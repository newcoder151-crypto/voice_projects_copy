"""Speaker labels for `transcribe file`: merge logic, writer output, service wiring and (if the models are there) the real model."""
import contextlib
import importlib.metadata
import json
import sys
import threading
import time
import types
from pathlib import Path

import numpy as np
import pytest

from voice.asr import Transcriber
from voice.cli import parse_args
from voice.diarize import (DiarizationCancelled, PyannoteDiarizer, SherpaDiarizer, Turn, _progress_hook,
                           _turns_from_output, build_diarizer)
from voice.models import Segment, Word
from voice.progress import FileProgress  # noqa: F401  (patched by name in the service tests)
from voice.transcribe.service import TranscribeService, _TurnsJob
from voice.transcribe.speakers import assign_speakers
from voice.transcribe.writer import _segment_dict, _txt_line, write_file_transcript


def words(*items):
    """words(("Hello", 1.0, 1.4), ...) -> tuple of Word (Whisper style: a leading space on every word but the first)."""
    return tuple(Word(start, end, ("" if i == 0 else " ") + text) for i, (text, start, end) in enumerate(items))


def seg(start, end, text, w=None, conf=0.9):
    return Segment(start, end, text, conf, "en", words=w)


# ---------------------------------------------------------------- assign_speakers

def test_two_speakers_are_numbered_by_first_appearance_not_by_cluster_id():
    segments = [seg(1.0, 3.0, "Good morning."), seg(4.0, 6.0, "Hello, I need help.")]
    turns = [Turn(0.9, 3.1, 7), Turn(3.9, 6.1, 3)]  # raw ids 7 and 3: the first one to speak is still Speaker 1
    out = assign_speakers(segments, turns)
    assert [(s.speaker, s.text) for s in out] == [(1, "Good morning."), (2, "Hello, I need help.")]


def test_segment_is_split_where_the_speaker_changes():
    w = words(("Yes.", 1.0, 1.4), ("And", 2.1, 2.3), ("where", 2.3, 2.6), ("were", 2.6, 2.8), ("you?", 2.8, 3.2))
    segments = [seg(1.0, 3.2, "Yes. And where were you?", w)]
    turns = [Turn(0.9, 1.8, 0), Turn(2.0, 3.3, 1)]
    out = assign_speakers(segments, turns)
    assert [(s.speaker, s.text) for s in out] == [(1, "Yes."), (2, "And where were you?")]
    assert (out[1].start, out[1].end) == (2.1, 3.2)  # times come from the first and last word of the piece
    assert all(s.words is None for s in out)


def test_segment_inside_one_turn_is_kept_exactly_as_whisper_made_it():
    w = words(("Hello", 1.0, 1.3), ("there.", 1.3, 1.8))
    original = seg(0.95, 1.85, "Hello there.", w)
    out = assign_speakers([original], [Turn(0.5, 2.5, 0)])
    assert (out[0].start, out[0].end, out[0].text, out[0].confidence) == (0.95, 1.85, "Hello there.", 0.9)


def test_a_lone_short_word_between_two_words_of_another_speaker_is_a_boundary_error():
    w = words(("I", 1.0, 1.2), ("really", 1.2, 1.5), ("do", 1.5, 1.7), ("think", 1.7, 2.0), ("so.", 2.0, 2.3))
    # the second speaker's turn clips only the word "do" (1.5-1.7)
    turns = [Turn(0.9, 1.5, 0), Turn(1.5, 1.7, 1), Turn(1.7, 2.4, 0)]
    out = assign_speakers([seg(1.0, 2.3, "I really do think so.", w)], turns)
    assert [(s.speaker, s.text) for s in out] == [(1, "I really do think so.")]


def test_a_real_one_word_answer_at_the_end_is_kept():
    w = words(("Are", 1.0, 1.2), ("you", 1.2, 1.4), ("sure?", 1.4, 1.9), ("Yes.", 2.0, 2.5))
    turns = [Turn(0.9, 1.95, 0), Turn(1.96, 2.6, 1)]
    out = assign_speakers([seg(1.0, 2.5, "Are you sure? Yes.", w)], turns)
    assert [(s.speaker, s.text) for s in out] == [(1, "Are you sure?"), (2, "Yes.")]


def test_word_in_a_gap_goes_to_the_nearest_turn():
    w = words(("Hold", 1.0, 1.3), ("on.", 1.4, 1.7))  # "on." falls in the gap 1.5-3.0 between the turns, closer to the first
    out = assign_speakers([seg(1.0, 1.7, "Hold on.", w)], [Turn(0.5, 1.5, 0), Turn(3.0, 4.0, 1)])
    assert [s.speaker for s in out] == [1]


def test_segment_without_word_times_gets_the_speaker_it_overlaps_most():
    out = assign_speakers([seg(1.0, 5.0, "a long sentence")], [Turn(0.0, 2.0, 0), Turn(2.0, 6.0, 1)])
    assert out[0].speaker == 1 and out[0].text == "a long sentence"


def test_neighbouring_pieces_of_one_speaker_are_joined_up_to_the_gap_and_length_limits():
    segments = [seg(0.0, 2.0, "One."), seg(2.5, 4.0, "Two."), seg(9.0, 10.0, "Three."), seg(10.2, 11.0, "Four.")]
    turns = [Turn(0.0, 11.0, 0)]
    out = assign_speakers(segments, turns, merge_gap_seconds=1.5, max_turn_seconds=30)
    assert [(s.start, s.end, s.text) for s in out] == [(0.0, 4.0, "One. Two."), (9.0, 11.0, "Three. Four.")]
    no_merge = assign_speakers(segments, turns, merge_gap_seconds=0, max_turn_seconds=30)
    assert len(no_merge) == 4
    capped = assign_speakers(segments, turns, merge_gap_seconds=1.5, max_turn_seconds=3)
    assert len(capped) == 3  # "One. Two." would be 4 s long


def test_no_turns_means_no_labels():
    out = assign_speakers([seg(0.0, 1.0, "Hi.")], [])
    assert out[0].speaker is None and out[0].text == "Hi."


def test_overlapping_speech_goes_to_the_speaker_with_more_of_the_word():
    w = words(("okay", 1.0, 1.5))
    segments = [seg(0.0, 0.9, "Right."), seg(1.0, 1.5, "okay", w)]
    # raw speaker 0 talks until 1.1, raw speaker 1 from 1.0: the word overlaps speaker 1 for 0.5 s and speaker 0 for 0.1 s
    out = assign_speakers(segments, [Turn(0.0, 1.1, 0), Turn(1.0, 2.0, 1)], merge_gap_seconds=0)
    assert [(s.speaker, s.text) for s in out] == [(1, "Right."), (2, "okay")]


# ---------------------------------------------------------------- writer

def test_txt_line_shows_timestamp_speaker_and_text():
    s = Segment(1.2, 4.8, "Good morning.", 0.9, "en", speaker=1)
    assert _txt_line(s, True) == "[00:00:01.200 --> 00:00:04.800] Speaker 1: Good morning."
    assert _txt_line(s, False) == "Speaker 1: Good morning."
    assert _txt_line(Segment(1.2, 4.8, "Good morning."), True) == "[00:00:01.200 --> 00:00:04.800] Good morning."


def test_json_segment_has_speaker_only_when_labelled():
    labelled = _segment_dict(Segment(1.0, 2.0, "Hi.", 0.5, "en", speaker=2))
    assert list(labelled) == ["start", "end", "speaker", "text", "confidence", "language"] and labelled["speaker"] == "Speaker 2"
    assert "speaker" not in _segment_dict(Segment(1.0, 2.0, "Hi.", 0.5, "en"))


def test_file_transcript_lists_the_speakers(tmp_path):
    segments = [Segment(0.0, 2.0, "Hello.", 0.9, "en", speaker=1), Segment(2.5, 3.5, "Hi.", 0.9, "en", speaker=2),
                Segment(4.0, 6.0, "How are you?", 0.9, "en", speaker=1)]
    txt, js = write_file_transcript(tmp_path, Path("call.wav"), segments)
    assert txt.read_text().splitlines() == [
        "[00:00:00.000 --> 00:00:02.000] Speaker 1: Hello.",
        "[00:00:02.500 --> 00:00:03.500] Speaker 2: Hi.",
        "[00:00:04.000 --> 00:00:06.000] Speaker 1: How are you?",
    ]
    doc = json.loads(js.read_text())
    assert doc["speakers"] == [{"speaker": "Speaker 1", "segments": 2, "speaking_seconds": 4.0},
                               {"speaker": "Speaker 2", "segments": 1, "speaking_seconds": 1.0}]
    assert doc["text"] == "Hello. Hi. How are you?"


def test_file_transcript_without_speakers_has_no_speaker_keys(tmp_path):
    _, js = write_file_transcript(tmp_path, Path("a.wav"), [Segment(0.0, 1.0, "Hi.", 0.9, "en")])
    doc = json.loads(js.read_text())
    assert "speakers" not in doc and "speaker" not in doc["segments"][0]


# ---------------------------------------------------------------- service

class SpeakerTranscriber:
    """Whisper stand-in that returns two sentences with word times, and remembers how it was called."""

    def __init__(self, events=None, error=None, wait_for=None):
        self.kwargs, self.events, self.error, self.wait_for = None, events, error, wait_for

    def transcribe_file(self, path, language=None, initial_prompt=None, show_progress=True, profile=None,
                        word_timestamps=False):
        if self.events is not None:
            self.events.append("whisper")
        if self.wait_for is not None:  # "Whisper is still busy until the speaker model has started"
            assert self.wait_for.wait(5), "speaker model never started while Whisper was running"
        if self.error:
            raise self.error
        self.kwargs = {"profile": profile, "word_timestamps": word_timestamps}
        w1 = words(("Good", 1.0, 1.3), ("morning.", 1.3, 1.9))
        w2 = words(("Hello,", 4.0, 4.4), ("I", 4.4, 4.5), ("need", 4.5, 4.8), ("help.", 4.8, 5.3))
        return [seg(1.0, 1.9, "Good morning.", w1), seg(4.0, 5.3, "Hello, I need help.", w2)]


class FakeDiarizer:
    def __init__(self, turns=None, error=None, events=None):
        self.turns, self.error, self.calls, self.loaded, self.events = turns, error, [], 0, events
        self.started = threading.Event()

    def load(self):
        self.loaded += 1

    def diarize(self, audio, num_speakers=None, cancel=None, on_progress=None):
        self.started.set()
        if self.events is not None:
            self.events.append("diarize")
        self.calls.append((len(audio), num_speakers))
        if self.error:
            raise self.error
        return self.turns


@pytest.fixture
def fake_audio(monkeypatch):
    monkeypatch.setattr("voice.diarize.load_audio", lambda path, rate=16000: np.zeros(16000 * 8, dtype=np.float32))


def build(make_cfg, diarizer, **overrides):
    cfg = make_cfg({"diarization.enabled": True, **overrides})
    transcriber = SpeakerTranscriber()
    return TranscribeService(cfg, transcriber, diarizer=diarizer), transcriber


TURNS = [Turn(0.9, 2.0, 0), Turn(3.9, 5.4, 1)]


def test_file_gets_speaker_labels(make_cfg, tmp_path, fake_audio):
    diarizer = FakeDiarizer(TURNS)
    service, transcriber = build(make_cfg, diarizer)
    txt, js = service.process_file(tmp_path / "call.wav")
    assert txt.read_text().splitlines() == [
        "[00:00:01.000 --> 00:00:01.900] Speaker 1: Good morning.",
        "[00:00:04.000 --> 00:00:05.300] Speaker 2: Hello, I need help.",
    ]
    assert transcriber.kwargs == {"profile": "transcribe", "word_timestamps": True}
    assert diarizer.calls == [(16000 * 8, None)]  # number of speakers not set: detected automatically
    assert [s["speaker"] for s in json.loads(js.read_text())["segments"]] == ["Speaker 1", "Speaker 2"]


def test_number_of_speakers_from_settings_and_from_the_command_line(make_cfg, tmp_path, fake_audio):
    diarizer = FakeDiarizer(TURNS)
    service, _ = build(make_cfg, diarizer, **{"diarization.num_speakers": 3})
    service.process_file(tmp_path / "a.wav")
    service.configure(num_speakers=2)
    service.process_file(tmp_path / "b.wav")
    assert [n for _, n in diarizer.calls] == [3, 2]


def test_labels_off_means_plain_whisper_call_and_no_diarizer(make_cfg, tmp_path):
    diarizer = FakeDiarizer(TURNS)
    service, transcriber = build(make_cfg, diarizer)
    service.configure(speakers=False)
    txt, _ = service.process_file(tmp_path / "a.wav")
    assert transcriber.kwargs == {"profile": "transcribe", "word_timestamps": False}
    assert "Speaker" not in txt.read_text() and diarizer.calls == []


def test_a_diarization_failure_still_writes_the_transcript(make_cfg, tmp_path, fake_audio, caplog):
    service, _ = build(make_cfg, FakeDiarizer(error=RuntimeError("boom")))
    txt, _ = service.process_file(tmp_path / "a.wav")
    assert txt.read_text().splitlines() == ["[00:00:01.000 --> 00:00:01.900] Good morning.",
                                            "[00:00:04.000 --> 00:00:05.300] Hello, I need help."]
    assert "WITHOUT speaker labels" in caplog.text


def test_prepare_loads_the_diarizer_only_when_labels_are_on(make_cfg):
    diarizer = FakeDiarizer(TURNS)
    service, _ = build(make_cfg, diarizer)
    service.prepare()
    assert diarizer.loaded == 1
    off, _ = build(make_cfg, diarizer, **{"diarization.enabled": False})
    off.prepare()
    assert diarizer.loaded == 1


@pytest.mark.parametrize("backend", ["pyannote", "sherpa"])
def test_missing_speaker_model_gives_the_fix(make_cfg, tmp_path, backend):
    cfg = make_cfg({"diarization.enabled": True, "diarization.backend": backend,
                    "diarization.pyannote_model": str(tmp_path / "no-such-folder"),
                    "diarization.segmentation_model": str(tmp_path / "nope.onnx"),
                    "diarization.embedding_model": str(tmp_path / "nope2.onnx")})
    service = TranscribeService(cfg, SpeakerTranscriber())
    with pytest.raises(FileNotFoundError, match="download_models.py"):
        service.prepare()


def test_live_transcription_is_never_labelled(make_cfg):
    from voice.models import Utterance
    from conftest import FakeTranscriber

    cfg = make_cfg({"diarization.enabled": True, "transcribe.timestamps_in_txt": False})
    service = TranscribeService(cfg, FakeTranscriber("good morning"), diarizer=FakeDiarizer(TURNS))
    service.handle_utterance(Utterance(np.zeros(16000, dtype=np.float32), 10.0, 11.0))
    session = service._session
    service.close()
    assert session.txt_path.read_text() == "good morning\n"


# ---------------------------------------------------------------- command line

def test_cli_speaker_flags_exist_for_transcribe_only():
    assert parse_args(["transcribe", "file", "a.wav", "--speakers", "2"]).speakers == 2
    assert parse_args(["transcribe", "watch", "--no-speakers"]).no_speakers is True
    assert parse_args(["transcribe", "file", "a.wav"]).speakers is None
    with pytest.raises(SystemExit):
        parse_args(["dial", "file", "a.wav", "--speakers", "2"])


# ---------------------------------------------------------------- Whisper word times (opt-in, dial never asks)

class _Info:
    language = "en"
    duration = 10.0


class _W:
    def __init__(self, start, end, word):
        self.start, self.end, self.word = start, end, word


class _Seg:
    def __init__(self, start, end, text, words=None):
        self.start, self.end, self.text, self.avg_logprob = start, end, text, -0.1
        if words is not None:
            self.words = words


class _RecordingModel:
    def __init__(self):
        self.kwargs = None

    def transcribe(self, audio, **kwargs):
        self.kwargs = kwargs
        words = [_W(0.0, 0.5, " Hello"), _W(0.5, 1.0, " there.")] if kwargs.get("word_timestamps") else None
        return iter([_Seg(0.0, 1.0, "Hello there.", words)]), _Info()


def _transcriber(monkeypatch, make_cfg, tmp_path):
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "16.1.0")
    (tmp_path / "m").mkdir(exist_ok=True)
    model = _RecordingModel()
    cfg = make_cfg({"asr.model_path": str(tmp_path / "m")})
    monkeypatch.setattr(Transcriber, "_create_model", lambda self: model)
    return Transcriber(cfg), model


def test_word_timestamps_are_asked_for_only_on_request(monkeypatch, make_cfg, tmp_path):
    transcriber, model = _transcriber(monkeypatch, make_cfg, tmp_path)
    plain = transcriber.transcribe_file(tmp_path / "a.wav", profile="transcribe", show_progress=False)
    assert "word_timestamps" not in model.kwargs and plain[0].words is None
    labelled = transcriber.transcribe_file(tmp_path / "a.wav", profile="transcribe", show_progress=False,
                                           word_timestamps=True)
    assert model.kwargs["word_timestamps"] is True
    assert [(w.start, w.end, w.text) for w in labelled[0].words] == [(0.0, 0.5, " Hello"), (0.5, 1.0, " there.")]
    transcriber.transcribe_array(np.zeros(16000, dtype=np.float32), profile="dial")
    assert "word_timestamps" not in model.kwargs  # live and dial calls are unchanged


# ---------------------------------------------------------------- the real models (skipped when they are not installed)

def test_real_diarizer_loads_and_runs(make_cfg):
    cfg = make_cfg()
    root = Path(__file__).resolve().parent.parent
    if not (cfg.path("diarization.segmentation_model").is_file() and cfg.path("diarization.embedding_model").is_file()):
        pytest.skip(f"speaker models not downloaded (python scripts/download_models.py); looked in {root / 'models'}")
    turns = SherpaDiarizer(cfg).diarize(np.zeros(16000 * 3, dtype=np.float32))
    assert turns == []  # silence has no speakers


# ---------------------------------------------------------------- backends: pyannote community-1

def test_backend_is_chosen_by_settings(make_cfg):
    assert isinstance(build_diarizer(make_cfg()), PyannoteDiarizer)  # the shipped default
    assert isinstance(build_diarizer(make_cfg({"diarization.backend": "sherpa"})), SherpaDiarizer)
    with pytest.raises(ValueError, match="pyannote' or 'sherpa"):
        build_diarizer(make_cfg({"diarization.backend": "whisperx"}))


class _Output:
    """pyannote.audio 4 result object."""

    def __init__(self, exclusive=None, full=None):
        if exclusive is not None:
            self.exclusive_speaker_diarization = exclusive
        if full is not None:
            self.speaker_diarization = full


def _annotation(*items):
    core = pytest.importorskip("pyannote.core")
    annotation = core.Annotation()
    for start, end, label in items:
        annotation[core.Segment(start, end)] = label
    return annotation


def test_pyannote_result_becomes_turns_numbered_in_order_of_appearance():
    annotation = _annotation((5.0, 6.0, "SPEAKER_00"), (0.0, 2.0, "SPEAKER_07"), (2.5, 4.0, "SPEAKER_00"))
    turns = _turns_from_output(_Output(exclusive=annotation))
    assert turns == [Turn(0.0, 2.0, 0), Turn(2.5, 4.0, 1), Turn(5.0, 6.0, 1)]


def test_exclusive_diarization_is_preferred_and_old_annotation_result_still_works():
    exclusive = _annotation((0.0, 1.0, "A"))
    full = _annotation((0.0, 1.0, "A"), (0.5, 1.5, "B"))
    assert len(_turns_from_output(_Output(exclusive=exclusive, full=full))) == 1
    assert len(_turns_from_output(_Output(full=full))) == 2
    assert len(_turns_from_output(full)) == 2  # pyannote.audio 3 returned the Annotation itself


class _FakePipeline:
    def __init__(self, output, fail_on_gpu=False):
        self.output, self.calls, self.device, self.fail_on_gpu = output, [], None, fail_on_gpu

    def to(self, device):
        self.device = device

    def __call__(self, data, hook=None, **options):
        if hook is not None:
            hook("segmentation", None, total=10, completed=5)  # pyannote reports progress like this
        if self.fail_on_gpu and self.device == "cuda":
            raise _OutOfMemory("CUDA out of memory")
        self.calls.append((data, options, self.device))
        return self.output


class _OutOfMemory(RuntimeError):
    pass


class _Tensor:
    def __init__(self, array):
        self.array = array

    def unsqueeze(self, axis):
        return types.SimpleNamespace(shape=np.expand_dims(self.array, axis).shape)


@pytest.fixture
def fake_pyannote(monkeypatch, tmp_path):
    """Fake torch + pyannote.audio, and a model folder that looks downloaded."""
    folder = tmp_path / "community-1"
    folder.mkdir()
    (folder / "config.yaml").write_text("pipeline: fake\n")
    state = types.SimpleNamespace(pipeline=_FakePipeline(_Output(exclusive=_annotation((0.0, 2.0, "A"), (3.0, 5.0, "B")))),
                                  loaded_from=None, cuda=False)
    torch = types.ModuleType("torch")
    torch.from_numpy = _Tensor
    torch.device = lambda name: name
    torch.inference_mode = lambda: contextlib.nullcontext()
    torch.cuda = types.SimpleNamespace(is_available=lambda: state.cuda, OutOfMemoryError=_OutOfMemory,
                                       empty_cache=lambda: None)
    audio = types.ModuleType("pyannote.audio")

    class Pipeline:
        @staticmethod
        def from_pretrained(path):
            state.loaded_from = path
            return state.pipeline

    audio.Pipeline = Pipeline
    package = types.ModuleType("pyannote")
    package.audio = audio
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "pyannote", package)
    monkeypatch.setitem(sys.modules, "pyannote.audio", audio)
    state.folder = folder
    return state


def test_pyannote_diarizer_runs_the_pipeline_on_an_in_memory_waveform(make_cfg, fake_pyannote):
    cfg = make_cfg({"diarization.pyannote_model": str(fake_pyannote.folder)})
    turns = PyannoteDiarizer(cfg).diarize(np.zeros(16000 * 8, dtype=np.float32))
    assert turns == [Turn(0.0, 2.0, 0), Turn(3.0, 5.0, 1)]
    data, options, device = fake_pyannote.pipeline.calls[0]
    assert data["sample_rate"] == 16000 and data["waveform"].shape == (1, 16000 * 8)  # (channel, time)
    assert options == {} and device == "cpu" and fake_pyannote.loaded_from == str(fake_pyannote.folder)


def test_pyannote_speaker_count_options(make_cfg, fake_pyannote):
    audio = np.zeros(16000, dtype=np.float32)
    cfg = make_cfg({"diarization.pyannote_model": str(fake_pyannote.folder),
                    "diarization.min_speakers": 2, "diarization.max_speakers": 5})
    diarizer = PyannoteDiarizer(cfg)
    diarizer.diarize(audio)
    diarizer.diarize(audio, num_speakers=3)  # a known count wins over the limits
    assert [options for _, options, _ in fake_pyannote.pipeline.calls] == [{"min_speakers": 2, "max_speakers": 5},
                                                                           {"num_speakers": 3}]


def test_pyannote_uses_the_gpu_when_there_is_one_and_falls_back_to_cpu_when_it_is_full(make_cfg, fake_pyannote):
    fake_pyannote.cuda = True
    fake_pyannote.pipeline.fail_on_gpu = True
    cfg = make_cfg({"diarization.pyannote_model": str(fake_pyannote.folder)})
    diarizer = PyannoteDiarizer(cfg)
    turns = diarizer.diarize(np.zeros(16000, dtype=np.float32))
    assert len(turns) == 2 and fake_pyannote.pipeline.device == "cpu"  # started on cuda, ran out of memory, finished on cpu
    diarizer.diarize(np.zeros(16000, dtype=np.float32))
    assert [device for _, _, device in fake_pyannote.pipeline.calls] == ["cpu", "cpu"]


def test_pyannote_other_errors_are_not_swallowed(make_cfg, fake_pyannote):
    fake_pyannote.pipeline = _FakePipeline(None)  # output None -> conversion fails
    cfg = make_cfg({"diarization.pyannote_model": str(fake_pyannote.folder)})
    with pytest.raises(Exception):
        PyannoteDiarizer(cfg).diarize(np.zeros(16000, dtype=np.float32))


def test_pyannote_not_installed_gives_the_fix(make_cfg, tmp_path, monkeypatch):
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "config.yaml").write_text("x: 1\n")
    monkeypatch.setitem(sys.modules, "pyannote.audio", None)  # makes `import pyannote.audio` fail
    cfg = make_cfg({"diarization.pyannote_model": str(tmp_path / "model")})
    with pytest.raises(RuntimeError, match="requirements-diarization.txt"):
        PyannoteDiarizer(cfg).load()


def test_service_uses_the_pyannote_backend_end_to_end(make_cfg, fake_pyannote, fake_audio, tmp_path):
    fake_pyannote.pipeline = _FakePipeline(_Output(exclusive=_annotation((0.9, 2.0, "X"), (3.9, 5.4, "Y"))))
    cfg = make_cfg({"diarization.enabled": True, "diarization.pyannote_model": str(fake_pyannote.folder)})
    service = TranscribeService(cfg, SpeakerTranscriber())
    service.prepare()
    txt, _ = service.process_file(tmp_path / "talk.wav")
    assert txt.read_text().splitlines() == ["[00:00:01.000 --> 00:00:01.900] Speaker 1: Good morning.",
                                            "[00:00:04.000 --> 00:00:05.300] Speaker 2: Hello, I need help."]


# ---------------------------------------------------------------- stability: Ctrl+C, progress, GPU memory, order

def test_speaker_thread_is_a_daemon_so_ctrl_c_can_always_end_the_program():
    assert _TurnsJob(lambda job: [])._thread.daemon is True


def test_without_a_progress_bar_the_wait_logs_a_line_now_and_then(caplog):
    caplog.set_level("INFO")
    job = _TurnsJob(lambda job: (time.sleep(0.35), [Turn(0.0, 1.0, 0)])[1])
    job.start()
    assert job.wait("long.m4a", heartbeat=0.1) == [Turn(0.0, 1.0, 0)]
    assert "Identifying speakers in long.m4a" in caplog.text


def test_with_a_progress_bar_the_wait_logs_nothing(caplog):
    caplog.set_level("INFO")

    def work(job):
        job.has_bar = True
        time.sleep(0.3)
        return []

    job = _TurnsJob(work)
    job.start()
    job.wait("long.m4a", heartbeat=0.05)
    assert caplog.text == ""


def test_an_error_in_the_speaker_thread_reaches_the_caller():
    job = _TurnsJob(lambda job: (_ for _ in ()).throw(ValueError("bad audio")))
    job.start()
    with pytest.raises(ValueError, match="bad audio"):
        job.wait("a.wav", heartbeat=0.05)


def test_progress_hook_reports_one_smooth_fraction_and_stops_when_cancelled():
    seen, cancel = [], threading.Event()
    hook = _progress_hook(cancel, seen.append)
    hook("segmentation", None, total=10, completed=5)
    hook("segmentation", None, total=10, completed=10)
    hook("embeddings", None, total=4, completed=0)
    hook("embeddings", None, total=4, completed=4)
    hook("speaker_counting", None)  # steps without a total are ignored
    assert seen == pytest.approx([0.2, 0.4, 0.4, 0.95])
    assert seen == sorted(seen)  # never goes backwards
    cancel.set()
    with pytest.raises(DiarizationCancelled):
        hook("embeddings", None, total=4, completed=2)


def test_pyannote_diarizer_passes_progress_on(make_cfg, fake_pyannote):
    seen = []
    cfg = make_cfg({"diarization.pyannote_model": str(fake_pyannote.folder)})
    PyannoteDiarizer(cfg).diarize(np.zeros(16000, dtype=np.float32), on_progress=seen.append)
    assert seen == pytest.approx([0.2])  # the fake pipeline reports segmentation 5/10 once


class _FakeBar:
    """Stands in for FileProgress: records what the service does with the bar."""

    instances = []

    def __init__(self, label, enabled=True, min_seconds=60.0, status=None):
        self.label, self.enabled, self.min_seconds = label, enabled, min_seconds
        self.total, self.updates, self.closed, self.visible = None, [], None, True
        _FakeBar.instances.append(self)

    def begin(self, total):
        self.total = total

    def update_to(self, seconds):
        self.updates.append(seconds)

    def close(self, finished=True):
        self.closed = finished


class _ProgressDiarizer(FakeDiarizer):
    def diarize(self, audio, num_speakers=None, cancel=None, on_progress=None):
        if on_progress:
            on_progress(0.5)
        return super().diarize(audio, num_speakers, cancel, on_progress)


def test_speaker_progress_bar_runs_like_the_whisper_bar(make_cfg, tmp_path, fake_audio, monkeypatch):
    _FakeBar.instances.clear()
    monkeypatch.setattr("voice.transcribe.service.FileProgress", _FakeBar)
    cfg = make_cfg({"diarization.enabled": True})
    TranscribeService(cfg, SpeakerTranscriber(), diarizer=_ProgressDiarizer(TURNS)).process_file(tmp_path / "talk.m4a")
    (bar,) = _FakeBar.instances
    assert bar.label == "talk.m4a (speakers)" and bar.total == 8.0  # 8 s of fake audio
    assert bar.updates == [4.0] and bar.closed is True


def test_no_second_bar_when_speakers_run_next_to_whisper(make_cfg, tmp_path, fake_audio, monkeypatch):
    _FakeBar.instances.clear()
    monkeypatch.setattr("voice.transcribe.service.FileProgress", _FakeBar)
    cfg = make_cfg({"diarization.enabled": True, "diarization.parallel": True})
    TranscribeService(cfg, SpeakerTranscriber(), diarizer=_ProgressDiarizer(TURNS)).process_file(tmp_path / "talk.m4a")
    assert _FakeBar.instances == []


def test_the_bar_is_closed_unfinished_when_speaker_detection_fails(make_cfg, tmp_path, fake_audio, monkeypatch):
    _FakeBar.instances.clear()
    monkeypatch.setattr("voice.transcribe.service.FileProgress", _FakeBar)
    cfg = make_cfg({"diarization.enabled": True})
    TranscribeService(cfg, SpeakerTranscriber(), diarizer=FakeDiarizer(error=RuntimeError("boom"))).process_file(tmp_path / "a.wav")
    assert _FakeBar.instances[0].closed is False


def test_a_normal_run_logs_only_what_matters(make_cfg, tmp_path, fake_audio, caplog):
    caplog.set_level("INFO")
    service = TranscribeService(make_cfg({"diarization.enabled": True}), SpeakerTranscriber(), diarizer=FakeDiarizer(TURNS))
    service.process_file(tmp_path / "call.wav")
    assert [r.getMessage() for r in caplog.records] == [
        "Speakers found: 2 (Speaker 1 1 s, Speaker 2 1 s)",
        "call.wav -> call.txt (2 segments)",
    ]


def test_batch_size_is_applied_to_the_pyannote_pipeline(make_cfg, fake_pyannote):
    fake_pyannote.pipeline.segmentation_batch_size = 32
    fake_pyannote.pipeline.embedding_batch_size = 32
    PyannoteDiarizer(make_cfg({"diarization.pyannote_model": str(fake_pyannote.folder)})).load()
    assert (fake_pyannote.pipeline.segmentation_batch_size, fake_pyannote.pipeline.embedding_batch_size) == (8, 8)
    fake_pyannote.pipeline.segmentation_batch_size = 32
    PyannoteDiarizer(make_cfg({"diarization.pyannote_model": str(fake_pyannote.folder),
                               "diarization.batch_size": 0})).load()
    assert fake_pyannote.pipeline.segmentation_batch_size == 32  # 0 = leave pyannote's own value


def test_gpu_fallback_warns_that_it_is_slow(make_cfg, fake_pyannote, caplog):
    fake_pyannote.cuda = True
    fake_pyannote.pipeline.fail_on_gpu = True
    PyannoteDiarizer(make_cfg({"diarization.pyannote_model": str(fake_pyannote.folder)})).diarize(
        np.zeros(16000, dtype=np.float32))
    assert "continuing on the CPU" in caplog.text and "batch_size" in caplog.text


def test_speakers_are_found_after_whisper_by_default(make_cfg, tmp_path, fake_audio):
    events = []
    service = TranscribeService(make_cfg({"diarization.enabled": True}), SpeakerTranscriber(events=events),
                                diarizer=FakeDiarizer(TURNS, events=events))
    service.process_file(tmp_path / "a.wav")
    assert events == ["whisper", "diarize"]


def test_with_parallel_the_speaker_model_runs_while_whisper_is_still_working(make_cfg, tmp_path, fake_audio):
    diarizer = FakeDiarizer(TURNS)
    transcriber = SpeakerTranscriber(wait_for=diarizer.started)  # fails unless diarization started during Whisper
    cfg = make_cfg({"diarization.enabled": True, "diarization.parallel": True})
    TranscribeService(cfg, transcriber, diarizer=diarizer).process_file(tmp_path / "a.wav")
    assert diarizer.calls


def test_a_whisper_failure_cancels_the_speaker_thread(make_cfg, tmp_path, fake_audio):
    jobs = []
    real_init = _TurnsJob.__init__

    def spy(self, work):
        real_init(self, work)
        jobs.append(self)

    cfg = make_cfg({"diarization.enabled": True, "diarization.parallel": True})
    service = TranscribeService(cfg, SpeakerTranscriber(error=KeyboardInterrupt()), diarizer=FakeDiarizer(TURNS))
    _TurnsJob.__init__ = spy
    try:
        with pytest.raises(KeyboardInterrupt):
            service.process_file(tmp_path / "a.wav")
    finally:
        _TurnsJob.__init__ = real_init
    assert jobs and jobs[0].cancel.is_set()
