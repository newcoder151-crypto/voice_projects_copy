import importlib.metadata

import pytest

from voice.asr import Transcriber, check_av_version


def test_av_19_is_rejected_with_fix(monkeypatch):
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "19.0.2")
    with pytest.raises(ValueError, match=r'av==16\.1\.0'):
        check_av_version()


@pytest.mark.parametrize("version", ["16.1.0", "18.1.1", "14.0.0"])
def test_older_av_is_accepted(monkeypatch, version):
    monkeypatch.setattr(importlib.metadata, "version", lambda name: version)
    check_av_version()


def test_load_stops_on_bad_av_before_touching_model(monkeypatch, make_cfg, tmp_path):
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "19.0.2")
    (tmp_path / "model").mkdir()
    cfg = make_cfg({"asr.model_path": str(tmp_path / "model")})
    with pytest.raises(ValueError, match="too new"):
        Transcriber(cfg).load()


class _Info:
    language = "en"
    duration = 100.0


class _Seg:
    def __init__(self, start, end, text):
        self.start, self.end, self.text, self.avg_logprob = start, end, text, -0.1


class _OomModel:
    def transcribe(self, audio, **kwargs):
        def generate():
            raise RuntimeError("CUDA failed with error out of memory")
            yield  # makes this a generator, like the real one that fails while iterating

        return generate(), _Info()


class _GoodModel:
    def transcribe(self, audio, **kwargs):
        return iter([_Seg(0, 40, "hello"), _Seg(40, 90, "world")]), _Info()


def _prepare(monkeypatch, make_cfg, tmp_path, models, overrides=None):
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "16.1.0")
    (tmp_path / "m").mkdir(exist_ok=True)
    cfg = make_cfg({"asr.model_path": str(tmp_path / "m"), **(overrides or {})})
    created = []

    def fake_create(self):
        created.append((self._device, self._compute_type, self._beam_size))
        return models[len(created) - 1]

    monkeypatch.setattr(Transcriber, "_create_model", fake_create)
    return cfg, created


def test_gpu_out_of_memory_retries_with_lower_settings(monkeypatch, make_cfg, tmp_path):
    cfg, created = _prepare(
        monkeypatch, make_cfg, tmp_path, [_OomModel(), _GoodModel()],
        {"asr.oom_fallback": [{"compute_type": "int8", "beam_size": 1}]},
    )
    first = (cfg.get("asr.device"), cfg.get("asr.compute_type"), cfg.get("asr.beam_size"))
    segments = Transcriber(cfg).transcribe_file("x.wav")
    assert [s.text for s in segments] == ["hello", "world"]
    assert created == [first, (first[0], "int8", 1)]


def test_out_of_memory_without_fallback_still_raises(monkeypatch, make_cfg, tmp_path):
    cfg, _ = _prepare(monkeypatch, make_cfg, tmp_path, [_OomModel()], {"asr.oom_fallback": []})
    with pytest.raises(RuntimeError, match="out of memory"):
        Transcriber(cfg).transcribe_file("x.wav")


def test_other_runtime_errors_are_not_retried(monkeypatch, make_cfg, tmp_path):
    class Broken:
        def transcribe(self, audio, **kwargs):
            raise RuntimeError("something else")

    cfg, created = _prepare(monkeypatch, make_cfg, tmp_path, [Broken(), _GoodModel()])
    with pytest.raises(RuntimeError, match="something else"):
        Transcriber(cfg).transcribe_file("x.wav")
    assert len(created) == 1


class _Recorder:
    """Stands in for FileProgress and records how it is used."""

    instances = []

    def __init__(self, label, enabled=True, min_seconds=60, status=None):
        self.events = [("init", label, enabled, min_seconds)]
        _Recorder.instances.append(self)

    def begin(self, total):
        self.events.append(("begin", total))

    def update_to(self, seconds):
        self.events.append(("at", seconds))

    def close(self, finished=True):
        self.events.append(("close", finished))


def test_file_progress_follows_segments(monkeypatch, make_cfg, tmp_path):
    _Recorder.instances = []
    cfg, _ = _prepare(monkeypatch, make_cfg, tmp_path, [_GoodModel()])
    monkeypatch.setattr("voice.asr.FileProgress", _Recorder)
    Transcriber(cfg).transcribe_file("/some/dir/talk.ogg")
    (bar,) = _Recorder.instances
    assert bar.events[0] == ("init", "talk.ogg", True, 60.0)
    assert ("begin", 100.0) in bar.events
    assert ("at", 40.0) in bar.events and ("at", 90.0) in bar.events
    assert bar.events[-1] == ("close", True)


def test_no_progress_label_for_live_phrases(monkeypatch, make_cfg, tmp_path):
    import numpy as np

    _Recorder.instances = []
    cfg, _ = _prepare(monkeypatch, make_cfg, tmp_path, [_GoodModel()])
    monkeypatch.setattr("voice.asr.FileProgress", _Recorder)
    Transcriber(cfg).transcribe_array(np.zeros(16000, dtype=np.float32), offset=5.0)
    assert _Recorder.instances[0].events[0][2] is False  # progress disabled


class _FailsMidWayModel:
    """Yields two segments, then runs out of GPU memory."""

    def transcribe(self, audio, **kwargs):
        def generate():
            yield _Seg(0, 30, "first part")
            yield _Seg(30, 52, "second part")
            raise RuntimeError("CUDA failed with error out of memory")

        return generate(), _Info()


class _ResumeModel:
    """Re-reads the whole audio after the retry, like the real model does."""

    def transcribe(self, audio, **kwargs):
        return iter([_Seg(0, 30, "first part"), _Seg(30.1, 52.1, "second part"),
                     _Seg(52.1, 80, "third part"), _Seg(80, 99, "fourth part")]), _Info()


def test_retry_keeps_one_bar_and_does_not_repeat_text(monkeypatch, make_cfg, tmp_path):
    _Recorder.instances = []
    cfg, created = _prepare(
        monkeypatch, make_cfg, tmp_path, [_FailsMidWayModel(), _ResumeModel()],
        {"asr.oom_fallback": [{"compute_type": "int8", "beam_size": 1}]},
    )
    monkeypatch.setattr("voice.asr.FileProgress", _Recorder)
    segments = Transcriber(cfg).transcribe_file("long.ogg")
    assert [s.text for s in segments] == ["first part", "second part", "third part", "fourth part"]
    assert len(created) == 2
    assert len(_Recorder.instances) == 1  # a single bar for the whole run, not one per attempt
    events = _Recorder.instances[0].events
    assert [e for e in events if e[0] == "close"] == [("close", True)]


def test_failure_closes_the_bar_unfinished(monkeypatch, make_cfg, tmp_path):
    _Recorder.instances = []
    cfg, _ = _prepare(monkeypatch, make_cfg, tmp_path, [_FailsMidWayModel()], {"asr.oom_fallback": []})
    monkeypatch.setattr("voice.asr.FileProgress", _Recorder)
    with pytest.raises(RuntimeError):
        Transcriber(cfg).transcribe_file("long.ogg")
    assert _Recorder.instances[0].events[-1] == ("close", False)


def test_best_of_is_passed_to_the_model(monkeypatch, make_cfg, tmp_path):
    seen = {}

    class Spy:
        def transcribe(self, audio, **kwargs):
            seen.update(kwargs)
            return iter([]), _Info()

    cfg, _ = _prepare(monkeypatch, make_cfg, tmp_path, [Spy()], {"asr.best_of": 1})
    Transcriber(cfg).transcribe_file("x.wav", show_progress=False)
    assert seen["best_of"] == 1 and seen["beam_size"] == cfg.get("asr.beam_size")


# ------------------------------------------------------------------ anti-hallucination filtering and decoding options
class _StatSeg(_Seg):
    def __init__(self, start, end, text, avg_logprob=-0.2, no_speech_prob=0.01, compression_ratio=1.2):
        super().__init__(start, end, text)
        self.avg_logprob, self.no_speech_prob, self.compression_ratio = avg_logprob, no_speech_prob, compression_ratio


class _ListModel:
    def __init__(self, segments):
        self.segments = segments

    def transcribe(self, audio, **kwargs):
        return iter(self.segments), _Info()


INVENTED = [
    _StatSeg(0, 2, "Dial 8783987359 connect"),
    _StatSeg(2, 4, "Thanks for watching!", no_speech_prob=0.9),            # Whisper itself doubts there is speech
    _StatSeg(4, 6, "Good night.", avg_logprob=-1.6),                        # low confidence
    _StatSeg(6, 8, "Look look look look look"),                             # loop
    _StatSeg(8, 9, "fine words", compression_ratio=3.5),                    # repetitive
]


def test_the_dial_profile_drops_text_invented_from_noise(monkeypatch, make_cfg, tmp_path):
    import numpy as np

    cfg, _ = _prepare(monkeypatch, make_cfg, tmp_path, [_ListModel(INVENTED)])
    segments = Transcriber(cfg).transcribe_array(np.zeros(16000, dtype=np.float32), profile="dial")
    assert [s.text for s in segments] == ["Dial 8783987359 connect"]


def test_without_a_profile_nothing_is_filtered(monkeypatch, make_cfg, tmp_path):
    import numpy as np

    cfg, _ = _prepare(monkeypatch, make_cfg, tmp_path, [_ListModel(INVENTED)])
    assert len(Transcriber(cfg).transcribe_array(np.zeros(16000, dtype=np.float32))) == 5


def test_the_transcribe_profile_is_gentler_but_removes_known_phrases(monkeypatch, make_cfg, tmp_path):
    import numpy as np

    segments = [
        _StatSeg(0, 2, "This line was hard to hear", avg_logprob=-1.2, no_speech_prob=0.6),   # kept: real, noisy speech
        _StatSeg(2, 4, "Thanks for watching!"),                                              # on the blocklist
        _StatSeg(4, 6, "Look look look look look"),
    ]
    cfg, _ = _prepare(monkeypatch, make_cfg, tmp_path, [_ListModel(segments)])
    kept = Transcriber(cfg).transcribe_array(np.zeros(16000, dtype=np.float32), profile="transcribe")
    assert [s.text for s in kept] == ["This line was hard to hear"]


def test_decoding_options_come_from_the_config(monkeypatch, make_cfg, tmp_path):
    seen = {}

    class Spy:
        def transcribe(self, audio, **kwargs):
            seen.update(kwargs)
            return iter([]), _Info()

    cfg, _ = _prepare(
        monkeypatch, make_cfg, tmp_path, [Spy()],
        {"asr.temperature": [0.0], "asr.no_speech_threshold": 0.4, "asr.log_prob_threshold": -0.8,
         "asr.compression_ratio_threshold": 2.0},
    )
    Transcriber(cfg).transcribe_file("x.wav", show_progress=False)
    assert seen["temperature"] == [0.0]                       # no random re-sampling
    assert seen["no_speech_threshold"] == 0.4 and seen["log_prob_threshold"] == -0.8
    assert seen["compression_ratio_threshold"] == 2.0
    assert seen["condition_on_previous_text"] is False
