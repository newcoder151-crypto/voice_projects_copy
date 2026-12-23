"""Radio mode: transmissions, packing, words back to their transmission, one speaker per transmission, and the service."""
import logging

import numpy as np
import pytest

from voice.cli import _radio_mode, _whisper_config, parse_args
from voice.models import Segment, Word
from voice.transcribe import radio
from voice.transcribe.radio import (Transmission, assign_words, build_packs, estimate_voices, find_bursts,
                                    find_transmissions, is_placeholder, label_speakers, spectral_cluster,
                                    transcribe_transmissions, with_speech)
from voice.transcribe.service import TranscribeService

RATE = 16000


def net(spans, seconds=40.0):
    """Audio with sound only in `spans` (start, end seconds) and exact silence elsewhere."""
    audio = np.zeros(int(seconds * RATE), dtype=np.float32)
    for a, b in spans:
        t = np.arange(int((b - a) * RATE)) / RATE
        audio[int(a * RATE):int(b * RATE)] = 0.2 * np.sin(2 * np.pi * 300 * t) + 0.01
    return audio


SPANS = [(2.0, 6.0), (8.0, 10.0), (15.0, 24.0), (30.0, 33.0)]


# ------------------------------------------------------------------ transmissions

def test_transmissions_are_found_between_the_silences():
    assert [(round(a), round(b)) for a, b in find_bursts(net(SPANS))] == [(2, 6), (8, 10), (15, 24), (30, 33)]


def test_a_short_pause_stays_inside_one_transmission_and_a_click_is_ignored():
    audio = net(SPANS)
    audio[int(3.0 * RATE):int(3.3 * RATE)] = 0.0       # 0.3 s pause inside the first transmission
    audio[int(12.0 * RATE):int(12.1 * RATE)] = 0.3     # a 0.1 s click
    assert len(find_bursts(audio)) == 4


def test_padding_widens_but_never_runs_into_the_neighbour():
    txs = find_transmissions(net([(2.0, 6.0), (7.0, 9.0)]), pad_s=0.8)     # 1 s of silence between them
    assert txs[0].start == pytest.approx(1.2, abs=0.11) and txs[1].end == pytest.approx(9.8, abs=0.11)
    assert txs[0].end == pytest.approx(6.5, abs=0.11) and txs[1].start == pytest.approx(6.5, abs=0.11)  # they meet in the middle
    assert len(find_transmissions(net([(2.0, 6.0), (6.3, 9.0)]))) == 1       # a 0.3 s pause does not split a transmission


# ------------------------------------------------------------------ packing

def test_packs_hold_whole_transmissions_in_order_within_the_capacity():
    audio = net(SPANS)
    txs = find_transmissions(audio, pad_s=0.0)
    packs = build_packs(audio, txs, capacity_s=12.0, gap_s=0.7)
    assert [[i for *_, i in p.parts] for p in packs] == [[0, 1], [2], [3]]  # 4+0.7+2 fit; 9+0.7+3 = 12.7 does not fit in 12
    first = packs[0]
    assert first.parts[0][:2] == pytest.approx((0.0, 4.0), abs=0.15)
    assert first.parts[1][0] == pytest.approx(first.parts[0][1] + 0.7)         # the silence between the two
    assert len(first.audio) / RATE == pytest.approx(first.parts[1][1], abs=0.01)


def test_a_transmission_longer_than_the_capacity_gets_a_pack_of_its_own():
    audio = net([(1.0, 3.0), (5.0, 38.0)], seconds=40.0)
    packs = build_packs(audio, find_transmissions(audio, pad_s=0.0), capacity_s=28.0)
    assert [len(p.parts) for p in packs] == [1, 1]


# ------------------------------------------------------------------ words back to their transmission

def pack_of_two():
    audio = net([(10.0, 14.0), (20.0, 23.0)], seconds=30.0)
    txs = [Transmission(10.0, 14.0), Transmission(20.0, 23.0)]
    return build_packs(audio, txs, gap_s=0.7)[0], txs


def test_words_return_to_their_transmission_with_the_times_of_the_recording():
    pack, txs = pack_of_two()                  # pack time: tx0 0-4 s, silence 4-4.7 s, tx1 4.7-7.7 s
    words = tuple(Word(a, b, t) for a, b, t in ((0.5, 1.0, "Lima"), (1.0, 1.5, " this"), (1.5, 2.0, " is"), (2.0, 2.6, " Sierra"),
                                               (5.0, 5.5, " Roger"), (5.6, 6.2, " out")))
    out = assign_words(pack, [Segment(0.5, 6.2, "x", 0.8, "en", words=words)], txs)
    assert [w.text for w in out[0][0]] == ["Lima", " this", " is", " Sierra"]
    assert [w.text for w in out[1][0]] == [" Roger", " out"]
    assert out[0][0][0].start == pytest.approx(10.5) and out[1][0][0].start == pytest.approx(20.0 + (5.0 - 4.7))


def test_words_invented_in_the_silence_between_transmissions_are_dropped():
    pack, txs = pack_of_two()
    words = (Word(0.5, 1.0, "Lima"), Word(4.2, 4.6, " Thank"), Word(4.6, 4.69, " you"))   # the last two are inside the silence
    out = assign_words(pack, [Segment(0.5, 4.69, "x", None, "en", words=words)], txs)
    assert [w.text for w in out[0][0]] == ["Lima"] and 1 not in out


def test_a_segment_without_word_times_goes_where_its_middle_is():
    pack, txs = pack_of_two()
    out = assign_words(pack, [Segment(5.0, 7.0, " affirm", 0.7, "en")], txs)
    assert [w.text for w in out[1][0]] == [" affirm"]


class Echo:
    """Whisper stand-in: says one word per transmission of the pack it is given, plus one invented word in each gap."""

    def __init__(self, txs, audio, plan=None):
        self.calls, self.txs, self.audio = [], txs, audio

    def transcribe_array(self, pack_audio, offset=0.0, language=None, initial_prompt=None, profile=None, word_timestamps=False):
        self.calls.append((language, initial_prompt, profile, word_timestamps))
        packs = build_packs(self.audio, self.txs)
        pack = next(p for p in packs if len(p.audio) == len(pack_audio) and np.array_equal(p.audio, pack_audio))
        words = []
        for k, (a, b, index) in enumerate(pack.parts):
            words.append(Word(a + 0.1, a + 0.5, f" word{index}"))
            if k + 1 < len(pack.parts):
                words.append(Word(b + 0.2, b + 0.5, " invented"))
        return [Segment(words[0].start, words[-1].end, "".join(w.text for w in words), 0.9, "en", words=tuple(words))]


def test_one_segment_per_transmission_with_text_and_recording_times():
    audio = net(SPANS)
    txs = find_transmissions(audio)
    echo = Echo(txs, audio)
    out = transcribe_transmissions(echo, audio, txs, language=None, prompt="Alpha Tango", profile="transcribe")
    assert [s.text for s in out] == ["word0", "word1", "word2", "word3"]            # nothing from the gaps
    assert all(tx.start <= s.start < s.end <= tx.end for s, tx in zip(out, txs))      # times inside their transmission
    assert echo.calls[0] == (None, "Alpha Tango", "transcribe", True)
    assert all(call[0] == "en" for call in echo.calls[1:])                          # language decided once, on the first window


# ------------------------------------------------------------------ one speaker per transmission

def voices(n_voices, per_voice, rng, dim=32, noise=0.25):
    centres = rng.standard_normal((n_voices, dim))
    rows = [centres[v] + noise * rng.standard_normal(dim) for _ in range(per_voice) for v in range(n_voices)]
    truth = [v for _ in range(per_voice) for v in range(n_voices)]
    return np.array(rows, dtype=np.float32), truth


def test_spectral_clustering_finds_the_voices():
    vectors, truth = voices(4, 12, np.random.default_rng(0))
    labels = spectral_cluster(vectors, 4)
    assert len(set(labels)) == 4
    for v in range(4):
        assert len({labels[i] for i, t in enumerate(truth) if t == v}) == 1


def test_clustering_is_balanced_when_a_few_outliers_are_present():
    """Average-linkage turned this into one giant group plus the outliers; the spectral method keeps the voices apart."""
    rng = np.random.default_rng(2)
    vectors, truth = voices(3, 30, rng)
    outliers = 3 * rng.standard_normal((3, vectors.shape[1])).astype(np.float32)
    labels = spectral_cluster(np.vstack([vectors, outliers]), 3)
    sizes = sorted(np.bincount(labels).tolist(), reverse=True)
    assert sizes[-1] >= 25                                      # no cluster is just a few outliers


def test_clustering_edge_cases():
    assert list(spectral_cluster(np.ones((5, 4)), 1)) == [0] * 5
    assert len(spectral_cluster(np.ones((3, 4)), 8)) == 3       # more clusters asked for than vectors


@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_the_number_of_voices_is_estimated(n):
    vectors, _ = voices(n, 25, np.random.default_rng(n))
    assert estimate_voices(vectors) == n


def test_speakers_are_numbered_by_first_appearance_with_a_given_count():
    vectors, truth = voices(3, 10, np.random.default_rng(5))
    labels = label_speakers(list(vectors), [3.0] * len(vectors), num_speakers=3)
    assert labels[:3] == [1, 2, 3]
    assert [labels[i] for i in range(len(labels))] == [truth[i] + 1 for i in range(len(truth))]


def test_the_count_is_found_when_not_given_and_limits_apply():
    vectors, _ = voices(4, 20, np.random.default_rng(9))
    assert len(set(label_speakers(list(vectors), [3.0] * len(vectors)))) == 4
    assert len(set(label_speakers(list(vectors), [3.0] * len(vectors), max_speakers=2))) == 2


def test_short_transmissions_take_the_nearest_voice_and_missing_fingerprints_the_previous_speaker():
    vectors, truth = voices(2, 10, np.random.default_rng(3))
    embeddings = list(vectors)
    durations = [3.0] * len(embeddings)
    durations[4] = 0.7          # too short to define a voice, but it still has a fingerprint
    embeddings[7] = None        # no fingerprint at all
    labels = label_speakers(embeddings, durations, num_speakers=2)
    assert labels[4] == truth[4] + 1
    assert labels[7] == labels[6]


def test_without_any_fingerprint_everything_is_one_speaker():
    assert label_speakers([None, None], [1.0, 1.0]) == [1, 1]


# ------------------------------------------------------------------ the service

class Recorder:
    """Whisper stand-in for the service: the transmissions of the fixture, one invented word in every gap."""

    def __init__(self, audio):
        self.audio, self.calls = audio, 0

    def transcribe_array(self, pack_audio, offset=0.0, language=None, initial_prompt=None, profile=None, word_timestamps=False):
        self.calls += 1
        txs = find_transmissions(self.audio)
        pack = next(p for p in build_packs(self.audio, txs) if len(p.audio) == len(pack_audio))
        words = [Word(a + 0.1, a + 0.6, f" said{index}") for a, b, index in pack.parts]
        return [Segment(words[0].start, words[-1].end, "x", 0.9, "en", words=tuple(words))]


@pytest.fixture
def radio_service(make_cfg, monkeypatch):
    audio = net(SPANS)
    monkeypatch.setattr("voice.diarize.load_audio", lambda path, rate=16000: audio)
    monkeypatch.setattr(radio, "detect_speech", lambda audio_, threshold=0.3, rate=16000: [(a, b) for a, b in SPANS])
    monkeypatch.setattr(radio, "embed_transmissions",
                        lambda audio_, txs, model, **kw: [np.array([1.0, 0.0, 0.0]) if i % 2 == 0 else np.array([0.0, 1.0, 0.0]) for i in range(len(txs))])
    cfg = make_cfg({"transcribe.mode": "radio", "diarization.enabled": True, "diarization.num_speakers": 2,
                    "diarization.merge_gap_seconds": 0.0})
    return TranscribeService(cfg, Recorder(audio)), audio


def test_radio_mode_writes_one_line_and_one_speaker_per_transmission(radio_service, tmp_path):
    service, _ = radio_service
    txt, js = service.process_file(tmp_path / "net.wav")
    lines = txt.read_text().splitlines()
    assert [l.split("] ")[1] for l in lines] == ["Speaker 1: said0", "Speaker 2: said1", "Speaker 1: said2", "Speaker 2: said3"]
    assert lines[0].startswith("[00:00:01.9") and "--> 00:00:02.4" in lines[0]       # times are the transmission's own


def test_radio_mode_without_speaker_labels_needs_no_voice_model(radio_service, tmp_path):
    service, _ = radio_service
    service.configure(speakers=False)
    txt, _ = service.process_file(tmp_path / "net.wav")
    assert "Speaker" not in txt.read_text() and len(txt.read_text().splitlines()) == 4


def test_neighbouring_transmissions_of_one_speaker_can_be_joined(make_cfg, monkeypatch, tmp_path):
    audio = net(SPANS)
    monkeypatch.setattr("voice.diarize.load_audio", lambda path, rate=16000: audio)
    monkeypatch.setattr(radio, "detect_speech", lambda a, threshold=0.3, rate=16000: list(SPANS))
    monkeypatch.setattr(radio, "embed_transmissions", lambda a, t, m, **kw: [np.array([1.0, 0.0])] * len(t))   # one voice
    cfg = make_cfg({"transcribe.mode": "radio", "diarization.enabled": True, "diarization.merge_gap_seconds": 7.0})
    txt, _ = TranscribeService(cfg, Recorder(audio)).process_file(tmp_path / "net.wav")
    # the words of the four transmissions are 5.5 s, 6.5 s and 14.5 s apart: the first two gaps are within 7 s, the last is not
    assert [l.split("] ")[1] for l in txt.read_text().splitlines()] == ["Speaker 1: said0 said1 said2", "Speaker 1: said3"]


def test_a_recording_without_gaps_falls_back_to_the_standard_mode(make_cfg, monkeypatch, tmp_path, caplog):
    from conftest import FakeTranscriber

    continuous = 0.1 * np.sin(2 * np.pi * 300 * np.arange(20 * RATE) / RATE).astype(np.float32)
    monkeypatch.setattr("voice.diarize.load_audio", lambda path, rate=16000: continuous)
    fake = FakeTranscriber("plain text")
    service = TranscribeService(make_cfg({"transcribe.mode": "radio"}), fake)
    with caplog.at_level(logging.WARNING):
        txt, _ = service.process_file(tmp_path / "a.wav")
    assert "no silence between transmissions" in caplog.text and fake.calls and "plain text" in txt.read_text()


def test_prepare_in_radio_mode_checks_the_voice_model_and_skips_pyannote(make_cfg, tmp_path):
    service = TranscribeService(make_cfg({"transcribe.mode": "radio", "diarization.enabled": True,
                                          "diarization.embedding_model": str(tmp_path / "missing.onnx")}), object())
    with pytest.raises(FileNotFoundError, match="download_models.py"):
        service.prepare()
    voice = tmp_path / "voice.onnx"
    voice.write_bytes(b"x")
    ok = TranscribeService(make_cfg({"transcribe.mode": "radio", "diarization.enabled": True, "diarization.embedding_model": str(voice)}), object())
    ok.prepare()  # no pyannote pipeline is built (the service has none to build)


# ------------------------------------------------------------------ command line

def test_radio_flags_and_setting(make_cfg):
    assert _radio_mode(parse_args(["transcribe", "file", "a.wav", "--radio"]), make_cfg()) is True
    assert _radio_mode(parse_args(["transcribe", "file", "a.wav"]), make_cfg()) is False
    on = make_cfg({"transcribe.mode": "radio"})
    assert _radio_mode(parse_args(["transcribe", "watch"]), on) is True
    assert _radio_mode(parse_args(["transcribe", "file", "a.wav", "--no-radio"]), on) is False
    assert _radio_mode(parse_args(["transcribe", "live"]), on) is False        # live audio is not split into transmissions
    assert _radio_mode(parse_args(["dial", "file", "a.wav"]), on) is False
    with pytest.raises(SystemExit):
        parse_args(["dial", "file", "a.wav", "--radio"])


def test_radio_mode_turns_batching_off(make_cfg):
    cfg = make_cfg({"transcribe.asr.batch_size": "auto"})
    assert _whisper_config("transcribe", cfg, radio=True).get("asr.batch_size") == 0
    assert _whisper_config("transcribe", cfg, radio=False).get("asr.batch_size") == "auto"


# ------------------------------------------------------------------ the real voice model (skipped when not installed)

def test_real_voice_fingerprints_have_the_same_length_for_every_transmission(make_cfg):
    model = make_cfg().path("diarization.embedding_model")
    if not model.is_file():
        pytest.skip("voice model not downloaded (python scripts/download_models.py)")
    audio = net(SPANS)
    txs = find_transmissions(audio)
    rng = np.random.default_rng(0)
    audio = audio + 0.05 * rng.standard_normal(len(audio)).astype(np.float32) * (audio != 0)   # something voice-like to embed
    out = radio.embed_transmissions(audio, txs, str(model))
    assert len(out) == 4 and len({e.shape for e in out if e is not None}) == 1


# ------------------------------------------------------------------ noise-only transmissions are not decoded

def test_only_transmissions_with_speech_are_kept():
    txs = [Transmission(1.0, 3.0), Transmission(5.0, 7.0), Transmission(9.0, 10.0)]
    speech = [(1.2, 2.6), (9.9, 10.5)]            # nothing in the second; 0.1 s at the edge of the third
    assert with_speech(txs, speech, min_seconds=0.3) == [0]
    assert with_speech(txs, speech, min_seconds=0.05) == [0, 2]


def test_noise_only_transmissions_are_not_sent_to_whisper(radio_service, tmp_path, monkeypatch):
    service, audio = radio_service
    monkeypatch.setattr(radio, "detect_speech", lambda a, threshold=0.3, rate=16000: [(2.0, 6.0), (30.0, 33.0)])  # nothing in the 2nd and 3rd
    sent = []

    class TwoTransmissions:
        def transcribe_array(self, pack_audio, offset=0.0, language=None, initial_prompt=None, profile=None, word_timestamps=False):
            sent.append(len(pack_audio) / 16000)
            words = (Word(0.1, 0.6, " said0"), Word(5.1, 5.6, " said3"))   # the pack: 4.3 s, 0.7 s silence, 3.3 s
            return [Segment(0.1, 5.6, "x", 0.9, "en", words=words)]

    service._transcriber = TwoTransmissions()
    txt, _ = service.process_file(tmp_path / "net.wav")
    assert len(sent) == 1 and sent[0] == pytest.approx(8.3, abs=0.2)          # only the two transmissions with speech
    assert [l.split("] ")[1] for l in txt.read_text().splitlines()] == ["Speaker 1: said0", "Speaker 2: said3"]


@pytest.mark.parametrize("text, placeholder", [("[INAUDIBLE]", True), ("(speaking in foreign language)", True), ("[ Pause ]", True),
                                               ("[BLANK_AUDIO].", True), ("Roger [inaudible] copy", False), ("Lima, go ahead", False)])
def test_bracket_only_text_is_a_placeholder_not_a_transcript(text, placeholder):
    assert is_placeholder(text) is placeholder
