import wave
from pathlib import Path

import numpy as np
import pytest

from voice.vad import HysteresisGate, OnnxStreamingVAD, build_streaming_vad

SAMPLE = Path(__file__).parent / "data" / "speech_sample.wav"


def run_gate(gate, probabilities):
    return [gate.update(p) for p in probabilities]


# ------------------------------------------------------------------ the start / end logic
def test_speech_starts_after_two_frames_and_ends_after_the_silence():
    gate = HysteresisGate(threshold=0.5, min_silence_frames=3, min_speech_frames=2)
    events = run_gate(gate, [0.1, 0.9, 0.9, 0.8, 0.1, 0.1, 0.1, 0.1])
    assert events == [None, None, "start", None, None, None, "end", None]


def test_a_single_loud_blip_is_not_speech():
    gate = HysteresisGate(min_silence_frames=3, min_speech_frames=2)
    assert run_gate(gate, [0.9, 0.1, 0.9, 0.1, 0.9, 0.1]) == [None] * 6


def test_gray_zone_keeps_speech_alive():
    gate = HysteresisGate(threshold=0.5, min_silence_frames=3, min_speech_frames=1)   # neg threshold 0.35
    assert run_gate(gate, [0.9, 0.2, 0.2, 0.4, 0.2, 0.2, 0.2]) == ["start", None, None, None, None, None, "end"]


def test_gate_reset():
    gate = HysteresisGate(min_speech_frames=1)
    gate.update(0.9)
    assert gate.triggered
    gate.reset()
    assert not gate.triggered


# ------------------------------------------------------------------ the model wrapper (fake session)
class FakeSession:
    def __init__(self, probabilities):
        self.probabilities = list(probabilities)
        self.calls = []

    def run(self, _, feed):
        self.calls.append({k: v.copy() for k, v in feed.items()})
        p = self.probabilities.pop(0) if self.probabilities else 0.0
        return np.array([[p]], dtype=np.float32), feed["h"] + 1, feed["c"] + 2


def frame(value=0.0):
    return np.full(512, value, dtype=np.float32)


def test_state_and_context_are_carried_from_frame_to_frame():
    session = FakeSession([0.0, 0.0, 0.0])
    vad = OnnxStreamingVAD(session, HysteresisGate())
    for value in (0.1, 0.2, 0.3):
        vad.process(frame(value))
    first, second, third = session.calls
    assert first["input"].shape == (1, 64 + 512) and not first["input"][0, :64].any()
    assert second["input"][0, :64] == pytest.approx(0.1)             # last samples of the previous frame
    assert third["input"][0, :64] == pytest.approx(0.2)
    assert (first["h"] == 0).all() and (second["h"] == 1).all() and (third["h"] == 2).all()
    assert (third["c"] == 4).all()


def test_the_model_is_reset_after_each_phrase():
    session = FakeSession([0.9, 0.9, 0.0, 0.0, 0.0])
    vad = OnnxStreamingVAD(session, HysteresisGate(min_silence_frames=2, min_speech_frames=2))
    events = [vad.process(frame()) for _ in range(5)]
    assert events == [None, "start", None, "end", None]
    assert session.calls[3]["h"].max() == 3          # the state had built up during the phrase
    assert (session.calls[4]["h"] == 0).all()        # and the next phrase starts from a fresh state


def test_the_model_is_reset_after_long_silence_too():
    session = FakeSession([0.0] * 10)
    vad = OnnxStreamingVAD(session, HysteresisGate(), idle_reset_frames=4)
    for _ in range(6):
        vad.process(frame())
    h_values = [int(c["h"].max()) for c in session.calls]
    assert h_values == [0, 1, 2, 3, 0, 1]                              # reset every 4 idle frames


def test_probability_is_exposed():
    vad = OnnxStreamingVAD(FakeSession([0.73]), HysteresisGate())
    vad.process(frame())
    assert vad.probability == pytest.approx(0.73)


# ------------------------------------------------------------------ the real Silero model that ships in faster-whisper
@pytest.fixture(scope="module")
def real():
    pytest.importorskip("onnxruntime")
    pytest.importorskip("faster_whisper")


def load_sample():
    with wave.open(str(SAMPLE)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0


def frames_of(audio):
    return [audio[i:i + 512] for i in range(0, len(audio) // 512 * 512, 512)]


def run_vad(vad, audio):
    events, probs = [], []
    for f in frames_of(audio):
        events.append(vad.process(f))
        probs.append(vad.probability)
    return events, np.array(probs)


def test_real_model_finds_speech_in_a_real_recording(real, make_cfg):
    events, probs = run_vad(build_streaming_vad(make_cfg()), load_sample())
    assert events.count("start") >= 2 and events.count("end") >= 1
    assert 0.3 < (probs > 0.5).mean() < 0.9


@pytest.mark.parametrize("name", ["silence", "hiss", "hum"])
def test_real_model_ignores_non_speech(real, make_cfg, name):
    n = 16000 * 6
    rng = np.random.default_rng(1)
    audio = {
        "silence": np.zeros(n, dtype=np.float32),
        "hiss": (0.01 * rng.standard_normal(n)).astype(np.float32),
        "hum": (0.05 * np.sin(2 * np.pi * 50 * np.arange(n) / 16000)).astype(np.float32),
    }[name]
    events, _ = run_vad(build_streaming_vad(make_cfg()), audio)
    assert "start" not in events


def test_streaming_matches_faster_whispers_own_batch_result(real):
    from faster_whisper.vad import get_vad_model

    audio = load_sample()
    audio = audio[: len(audio) // 512 * 512]
    reference = get_vad_model()(audio).reshape(-1)
    import onnxruntime
    from faster_whisper.vad import get_assets_path

    session = onnxruntime.InferenceSession(str(Path(get_assets_path()) / "silero_vad_v6.onnx"), providers=["CPUExecutionProvider"])
    gate = HysteresisGate(threshold=2.0)                                   # never triggers: no resets inside the run
    vad = OnnxStreamingVAD(session, gate, idle_reset_frames=10**9)
    _, probs = run_vad(vad, audio)
    assert np.abs(probs - reference).max() < 1e-4


def test_real_vad_and_segmenter_cut_the_recording_into_phrases(real, make_cfg):
    from voice.live import build_segmenter

    segmenter = build_segmenter(make_cfg({"live.min_loudness_db": None}))
    audio = np.concatenate([np.zeros(16000, dtype=np.float32), load_sample(), np.zeros(16000, dtype=np.float32)])
    phrases = []
    for f in frames_of(audio):
        phrases += segmenter.feed(f)
    phrases += segmenter.flush()
    assert 1 <= len(phrases) <= 4
    assert all(p.end > p.start and len(p.audio) > 4000 for p in phrases)


def test_real_vad_keeps_hearing_phrase_after_phrase(real, make_cfg):
    """Regression for 'works for two or three commands, then never switches to speaking again'."""
    from voice.live import build_segmenter

    sample = load_sample()
    one = np.concatenate([np.zeros(16000, dtype=np.float32), sample])
    rng = np.random.default_rng(7)

    def count(audio):
        segmenter = build_segmenter(make_cfg({"live.min_loudness_db": None}))
        found = []
        for f in frames_of(audio):
            found += segmenter.feed(f)
        return len(found + segmenter.flush())

    per_round = count(one)
    assert per_round >= 1
    assert count(np.tile(one, 30)) == 30 * per_round                      # 3 minutes of audio, nothing is ever missed
    hiss = (0.003 * rng.standard_normal(len(one) * 30)).astype(np.float32)   # about -50 dBFS line noise underneath
    assert count(np.tile(one, 30) + hiss) == 30 * per_round


def test_real_vad_recovers_after_a_long_quiet_time(real, make_cfg):
    from voice.live import build_segmenter

    audio = np.concatenate([load_sample(), np.zeros(16000 * 90, dtype=np.float32), load_sample()])   # 90 s of nothing in between
    segmenter = build_segmenter(make_cfg({"live.min_loudness_db": None}))
    found = []
    for f in frames_of(audio):
        found += segmenter.feed(f)
    found += segmenter.flush()
    half = len(found) // 2
    assert len(found) >= 2 and len(found) % 2 == 0 and half >= 1          # both recordings were heard in full
