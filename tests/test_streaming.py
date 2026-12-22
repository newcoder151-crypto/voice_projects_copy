"""Streaming recognition (asr.backend: sherpa): frames are fed to the recogniser while the phrase is spoken."""
import numpy as np

from voice.asr_sherpa import SherpaStream, SherpaTranscriber
from voice.dial.service import DialService
from voice.live import StreamingLiveSegmenter
from voice.models import Utterance
from tests.test_live import EnergyVAD, FRAME, silence, tone


class FakeEngine:
    streaming = True

    def __init__(self):
        self.began, self.fed, self.discarded = 0, [], []

    def begin(self):
        self.began += 1
        return SherpaStream(handle=object())

    def feed(self, stream, audio):
        self.fed.append((stream, len(audio)))

    def discard(self, stream):
        if stream is not None:
            self.discarded.append(stream)


def make(engine, **kw):
    defaults = dict(vad=EnergyVAD(), sample_rate=16000, frame_samples=FRAME, pre_roll_ms=64, min_speech_ms=100,
                    max_utterance_sec=20, trailing_silence_ms=160, engine=engine)
    defaults.update(kw)
    return StreamingLiveSegmenter(**defaults)


def run(seg, frames):
    out = []
    for frame in frames:
        out += seg.feed(frame)
    return out


def test_every_sample_of_the_phrase_reaches_the_recogniser_and_the_stream_travels_with_the_utterance():
    engine = FakeEngine()
    out = run(make(engine), silence(4) + tone(10) + silence(8))
    assert len(out) == 1 and out[0].stream is not None
    assert engine.began == 1 and not engine.discarded
    assert {s for s, _ in engine.fed} == {out[0].stream}
    assert sum(n for _, n in engine.fed) == len(out[0].audio)   # pre-roll + speech + the silence that closed it


def test_a_phrase_that_is_dropped_discards_its_stream():
    engine = FakeEngine()
    out = run(make(engine, min_speech_ms=1000), silence(4) + tone(2) + silence(8))
    assert out == [] and engine.began == 1 and len(engine.discarded) == 1


def test_flush_at_stop_hands_over_the_stream():
    engine = FakeEngine()
    seg = make(engine)
    assert run(seg, silence(2) + tone(12)) == []
    out = seg.flush()
    assert len(out) == 1 and out[0].stream is not None
    assert sum(n for _, n in engine.fed) == len(out[0].audio)


def test_each_phrase_gets_its_own_stream():
    engine = FakeEngine()
    out = run(make(engine), tone(8) + silence(8) + tone(8) + silence(8))
    assert len(out) == 2 and out[0].stream is not out[1].stream and engine.began == 2


def test_dial_service_finishes_the_stream_instead_of_decoding_the_audio_again():
    class Engine:
        def __init__(self):
            self.finished, self.arrays = [], 0

        def finish(self, stream, offset=0.0, audio_seconds=None, marks=None):
            from voice.models import Segment
            self.finished.append(stream)
            return [Segment(offset, offset + 1.0, "DIAL ONE TWO THREE FOUR FIVE CONNECT", 0.9, "en")]

        def transcribe_array(self, *a, **k):
            self.arrays += 1
            return []

    sent, digits = [], []

    class Out:
        def dial(self, number, reason):
            sent.append(number)
            return number

        def digit(self, digit, reason):  # the shipped config also sends every digit on its own thread (dial.digits)
            digits.append(digit)
            return digit

        def disconnect(self, reason):
            return "dc"

        def close(self):
            pass

    from tests.conftest import ROOT
    from voice.config import Config
    engine = Engine()
    service = DialService(Config.load(ROOT / "config" / "settings.yaml"), engine, output=Out())
    stream = SherpaStream(handle=object())
    service.handle_utterance(Utterance(audio=np.zeros(16000, np.float32), start=0.0, end=1.0, stream=stream))
    service.wait_digits()
    assert engine.finished == [stream] and engine.arrays == 0 and sent == ["12345"] and digits == list("12345")
    service.close()


class _Result:
    def __init__(self, text, probs):
        self.text, self.ys_probs = text, probs


class _Handle:
    def __init__(self):
        self.audio, self.done = [], False

    def accept_waveform(self, rate, samples):
        self.audio.append(len(samples))

    def input_finished(self):
        self.done = True


class _Recognizer:
    def create_stream(self):
        return _Handle()

    def is_ready(self, handle):
        return False

    def decode_stream(self, handle):
        pass

    def get_result_all(self, handle):
        return _Result("DIAL ONE TWO THREE", [-0.1, -0.2, -0.3, -0.2])


def test_transcriber_returns_text_with_a_0_to_1_confidence(make_cfg):
    engine = SherpaTranscriber(make_cfg())
    engine._rec = _Recognizer()
    stream = engine.begin()
    engine.feed(stream, np.zeros(1600, np.float32))
    (segment,) = engine.finish(stream, offset=2.0)
    assert segment.text == "DIAL ONE TWO THREE" and segment.start == 2.0 and abs(segment.end - 2.1) < 1e-6
    assert 0.79 < segment.confidence < 0.83                    # exp(mean(log-probs)) = exp(-0.2)
    assert engine.last_timing()["marks"].keys() >= {"asr_lock", "asr_setup", "asr_done"}


def test_silence_gives_no_segment(make_cfg):
    class Quiet(_Recognizer):
        def get_result_all(self, handle):
            return _Result("  ", [])

    engine = SherpaTranscriber(make_cfg())
    engine._rec = Quiet()
    assert engine.finish(engine.begin()) == []
