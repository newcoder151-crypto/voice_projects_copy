import io
import logging
import threading

import numpy as np
import pytest

from voice.live import LiveSegmenter, loudness_db, run_live
from voice.progress import LiveMeter

FRAME = 512


class ThresholdVAD:
    """Speech = frames whose average level is above a threshold; counts how often it was reset."""

    def __init__(self, threshold=0.0005, quiet_frames=5):
        self.threshold, self.quiet_frames = threshold, quiet_frames
        self.active, self.quiet, self.resets = False, 0, 0
        self.probability = 0.0

    def process(self, frame):
        loud = float(np.abs(frame).mean()) > self.threshold
        self.probability = 1.0 if loud else 0.0
        if not self.active:
            if loud:
                self.active, self.quiet = True, 0
                return "start"
            return None
        self.quiet = 0 if loud else self.quiet + 1
        if self.quiet >= self.quiet_frames:
            self.active = False
            return "end"
        return None

    def reset(self):
        self.active, self.quiet = False, 0
        self.resets += 1


def level(n, amp):
    return [np.full(FRAME, amp, dtype=np.float32) for _ in range(n)]


def make(vad=None, **kw):
    defaults = dict(sample_rate=16000, frame_samples=FRAME, pre_roll_ms=64, min_speech_ms=100,
                    max_utterance_sec=20, trailing_silence_ms=160)
    defaults.update(kw)
    return LiveSegmenter(vad or ThresholdVAD(), **defaults)


def phrases(seg, frames):
    out = []
    for f in frames:
        out += seg.feed(f)
    return out + seg.flush()


# ------------------------------------------------------------------ loudness gate
def test_loudness_values():
    assert loudness_db(np.sin(2 * np.pi * 440 * np.arange(16000) / 16000).astype(np.float32)) == pytest.approx(-3.0, abs=0.3)
    assert loudness_db(np.zeros(16000, dtype=np.float32)) < -100
    assert loudness_db(np.zeros(10, dtype=np.float32)) == -120.0          # shorter than one block


def test_quiet_sounds_are_not_sent_to_the_speech_model():
    audio = level(5, 0.0) + level(20, 0.002) + level(10, 0.0)              # about -54 dBFS: hiss or a far-away hum
    assert phrases(make(min_loudness_db=-45), audio) == []
    assert len(phrases(make(min_loudness_db=None), audio)) == 1             # the gate is what removed it


def test_normal_speech_level_passes_the_gate():
    audio = level(5, 0.0) + level(20, 0.05) + level(10, 0.0)                # about -26 dBFS
    assert len(phrases(make(min_loudness_db=-45), audio)) == 1


def test_a_short_loud_word_in_a_quiet_phrase_still_counts():
    audio = level(5, 0.0) + level(10, 0.002) + level(6, 0.1) + level(10, 0.0)
    assert len(phrases(make(min_loudness_db=-45), audio)) == 1


# ------------------------------------------------------------------ segmenter state
def test_vad_probability_is_exposed_when_the_vad_has_one():
    seg = make()
    seg.feed(level(1, 0.5)[0])
    assert seg.vad_probability == 1.0

    class Plain:
        def process(self, frame): return None
        def reset(self): pass

    assert make(Plain()).vad_probability is None


def test_reset_forgets_the_phrase_in_progress_and_resets_the_vad():
    vad = ThresholdVAD()
    seg = make(vad)
    for f in level(10, 0.5):
        seg.feed(f)
    assert seg.speaking
    seg.reset()
    assert not seg.speaking and vad.resets == 1
    assert seg.flush() == []                                                # nothing is left over


# ------------------------------------------------------------------ run_live: falling behind
class ScriptedSource:
    def __init__(self, frames, lags=None, release=None):
        self._frames, self._lags = list(frames), list(lags or [])
        self.dropped = 0
        self.closed = False

    def frames(self):
        yield from self._frames

    def backlog_seconds(self):
        return self._lags.pop(0) if self._lags else 0.0

    def drop_backlog(self):
        self.dropped += 1
        return 3.0

    def close(self):
        self.closed = True


def test_audio_is_skipped_when_processing_falls_behind(caplog):
    frames = level(5, 0.0) + level(15, 0.5) + level(10, 0.0) + level(3, 0.0) + level(15, 0.5) + level(10, 0.0)
    lags = [0.0] * 33 + [4.0]                       # a 4 s backlog is noticed on the 34th frame (between the phrases)
    source, vad, seen = ScriptedSource(frames, lags), ThresholdVAD(), []
    with caplog.at_level(logging.WARNING):
        run_live(source, make(vad), seen.append, threading.Event(), max_lag_seconds=1.5)
    assert source.dropped == 1 and vad.resets == 1
    assert "behind real time" in caplog.text and "skipped 3.0 s" in caplog.text
    assert len(seen) == 2                           # both phrases around the skipped part were still heard


def test_no_lag_handling_when_it_is_switched_off():
    source = ScriptedSource(level(40, 0.0), lags=[9.0] * 40)
    run_live(source, make(), lambda u: None, threading.Event(), max_lag_seconds=0)
    assert source.dropped == 0


def test_sources_without_a_backlog_still_work():
    class Plain:
        def frames(self):
            yield from level(5, 0.0) + level(15, 0.5) + level(10, 0.0)

        def close(self):
            pass

    seen = []
    run_live(Plain(), make(), seen.append, threading.Event(), max_lag_seconds=1.5)
    assert len(seen) == 1


# ------------------------------------------------------------------ run_live: slow speech recognition
def test_waiting_phrases_are_bounded_and_the_oldest_are_dropped(caplog):
    amplitudes = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55]
    started, release = threading.Event(), threading.Event()
    heard = []

    def handler(utterance):
        heard.append(round(float(utterance.audio.max()), 2))
        started.set()
        release.wait(5)

    class Source:
        def frames(self):
            for n, amp in enumerate(amplitudes):
                yield from level(3, 0.0) + level(6, amp) + level(8, 0.0)
                if n == 0:
                    started.wait(5)                 # the first phrase is now inside the slow handler
            release.set()

        def close(self):
            pass

    with caplog.at_level(logging.WARNING):
        run_live(Source(), make(), handler, threading.Event(), max_pending=2)
    assert heard == [0.30, 0.50, 0.55]              # the first, and the two newest; the middle ones were dropped
    assert "oldest waiting phrase was dropped" in caplog.text


def test_a_failing_handler_does_not_stop_listening(caplog):
    calls = []

    def handler(utterance):
        calls.append(1)
        raise RuntimeError("boom")

    frames = (level(3, 0.0) + level(6, 0.5) + level(8, 0.0)) * 3

    class Source:
        def frames(self):
            yield from frames

        def close(self):
            pass

    with caplog.at_level(logging.ERROR):
        run_live(Source(), make(), handler, threading.Event())
    assert len(calls) == 3 and "Failed to process a live phrase" in caplog.text


# ------------------------------------------------------------------ the status line
def test_the_meter_shows_vad_probability_and_lag():
    out = io.StringIO()
    meter = LiveMeter(stream=out, min_interval=0.0)
    meter.update(np.full(512, 0.5, dtype=np.float32), True, probability=0.87, lag=0.4)
    text = out.getvalue()
    assert "vad 0.87" in text and "lag 0.4s" in text and "speaking" in text
    meter.update(np.zeros(512, dtype=np.float32), False)
    assert "vad" not in out.getvalue().split("\r")[-1]
