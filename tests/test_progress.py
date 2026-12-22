import io
import logging
import sys
import threading
import types

import pytest

import numpy as np

from test_live import EnergyVAD, feed_all, make, silence, tone  # noqa: F401
from voice import progress as progress_module
from voice.live import run_live
from voice.logging_setup import _ConsoleHandler
from voice.progress import FileProgress, LiveMeter, set_active_meter


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_meter_shows_level_state_and_count():
    out, clock = io.StringIO(), Clock()
    meter = LiveMeter(stream=out, clock=clock)
    meter.update(np.full(512, 0.5, dtype=np.float32), speaking=True)
    text = out.getvalue()
    assert "speaking" in text and "█" in text and "phrases: 0" in text
    clock.now = 1.0
    meter.update(np.zeros(512, dtype=np.float32), speaking=False)
    assert "listening" in out.getvalue().split("\r")[-1]
    meter.set_busy(True)
    assert "transcribing" in out.getvalue().split("\r")[-1]
    meter.set_busy(False)
    meter.phrase_done()
    clock.now = 2.0
    meter.update(np.zeros(512, dtype=np.float32), speaking=False)
    assert "phrases: 1" in out.getvalue().split("\r")[-1]


def test_meter_is_throttled_and_clearable():
    out, clock = io.StringIO(), Clock()
    meter = LiveMeter(stream=out, min_interval=0.5, clock=clock)
    frame = np.full(512, 0.3, dtype=np.float32)
    meter.update(frame, True)
    clock.now = 0.1
    meter.update(frame, True)  # too soon, not drawn
    assert out.getvalue().count("mic ") == 1
    meter.clear()
    assert out.getvalue().endswith("\r\x1b[2K")
    before = out.getvalue()
    meter.clear()  # already clear
    assert out.getvalue() == before


def test_run_live_updates_meter_and_counts_phrases():
    out = io.StringIO()
    meter = LiveMeter(stream=out, min_interval=0.0)
    frames = silence(5) + tone(20) + silence(10)

    class Source:
        def frames(self):
            yield from frames

        def close(self):
            pass

    seen = []
    run_live(Source(), make(), seen.append, threading.Event(), meter)
    assert len(seen) == 1
    assert "phrases: 1" in out.getvalue() and "speaking" in out.getvalue()
    assert out.getvalue().endswith("\r\x1b[2K")  # closed cleanly


class _FakeTqdm:
    created = []
    written = []

    def __init__(self, **kw):
        self.kw, self.n, self.closed = kw, 0.0, False
        _FakeTqdm.created.append(self)

    def update(self, delta):
        self.n += delta

    def close(self):
        self.closed = True

    @classmethod
    def write(cls, message, file=None):
        cls.written.append(message)


@pytest.fixture
def fake_tqdm(monkeypatch):
    _FakeTqdm.created, _FakeTqdm.written = [], []
    monkeypatch.setitem(sys.modules, "tqdm", types.SimpleNamespace(tqdm=_FakeTqdm))
    yield _FakeTqdm
    progress_module._active_bar = None


def test_file_progress_skips_short_audio_and_disabled(fake_tqdm):
    short = FileProgress("short.wav", enabled=True, min_seconds=60)
    short.begin(30)
    short.close()
    off = FileProgress("off.wav", enabled=False)
    off.begin(900)
    off.close()
    assert fake_tqdm.created == []


def test_file_progress_is_one_bar_even_if_begun_again(fake_tqdm):
    progress = FileProgress("long_recording.ogg", enabled=True, min_seconds=60)
    progress.begin(900)
    progress.update_to(300)
    progress.update_to(200)  # going backwards is ignored
    progress.begin(900)  # a retry begins again: still the same bar
    assert len(fake_tqdm.created) == 1 and fake_tqdm.created[0].n == 300
    progress.close(finished=True)  # trailing silence removed by the VAD still counts
    bar = fake_tqdm.created[0]
    assert bar.n == 900 and bar.closed and bar.kw["total"] == 900.0


def test_unfinished_close_keeps_position(fake_tqdm):
    progress = FileProgress("failed.ogg", enabled=True)
    progress.begin(900)
    progress.update_to(100)
    progress.close(finished=False)
    assert fake_tqdm.created[0].n == 100 and fake_tqdm.created[0].closed


def test_log_messages_go_above_the_bar(fake_tqdm):
    out = io.StringIO()
    handler = _ConsoleHandler(out)
    handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
    record = logging.LogRecord("t", logging.INFO, __file__, 1, "hello", None, None)

    handler.emit(record)  # no bar active: plain output
    assert out.getvalue() == "INFO hello\n" and fake_tqdm.written == []

    progress = FileProgress("long.ogg", enabled=True)
    progress.begin(900)
    handler.emit(record)  # bar active: printed through the bar, not on the stream directly
    assert fake_tqdm.written == ["INFO hello"] and out.getvalue() == "INFO hello\n"
    progress.close()
    handler.emit(record)
    assert out.getvalue() == "INFO hello\nINFO hello\n"


def test_log_messages_clear_the_live_meter():
    out = io.StringIO()
    meter = LiveMeter(stream=io.StringIO())
    meter.update(np.full(512, 0.5, dtype=np.float32), True)
    set_active_meter(meter)
    try:
        handler = _ConsoleHandler(out)
        handler.setFormatter(logging.Formatter("%(message)s"))
        handler.emit(logging.LogRecord("t", logging.INFO, __file__, 1, "heard", None, None))
    finally:
        set_active_meter(None)
    assert out.getvalue() == "heard\n"
    assert meter._visible is False
