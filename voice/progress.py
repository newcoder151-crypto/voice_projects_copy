"""Progress display: a bar for long audio files and a level meter for live listening."""
from __future__ import annotations

import math
import sys
import threading
import time
from typing import Callable

import numpy as np


_active_bar = None


def write_through_bar(message: str, stream) -> bool:
    """Print a message above the progress bar so the bar stays on the last line.

    Returns False when no bar is active (the caller then prints normally).
    """
    bar = _active_bar
    if bar is None:
        return False
    type(bar).write(message, file=stream)
    return True


class FileProgress:
    """One tqdm bar (in seconds of audio) for a whole transcription, including any retries.

    Does nothing for short audio, when disabled, or when output is not a terminal.
    """

    def __init__(self, label: str, enabled: bool = True, min_seconds: float = 60.0,
                 status: Callable[[], str] | None = None):
        self._label = label
        self._enabled = enabled
        self._min = min_seconds
        self._status = status  # text shown at the end of the bar, refreshed every second (device load)
        self._stop_status = threading.Event()
        self._bar = None
        self._total = 0.0
        self._pos = 0.0

    @property
    def visible(self) -> bool:
        """True while a bar is actually on screen (long enough audio, a terminal, tqdm installed)."""
        return self._bar is not None

    def begin(self, total_seconds: float) -> None:
        """Create the bar once the audio length is known. Later calls (retries) keep the same bar."""
        global _active_bar
        if self._bar is not None or not self._enabled:
            return
        self._total = float(total_seconds or 0.0)
        if self._total < self._min:
            self._enabled = False
            return
        try:
            from tqdm import tqdm
        except ImportError:
            self._enabled = False
            return
        self._bar = tqdm(
            total=round(self._total, 1),
            desc=self._label[:40],
            bar_format="{desc}: {percentage:3.0f}%|{bar}| {n:.0f}/{total:.0f}s [{elapsed}<{remaining}]{postfix}",
            disable=None,  # off automatically when output is not a terminal
            leave=True,
        )
        _active_bar = self._bar
        if self._status is not None:
            threading.Thread(target=self._refresh_status, args=(self._bar,), name="bar-status", daemon=True).start()

    def _refresh_status(self, bar) -> None:
        """Keeps the device load at the end of the bar current, also while a long step produces no segment."""
        while True:
            try:
                bar.set_postfix_str(self._status(), refresh=True)  # tqdm puts ", " in front
            except Exception:  # noqa: BLE001  a status that cannot be read must never disturb the bar
                return
            if self._stop_status.wait(1.0):
                return

    def update_to(self, seconds: float) -> None:
        if self._bar is None:
            return
        target = min(float(seconds), self._total)
        if target > self._pos:
            self._bar.update(target - self._pos)
            self._pos = target

    def close(self, finished: bool = True) -> None:
        global _active_bar
        if self._bar is None:
            return
        self._stop_status.set()
        if finished:
            self.update_to(self._total)  # audio removed by the VAD at the end still counts as done
        self._bar.close()
        _active_bar = None
        self._bar = None
        self._enabled = False


_active_meter: "LiveMeter | None" = None


def set_active_meter(meter: "LiveMeter | None") -> None:
    global _active_meter
    _active_meter = meter


def active_meter() -> "LiveMeter | None":
    return _active_meter


class LiveMeter:
    """One status line: microphone level, state (listening / speaking / transcribing), phrase count."""

    WIDTH = 24

    def __init__(self, stream=None, min_interval: float = 0.1, clock: Callable[[], float] = time.monotonic):
        self._stream = stream or sys.stderr
        self._interval = min_interval
        self._clock = clock
        self._lock = threading.Lock()
        self._last_draw = -1e9
        self._level = 0.0
        self._speaking = False
        self._busy = False
        self._probability: float | None = None
        self._lag: float | None = None
        self._phrases = 0
        self._visible = False

    def update(self, frame: np.ndarray, speaking: bool, probability: float | None = None, lag: float | None = None) -> None:
        rms = float(np.sqrt(np.mean(np.square(frame)))) if len(frame) else 0.0
        level = min(1.0, max(0.0, (20 * math.log10(max(rms, 1e-6)) + 60) / 60))  # -60 dB .. 0 dB
        with self._lock:
            self._level = max(level, self._level * 0.8)  # quick rise, slow fall
            self._speaking = speaking
            self._probability = probability
            self._lag = lag
            self._draw()

    def set_busy(self, busy: bool) -> None:
        with self._lock:
            self._busy = busy
            self._draw(force=True)

    def phrase_done(self) -> None:
        with self._lock:
            self._phrases += 1

    def clear(self) -> None:
        """Erase the line so a log message can be printed cleanly."""
        with self._lock:
            if self._visible:
                self._stream.write("\r\x1b[2K")
                self._stream.flush()
                self._visible = False

    def close(self) -> None:
        self.clear()

    def _state(self) -> str:
        if self._busy:
            return "transcribing"
        return "speaking" if self._speaking else "listening"

    def _draw(self, force: bool = False) -> None:
        now = self._clock()
        if not force and now - self._last_draw < self._interval:
            return
        self._last_draw = now
        filled = int(self._level * self.WIDTH)
        bar = "█" * filled + "░" * (self.WIDTH - filled)
        extras = ""
        if self._probability is not None:
            extras += f" vad {self._probability:.2f}"
        if self._lag is not None:
            extras += f" lag {self._lag:.1f}s"
        self._stream.write(f"\r\x1b[2Kmic {bar} {self._state():<12}{extras} phrases: {self._phrases}")
        self._stream.flush()
        self._visible = True
