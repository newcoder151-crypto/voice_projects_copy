"""Optional noise cleanup in front of speech recognition (transcribe project only), built on ffmpeg filters in PyAV.

Methods (audio_cleanup.method):
  highpass  removes rumble and mains hum below audio_cleanup.highpass_hz (engines, trains, 50 Hz hum)
  fft       highpass plus ffmpeg's adaptive spectral denoiser (afftdn): steady background noise is turned down

It is OFF by default (audio_cleanup.enabled: false). Whisper is trained on noisy recordings, and in our tests with a
real Whisper model on speech mixed with hiss, engine rumble and babble, none of the cleanups lowered the word error
rate (see README): enable it only where it helps your own recordings (compare with `--denoise` / `--no-denoise`).
"""
from __future__ import annotations

import logging
from functools import lru_cache

import numpy as np

from voice.config import Config

log = logging.getLogger(__name__)

METHODS = ("highpass", "fft")
CHUNK = 4000  # samples pushed into the filter graph at a time (files)


def build_chain(cfg: Config, method: str | None = None) -> str:
    """The ffmpeg filter chain for `method` (default: audio_cleanup.method) from the audio_cleanup settings."""
    method = str(method or cfg.get("audio_cleanup.method", "fft")).strip().lower()
    if method not in METHODS:
        raise ValueError(f"audio_cleanup.method must be one of {', '.join(METHODS)}, not {method!r}")
    parts = []
    cutoff = int(cfg.get("audio_cleanup.highpass_hz", 80) or 0)
    if cutoff > 0:
        parts.append(f"highpass=f={cutoff}")
    if method == "fft":
        strength = float(cfg.get("audio_cleanup.fft_strength_db", 20))
        floor = float(cfg.get("audio_cleanup.fft_noise_floor_db", -35))
        tracking = ":tn=1" if cfg.get("audio_cleanup.fft_track_noise", False) else ""  # follows changing noise, but cleans less
        parts.append(f"afftdn=nr={strength:g}:nf={floor:g}{tracking}")
    return ",".join(parts) if parts else "anull"


def _graph(chain: str, rate: int):
    """(graph, source, sink). Keep the graph referenced for as long as source and sink are used: when it is garbage
    collected the other two point into freed memory (a crash)."""
    import av

    graph = av.filter.Graph()
    source = graph.add_abuffer(sample_rate=rate, format="flt", layout="mono", time_base=f"1/{rate}")
    previous = source
    for spec in chain.split(","):
        name, _, args = spec.partition("=")
        node = graph.add(name, args or None)
        previous.link_to(node)
        previous = node
    sink = graph.add("abuffersink")
    previous.link_to(sink)
    graph.configure()
    return graph, source, sink


def _push(source, samples: np.ndarray, position: int, rate: int) -> None:
    import av

    frame = av.AudioFrame.from_ndarray(np.ascontiguousarray(samples, dtype=np.float32)[None, :], format="flt", layout="mono")
    frame.sample_rate = rate
    frame.pts = position
    source.push(frame)


def _pull(sink) -> list[np.ndarray]:
    import av

    out = []
    while True:
        try:
            out.append(sink.pull().to_ndarray()[0])
        except (av.error.BlockingIOError, av.error.EOFError):
            return out


def _run_graph(chain: str, samples: np.ndarray, rate: int) -> np.ndarray:
    """Whole array through a fresh graph, in chunks (constant memory), including the tail still inside the filters."""
    graph, source, sink = _graph(chain, rate)
    out: list[np.ndarray] = []
    for start in range(0, len(samples), CHUNK):
        _push(source, samples[start:start + CHUNK], start, rate)
        out.extend(_pull(sink))
    source.push(None)
    out.extend(_pull(sink))
    del graph  # only now: after the last use of source and sink
    return np.concatenate(out).astype(np.float32) if out else np.zeros(0, dtype=np.float32)


@lru_cache(maxsize=16)
def delay_samples(chain: str, rate: int = 16000) -> int:
    """How many samples later the filters output what went in (found with a click; the denoiser adds about 25 ms)."""
    click = np.zeros(rate * 2, dtype=np.float32)
    click[rate // 2], click[rate // 2 + 1] = 0.5, -0.5
    click += 1e-4 * np.random.default_rng(0).standard_normal(len(click)).astype(np.float32)
    return max(0, int(np.argmax(np.abs(_run_graph(chain, click, rate)))) - rate // 2)


def clean_array(samples: np.ndarray, chain: str, rate: int = 16000) -> np.ndarray:
    """Cleaned copy of `samples`: same length, and time-aligned with the original (word times stay valid)."""
    if len(samples) == 0:
        return samples
    delay = delay_samples(chain, rate)
    cleaned = _run_graph(chain, np.asarray(samples, dtype=np.float32), rate)[delay:delay + len(samples)]
    if len(cleaned) < len(samples):
        cleaned = np.pad(cleaned, (0, len(samples) - len(cleaned)))
    return cleaned


class AudioCleaner:
    """Live audio: `process(frame)` returns a cleaned frame of the same size, a fixed (short) time later."""

    PRIME = 1024  # samples of silence the output starts with, so that it never runs dry (64 ms at 16 kHz)

    def __init__(self, chain: str, rate: int = 16000):
        self._rate = rate
        self._graph, self._source, self._sink = _graph(chain, rate)
        self._pushed = 0
        self._ready = np.zeros(self.PRIME + delay_samples(chain, rate), dtype=np.float32)

    def process(self, frame: np.ndarray) -> np.ndarray:
        n = len(frame)
        _push(self._source, frame, self._pushed, self._rate)
        self._pushed += n
        pulled = _pull(self._sink)
        if pulled:
            self._ready = np.concatenate([self._ready, *pulled])
        out, self._ready = self._ready[:n], self._ready[n:]
        if len(out) < n:  # should not happen after priming; never fail a live stream because of it
            out = np.pad(out, (0, n - len(out)))
        return out
