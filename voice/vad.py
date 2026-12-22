"""Streaming voice activity detection for live audio.

Runs the Silero VAD ONNX model that ships inside the faster-whisper package, one 32 ms frame at a
time with onnxruntime. No torch is needed, and it uses a single CPU thread so it never competes
with the speech model.
"""
from __future__ import annotations

import logging
import math
from typing import Protocol

import numpy as np

from voice.config import Config

log = logging.getLogger(__name__)

CONTEXT_SAMPLES = 64  # the model looks at the last 64 samples of the previous frame as well
FRAME_SAMPLES = 512   # 32 ms at 16 kHz


class StreamingVAD(Protocol):
    probability: float

    def process(self, frame: np.ndarray) -> str | None:
        """Feed one frame. Returns "start" when speech begins, "end" when it ends, else None."""

    def reset(self) -> None: ...


class HysteresisGate:
    """Turns a stream of speech probabilities into start / end events."""

    def __init__(self, threshold: float = 0.5, neg_threshold: float | None = None,
                 min_silence_frames: int = 16, min_speech_frames: int = 2):
        self.threshold = threshold
        self.neg_threshold = max(threshold - 0.15, 0.01) if neg_threshold is None else neg_threshold
        self.min_silence_frames = max(1, min_silence_frames)
        self.min_speech_frames = max(1, min_speech_frames)
        self.triggered = False
        self._speech_run = 0
        self._silence_run = 0

    def update(self, probability: float) -> str | None:
        if not self.triggered:
            self._speech_run = self._speech_run + 1 if probability >= self.threshold else 0
            if self._speech_run >= self.min_speech_frames:  # a single loud blip is not speech
                self.triggered, self._speech_run, self._silence_run = True, 0, 0
                return "start"
            return None
        if probability < self.neg_threshold:
            self._silence_run += 1
            if self._silence_run >= self.min_silence_frames:
                self.triggered, self._silence_run = False, 0
                return "end"
        else:
            self._silence_run = 0
        return None

    def reset(self) -> None:
        self.triggered, self._speech_run, self._silence_run = False, 0, 0


class OnnxStreamingVAD:
    def __init__(self, session, gate: HysteresisGate, idle_reset_frames: int = 1000):
        self._session = session
        self._gate = gate
        self._idle_reset_frames = idle_reset_frames
        self._idle_frames = 0
        self.probability = 0.0
        self._reset_model()

    def _reset_model(self) -> None:
        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros((1, 1, 128), dtype=np.float32)
        self._context = np.zeros(CONTEXT_SAMPLES, dtype=np.float32)

    def process(self, frame: np.ndarray) -> str | None:
        x = np.concatenate([self._context, frame.astype(np.float32, copy=False)])[None, :]
        out, self._h, self._c = self._session.run(None, {"input": x, "h": self._h, "c": self._c})
        self._context = frame[-CONTEXT_SAMPLES:].astype(np.float32, copy=True)
        self.probability = float(np.asarray(out).reshape(-1)[0])
        event = self._gate.update(self.probability)
        if event == "end":
            self._reset_model()  # every phrase starts from a clean model state
            self._idle_frames = 0
        elif self._gate.triggered:
            self._idle_frames = 0
        else:
            self._idle_frames += 1
            if self._idle_frames >= self._idle_reset_frames:
                # Hours of continuous listening: start fresh now and then so the recurrent state
                # can never drift into a state where speech is no longer recognised.
                self._reset_model()
                self._idle_frames = 0
        return event

    def reset(self) -> None:
        self._gate.reset()
        self._reset_model()
        self._idle_frames = 0


def min_silence_ms(cfg: Config, project: str | None = None) -> float:
    """Silence that closes a phrase. `<project>.live.min_silence_ms` overrides `live.vad.min_silence_ms`.

    The voice dial wants a short wait (the command is short and the answer is needed quickly); transcription
    keeps the longer default so sentences are not cut in pieces."""
    if project:
        override = cfg.get(f"{project}.live.min_silence_ms", None)
        if override is not None:
            return float(override)
    return float(cfg.get("live.vad.min_silence_ms", 500))


def build_streaming_vad(cfg: Config, project: str | None = None) -> StreamingVAD:
    import os

    import onnxruntime
    from faster_whisper.vad import get_assets_path

    rate = int(cfg.get("live.sample_rate", 16000))
    frame_samples = int(cfg.get("live.frame_samples", FRAME_SAMPLES))
    if rate != 16000 or frame_samples != FRAME_SAMPLES:
        raise ValueError("live.sample_rate must be 16000 and live.frame_samples 512 for the voice activity model")
    frame_ms = frame_samples / rate * 1000
    options = onnxruntime.SessionOptions()
    options.inter_op_num_threads = 1
    options.intra_op_num_threads = 1
    options.log_severity_level = 4
    session = onnxruntime.InferenceSession(
        os.path.join(get_assets_path(), "silero_vad_v6.onnx"),
        providers=["CPUExecutionProvider"],
        sess_options=options,
    )
    gate = HysteresisGate(
        threshold=float(cfg.get("live.vad.threshold", 0.5)),
        min_silence_frames=math.ceil(min_silence_ms(cfg, project) / frame_ms),
        min_speech_frames=int(cfg.get("live.vad.min_speech_frames", 2)),
    )
    idle_seconds = float(cfg.get("live.vad.idle_reset_seconds", 30))
    return OnnxStreamingVAD(session, gate, idle_reset_frames=max(1, int(idle_seconds * 1000 / frame_ms)))
