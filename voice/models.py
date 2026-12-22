from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Word:
    """One word with its own times in seconds (only filled when word timestamps are asked for)."""

    start: float
    end: float
    text: str


@dataclass(frozen=True)
class Segment:
    """One piece of transcribed speech with times in seconds."""

    start: float
    end: float
    text: str
    confidence: float | None = None
    language: str | None = None
    # Only set by the transcribe project when speaker labels are on (see voice/transcribe/speakers.py):
    speaker: int | None = None  # 1, 2, 3 ... in order of first appearance; None = not labelled
    words: tuple[Word, ...] | None = None  # per-word times, needed to split a segment where the speaker changes


@dataclass
class Utterance:
    """A phrase of live audio (float32, mono) cut out by the VAD."""

    audio: np.ndarray
    start: float
    end: float
    # Stage timestamps (time.monotonic() seconds) filled in on the way, see voice/timing.py.
    marks: dict[str, float] = field(default_factory=dict)
    # How much audio was waiting in the receive queue when the phrase closed (0 = processing keeps up).
    backlog_s: float = 0.0
    # Streaming recognition (asr.backend: sherpa): the recogniser already heard this phrase while it was spoken.
    stream: Any = None
    # Which phrase this is (1, 2, 3 ... counted by the live segmenter). The interim decoder that sends digits while the
    # phrase is still being spoken uses it to tell the end-of-phrase result which digits were already sent.
    phrase: int = 0
