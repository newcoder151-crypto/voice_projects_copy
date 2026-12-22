"""Filters that remove text Whisper invents on silence, noise and bad phone lines."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from voice.config import Config

_NON_WORD = re.compile(r"[^\w\s]", re.UNICODE)
# Spoken digits are legitimately repeated ("nine nine nine nine"), so they never count as a loop.
_DIGIT_WORDS = {"zero", "oh", "o", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "niner",
                "double", "triple", "treble"}


def normalize(text: str) -> str:
    return " ".join(_NON_WORD.sub(" ", text.lower()).split())


def is_repetition_loop(text: str) -> bool:
    """True for the typical Whisper loops: one word said many times, or a sentence repeated."""
    words = normalize(text).split()
    if len(words) < 3:
        return False
    run = 1
    for before, after in zip(words, words[1:]):
        countable = not (before.isdigit() or before in _DIGIT_WORDS)
        run = run + 1 if before == after and countable else 1
        if run >= 4:
            return True
    for size in range(3, len(words) // 2 + 1):  # a phrase of 3+ words directly repeated
        for start in range(0, len(words) - 2 * size + 1):
            phrase = words[start:start + size]
            if all(w.isdigit() or w in _DIGIT_WORDS for w in phrase):
                continue  # "9 9 9 9 9 9" or "five six seven five six seven" is just a number
            if phrase == words[start + size:start + 2 * size]:
                return True
    return False


@dataclass
class SegmentFilter:
    max_no_speech_prob: float = 1.0
    min_avg_logprob: float = -100.0
    max_compression_ratio: float = 100.0
    loop_filter: bool = True
    blocklist: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        # "=thank you" must match the whole segment; any other multi-word entry may appear inside it
        self._blocked: list[tuple[str, bool]] = []
        for entry in self.blocklist:
            exact_only = str(entry).startswith("=")
            phrase = normalize(str(entry).lstrip("="))
            if phrase:
                self._blocked.append((phrase, exact_only or len(phrase.split()) < 2))

    @classmethod
    def from_config(cls, cfg: Config, profile: str) -> "SegmentFilter":
        section = dict(cfg.get(f"asr.filters.{profile}", {}) or {})
        return cls(
            max_no_speech_prob=float(section.get("max_no_speech_prob", 1.0)),
            min_avg_logprob=float(section.get("min_avg_logprob", -100.0)),
            max_compression_ratio=float(section.get("max_compression_ratio", 100.0)),
            loop_filter=bool(section.get("loop_filter", True)),
            blocklist=list(section.get("blocklist", []) or []),
        )

    def reject_reason(self, text: str, no_speech_prob: float | None = None,
                      avg_logprob: float | None = None, compression_ratio: float | None = None) -> str | None:
        """Why this segment is probably not real speech, or None to keep it."""
        if no_speech_prob is not None and no_speech_prob > self.max_no_speech_prob:
            return f"no-speech probability {no_speech_prob:.2f}"
        if avg_logprob is not None and avg_logprob < self.min_avg_logprob:
            return f"low confidence (log-prob {avg_logprob:.2f})"
        if compression_ratio is not None and compression_ratio > self.max_compression_ratio:
            return f"repetitive text (compression ratio {compression_ratio:.1f})"
        normalized = normalize(text)
        if not normalized:
            return "empty"
        for phrase, exact_only in self._blocked:
            if normalized == phrase or (not exact_only and phrase in normalized):
                return f"known hallucination '{phrase}'"
        if self.loop_filter and is_repetition_loop(text):
            return "repetition loop"
        return None
