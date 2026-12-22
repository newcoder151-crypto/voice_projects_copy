"""Puts speaker numbers on a transcript: Whisper says WHAT was said and when, diarization says WHO spoke when.

assign_speakers() lays the diarization turns over the Whisper words:

  * every word goes to the speaker whose turn overlaps it most (a word in a gap goes to the nearest turn);
  * a Whisper segment in which the speaker changes is split at that word, so "Yes. And where were you?" spoken by
    two people becomes two lines;
  * speakers are numbered 1, 2, 3 ... in order of first appearance;
  * neighbouring pieces of the same speaker are joined into one turn, so the result reads like a dialogue.

A segment without word times (or a recording where nothing was diarized) is given the speaker it overlaps most.
This module is pure Python: no models, so it is cheap to test.
"""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import replace
from typing import Sequence

from voice.diarize import Turn
from voice.models import Segment, Word

# A single word that differs from the speaker on both sides of it, inside one segment, is almost always a boundary
# error (the two clocks are never perfectly aligned) rather than a real one-word interruption.
ISOLATED_WORD_MAX_SECONDS = 0.35


def speaker_label(number: int) -> str:
    return f"Speaker {number}"


class _TurnIndex:
    def __init__(self, turns: Sequence[Turn]):
        self.turns = sorted(turns, key=lambda t: (t.start, t.end))
        self._starts = [t.start for t in self.turns]
        self._longest = max((t.end - t.start for t in self.turns), default=0.0)

    def speaker_for(self, start: float, end: float) -> int | None:
        """The speaker with the largest overlap with [start, end]; if nobody overlaps, the nearest turn's speaker."""
        if not self.turns:
            return None
        end = max(end, start)
        overlap: dict[int, float] = {}
        # Only turns that start before `end` and not earlier than `start - longest turn` can overlap.
        index = bisect_left(self._starts, end) - 1
        while index >= 0 and self.turns[index].start > start - self._longest:
            turn = self.turns[index]
            shared = min(end, turn.end) - max(start, turn.start)
            if shared > 0:
                overlap[turn.speaker] = overlap.get(turn.speaker, 0.0) + shared
            index -= 1
        if overlap:
            return max(overlap.items(), key=lambda item: item[1])[0]
        middle = (start + end) / 2
        nearest = min(self.turns, key=lambda t: 0.0 if t.start <= middle <= t.end else min(abs(middle - t.start), abs(middle - t.end)))
        return nearest.speaker


def _smooth(words: list[Word], speakers: list[int]) -> list[int]:
    """Relabel a lone short word whose neighbours on both sides belong to the same other speaker."""
    smoothed = list(speakers)
    for i in range(1, len(words) - 1):
        if (speakers[i - 1] == speakers[i + 1] != speakers[i]
                and words[i].end - words[i].start <= ISOLATED_WORD_MAX_SECONDS):
            smoothed[i] = speakers[i - 1]
    return smoothed


def _split_segment(seg: Segment, index: _TurnIndex) -> list[tuple[int | None, Segment]]:
    """One Whisper segment -> one or more (raw speaker, piece). More than one when the speaker changes inside it."""
    if not seg.words:
        return [(index.speaker_for(seg.start, seg.end), replace(seg, words=None))]
    words = list(seg.words)
    speakers = [index.speaker_for(w.start, w.end) for w in words]
    if any(s is None for s in speakers):
        return [(None, replace(seg, words=None))]
    speakers = _smooth(words, speakers)
    runs: list[tuple[int, list[Word]]] = []
    for word, speaker in zip(words, speakers):
        if runs and runs[-1][0] == speaker:
            runs[-1][1].append(word)
        else:
            runs.append((speaker, [word]))
    if len(runs) == 1:  # the usual case: keep Whisper's own segment untouched
        return [(runs[0][0], replace(seg, words=None))]
    pieces = []
    for speaker, run in runs:
        text = "".join(w.text for w in run).strip()
        if text:
            pieces.append((speaker, replace(seg, start=run[0].start, end=max(run[-1].end, run[0].start), text=text, words=None)))
    return pieces


def _join(a: Segment, b: Segment) -> Segment:
    confidence = a.confidence
    if a.confidence is not None and b.confidence is not None:
        da, db = max(a.end - a.start, 1e-3), max(b.end - b.start, 1e-3)
        confidence = (a.confidence * da + b.confidence * db) / (da + db)
    elif b.confidence is not None:
        confidence = b.confidence
    return replace(a, end=max(a.end, b.end), text=f"{a.text} {b.text}", confidence=confidence)


def assign_speakers(
    segments: Sequence[Segment],
    turns: Sequence[Turn],
    merge_gap_seconds: float = 1.5,
    max_turn_seconds: float = 30.0,
) -> list[Segment]:
    """Segments with `speaker` set (1, 2, 3 ... by first appearance). Without any turns the segments come back unlabelled."""
    if not turns:
        return [replace(s, words=None) for s in segments]
    index = _TurnIndex(turns)
    pieces: list[tuple[int | None, Segment]] = []
    for seg in segments:
        pieces.extend(_split_segment(seg, index))

    numbers: dict[int, int] = {}  # raw speaker -> 1, 2, 3 in order of first appearance
    for raw, _ in pieces:
        if raw is not None and raw not in numbers:
            numbers[raw] = len(numbers) + 1

    merged: list[Segment] = []
    for raw, piece in pieces:
        piece = replace(piece, speaker=numbers.get(raw) if raw is not None else None)
        last = merged[-1] if merged else None
        if (last is not None and piece.speaker is not None and last.speaker == piece.speaker
                and piece.start - last.end <= merge_gap_seconds
                and piece.end - last.start <= max_turn_seconds):
            merged[-1] = _join(last, piece)
        else:
            merged.append(piece)
    return merged
