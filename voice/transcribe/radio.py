"""Radio mode for push-to-talk recordings: one transmission = one speaker.

A radio net recording has exact silence between transmissions and only one person talking in each. The standard
pipeline ignores that, so it drops sentences, gives lines times that lie over silence and changes speaker in the
middle of a sentence. Radio mode uses the structure instead:

  1. find the transmissions (stretches of sound between digital silences), with exact start and end times;
  2. pack them into windows of at most ~28 s for Whisper, silence in between, and decode each window with word times;
  3. give every word back to the transmission it was spoken in (words in the silence gaps are dropped: that is where
     Whisper invents text), with times mapped back to the recording;
  4. take ONE voice fingerprint per transmission and cluster the fingerprints: the speaker is per transmission.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from voice.models import Segment, Word

log = logging.getLogger(__name__)

RATE = 16000
FRAME_S = 0.1


@dataclass(frozen=True)
class Transmission:
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class Pack:
    """Several transmissions laid one after another in one array: parts = (start, end) in pack time, per transmission."""

    audio: np.ndarray
    parts: list[tuple[float, float, int]]  # (pack_start, pack_end, transmission index)


# ------------------------------------------------------------------ 1. transmissions

def find_bursts(audio: np.ndarray, silence_db: float = -70.0, bridge_s: float = 0.6, min_s: float = 0.4,
                rate: int = RATE) -> list[tuple[float, float]]:
    """(start, end) of every stretch with audible sound; pauses shorter than `bridge_s` do not split it."""
    step = int(rate * FRAME_S)
    n = len(audio) // step
    if n == 0:
        return []
    frames = audio[: n * step].reshape(n, step)
    active = 20 * np.log10(np.sqrt((frames.astype(np.float64) ** 2).mean(1)) + 1e-9) > silence_db
    bridge = max(1, int(bridge_s / FRAME_S))
    runs, i = [], 0
    while i < n:
        if active[i]:
            j = i
            while j < n and (active[j] or active[j:j + bridge].any()):
                j += 1
            runs.append((i * FRAME_S, j * FRAME_S))
            i = j
        else:
            i += 1
    return [(a, b) for a, b in runs if b - a >= min_s]


def find_transmissions(audio: np.ndarray, silence_db: float = -70.0, bridge_s: float = 0.6, min_s: float = 0.4,
                       pad_s: float = 0.15, rate: int = RATE) -> list[Transmission]:
    """The transmissions of a recording, each widened by `pad_s` (never into its neighbour)."""
    bursts = find_bursts(audio, silence_db, bridge_s, min_s, rate)
    total = len(audio) / rate
    out = []
    for k, (a, b) in enumerate(bursts):
        before = bursts[k - 1][1] if k else 0.0
        after = bursts[k + 1][0] if k + 1 < len(bursts) else total
        out.append(Transmission(max(a - pad_s, (before + a) / 2 if k else 0.0), min(b + pad_s, (b + after) / 2 if k + 1 < len(bursts) else total)))
    return out


def detect_speech(audio: np.ndarray, threshold: float = 0.3, rate: int = RATE) -> list[tuple[float, float]]:
    """(start, end) of the speech the voice detector hears; a low threshold so that faint transmissions are kept."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    chunks = get_speech_timestamps(audio, VadOptions(threshold=threshold, min_speech_duration_ms=100,
                                                     min_silence_duration_ms=150, speech_pad_ms=100), sampling_rate=rate)
    return [(c["start"] / rate, c["end"] / rate) for c in chunks]


def with_speech(transmissions: Sequence[Transmission], speech: Sequence[tuple[float, float]],
                min_seconds: float = 0.3) -> list[int]:
    """Indexes of the transmissions that contain at least `min_seconds` of speech: noise-only ones (squelch tails,
    clicks) are not decoded, because that is where Whisper invents text."""
    keep = []
    for index, tx in enumerate(transmissions):
        heard = sum(max(0.0, min(tx.end, e) - max(tx.start, b)) for b, e in speech)
        if heard >= min_seconds:
            keep.append(index)
    return keep


PLACEHOLDER = re.compile(r"^\s*[\[(].*[\])]\s*[.!]?\s*$")  # "[INAUDIBLE]", "(speaking in foreign language)", "[ Pause ]"


def is_placeholder(text: str) -> bool:
    return bool(PLACEHOLDER.match(text))


# ------------------------------------------------------------------ 2. packing

def build_packs(audio: np.ndarray, transmissions: Sequence[Transmission], capacity_s: float = 28.0,
                gap_s: float = 0.7, rate: int = RATE) -> list[Pack]:
    """Transmissions in order, packed into arrays of at most `capacity_s` (a longer one gets a pack of its own)."""
    packs: list[Pack] = []
    chunks: list[np.ndarray] = []
    parts: list[tuple[float, float, int]] = []
    length = 0.0

    def flush():
        nonlocal chunks, parts, length
        if parts:
            packs.append(Pack(np.concatenate(chunks).astype(np.float32), parts))
        chunks, parts, length = [], [], 0.0

    for index, tx in enumerate(transmissions):
        clip = audio[int(tx.start * rate):int(tx.end * rate)]
        duration = len(clip) / rate
        if parts and length + gap_s + duration > capacity_s:
            flush()
        if parts:
            chunks.append(np.zeros(int(gap_s * rate), dtype=np.float32))
            length += gap_s
        parts.append((length, length + duration, index))
        chunks.append(clip)
        length += duration
    flush()
    return packs


# ------------------------------------------------------------------ 3. words back to transmissions

def assign_words(pack: Pack, segments: Sequence[Segment], transmissions: Sequence[Transmission]
                 ) -> dict[int, tuple[list[Word], list[float]]]:
    """{transmission index: (words with times in the recording, confidences)}. Words in the gaps are dropped."""
    out: dict[int, tuple[list[Word], list[float]]] = {}

    def place(start: float, end: float, text: str, confidence: float | None) -> None:
        middle = (start + end) / 2
        for p_start, p_end, index in pack.parts:
            if p_start - 0.05 <= middle <= p_end + 0.05:
                tx = transmissions[index]
                shift = tx.start - p_start
                word = Word(min(max(start + shift, tx.start), tx.end), min(max(end + shift, tx.start), tx.end), text)
                words, confs = out.setdefault(index, ([], []))
                words.append(word)
                if confidence is not None:
                    confs.append(confidence)
                return  # a word in the silence between two transmissions matches no part: it is not placed

    for seg in segments:
        if seg.words:
            for w in seg.words:
                place(w.start, w.end, w.text, seg.confidence)
        elif seg.text.strip():  # no word times: the whole segment goes where its middle is
            place(seg.start, seg.end, seg.text, seg.confidence)
    for words, _ in out.values():
        words.sort(key=lambda w: w.start)
    return out


def transcribe_transmissions(
    transcriber, audio: np.ndarray, transmissions: Sequence[Transmission], *, language: str | None = None,
    prompt: str | None = None, profile: str | None = None, capacity_s: float = 28.0,
    on_progress: Callable[[float], None] | None = None,
) -> list[Segment | None]:
    """One Segment per transmission (None where nothing was said), with the times of the recording."""
    results: list[Segment | None] = [None] * len(transmissions)
    for pack in build_packs(audio, transmissions, capacity_s):
        segments = transcriber.transcribe_array(pack.audio, 0.0, language, prompt, profile, word_timestamps=True)
        if language is None and segments and segments[0].language:
            language = segments[0].language  # decided once, on the first window: not per window
            log.info("Language: %s", language)
        for index, (words, confidences) in assign_words(pack, segments, transmissions).items():
            text = "".join(w.text for w in words).strip()
            if text and not is_placeholder(text):
                results[index] = Segment(words[0].start, max(words[-1].end, words[0].start), text,
                                         float(np.mean(confidences)) if confidences else None, language)
        if on_progress:
            on_progress(transmissions[pack.parts[-1][2]].end)
    return results


# ------------------------------------------------------------------ nothing is dropped silently

UNINTELLIGIBLE = "[unintelligible]"


def recover_missing(
    transcriber, audio: np.ndarray, transmissions: Sequence[Transmission], results: Sequence[Segment | None], *,
    language: str | None = None, accept: Callable[[str], bool] = lambda text: True, pad_s: float = 0.5,
    rate: int = RATE,
) -> list[Segment]:
    """Every transmission gets a line. One that gave no text is decoded again on its own, louder and with silence
    around it, without the confidence filters; its text is marked "(unclear)". If that gives nothing either, the line
    says [unintelligible], so the gap is visible in the transcript with its exact time."""
    out: list[Segment] = []
    pad = np.zeros(int(pad_s * rate), dtype=np.float32)
    for tx, found in zip(transmissions, results):
        if found is not None:
            out.append(found)
            continue
        clip = np.asarray(audio[int(tx.start * rate):int(tx.end * rate)], dtype=np.float32)
        peak = float(np.abs(clip).max()) if len(clip) else 0.0
        if peak > 0:
            clip = clip * (0.9 / peak)
        # no prompt here: on a faint clip Whisper tends to repeat the prompt instead of what was said
        segments = transcriber.transcribe_array(np.concatenate([pad, clip, pad]), 0.0, language, None, None)
        text = " ".join(s.text.strip() for s in segments if not is_placeholder(s.text)).strip()
        confidences = [s.confidence for s in segments if s.confidence is not None]
        if text and accept(text):
            out.append(Segment(tx.start, tx.end, f"(unclear) {text}",
                               float(np.mean(confidences)) if confidences else None, language))
        else:
            out.append(Segment(tx.start, tx.end, UNINTELLIGIBLE, None, language))
    return out


# ------------------------------------------------------------------ 4. one speaker per transmission

def embed_transmissions(audio: np.ndarray, transmissions: Sequence[Transmission], model_path: str,
                        rate: int = RATE, threads: int = 2) -> list[np.ndarray | None]:
    """One voice fingerprint per transmission (None where it is too short to give one)."""
    import sherpa_onnx

    extractor = sherpa_onnx.SpeakerEmbeddingExtractor(
        sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=model_path, num_threads=threads))
    out: list[np.ndarray | None] = []
    for tx in transmissions:
        stream = extractor.create_stream()
        stream.accept_waveform(rate, np.ascontiguousarray(audio[int(tx.start * rate):int(tx.end * rate)], dtype=np.float32))
        stream.input_finished()
        out.append(np.asarray(extractor.compute(stream), dtype=np.float32) if extractor.is_ready(stream) else None)
    return out


def _cosine_similarity(a: np.ndarray) -> np.ndarray:
    unit = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)
    return unit @ unit.T


def _voice_graph(vectors: np.ndarray) -> np.ndarray:
    """Normalised Laplacian of the graph that links every transmission to its 10 most similar ones."""
    n = len(vectors)
    similarity = np.clip(_cosine_similarity(vectors), 0, 1)
    np.fill_diagonal(similarity, 0)
    affinity = np.zeros_like(similarity)
    nearest = np.argsort(-similarity, axis=1)[:, : min(10, n - 1)]
    for row, columns in enumerate(nearest):
        affinity[row, columns] = similarity[row, columns]
    affinity = np.maximum(affinity, affinity.T)
    degree = affinity.sum(1) + 1e-9
    return np.eye(n) - affinity / np.sqrt(np.outer(degree, degree))


def spectral_cluster(vectors: np.ndarray, clusters: int, seed: int = 0) -> np.ndarray:
    """Spectral clustering: a label (0..) per vector. On real radio recordings it gives balanced, stable voices
    where average-linkage clustering made one giant group and a few outliers."""
    n = len(vectors)
    clusters = max(1, min(clusters, n))
    if clusters == 1:
        return np.zeros(n, dtype=int)
    _, eigenvectors = np.linalg.eigh(_voice_graph(vectors))
    points = eigenvectors[:, :clusters]
    points = points / (np.linalg.norm(points, axis=1, keepdims=True) + 1e-9)
    rng = np.random.default_rng(seed)
    best, best_inertia = np.zeros(n, dtype=int), np.inf
    for _ in range(10):  # k-means, k-means++ start, the best of 10 runs
        centres = [points[rng.integers(n)]]
        for _ in range(clusters - 1):
            spread = np.min([((points - c) ** 2).sum(1) for c in centres], axis=0)
            centres.append(points[rng.choice(n, p=spread / spread.sum())] if spread.sum() > 0 else points[rng.integers(n)])
        centres = np.array(centres)
        for _ in range(50):
            labels = np.argmin(((points[:, None] - centres[None]) ** 2).sum(2), axis=1)
            centres = np.array([points[labels == j].mean(0) if (labels == j).any() else centres[j] for j in range(clusters)])
        inertia = ((points - centres[labels]) ** 2).sum()
        if inertia < best_inertia:
            best, best_inertia = labels, inertia
    return best


def silhouette(vectors: np.ndarray, labels: np.ndarray) -> float:
    """Mean silhouette (cosine distance) of a grouping: how much closer each voice is to its own group than to the next."""
    distance = 1.0 - _cosine_similarity(vectors)
    groups = np.unique(labels)
    scores = []
    for i in range(len(vectors)):
        own = labels == labels[i]
        if own.sum() < 2 or len(groups) < 2:
            scores.append(0.0)
            continue
        inside = distance[i, own].sum() / (own.sum() - 1)
        outside = min(distance[i, labels == g].mean() for g in groups if g != labels[i])
        scores.append((outside - inside) / max(inside, outside, 1e-9))
    return float(np.mean(scores))


def estimate_voices(vectors: np.ndarray, max_voices: int = 8, one_voice_below: float = 0.05) -> int:
    """How many different voices: the grouping with the best silhouette; 1 when no grouping separates anything."""
    if len(vectors) < 4:
        return 1
    scores = {k: silhouette(vectors, spectral_cluster(vectors, k))
              for k in range(2, min(max_voices, len(vectors) - 1) + 1)}
    if not scores:
        return 1
    best = max(scores, key=scores.get)
    log.info("Speaker count scores (higher = clearer, close values = unsure): %s",
             ", ".join(f"{k}: {v:.2f}" for k, v in scores.items()))
    return best if scores[best] >= one_voice_below else 1


def label_speakers(embeddings: Sequence[np.ndarray | None], durations: Sequence[float], num_speakers: int = 0,
                   min_speakers: int = 0, max_speakers: int = 8, reliable_s: float = 1.5) -> list[int]:
    """Speaker 1, 2, 3 ... (by first appearance) for every transmission.

    The voices are found from the transmissions long enough for a reliable fingerprint; every transmission is then
    given the nearest voice. A transmission with no fingerprint takes the speaker of the one before it.
    """
    have = [i for i, e in enumerate(embeddings) if e is not None]
    if not have:
        return [1] * len(embeddings)
    matrix = np.array([embeddings[i] for i in have], dtype=np.float64)
    reliable = [k for k, i in enumerate(have) if durations[i] >= reliable_s] or list(range(len(have)))
    base = matrix[reliable]
    count = num_speakers if num_speakers > 0 else estimate_voices(base, max_speakers)
    count = max(count, min_speakers, 1)
    count = min(count, max_speakers if num_speakers <= 0 and max_speakers > 0 else count, len(base))
    groups = spectral_cluster(base, count)
    unit = lambda m: m / (np.linalg.norm(m, axis=-1, keepdims=True) + 1e-9)  # noqa: E731
    centroids = unit(np.array([unit(base[groups == g]).mean(0) for g in range(groups.max() + 1)]))
    nearest = np.argmax(unit(matrix) @ centroids.T, axis=1)
    raw: list[int | None] = [None] * len(embeddings)
    for position, i in enumerate(have):
        raw[i] = int(nearest[position])
    previous = next((r for r in raw if r is not None), 0)
    for i, r in enumerate(raw):
        if r is None:
            raw[i] = previous
        previous = raw[i]
    numbers: dict[int, int] = {}
    return [numbers.setdefault(r, len(numbers) + 1) for r in raw]  # type: ignore[arg-type]
