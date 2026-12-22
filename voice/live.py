"""Live pipeline: audio frames -> VAD -> phrases -> a handler running on its own thread."""
from __future__ import annotations

import logging
import queue
import sys
import threading
import time
from collections import deque
from typing import Callable

import numpy as np

from voice.audio_sources import AudioSource, build_source
from voice.config import Config
from voice.models import Utterance
from voice.progress import LiveMeter, set_active_meter
from voice.vad import StreamingVAD, build_streaming_vad, min_silence_ms

log = logging.getLogger(__name__)


def loudness_db(audio: np.ndarray, rate: int = 16000) -> float:
    """Loudness of the louder parts of a clip in dBFS (90th percentile of 20 ms blocks)."""
    block = max(1, rate // 50)
    usable = len(audio) // block * block
    if usable == 0:
        return -120.0
    rms = np.sqrt(np.mean(np.square(audio[:usable].reshape(-1, block)), axis=1))
    return 20.0 * float(np.log10(max(float(np.percentile(rms, 90)), 1e-7)))


class LiveSegmenter:
    """Turns a stream of frames into phrases using VAD start/end events."""

    def __init__(
        self,
        vad: StreamingVAD,
        sample_rate: int = 16000,
        frame_samples: int = 512,
        pre_roll_ms: int = 300,
        min_speech_ms: int = 250,
        max_utterance_sec: float = 20.0,
        trailing_silence_ms: int = 0,
        min_loudness_db: float | None = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._clock = clock
        self._t_speech_start = 0.0
        self._vad = vad
        self._rate = sample_rate
        self._frame_sec = frame_samples / sample_rate
        self._min_frames = max(1, int(min_speech_ms / 1000 / self._frame_sec))
        self._max_frames = max(1, int(max_utterance_sec / self._frame_sec))
        # Silence the VAD waits for before it reports "end"; not counted as speech.
        self._trailing_frames = int(trailing_silence_ms / 1000 / self._frame_sec)
        self._preroll_used = 0
        self._min_loudness_db = min_loudness_db
        self._rate_hz = sample_rate
        self._preroll: deque[np.ndarray] = deque(maxlen=max(0, int(pre_roll_ms / 1000 / self._frame_sec)))
        self._buffer: list[np.ndarray] = []
        self._speaking = False
        self._start_time = 0.0
        self._index = 0
        self._phrase = 0

    def snapshot(self) -> tuple[int, np.ndarray] | None:
        """(phrase number, audio so far) of the phrase being spoken right now, or None. Safe to call from another thread."""
        if not self._speaking:
            return None
        frames, phrase = list(self._buffer), self._phrase
        return (phrase, np.concatenate(frames)) if frames else None

    @property
    def speaking(self) -> bool:
        return self._speaking

    @property
    def vad_probability(self) -> float | None:
        return getattr(self._vad, "probability", None)

    def reset(self) -> None:
        """Forget the phrase in progress (used after audio was skipped)."""
        self._buffer = []
        self._speaking = False
        self._preroll.clear()
        self._vad.reset()

    def feed(self, frame: np.ndarray) -> list[Utterance]:
        event = self._vad.process(frame)
        now = self._index * self._frame_sec
        self._index += 1

        if not self._speaking:
            if event == "start":
                self._phrase += 1
                self._speaking = True
                self._t_speech_start = self._clock()
                self._preroll_used = len(self._preroll)
                self._start_time = now - self._preroll_used * self._frame_sec
                self._buffer = list(self._preroll) + [frame]
                self._preroll.clear()
            else:
                self._preroll.append(frame)
            return []

        self._buffer.append(frame)
        if event == "end":
            return self._finish(now + self._frame_sec, self._trailing_frames)
        if len(self._buffer) >= self._max_frames:
            self._vad.reset()
            return self._finish(now + self._frame_sec, 0)
        return []

    def flush(self) -> list[Utterance]:
        """Call when the stream ends so a phrase in progress is not lost."""
        if self._speaking:
            return self._finish(self._index * self._frame_sec, 0)
        return []

    def _finish(self, end_time: float, trailing_frames: int) -> list[Utterance]:
        closed_at = self._clock()
        frames, self._buffer = self._buffer, []
        self._speaking = False
        speech_frames = len(frames) - self._preroll_used - trailing_frames
        if speech_frames < self._min_frames:
            return []
        audio = np.concatenate(frames)
        if self._min_loudness_db is not None:
            level = loudness_db(audio, self._rate_hz)
            if level < self._min_loudness_db:
                log.debug("Skipped a quiet sound (%.0f dBFS, limit %.0f)", level, self._min_loudness_db)
                return []  # too quiet to be speech: sending it to Whisper only invites invented text
        marks = {
            "speech_start": self._t_speech_start,
            # the voice detector needs `trailing` of silence before it closes a phrase: the speech ended that much earlier
            "speech_end_est": closed_at - trailing_frames * self._frame_sec,
            "vad_end": closed_at,
        }
        return [Utterance(audio=audio, start=self._start_time, end=end_time, marks=marks, phrase=self._phrase)]


class StreamingLiveSegmenter(LiveSegmenter):
    """LiveSegmenter that also hands every frame of a phrase to a streaming recogniser while it is spoken.

    `engine` is a SherpaTranscriber: begin() / feed(stream, audio) / discard(stream). The finished Utterance
    carries the stream (utterance.stream), so only the last fraction of a second is left to decode at the end.
    """

    def __init__(self, *args, engine, on_partial=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._engine = engine
        self._on_partial = on_partial   # called as on_partial(stream, text_so_far) whenever the recogniser decoded more
        self._stream = None

    def _report_partial(self, decoded) -> None:
        if not decoded or self._on_partial is None or self._stream is None:
            return
        try:
            self._on_partial(self._stream, self._engine.partial_text(self._stream))
        except Exception:  # noqa: BLE001  the audio thread must never die because of this
            log.exception("Acting on a partly recognised phrase failed")

    def reset(self) -> None:
        self._engine.discard(self._stream)
        self._stream = None
        super().reset()

    def feed(self, frame: np.ndarray) -> list[Utterance]:
        was_speaking = self._speaking
        out = super().feed(frame)
        if not was_speaking and self._speaking:      # a phrase just started: give the recogniser the pre-roll too
            self._stream = self._engine.begin()
            self._report_partial(self._engine.feed(self._stream, np.concatenate(self._buffer)))
        elif was_speaking and self._stream is not None:
            decoded = self._engine.feed(self._stream, frame)   # the last frame of a phrase is part of it
            if not out:
                self._report_partial(decoded)
        return self._attach(out)

    def flush(self) -> list[Utterance]:
        return self._attach(super().flush())

    def _attach(self, utterances: list[Utterance]) -> list[Utterance]:
        if self._speaking:
            return utterances
        stream, self._stream = self._stream, None
        if utterances:
            utterances[0].stream = stream
        else:
            self._engine.discard(stream)             # too short or too quiet: the phrase was dropped
        return utterances


def build_segmenter(cfg: Config, vad: StreamingVAD | None = None, project: str | None = None,
                    engine=None, on_partial=None) -> LiveSegmenter:
    kwargs = {"engine": engine, "on_partial": on_partial} if engine is not None else {}
    return (StreamingLiveSegmenter if engine is not None else LiveSegmenter)(
        vad=vad or build_streaming_vad(cfg, project),
        sample_rate=int(cfg.get("live.sample_rate", 16000)),
        frame_samples=int(cfg.get("live.frame_samples", 512)),
        pre_roll_ms=int(cfg.get("live.pre_roll_ms", 300)),
        min_speech_ms=int(cfg.get("live.min_speech_ms", 250)),
        max_utterance_sec=float(cfg.get("live.max_utterance_sec", 20)),
        trailing_silence_ms=int(min_silence_ms(cfg, project)),
        min_loudness_db=(None if cfg.get("live.min_loudness_db", None) is None else float(cfg.get("live.min_loudness_db"))),
        **kwargs,
    )


def _interim_loop(segmenter: LiveSegmenter, callback, interval: float, done: threading.Event, stop: threading.Event) -> None:
    """Every `interval` seconds hand the audio of the phrase being spoken to `callback(phrase, audio)` (own thread)."""
    seen: tuple[int, int] = (0, 0)
    while not done.wait(interval) and not stop.is_set():
        snap = segmenter.snapshot()
        if snap is None or (snap[0], len(snap[1])) == seen:
            continue                      # nothing is being spoken, or nothing new since the last look
        seen = (snap[0], len(snap[1]))
        try:
            callback(*snap)
        except Exception:  # noqa: BLE001  a failed interim decode must never stop the live pipeline
            log.exception("Interim recognition failed")


def run_live(
    source: AudioSource,
    segmenter: LiveSegmenter,
    handler: Callable[[Utterance], None],
    stop: threading.Event,
    meter: LiveMeter | None = None,
    max_lag_seconds: float = 0.0,
    max_pending: int = 8,
    interim: tuple[Callable[[int, np.ndarray], None], float] | None = None,
    cleaner: Callable[[np.ndarray], np.ndarray] | None = None,
) -> None:
    """Capture on this thread, run the handler (ASR etc.) on a worker so audio is never missed.

    If processing falls behind real time by more than max_lag_seconds, the old audio is skipped
    (and a warning logged): a command heard late is worse than a command that is not heard.
    """
    pending: queue.Queue[Utterance | None] = queue.Queue(maxsize=max(1, max_pending))

    def enqueue(utterance: Utterance) -> None:
        utterance.marks["queued"] = time.monotonic()
        try:
            pending.put_nowait(utterance)
        except queue.Full:
            try:
                pending.get_nowait()  # drop the oldest waiting phrase
            except queue.Empty:
                pass
            log.warning("Speech recognition cannot keep up: the oldest waiting phrase was dropped")
            pending.put_nowait(utterance)

    def worker() -> None:
        while True:
            item = pending.get()
            if item is None:
                return
            item.marks["dequeued"] = time.monotonic()
            if meter:
                meter.set_busy(True)
            try:
                handler(item)
            except Exception:
                log.exception("Failed to process a live phrase")
            finally:
                if meter:
                    meter.phrase_done()
                    meter.set_busy(False)

    thread = threading.Thread(target=worker, name="live-handler", daemon=True)
    thread.start()
    interim_stop = threading.Event()
    interim_thread = None
    if interim is not None and interim[1] > 0:
        interim_thread = threading.Thread(target=_interim_loop, args=(segmenter, interim[0], interim[1], interim_stop, stop),
                                          name="live-interim", daemon=True)
        interim_thread.start()
    backlog = getattr(source, "backlog_seconds", None)
    try:
        for frame in source.frames():
            lag = backlog() if backlog else 0.0
            if max_lag_seconds and lag > max_lag_seconds:
                skipped = source.drop_backlog()
                segmenter.reset()
                log.warning("Audio processing was %.1f s behind real time: skipped %.1f s of audio", lag, skipped)
                lag = 0.0
            heard = cleaner(frame) if cleaner else frame  # noise cleanup (optional) before the voice detector
            for utterance in segmenter.feed(heard):
                utterance.backlog_s = lag
                enqueue(utterance)
            if meter:
                meter.update(frame, segmenter.speaking, segmenter.vad_probability, lag if backlog else None)
            if stop.is_set():
                break
        for utterance in segmenter.flush():
            enqueue(utterance)
    finally:
        interim_stop.set()
        if interim_thread is not None:
            interim_thread.join(timeout=5)
        source.close()
        pending.put(None)
        thread.join()
        if meter:
            meter.close()


def run_live_from_config(
    cfg: Config, handler: Callable[[Utterance], None], stop: threading.Event, project: str | None = None,
    engine=None, on_partial=None, interim=None, cleaner: Callable[[np.ndarray], np.ndarray] | None = None,
) -> None:
    meter = None
    if cfg.get("progress.live_meter", True) and sys.stderr.isatty():
        meter = LiveMeter()
        set_active_meter(meter)
    try:
        run_live(
            build_source(cfg, project, stop), build_segmenter(cfg, None, project, engine, on_partial), handler, stop, meter,
            max_lag_seconds=float(cfg.get("live.max_lag_seconds", 1.5)),
            max_pending=int(cfg.get("live.max_pending_phrases", 8)), interim=interim, cleaner=cleaner,
        )
    finally:
        set_active_meter(None)
