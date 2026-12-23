"""faster-whisper wrapper. Loads the model from a local folder only (offline)."""
from __future__ import annotations

import gc
import importlib.metadata
import logging
import math
import os
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from voice.config import Config
from voice.filters import SegmentFilter
from voice.models import Segment, Word
from voice.progress import FileProgress
from voice.resources import ResourceMonitor, describe_device, gpu_memory_mb

log = logging.getLogger(__name__)


def check_av_version() -> None:
    """faster-whisper 1.2.1 decodes audio with PyAV, and PyAV 19 removed an option it needs."""
    try:
        version = importlib.metadata.version("av")
    except importlib.metadata.PackageNotFoundError:
        return
    if int(version.split(".")[0]) >= 19:
        raise ValueError(
            f"PyAV {version} is too new for faster-whisper 1.2.1 (audio decoding would fail). "
            'Fix:  pip install "av==16.1.0"'
        )


def _is_oom(exc: BaseException) -> bool:
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def _is_cuda_error(exc: BaseException) -> bool:
    return isinstance(exc, RuntimeError) and "cuda" in str(exc).lower()


# GPU memory one sequence being decoded needs (cross-attention and cache of a large Whisper model, 30 s of audio):
# about 0.35 GB according to faster-whisper's own benchmarks, and a beam search multiplies it.
BATCH_ITEM_MB = 350.0
MAX_AUTO_BATCH = 16


class Transcriber:
    def __init__(self, cfg: Config):
        self._cfg = cfg
        self._model: Any = None
        self._lock = threading.Lock()
        self._device = str(cfg.get("asr.device", "auto"))
        self._device_index = int(cfg.get("asr.device_index", 0) or 0)
        self._monitor: ResourceMonitor | None = None
        self._monitor_device: str | None = None
        self._actual_device: str | None = None  # what the model really runs on (set by load): auto may pick the CPU
        self._compute_type = str(cfg.get("asr.compute_type", "auto"))
        self._beam_size = int(cfg.get("asr.beam_size", 5))
        # Hypotheses sampled when Whisper retries a doubtful segment at a higher temperature. The
        # library default (5) multiplies decoder memory and can run a small GPU out of memory.
        self._best_of = int(cfg.get("asr.best_of", 1))
        self._filters: dict[str, SegmentFilter] = {}
        self._stepped_down = False  # True after a GPU out-of-memory fallback: per-profile decode settings no longer apply
        self._tls = threading.local()  # timing of the last transcription, per calling thread (sessions run in parallel)
        # Decoding without random re-sampling gives repeatable text and fewer invented sentences.
        temperature = cfg.get("asr.temperature", [0.0])
        self._temperature = [float(t) for t in temperature] if isinstance(temperature, (list, tuple)) else float(temperature)
        self._no_speech_threshold = float(cfg.get("asr.no_speech_threshold", 0.6))
        self._log_prob_threshold = float(cfg.get("asr.log_prob_threshold", -1.0))
        self._compression_ratio_threshold = float(cfg.get("asr.compression_ratio_threshold", 2.4))
        # Lower-memory settings tried in order if the GPU runs out of memory.
        self._fallbacks: list[dict] = list(cfg.get("asr.oom_fallback", []) or [])
        # Several 30 s pieces of a file decoded at once on the GPU (faster-whisper's batched mode): audio FILES only.
        setting = cfg.get("asr.batch_size", 0)
        self._batch_setting: int | str = "auto" if str(setting).strip().lower() == "auto" else int(setting or 0)
        self._batch_reserve_mb = float(cfg.get("asr.batch_reserve_mb", 0) or 0)  # GPU memory left for other models
        self._batch_cap: int | None = None  # lowered after a GPU out-of-memory: later files start at or below it
        self._batch_in_use = 0
        self._batch_logged: int | None = None
        self._batched = None  # BatchedInferencePipeline around the loaded model, created on first use

    def load(self, quiet: bool = False) -> None:
        log_level = logging.DEBUG if quiet else logging.INFO
        with self._lock:
            if self._model is not None:
                return
            check_av_version()
            model_path: Path = self._cfg.path("asr.model_path")
            if not model_path.is_dir():
                found = sorted(p.name for p in model_path.parent.glob("*") if (p / "model.bin").is_file()) \
                    if model_path.parent.is_dir() else []
                raise FileNotFoundError(
                    f"ASR model folder not found: {model_path}\n"
                    + (f"  Whisper models found next to it: {', '.join(found)}. Set asr.model_path (dial, server) or "
                       "transcribe.asr.model_path (transcribe) to the one you want.\n" if found else "")
                    + "  On a machine with internet, download it once:  python scripts/download_models.py\n"
                    "  On an offline machine, copy it from the bundle (bundle/models) into models/ "
                    "(scripts/install_offline.sh does this)."
                )
            log.log(log_level, "Loading ASR model from %s", model_path)
            while self._model is None:
                try:
                    self._model = self._create_model()
                except RuntimeError as exc:
                    if not _is_oom(exc) or not self._take_fallback():  # no memory and nothing lower to try: stop
                        raise
                    gc.collect()  # let go of whatever the failed attempt allocated before trying again
            device = getattr(getattr(self._model, "model", None), "device", "unknown")
            self._actual_device = str(device)
            if self._device == "cuda" and self._actual_device == "cpu":
                raise RuntimeError(f"asr.device is cuda but the model loaded on {self._actual_device}")
            if self._device == "auto" and self._actual_device == "cpu":
                log.warning("asr.device is auto and NO GPU was found: running on the CPU (slow). "
                            "Set asr.device: cuda to see the reason, or install the CUDA libraries (requirements-gpu.txt)")
            log.log(
                log_level,
                "ASR model ready: %s, %s, beam %s%s", describe_device(self._actual_device, self._device_index),
                self._compute_type, self._beam_size,
                f", batch {self._batch_setting}" if self._batch_setting not in (0, 1) and self._actual_device != "cpu" else "",
            )

    def last_timing(self) -> dict | None:
        """Timing of the most recent transcription made by the calling thread, or None.

        {"marks": {"asr_lock": t, "asr_setup": t, "asr_done": t}   time.monotonic() seconds, see voice/timing.py
         "audio_seconds": ..., "beam_size": ..., "device": ..., "compute_type": ...}
        """
        return getattr(self._tls, "timing", None)

    def warm_up(self, language: str | None = None, profile: str | None = None,
                seconds: float = 3.0, runs: int = 2, for_files: bool = False) -> list[float]:
        """Run the model on a few seconds of faint noise so the FIRST real phrase is not slow.

        The first run on a GPU initialises CUDA / cuDNN kernels and can take several seconds; without this
        the first spoken command pays for it. Each run is logged: the last one shows the normal speed.
        Returns the seconds taken by each run (empty if the warm-up failed; it never stops the program).

        for_files: quiet (one summary line) and, when audio files are decoded in batches on the GPU, also one batched
        pass of the real size: kernels are started, and a batch that does not fit the free GPU memory is found
        and lowered NOW, not in the middle of your file.
        """
        started_all = time.monotonic()
        self.load()
        rate = int(self._cfg.get("live.sample_rate", 16000))
        rng = np.random.default_rng(0)
        durations: list[float] = []
        for number in range(1, max(1, runs) + 1):
            audio = (rng.standard_normal(int(seconds * rate)) * 0.01).astype(np.float32)
            started = time.monotonic()
            try:
                self.transcribe_array(audio, language=language, profile=profile)
            except Exception:  # noqa: BLE001
                log.warning("ASR warm-up failed; continuing without it", exc_info=True)
                break
            durations.append(time.monotonic() - started)
            if not for_files:
                log.info("ASR warm-up run %d/%d: %.0f ms for %.1f s of audio%s", number, max(1, runs),
                         durations[-1] * 1000, seconds, "  (first run: one-time GPU start-up)" if number == 1 else "")
        if for_files and durations:
            try:
                self._warm_up_batch(language, profile)
            except Exception:  # noqa: BLE001
                log.warning("Batched warm-up failed; continuing without it", exc_info=True)
            log.info("ASR warm-up done in %.1f s", time.monotonic() - started_all)
        return durations

    def _warm_up_batch(self, language: str | None, profile: str | None) -> None:
        """One batched decode of `batch` faint-noise pieces (30 s each), recovering from GPU errors like a real file."""
        beam, _ = self._decode_settings(profile)
        recovering = False
        while True:
            self.load(quiet=True)
            if self._actual_device == "cpu":
                return
            batch = self._resolve_batch(beam)
            self._batch_in_use = batch
            if batch <= 1:
                return
            rate = int(self._cfg.get("live.sample_rate", 16000))
            audio = (np.random.default_rng(1).standard_normal(30 * batch * rate) * 0.01).astype(np.float32)
            clips = [{"start": 30.0 * i, "end": 30.0 * (i + 1)} for i in range(batch)]  # VAD is off: pieces are given
            try:
                with self._lock:
                    segments, _ = self._batched_transcribe(batch)(
                        audio, language=language or "en", beam_size=beam, temperature=[0.0], vad_filter=False,
                        clip_timestamps=clips, without_timestamps=False, max_new_tokens=24,
                    )
                    for _ in segments:  # the generator does the work
                        pass
                return
            except RuntimeError as exc:
                if not self._recover_from_gpu_error(exc, batch, recovering):
                    raise
                recovering = True

    def _decode_settings(self, profile: str | None) -> tuple[int, int]:
        """beam_size and best_of for this profile: asr.decode.<profile> overrides the global values."""
        beam, best_of = self._beam_size, self._best_of
        if profile and not self._stepped_down:
            override = self._cfg.get(f"asr.decode.{profile}", None) or {}
            beam = int(override.get("beam_size", beam))
            best_of = int(override.get("best_of", best_of))
        return beam, best_of

    def _decode_extras(self, profile: str | None) -> dict:
        """Extra faster-whisper options for this profile (asr.decode.<profile>): only the ones that are set.

        without_timestamps: skip the timestamp tokens; a short phrase becomes ONE segment (start 0, end = clip length).
        max_new_tokens:     hard limit on the tokens generated for a phrase; stops a runaway decode.
        """
        extras: dict = {}
        if profile and not self._stepped_down:
            override = self._cfg.get(f"asr.decode.{profile}", None) or {}
            if override.get("without_timestamps") is not None:
                extras["without_timestamps"] = bool(override["without_timestamps"])
            if override.get("max_new_tokens") is not None:
                extras["max_new_tokens"] = int(override["max_new_tokens"])
        return extras

    def _create_model(self) -> Any:
        from faster_whisper import WhisperModel  # imported lazily so tests need no GPU stack

        path = str(self._cfg.path("asr.model_path"))
        common = dict(
            device=self._device,
            device_index=self._cfg.get("asr.device_index", 0),
            local_files_only=True,
        )
        threads = self._cfg.get("asr.cpu_threads", 0)  # only matters on the CPU; "auto" = all cores
        threads = (os.cpu_count() or 0) if str(threads).lower() == "auto" else int(threads or 0)
        if threads > 0:
            common["cpu_threads"] = threads
        try:
            return WhisperModel(path, compute_type=self._compute_type, **common)
        except ValueError as exc:
            if "compute type" not in str(exc).lower() or self._compute_type == "auto":
                raise
            log.warning("compute_type %s is not supported here; using auto", self._compute_type)
            self._compute_type = "auto"
            return WhisperModel(path, compute_type="auto", **common)

    def transcribe_file(
        self,
        path: str | Path,
        language: str | None = None,
        initial_prompt: str | None = None,
        show_progress: bool = True,
        profile: str | None = None,
        word_timestamps: bool = False,
        audio: np.ndarray | None = None,
    ) -> list[Segment]:
        """Transcribe a whole audio file. faster-whisper decodes it and applies Silero VAD.

        word_timestamps=True also fills Segment.words (used to put speaker labels on the right words).
        audio: the file's samples (mono, 16 kHz) when they were already loaded, e.g. after noise cleanup.
        """
        vad = dict(self._cfg.get("asr.file_vad", {}) or {})
        label = Path(path).name if show_progress and self._cfg.get("progress.enabled", True) else None
        source = str(path) if audio is None else audio
        return self._run(source, 0.0, language, initial_prompt, True, vad, label, profile,
                         audio_seconds=None if audio is None else len(audio) / 16000,
                         word_timestamps=word_timestamps, use_batch=True)

    def transcribe_array(
        self,
        audio: np.ndarray,
        offset: float = 0.0,
        language: str | None = None,
        initial_prompt: str | None = None,
        profile: str | None = None,
        word_timestamps: bool = False,
    ) -> list[Segment]:
        """Transcribe an already-cut phrase (float32, 16 kHz, mono). Times are shifted by offset."""
        rate = int(self._cfg.get("live.sample_rate", 16000))
        return self._run(audio, offset, language, initial_prompt, False, None, None, profile,
                         audio_seconds=len(audio) / rate, word_timestamps=word_timestamps)

    def _run(self, audio, offset, language, initial_prompt, vad_filter, vad_parameters, progress_label, profile=None,
             audio_seconds=None, word_timestamps=False, use_batch=False) -> list[Segment]:
        self._tls.timing = {"marks": {"asr_start": time.monotonic()}, "audio_seconds": audio_seconds,
                            "beam_size": None, "device": self._actual_device or self._device, "compute_type": self._compute_type}
        progress = FileProgress(
            progress_label or "",
            enabled=progress_label is not None,
            min_seconds=float(self._cfg.get("progress.min_audio_seconds", 60)),
            status=self._device_status,
        )
        segments: list[Segment] = []
        first_attempt = True
        recovering = False  # True after a GPU error: the next CUDA error is then part of the same problem
        try:
            while True:
                try:
                    self._attempt(
                        audio, offset, language, initial_prompt, vad_filter, vad_parameters,
                        progress, segments, announce=first_attempt and progress_label is not None,
                        profile=profile, word_timestamps=word_timestamps, use_batch=use_batch,
                    )
                    break
                except RuntimeError as exc:
                    if not self._recover_from_gpu_error(exc, self._batch_in_use, recovering):
                        raise
                    recovering = True
                    first_attempt = False
        except BaseException:
            progress.close(finished=False)
            raise
        progress.close(finished=True)
        return segments

    def _attempt(
        self, audio, offset, language, initial_prompt, vad_filter, vad_parameters,
        progress: FileProgress, segments: list[Segment], announce: bool, profile: str | None = None,
        word_timestamps: bool = False, use_batch: bool = False,
    ) -> None:
        """One pass over the audio. After a retry, segments already collected are not repeated."""
        self.load(quiet=not announce)
        language = language or self._cfg.get("asr.language", None)
        done_until = segments[-1].end - offset if segments else -1.0
        beam_size, best_of = self._decode_settings(profile)
        extras = self._decode_extras(profile)
        if word_timestamps:
            extras["word_timestamps"] = True
        timing = getattr(self._tls, "timing", None)
        if timing is None:
            timing = self._tls.timing = {"marks": {}, "audio_seconds": None}
        timing.update(beam_size=beam_size, device=self._actual_device or self._device, compute_type=self._compute_type)
        marks = timing["marks"]
        transcribe = self._model.transcribe
        batch = self._resolve_batch(beam_size) if use_batch and self._actual_device != "cpu" else 0
        self._batch_in_use = batch
        if batch > 1:  # several pieces of the file at once on the GPU: much faster than one after the other
            transcribe = self._batched_transcribe(batch)
            extras.setdefault("without_timestamps", False)  # batched mode defaults to True: keep normal sentence timing
        with self._lock:
            marks["asr_lock"] = time.monotonic()  # the model is ours: before this we waited for another recognition
            raw_segments, info = transcribe(
                audio,
                language=language,
                beam_size=beam_size,
                best_of=best_of,
                temperature=self._temperature,
                no_speech_threshold=self._no_speech_threshold,
                log_prob_threshold=self._log_prob_threshold,
                compression_ratio_threshold=self._compression_ratio_threshold,
                initial_prompt=initial_prompt,
                vad_filter=vad_filter,
                vad_parameters=vad_parameters or None,
                condition_on_previous_text=False,
                **extras,
            )
            marks["asr_setup"] = time.monotonic()  # transcribe() returned: audio prepared (the real decoding is lazy)
            progress.begin(getattr(info, "duration", 0.0))
            if announce:
                probability = getattr(info, "language_probability", None)
                log.info(
                    "Language: %s%s", info.language,
                    "" if probability is None else f" ({probability:.0%} sure)",
                )
            for seg in raw_segments:  # the generator does the real work, so keep it under the lock
                progress.update_to(float(seg.end))
                if float(seg.end) <= done_until + 0.25:
                    continue  # already transcribed before the retry
                text = seg.text.strip()
                if not text:
                    continue
                reason = self._segment_filter(profile).reject_reason(
                    text,
                    getattr(seg, "no_speech_prob", None),
                    getattr(seg, "avg_logprob", None),
                    getattr(seg, "compression_ratio", None),
                ) if profile else None
                if reason:
                    log.debug("Dropped %r: %s", text, reason)
                    continue
                words = None
                if word_timestamps and getattr(seg, "words", None):
                    words = tuple(Word(offset + float(w.start), offset + float(w.end), str(w.word)) for w in seg.words)
                segments.append(
                    Segment(
                        start=offset + float(seg.start),
                        end=offset + float(seg.end),
                        text=text,
                        confidence=math.exp(seg.avg_logprob) if seg.avg_logprob is not None else None,
                        language=info.language,
                        words=words,
                    )
                )
            marks["asr_done"] = time.monotonic()

    def _batched_transcribe(self, batch_size: int):
        """transcribe() of faster-whisper's BatchedInferencePipeline around the loaded model, with this batch size."""
        from functools import partial

        from faster_whisper import BatchedInferencePipeline

        if self._batched is None or getattr(self._batched, "model", None) is not self._model:
            self._batched = BatchedInferencePipeline(model=self._model)
        return partial(self._batched.transcribe, batch_size=batch_size)

    def _device_status(self) -> str:
        """'GPU 91% · 3.4/6.0 GB' or 'CPU 45%' for the device the model runs on now (shown at the end of the bar)."""
        device = self._actual_device or self._device
        if self._monitor is None or self._monitor_device != device:
            self._monitor, self._monitor_device = ResourceMonitor(device, self._device_index), device
        return self._monitor.status()

    def _segment_filter(self, profile: str) -> SegmentFilter:
        if profile not in self._filters:
            self._filters[profile] = SegmentFilter.from_config(self._cfg, profile)
        return self._filters[profile]

    def _take_fallback(self, why: str = "out of memory") -> bool:
        """Switch to the next lower-memory settings from asr.oom_fallback. False when none are left."""
        if not self._fallbacks:
            return False
        step = self._fallbacks.pop(0)
        self._stepped_down = True
        self._device = str(step.get("device", self._device))
        self._compute_type = str(step.get("compute_type", self._compute_type))
        self._beam_size = int(step.get("beam_size", self._beam_size))
        log.warning(
            "GPU %s: continuing with device=%s compute_type=%s beam_size=%s "
            "(free GPU memory, or use a smaller model in config/settings.yaml, to avoid this)",
            why, self._device, self._compute_type, self._beam_size,
        )
        return True

    def _reset_model(self) -> None:
        """Drop the loaded model so that the next use loads a clean one (a model that just failed is not reused)."""
        with self._lock:
            self._model = None
            self._batched = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass

    def _step_down(self, why: str = "out of memory") -> bool:
        """After a GPU error, reload the model with the next lower-memory settings."""
        if not self._take_fallback(why):
            return False
        self._reset_model()
        return True

    def _recover_from_gpu_error(self, exc: BaseException, batch: int, recovering: bool) -> bool:
        """Handle a GPU error during decoding; False means "not a GPU memory problem": the caller re-raises.

        Out of memory: first fewer pieces at once (the batch is halved), then lower precision, then the CPU.
        The model is reloaded every time. A CUDA error right after an out-of-memory error is the same problem
        (the GPU is left in a bad state), so it also moves on to the next setting instead of stopping.
        """
        oom = _is_oom(exc)
        if not oom and not (recovering and _is_cuda_error(exc)):
            return False
        if oom and batch > 1:
            self._batch_cap = max(1, batch // 2)
            log.warning("GPU out of memory: decoding %s at a time",
                        self._batch_cap if self._batch_cap > 1 else "one piece")
            self._reset_model()
            return True
        return self._step_down("out of memory" if oom else "error")

    def _resolve_batch(self, beam_size: int) -> int:
        """Pieces of a file to decode at once: the setting, or (auto) what the free GPU memory allows, capped."""
        setting = self._batch_setting
        if setting == "auto":
            memory = gpu_memory_mb(self._device_index)
            if memory is None:
                setting = 4  # cannot tell how much memory is free: a modest size
            else:
                free = memory[1] - memory[0] - self._batch_reserve_mb
                setting = max(1, min(MAX_AUTO_BATCH, int(free * 0.75 // (BATCH_ITEM_MB * max(1, beam_size)))))
                if setting != self._batch_logged:
                    log.info("Decoding %s at a time (%.1f GB of GPU memory free)",
                             setting if setting > 1 else "one piece", (memory[1] - memory[0]) / 1024)
                    self._batch_logged = setting
        if self._batch_cap is not None:
            setting = min(int(setting), self._batch_cap)
        return int(setting)
