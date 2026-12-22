"""Speaker diarization ("who spoke when"), offline. Used only by the transcribe project.

Two interchangeable backends (diarization.backend in settings.yaml), both returning a list of Turn(start, end, speaker):

  pyannote  pyannote.audio "speaker-diarization-community-1" (needs torch; GPU or CPU). The more accurate one, and
            the default. Download once with scripts/download_models.py (free Hugging Face token), then it runs from
            a local folder with no internet.
  sherpa    two small ONNX models through sherpa-onnx (CPU only, no torch): pyannote segmentation 3.0 plus a speaker
            embedding model (NeMo TitaNet by default). Lighter, less accurate on long multi-speaker recordings.

Either way the stretches of speech are clustered by voice, and voice/transcribe/speakers.py lays the turns over the
Whisper words.
"""
from __future__ import annotations

import logging
import threading
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from voice.config import Config

log = logging.getLogger(__name__)

SAMPLE_RATE = 16000


@dataclass(frozen=True)
class Turn:
    """One stretch of speech by one speaker. `speaker` is the raw cluster number (0, 1, 2 ...), not yet 'Speaker 1'."""

    start: float
    end: float
    speaker: int


def load_audio(path: str | Path, rate: int = SAMPLE_RATE) -> np.ndarray:
    """Decode any audio/video file to mono float32 at `rate` (PyAV, the same decoder faster-whisper uses)."""
    from faster_whisper.audio import decode_audio  # imported lazily so tests need no audio stack

    return np.asarray(decode_audio(str(path), sampling_rate=rate), dtype=np.float32)


class DiarizationCancelled(Exception):
    """Raised inside the speaker model when the caller no longer wants the result (Ctrl+C, Whisper failed)."""


# Share of the whole run taken by each pyannote step, for one smooth progress bar (clustering at the end is quick).
_STEP_RANGE = {"segmentation": (0.0, 0.4), "embeddings": (0.4, 0.95)}


def _progress_hook(cancel: threading.Event | None, on_progress: Callable[[float], None] | None = None):
    """Hook handed to pyannote: reports overall progress (0..1) and stops the run when `cancel` is set."""

    def hook(step_name, step_artifact=None, file=None, total=None, completed=None, **_ignored):
        if cancel is not None and cancel.is_set():
            raise DiarizationCancelled()
        if on_progress is not None and total and completed is not None and step_name in _STEP_RANGE:
            low, high = _STEP_RANGE[step_name]
            on_progress(low + (high - low) * min(1.0, completed / total))

    return hook


def _turns_from_output(output) -> list[Turn]:
    """pyannote result -> Turn list, speakers renumbered 0, 1, 2 ... in order of appearance.

    pyannote.audio 4 returns an object: `exclusive_speaker_diarization` has no overlapping speech (one speaker at
    a time, which is what putting speakers on transcript words needs); `speaker_diarization` is the full version.
    pyannote.audio 3 returned the Annotation itself.
    """
    annotation = getattr(output, "exclusive_speaker_diarization", None)
    if annotation is None:
        annotation = getattr(output, "speaker_diarization", None)
    if annotation is None:
        annotation = output
    raw = sorted((float(seg.start), float(seg.end), str(label))
                 for seg, _track, label in annotation.itertracks(yield_label=True))
    ids: dict[str, int] = {}
    return [Turn(start, end, ids.setdefault(label, len(ids))) for start, end, label in raw]


class PyannoteDiarizer:
    """pyannote.audio community-1, loaded from a local folder (no internet at run time)."""

    def __init__(self, cfg: Config):
        self._model_dir: Path = cfg.path("diarization.pyannote_model")
        self._device = str(cfg.get("diarization.device", "auto")).lower()
        self._min_speakers = int(cfg.get("diarization.min_speakers", 0) or 0)
        self._max_speakers = int(cfg.get("diarization.max_speakers", 0) or 0)
        self._batch_size = int(cfg.get("diarization.batch_size", 8) or 0)
        self._pipeline = None
        self._torch = None
        self._on_gpu = False
        self._lock = threading.Lock()

    def load(self) -> None:
        """Check the model folder and load the pipeline. Raises FileNotFoundError / RuntimeError with the fix."""
        if not (self._model_dir / "config.yaml").is_file():
            raise FileNotFoundError(
                f"Speaker diarization model not found: {self._model_dir}\n"
                "  On a machine with internet, download it once (free Hugging Face token, see README):\n"
                "      python scripts/download_models.py --hf-token <token>\n"
                "  On an offline machine, copy it from the bundle (bundle/models) into models/ "
                "(scripts/install_offline.sh does this).\n"
                "  Or use the lighter backend:  diarization.backend: sherpa  ·  or turn labels off:  --no-speakers."
            )
        if self._pipeline is not None:
            return
        try:
            import torch
            from pyannote.audio import Pipeline
        except ImportError as exc:
            raise RuntimeError(
                f"pyannote.audio is not installed ({exc}).  Run:  pip install -r requirements-diarization.txt   "
                "(offline machine: scripts/install_offline.sh).  Or use  diarization.backend: sherpa."
            ) from exc
        # Harmless pyannote warning about a very short stretch of audio (a single frame): hide it.
        warnings.filterwarnings("ignore", message=r"std\(\): degrees of freedom is <= 0", category=UserWarning)
        pipeline = Pipeline.from_pretrained(str(self._model_dir))
        if pipeline is None:
            raise RuntimeError(f"pyannote could not load the pipeline from {self._model_dir} (is the download complete?)")
        if self._batch_size > 0:  # the shipped default of 32 needs several GB of GPU memory next to Whisper
            for name in ("segmentation_batch_size", "embedding_batch_size"):
                if hasattr(pipeline, name):
                    setattr(pipeline, name, self._batch_size)
        use_gpu = self._device == "cuda" or (self._device == "auto" and torch.cuda.is_available())
        pipeline.to(torch.device("cuda" if use_gpu else "cpu"))
        self._torch, self._pipeline, self._on_gpu = torch, pipeline, use_gpu
        log.info("Speaker diarization model loaded (pyannote community-1, %s)", "GPU" if use_gpu else "CPU")

    @property
    def device(self) -> str:
        """'cuda' or 'cpu': where the model runs now (after a GPU out-of-memory it is 'cpu')."""
        return "cuda" if self._on_gpu else "cpu"

    def _speaker_options(self, num_speakers: int | None) -> dict:
        if num_speakers and int(num_speakers) > 0:
            return {"num_speakers": int(num_speakers)}
        options = {}
        if self._min_speakers > 0:
            options["min_speakers"] = self._min_speakers
        if self._max_speakers > 0:
            options["max_speakers"] = self._max_speakers
        return options

    def _run(self, waveform, options: dict, cancel, on_progress):
        with self._torch.inference_mode():
            return self._pipeline({"waveform": waveform, "sample_rate": SAMPLE_RATE},
                                  hook=_progress_hook(cancel, on_progress), **options)

    def diarize(self, audio: np.ndarray, num_speakers: int | None = None, cancel: threading.Event | None = None,
                on_progress: Callable[[float], None] | None = None) -> list[Turn]:
        """Turns of speech, sorted by start time. num_speakers None or 0 = detect (within min/max_speakers).

        `cancel`: set this event to stop early (raises DiarizationCancelled at the next step of the model).
        `on_progress`: called with the overall progress, 0..1.
        """
        options = self._speaker_options(num_speakers)
        with self._lock:
            self.load()
            torch = self._torch
            waveform = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32)).unsqueeze(0)  # (channel, time)
            started = time.monotonic()
            try:
                output = self._run(waveform, options, cancel, on_progress)
            except Exception as exc:  # noqa: BLE001
                out_of_memory = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None)
                if not (self._on_gpu and out_of_memory is not None and isinstance(exc, out_of_memory)):
                    raise
                # Whisper and this model share the GPU: if it is full, finish this file (and later ones) on the CPU.
                log.warning("GPU out of memory during speaker diarization: continuing on the CPU (much slower). "
                            "To avoid this lower diarization.batch_size or keep diarization.parallel: false.")
                torch.cuda.empty_cache()
                self._pipeline.to(torch.device("cpu"))
                self._on_gpu = False
                output = self._run(waveform, options, cancel, on_progress)
            turns = _turns_from_output(output)
        log.debug("Speaker diarization: %d turns, %d speaker(s), %.1f s of audio in %.1f s",
                 len(turns), len({t.speaker for t in turns}), len(audio) / SAMPLE_RATE, time.monotonic() - started)
        return turns


def build_diarizer(cfg: Config):
    """The backend chosen by diarization.backend: pyannote (default) or sherpa."""
    backend = str(cfg.get("diarization.backend", "pyannote")).strip().lower()
    if backend == "pyannote":
        return PyannoteDiarizer(cfg)
    if backend == "sherpa":
        return SherpaDiarizer(cfg)
    raise ValueError(f"diarization.backend must be 'pyannote' or 'sherpa', not {backend!r}")


class SherpaDiarizer:
    def __init__(self, cfg: Config):
        self._cfg = cfg
        self._segmentation: Path = cfg.path("diarization.segmentation_model")
        self._embedding: Path = cfg.path("diarization.embedding_model")
        self._threshold = float(cfg.get("diarization.threshold", 0.5))
        self._min_on = float(cfg.get("diarization.min_duration_on", 0.3))
        self._min_off = float(cfg.get("diarization.min_duration_off", 0.5))
        self._threads = int(cfg.get("diarization.num_threads", 4))
        self._provider = str(cfg.get("diarization.provider", "cpu"))
        self._engines: dict[int, object] = {}  # one engine per requested number of speakers (-1 = automatic)
        self._lock = threading.Lock()
        self._sherpa = None

    def load(self) -> None:
        """Check the model files and import sherpa-onnx. Raises FileNotFoundError with the fix if something is missing."""
        missing = [p for p in (self._segmentation, self._embedding) if not p.is_file()]
        if missing:
            raise FileNotFoundError(
                "Speaker diarization model file(s) not found: " + ", ".join(str(p) for p in missing) + "\n"
                "  On a machine with internet, download them once:  python scripts/download_models.py\n"
                "  On an offline machine, copy them from the bundle (bundle/models) into models/ "
                "(scripts/install_offline.sh does this).\n"
                "  Or turn speaker labels off:  diarization.enabled: false  (or --no-speakers)."
            )
        if self._sherpa is None:
            import sherpa_onnx

            self._sherpa = sherpa_onnx

    def _engine(self, num_speakers: int):
        """Build (once) the sherpa-onnx diarizer for this speaker count. -1 = find the number of speakers itself."""
        if num_speakers not in self._engines:
            self.load()
            sherpa = self._sherpa
            config = sherpa.OfflineSpeakerDiarizationConfig(
                segmentation=sherpa.OfflineSpeakerSegmentationModelConfig(
                    pyannote=sherpa.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(self._segmentation)),
                    num_threads=self._threads,
                    provider=self._provider,
                ),
                embedding=sherpa.SpeakerEmbeddingExtractorConfig(
                    model=str(self._embedding), num_threads=self._threads, provider=self._provider,
                ),
                # num_clusters > 0 fixes the number of speakers (the threshold is then ignored);
                # -1 lets the clustering decide, with `threshold` (lower = more speakers).
                clustering=sherpa.FastClusteringConfig(num_clusters=num_speakers, threshold=self._threshold),
                min_duration_on=self._min_on,
                min_duration_off=self._min_off,
            )
            if not config.validate():
                raise ValueError("diarization settings are not valid (check the diarization section of settings.yaml)")
            self._engines[num_speakers] = sherpa.OfflineSpeakerDiarization(config)
        return self._engines[num_speakers]

    def diarize(self, audio: np.ndarray, num_speakers: int | None = None, cancel: threading.Event | None = None,
                on_progress: Callable[[float], None] | None = None) -> list[Turn]:
        """Turns of speech, sorted by start time. num_speakers None or 0 = detect automatically. (`cancel` is unused here.)"""
        wanted = int(num_speakers) if num_speakers and int(num_speakers) > 0 else -1
        with self._lock:
            engine = self._engine(wanted)
            started = time.monotonic()
            def chunks_done(processed: int, total: int) -> int:  # sherpa's own progress callback; 0 = carry on
                if on_progress is not None and total:
                    on_progress(min(1.0, processed / total))
                return 0

            result = engine.process(np.ascontiguousarray(audio, dtype=np.float32), callback=chunks_done).sort_by_start_time()
            turns = [Turn(float(r.start), float(r.end), int(r.speaker)) for r in result]
        log.debug("Speaker diarization: %d turns, %d speaker(s), %.1f s of audio in %.1f s",
                 len(turns), len({t.speaker for t in turns}), len(audio) / SAMPLE_RATE, time.monotonic() - started)
        return turns
