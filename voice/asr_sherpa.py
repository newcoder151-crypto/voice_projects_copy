"""sherpa-onnx streaming speech recognition (CPU, no GPU needed).

Unlike Whisper, which waits for the whole phrase and then decodes it, a streaming transducer decodes WHILE the
person is still speaking. When the OC's STOP request arrives only the last fraction of a second is left to
decode, so the answer is ready in tens of milliseconds whatever the length of the phrase.

The class has the same methods the rest of the program uses on the Whisper Transcriber (load, warm_up,
transcribe_array, transcribe_file, last_timing) plus the streaming ones:

    stream = engine.begin()            # a phrase starts
    engine.feed(stream, frames)        # every audio frame of the phrase, as it arrives (cheap)
    segments = engine.finish(stream)   # the phrase ended: decode the rest and return the text
"""
from __future__ import annotations

import logging
import math
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from voice.config import Config
from voice.models import Segment

log = logging.getLogger(__name__)


class SherpaStream:
    """One phrase being recognised."""

    def __init__(self, handle: Any):
        self.handle = handle
        self.samples = 0
        self.finished = False


class SherpaTranscriber:
    streaming = True  # the live pipeline checks this to feed audio into the recogniser while the phrase is spoken

    def __init__(self, cfg: Config):
        self._cfg = cfg
        self._rec: Any = None
        self._lock = threading.Lock()   # the recogniser is shared by every session: one decode call at a time
        self._tls = threading.local()   # timing of the last phrase finished by the calling thread
        self._rate = int(cfg.get("live.sample_rate", 16000))
        self._tail = float(cfg.get("asr.sherpa.tail_padding_seconds", 0.4))
        self.phrases = 0

    # ---- loading
    def load(self, quiet: bool = False) -> None:
        with self._lock:
            if self._rec is not None:
                return
            import sherpa_onnx  # imported here so the Whisper-only set-up does not need it

            folder: Path = self._cfg.path("asr.sherpa.model_dir")
            if not folder.is_dir():
                raise FileNotFoundError(
                    f"sherpa-onnx model folder not found: {folder}\n"
                    "  On a machine with internet, download it once:  python scripts/download_models.py\n"
                    "  On an offline machine, copy it from the bundle (bundle/models) into models/."
                )
            files = {}
            for key in ("tokens", "encoder", "decoder", "joiner"):
                path = folder / str(self._cfg.get(f"asr.sherpa.{key}"))
                if not path.is_file():
                    raise FileNotFoundError(f"sherpa-onnx model file missing: {path} (asr.sherpa.{key})")
                files[key] = str(path)
            threads = int(self._cfg.get("asr.sherpa.num_threads", 2))
            provider = str(self._cfg.get("asr.sherpa.provider", "cpu"))
            options: dict[str, Any] = {"decoding_method": str(self._cfg.get("asr.sherpa.decoding_method", "greedy_search"))}
            options.update(self._hotword_options(folder))
            log.log(logging.DEBUG if quiet else logging.INFO, "Loading sherpa-onnx model from %s", folder)
            self._rec = sherpa_onnx.OnlineRecognizer.from_transducer(
                tokens=files["tokens"], encoder=files["encoder"], decoder=files["decoder"], joiner=files["joiner"],
                num_threads=threads, sample_rate=self._rate, feature_dim=int(self._cfg.get("asr.sherpa.feature_dim", 80)),
                enable_endpoint_detection=False, provider=provider, **options,
            )
            log.log(logging.DEBUG if quiet else logging.INFO,
                    "ASR model ready: sherpa-onnx streaming transducer (provider=%s, threads=%d, decoding=%s%s)",
                    provider, threads, options["decoding_method"],
                    ", hotwords on" if "hotwords_file" in options else "")

    def _hotword_options(self, folder: Path) -> dict[str, Any]:
        """Optional: make the model prefer certain words (dial, connect, the digit words). Off when the list is empty."""
        words = [str(w).strip().upper() for w in (self._cfg.get("asr.sherpa.hotwords", []) or []) if str(w).strip()]
        if not words:
            return {}
        vocab = folder / str(self._cfg.get("asr.sherpa.bpe_vocab", "bpe.vocab"))
        if not vocab.is_file():
            log.warning("asr.sherpa.hotwords is set but %s is missing (python scripts/download_models.py creates it): "
                        "continuing without hotwords", vocab)
            return {}
        state = self._cfg.path("paths.state_dir")
        state.mkdir(parents=True, exist_ok=True)
        hotfile = state / "sherpa_hotwords.txt"
        hotfile.write_text("\n".join(words) + "\n", encoding="utf-8")
        return {"decoding_method": "modified_beam_search", "max_active_paths": int(self._cfg.get("asr.sherpa.max_active_paths", 4)),
                "hotwords_file": str(hotfile), "hotwords_score": float(self._cfg.get("asr.sherpa.hotwords_score", 3.0)),
                "modeling_unit": "bpe", "bpe_vocab": str(vocab)}

    # ---- streaming
    def begin(self) -> SherpaStream:
        self.load(quiet=True)
        with self._lock:
            return SherpaStream(self._rec.create_stream())

    def feed(self, stream: SherpaStream, audio: np.ndarray) -> bool:
        """Give the recogniser more audio (float32, 16 kHz, mono) and decode whatever is complete.

        Returns True if something was decoded, i.e. the text so far (partial_text) may have grown."""
        if stream.finished or len(audio) == 0:
            return False
        stream.samples += len(audio)
        decoded = False
        with self._lock:
            stream.handle.accept_waveform(self._rate, np.ascontiguousarray(audio, dtype=np.float32))
            while self._rec.is_ready(stream.handle):
                self._rec.decode_stream(stream.handle)
                decoded = True
        return decoded

    def partial_text(self, stream: SherpaStream) -> str:
        """What has been recognised so far in the phrase that is still being spoken."""
        with self._lock:
            if stream.finished or stream.handle is None:
                return ""
            result = self._rec.get_result(stream.handle)
        return " ".join(str(getattr(result, "text", result)).split())

    def discard(self, stream: SherpaStream | None) -> None:
        if stream is not None:
            stream.finished = True
            stream.handle = None

    def finish(self, stream: SherpaStream, offset: float = 0.0, audio_seconds: float | None = None,
               marks: dict[str, float] | None = None) -> list[Segment]:
        """The phrase is over: decode what is left and return the text (one Segment, or none for silence)."""
        started = time.monotonic()
        timing = {"marks": {"asr_start": started}, "audio_seconds": audio_seconds if audio_seconds is not None
                  else stream.samples / self._rate, "beam_size": "greedy", "device": "sherpa-onnx cpu",
                  "compute_type": "int8"}
        self._tls.timing = timing
        stream.finished = True
        with self._lock:
            timing["marks"]["asr_lock"] = time.monotonic()
            handle = stream.handle
            # silence after the last word lets the model emit its final words
            handle.accept_waveform(self._rate, np.zeros(int(self._tail * self._rate), dtype=np.float32))
            handle.input_finished()
            timing["marks"]["asr_setup"] = time.monotonic()
            while self._rec.is_ready(handle):
                self._rec.decode_stream(handle)
            result = self._rec.get_result_all(handle) if hasattr(self._rec, "get_result_all") else self._rec.get_result(handle)
        stream.handle = None
        timing["marks"]["asr_done"] = time.monotonic()
        self.phrases += 1
        text = " ".join(str(getattr(result, "text", result)).split())
        if not text:
            return []
        return [Segment(start=offset, end=offset + stream.samples / self._rate, text=text,
                        confidence=self._confidence(result), language="en")]

    @staticmethod
    def _confidence(result: Any) -> float | None:
        """exp(mean token log-probability), the same 0..1 scale as the Whisper confidence."""
        probs = list(getattr(result, "ys_probs", None) or [])
        if not probs:
            return None
        return float(math.exp(sum(probs) / len(probs)))

    def last_timing(self) -> dict | None:
        return getattr(self._tls, "timing", None)

    # ---- the same interface as the Whisper Transcriber (used by files, tests and the non-streaming path)
    def transcribe_array(self, audio: np.ndarray, offset: float = 0.0, language: str | None = None,
                         initial_prompt: str | None = None, profile: str | None = None) -> list[Segment]:
        stream = self.begin()
        step = self._rate // 10  # 100 ms
        for i in range(0, len(audio), step):
            self.feed(stream, audio[i:i + step])
        return self.finish(stream, offset=offset)

    def transcribe_file(self, path, language=None, initial_prompt=None, show_progress=True, profile=None) -> list[Segment]:
        from faster_whisper.audio import decode_audio  # PyAV based; already a dependency

        audio = decode_audio(str(path), sampling_rate=self._rate)
        return self.transcribe_array(audio, language=language, profile=profile)

    def warm_up(self, language: str | None = None, profile: str | None = None, seconds: float = 3.0,
                runs: int = 2) -> list[float]:
        self.load()
        rng = np.random.default_rng(0)
        durations: list[float] = []
        for number in range(1, max(1, runs) + 1):
            audio = (rng.standard_normal(int(seconds * self._rate)) * 0.01).astype(np.float32)
            started = time.monotonic()
            try:
                self.transcribe_array(audio)
            except Exception:  # noqa: BLE001
                log.warning("ASR warm-up failed; continuing without it", exc_info=True)
                break
            durations.append(time.monotonic() - started)
            log.info("ASR warm-up run %d/%d: %.0f ms for %.1f s of audio", number, max(1, runs),
                     durations[-1] * 1000, seconds)
        return durations
