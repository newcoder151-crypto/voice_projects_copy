"""Live audio sources. Each yields float32 mono frames of live.frame_samples samples at 16 kHz."""
from __future__ import annotations

import logging
import queue
import re
import subprocess
import threading
from typing import Iterator, Protocol

import numpy as np

from voice.config import Config
from voice.rtp import StreamResampler

log = logging.getLogger(__name__)


class AudioSource(Protocol):
    def frames(self) -> Iterator[np.ndarray]: ...

    def close(self) -> None: ...


class MicrophoneSource:
    """Microphone through PortAudio.

    The device is opened at its own native sample rate (many Linux sound cards do not support
    16 kHz directly) and converted here. The PortAudio callback only copies audio into a queue, so
    it never waits for speech recognition; if processing ever falls behind, backlog_seconds() shows
    it and drop_backlog() lets the pipeline skip old audio instead of listening to the past.
    """

    def __init__(self, sample_rate: int, frame_samples: int, device, latency="high", stop: threading.Event | None = None):
        self._rate = sample_rate
        self._frame_samples = frame_samples
        self._device = device
        self._latency = latency
        self._stop = stop or threading.Event()
        self._blocks: queue.Queue[np.ndarray] = queue.Queue()
        self._native_rate = sample_rate
        self._lock = threading.Lock()
        self._queued_native_samples = 0
        self._pending = np.zeros(0, dtype=np.float32)  # converted samples not yet a full frame
        self.overflows = 0                              # PortAudio had to drop audio

    # ---- used by the audio callback thread
    def _on_audio(self, indata, frame_count, time_info, status) -> None:
        if status and getattr(status, "input_overflow", False):
            self.overflows += 1
        block = indata[:, 0].copy()
        with self._lock:
            self._queued_native_samples += len(block)
        self._blocks.put(block)

    # ---- used by the pipeline
    def backlog_seconds(self) -> float:
        with self._lock:
            return self._queued_native_samples / self._native_rate + len(self._pending) / self._rate

    def drop_backlog(self) -> float:
        """Throw away audio that is waiting to be processed. Returns the seconds skipped."""
        skipped = self.backlog_seconds()
        while True:
            try:
                self._blocks.get_nowait()
            except queue.Empty:
                break
        with self._lock:
            self._queued_native_samples = 0
        self._pending = np.zeros(0, dtype=np.float32)
        return skipped

    def frames(self) -> Iterator[np.ndarray]:
        import sounddevice as sd  # lazy: needs PortAudio, only for live microphone mode

        info = sd.query_devices(self._device, "input")
        self._native_rate = int(info["default_samplerate"])
        converter = StreamResampler(self._native_rate, self._rate) if self._native_rate != self._rate else None
        fs = self._frame_samples
        reported = 0
        with sd.InputStream(
            samplerate=self._native_rate,
            channels=1,
            dtype="float32",
            blocksize=0,  # let the sound card pick its block size
            device=self._device,
            latency=self._latency,
            callback=self._on_audio,
        ):
            log.info("Listening on the microphone (%s, device rate %d Hz)", info.get("name", "default"), self._native_rate)
            while not self._stop.is_set():
                try:
                    block = self._blocks.get(timeout=0.5)
                except queue.Empty:
                    continue
                with self._lock:
                    self._queued_native_samples = max(0, self._queued_native_samples - len(block))
                samples = converter.process(block) if converter else block
                self._pending = np.concatenate([self._pending, samples])
                if self.overflows != reported:
                    log.warning("The microphone dropped audio (%d overflow(s)); the computer is too busy", self.overflows)
                    reported = self.overflows
                while len(self._pending) >= fs:
                    frame, self._pending = self._pending[:fs], self._pending[fs:]
                    yield frame.copy()

    def close(self) -> None:
        self._stop.set()


def _hide_password(url: str) -> str:
    return re.sub(r"//[^/@]*@", "//***@", url)


class PyAvStreamSource:
    """Reads a network stream (RTSP, RTP/SDP, HTTP, HLS, UDP, ...) with the FFmpeg libraries that
    are bundled inside the PyAV package, so no ffmpeg program has to be installed."""

    def __init__(
        self,
        url: str,
        sample_rate: int,
        frame_samples: int,
        options: dict | None = None,
        container_format: str | None = None,
        timeout_seconds: float = 10.0,
        reconnect_seconds: float = 3.0,
        stop: threading.Event | None = None,
    ):
        if not url:
            raise ValueError("live.stream_url is empty; set it in config/settings.yaml")
        self._url = url
        self._rate = sample_rate
        self._frame_samples = frame_samples
        self._options = {str(k): str(v) for k, v in (options or {}).items()}
        self._format = container_format
        self._timeout = float(timeout_seconds)
        self._reconnect = float(reconnect_seconds)
        self._stop = stop or threading.Event()
        self._delivered = False

    def frames(self) -> Iterator[np.ndarray]:
        import av

        while not self._stop.is_set():
            self._delivered = False
            try:
                yield from self._read_once(av)
                reason = "ended"
            except av.error.FFmpegError as exc:
                if self._delivered:  # it worked, then went silent or dropped: a normal end of a live stream
                    reason = f"stopped delivering audio ({exc})"
                else:
                    reason = f"failed: {exc}"
                    if self._reconnect <= 0:
                        raise ValueError(f"Cannot read audio stream {_hide_password(self._url)}: {exc}") from exc
            if self._reconnect <= 0 or self._stop.is_set():
                return
            log.warning("Audio stream %s %s; reconnecting in %.0f s", _hide_password(self._url), reason, self._reconnect)
            self._stop.wait(self._reconnect)

    def _read_once(self, av) -> Iterator[np.ndarray]:
        container = av.open(
            self._url,
            options=self._options or None,
            format=self._format,
            timeout=(self._timeout, self._timeout),
        )
        try:
            if not container.streams.audio:
                raise ValueError(f"The stream {_hide_password(self._url)} has no audio track")
            stream = container.streams.audio[0]
            log.info("Reading audio stream %s (%s, %s Hz)", _hide_password(self._url), stream.codec_context.name, stream.codec_context.sample_rate)
            resampler = av.AudioResampler(format="flt", layout="mono", rate=self._rate)
            buffer = np.zeros(0, dtype=np.float32)
            fs = self._frame_samples

            def convert(frames) -> np.ndarray:
                chunks = [f.to_ndarray().reshape(-1).astype(np.float32) for f in frames]
                return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)

            for packet in container.demux(stream):
                if self._stop.is_set():
                    return
                for decoded in packet.decode():
                    buffer = np.concatenate([buffer, convert(resampler.resample(decoded))])
                    while len(buffer) >= fs:
                        self._delivered = True
                        yield buffer[:fs].copy()
                        buffer = buffer[fs:]
            buffer = np.concatenate([buffer, convert(resampler.resample(None))])
            while len(buffer) >= fs:
                yield buffer[:fs].copy()
                buffer = buffer[fs:]
            log.info("Audio stream ended")
        finally:
            container.close()

    def close(self) -> None:
        self._stop.set()


class StreamSource:
    """Reads any network or device stream through the ffmpeg program (RTP, RTSP, HTTP, UDP, ...)."""

    def __init__(self, url: str, ffmpeg_path: str, input_args: list[str], sample_rate: int, frame_samples: int):
        if not url:
            raise ValueError("live.stream_url is empty; set it in config/settings.yaml")
        self._cmd = [
            ffmpeg_path, "-hide_banner", "-loglevel", "error",
            *[str(a) for a in input_args],
            "-i", url,
            "-vn", "-ac", "1", "-ar", str(sample_rate), "-f", "f32le", "-",
        ]
        self._frame_bytes = frame_samples * 4
        self._proc: subprocess.Popen | None = None

    def frames(self) -> Iterator[np.ndarray]:
        self._proc = subprocess.Popen(self._cmd, stdout=subprocess.PIPE)
        log.info("Reading audio stream through ffmpeg")
        assert self._proc.stdout is not None
        try:
            while True:
                data = self._proc.stdout.read(self._frame_bytes)
                if len(data) < self._frame_bytes:
                    log.info("Audio stream ended")
                    return
                yield np.frombuffer(data, dtype=np.float32).copy()
        finally:
            self.close()

    def close(self) -> None:
        proc, self._proc = self._proc, None
        if proc and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


def build_source(cfg: Config, project: str | None = None, stop: threading.Event | None = None) -> AudioSource:
    rate = int(cfg.get("live.sample_rate", 16000))
    frame = int(cfg.get("live.frame_samples", 512))
    kind = str(cfg.get("live.source", "rtp")).lower()
    if kind == "microphone":
        return MicrophoneSource(
            rate, frame, cfg.get("live.microphone_device", None),
            latency=cfg.get("live.microphone_latency", "high"), stop=stop,
        )
    if kind == "stream":
        backend = str(cfg.get("live.stream_backend", "pyav")).lower()
        if backend == "pyav":
            return PyAvStreamSource(
                url=str(cfg.get("live.stream_url", "")),
                sample_rate=rate,
                frame_samples=frame,
                options=cfg.get("live.stream_options", {}) or {},
                container_format=cfg.get("live.stream_format", None),
                timeout_seconds=float(cfg.get("live.stream_timeout_seconds", 10)),
                reconnect_seconds=float(cfg.get("live.stream_reconnect_seconds", 3)),
                stop=stop,
            )
        if backend == "ffmpeg":
            return StreamSource(
                url=str(cfg.get("live.stream_url", "")),
                ffmpeg_path=str(cfg.get("live.ffmpeg_path", "ffmpeg")),
                input_args=list(cfg.get("live.ffmpeg_input_args", []) or []),
                sample_rate=rate,
                frame_samples=frame,
            )
        raise ValueError(f"live.stream_backend must be 'pyav' or 'ffmpeg', got: {backend}")
    if kind == "rtp":
        from voice.rtp import RtpSource

        return RtpSource.from_config(cfg, project, stop)
    raise ValueError(f"live.source must be 'microphone', 'stream' or 'rtp', got: {kind}")
