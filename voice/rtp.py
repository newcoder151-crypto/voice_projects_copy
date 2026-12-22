"""RTP / UDP audio server for live mode (G.711, 16-bit PCM, Opus, G.722).

Senders (a phone gateway, ffmpeg, scripts/send_rtp.py, ...) send RTP packets to the host and port
set in config/settings.yaml. This module parses them, decodes the audio (G.711, 16-bit PCM, Opus, G.722),
converts it to 16 kHz mono and hands it to the live pipeline as fixed-size frames.
"""
from __future__ import annotations

import logging
import socket
import struct
import threading
import time
from dataclasses import dataclass
from typing import Iterator

import numpy as np

from voice.config import Config

log = logging.getLogger(__name__)

SIMPLE_CODECS = ("pcmu", "pcma", "l16", "pcm_s16le")  # decoded here with plain numpy
PYAV_CODECS = ("opus", "g722")  # decoded with the FFmpeg libraries bundled inside the PyAV package
SUPPORTED_CODECS = SIMPLE_CODECS + PYAV_CODECS


# --------------------------------------------------------------------------- G.711 / PCM codecs
def _ulaw_table() -> np.ndarray:
    u = (~np.arange(256, dtype=np.int32)) & 0xFF
    exponent, mantissa = (u >> 4) & 0x07, u & 0x0F
    sample = (((mantissa << 3) + 0x84) << exponent) - 0x84
    return (np.where(u & 0x80, -sample, sample) / 32768.0).astype(np.float32)


def _alaw_table() -> np.ndarray:
    a = np.arange(256, dtype=np.int32) ^ 0x55
    exponent, mantissa = (a >> 4) & 0x07, a & 0x0F
    magnitude = np.where(
        exponent == 0,
        (mantissa << 4) + 8,
        ((mantissa << 4) + 0x108) << np.maximum(exponent - 1, 0),
    )
    return (np.where(a & 0x80, magnitude, -magnitude) / 32768.0).astype(np.float32)


_ULAW = _ulaw_table()
_ALAW = _alaw_table()


def decode_audio_payload(codec: str, payload: bytes, channels: int = 1) -> np.ndarray:
    """Decode one packet of audio to float32 mono in the codec's own sample rate."""
    if codec == "pcmu":
        return _ULAW[np.frombuffer(payload, dtype=np.uint8)]
    if codec == "pcma":
        return _ALAW[np.frombuffer(payload, dtype=np.uint8)]
    if codec in ("l16", "pcm_s16le"):
        dtype = ">i2" if codec == "l16" else "<i2"  # RTP L16 is big-endian
        usable = len(payload) // 2 * 2
        pcm = np.frombuffer(payload[:usable], dtype=dtype).astype(np.float32) / 32768.0
        if channels > 1:
            pcm = pcm[: len(pcm) // channels * channels].reshape(-1, channels).mean(axis=1)
        return pcm
    raise ValueError(f"Unsupported codec: {codec}")


def encode_pcmu(samples: np.ndarray) -> bytes:
    """float32 mono (-1..1) to G.711 mu-law bytes. Used by the test sender."""
    pcm = np.clip(np.asarray(samples) * 32768.0, -32768, 32767).astype(np.int32)
    negative = pcm < 0
    magnitude = np.minimum(np.abs(pcm), 32635) + 0x84
    exponent = np.floor(np.log2(magnitude >> 7)).astype(np.int32)
    mantissa = (magnitude >> (exponent + 3)) & 0x0F
    byte = ~((negative.astype(np.int32) << 7) | (exponent << 4) | mantissa) & 0xFF
    return byte.astype(np.uint8).tobytes()


def encode_l16(samples: np.ndarray) -> bytes:
    """float32 mono to big-endian 16-bit PCM (RTP L16)."""
    pcm = np.clip(np.asarray(samples) * 32768.0, -32768, 32767).astype(">i2")
    return pcm.tobytes()


class PyavDecoder:
    """Packet-by-packet decoder for codecs that need a real codec library (Opus, G.722)."""

    _NAMES = {"opus": ("libopus", "opus"), "g722": ("g722",)}

    def __init__(self, codec: str, rate: int, channels: int = 1):
        try:
            import av
        except ImportError as exc:  # pragma: no cover
            raise ValueError(f"Codec {codec} needs the 'av' package (PyAV): {exc}") from exc
        self._av = av
        last_error: Exception | None = None
        for name in self._NAMES[codec]:
            try:
                context = av.CodecContext.create(name, "r")
                break
            except Exception as exc:  # noqa: BLE001
                last_error = exc
        else:
            raise ValueError(f"This PyAV build cannot decode {codec}: {last_error}")
        context.sample_rate = int(rate)
        context.layout = "mono" if channels == 1 else "stereo"
        self._context = context

    def decode(self, payload: bytes) -> np.ndarray:
        parts = []
        for frame in self._context.decode(self._av.Packet(payload)):
            pcm = frame.to_ndarray()
            channels = frame.layout.nb_channels
            if frame.format.is_planar:  # shape (channels, samples)
                mono = pcm.mean(axis=0) if channels > 1 else pcm[0]
            else:  # packed: one row, channels interleaved
                mono = pcm.reshape(-1, channels).mean(axis=1) if channels > 1 else pcm.reshape(-1)
            if pcm.dtype.kind == "i":
                mono = mono / 32768.0
            parts.append(mono.astype(np.float32))
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)


# --------------------------------------------------------------------------- resampling
class StreamResampler:
    """Streaming linear-interpolation resampler (with a low-pass filter when reducing the rate)."""

    def __init__(self, in_rate: int, out_rate: int, taps: int = 63):
        self._step = in_rate / out_rate
        self._pos = 0.0
        self._tail = np.zeros(0, dtype=np.float32)
        self._fir = None
        self._hist = None
        if in_rate > out_rate:
            cutoff = 0.45 * out_rate / in_rate  # cycles per input sample
            n = np.arange(taps) - (taps - 1) / 2
            fir = 2 * cutoff * np.sinc(2 * cutoff * n) * np.hamming(taps)
            self._fir = (fir / fir.sum()).astype(np.float32)
            self._hist = np.zeros(taps - 1, dtype=np.float32)

    def process(self, samples: np.ndarray) -> np.ndarray:
        x = np.asarray(samples, dtype=np.float32)
        if self._fir is not None:
            extended = np.concatenate([self._hist, x])
            self._hist = extended[-len(self._hist):]
            x = np.convolve(extended, self._fir, mode="valid").astype(np.float32)
        if self._step == 1.0:
            return x
        buf = np.concatenate([self._tail, x])
        count = int(np.floor((len(buf) - 1 - self._pos) / self._step)) + 1
        if count <= 0:
            self._tail = buf
            return np.zeros(0, dtype=np.float32)
        index = self._pos + np.arange(count) * self._step
        i0 = np.floor(index).astype(np.int64)
        frac = (index - i0).astype(np.float32)
        i1 = np.minimum(i0 + 1, len(buf) - 1)
        out = buf[i0] * (1 - frac) + buf[i1] * frac
        next_pos = self._pos + count * self._step
        drop = int(np.floor(next_pos))
        self._tail = buf[drop:]
        self._pos = next_pos - drop
        return out.astype(np.float32)


# --------------------------------------------------------------------------- RTP packets
@dataclass(frozen=True)
class RtpPacket:
    marker: bool
    payload_type: int
    seq: int
    timestamp: int
    ssrc: int
    payload: bytes


def parse_rtp(data: bytes) -> RtpPacket | None:
    """Parse an RTP packet. Returns None for anything that is not a valid RTP audio packet."""
    if len(data) < 12:
        return None
    b0, b1, seq, timestamp, ssrc = struct.unpack("!BBHII", data[:12])
    if b0 >> 6 != 2 or 192 <= b1 <= 223:  # wrong version, or RTCP (control) packet
        return None
    offset = 12 + 4 * (b0 & 0x0F)  # skip CSRC list
    if b0 & 0x10:  # header extension
        if len(data) < offset + 4:
            return None
        offset += 4 + 4 * struct.unpack("!H", data[offset + 2 : offset + 4])[0]
    end = len(data)
    if b0 & 0x20 and end > offset:  # padding
        end -= data[-1]
    if offset > end:
        return None
    return RtpPacket(bool(b1 & 0x80), b1 & 0x7F, seq, timestamp, ssrc, data[offset:end])


def packetize(
    samples: np.ndarray,
    rate: int,
    codec: str,
    payload_type: int,
    packet_ms: int = 20,
    ssrc: int = 0x1234ABCD,
    seq: int = 0,
    timestamp: int = 0,
) -> Iterator[bytes]:
    """Cut audio (already at `rate`) into RTP packets. Used by scripts/send_rtp.py and the tests."""
    encoder = {"pcmu": encode_pcmu, "l16": encode_l16}.get(codec)
    if encoder is None:
        raise ValueError(f"The test sender supports codecs pcmu and l16, not {codec}")
    per_packet = rate * packet_ms // 1000
    for start in range(0, len(samples), per_packet):
        chunk = samples[start : start + per_packet]
        header = struct.pack("!BBHII", 0x80, payload_type & 0x7F, seq & 0xFFFF, timestamp & 0xFFFFFFFF, ssrc)
        yield header + encoder(chunk)
        seq += 1
        timestamp += len(chunk)


# --------------------------------------------------------------------------- decoding one sender
class RtpStreamDecoder:
    """Turns RTP (or raw PCM) datagrams from ONE sender into 16 kHz mono samples.

    It has no socket, so the voice server can keep one per caller while a single thread receives.
    """

    def __init__(
        self,
        mode: str = "rtp",
        codecs: dict[int, dict] | None = None,
        raw: dict | None = None,
        sample_rate: int = 16000,
        stream_switch_seconds: float = 2.0,
        max_gap_fill_ms: int = 200,
    ):
        if mode not in ("rtp", "raw"):
            raise ValueError(f"live.rtp.mode must be 'rtp' or 'raw', got: {mode}")
        self._codecs = {int(pt): dict(spec) for pt, spec in (codecs or {}).items()}
        self._raw = dict(raw or {"codec": "pcm_s16le", "rate": 16000})
        for spec in [*self._codecs.values(), *([self._raw] if mode == "raw" else [])]:
            if spec.get("codec") not in SUPPORTED_CODECS:
                raise ValueError(f"Unsupported codec '{spec.get('codec')}'. Use one of: {', '.join(SUPPORTED_CODECS)}")
            if int(spec.get("rate", 0)) <= 0:
                raise ValueError(f"Codec entry needs a sample rate: {spec}")
        if mode == "rtp" and not self._codecs:
            raise ValueError("live.rtp.codecs is empty; list at least one payload type")
        if mode == "raw" and self._raw.get("codec") in PYAV_CODECS:
            raise ValueError(f"live.rtp.raw cannot use {self._raw['codec']}: it needs RTP packet boundaries")
        self._mode = mode
        self._rate = sample_rate
        self._switch_seconds = stream_switch_seconds
        self._max_gap_ms = max_gap_fill_ms
        self._resamplers: dict[int, StreamResampler] = {}
        self._decoders: dict[int, PyavDecoder] = {}
        self._ssrc: int | None = None
        self._expected: int | None = None
        self._last_len = 0
        self._last_packet = -1e9
        self._warned: set = set()

    @property
    def last_packet(self) -> float:
        return self._last_packet

    @property
    def ssrc(self) -> int | None:
        return self._ssrc

    @property
    def switch_seconds(self) -> float:
        return self._switch_seconds

    def check_codecs(self) -> None:
        """Find out now, not on the first packet, if Opus/G.722 cannot be decoded; those types are skipped."""
        if self._mode != "rtp":
            return
        for pt, spec in list(self._codecs.items()):
            if spec["codec"] in PYAV_CODECS:
                try:
                    self._decoder_for(pt, spec)
                except ValueError as exc:
                    log.warning("Payload type %d (%s) will be ignored: %s", pt, spec["codec"], exc)
                    del self._codecs[pt]
        if not self._codecs:
            raise ValueError("None of the codecs in live.rtp.codecs can be decoded on this machine")

    def reset(self) -> None:
        self._ssrc = None
        self._expected = None
        self._resamplers.clear()
        self._decoders.clear()  # codec state must not leak into the next call

    _reset_stream = reset

    def _decoder_for(self, payload_type: int, spec: dict) -> PyavDecoder:
        decoder = self._decoders.get(payload_type)
        if decoder is None:
            channels = int(spec.get("channels", 2 if spec["codec"] == "opus" else 1))
            decoder = self._decoders[payload_type] = PyavDecoder(spec["codec"], int(spec["rate"]), channels)
        return decoder

    def _resample(self, rate: int, samples: np.ndarray) -> np.ndarray:
        resampler = self._resamplers.get(rate)
        if resampler is None:
            resampler = self._resamplers[rate] = StreamResampler(rate, self._rate)
        return resampler.process(samples)

    def handle_datagram(self, data: bytes, address, now: float) -> np.ndarray | None:
        if self._mode == "raw":
            spec = self._raw
            self._note_first_packet(address, spec, None)
            self._last_packet = now
            return self._resample(int(spec["rate"]), decode_audio_payload(spec["codec"], data, int(spec.get("channels", 1))))

        packet = parse_rtp(data)
        if packet is None:
            return None
        spec = self._codecs.get(packet.payload_type)
        if spec is None:
            if packet.payload_type not in self._warned:
                self._warned.add(packet.payload_type)
                log.warning("Ignoring RTP payload type %d (not listed in live.rtp.codecs)", packet.payload_type)
            return None

        lead = None
        if self._ssrc is not None and packet.ssrc != self._ssrc:
            if now - self._last_packet < self._switch_seconds:
                if packet.ssrc not in self._warned:
                    self._warned.add(packet.ssrc)
                    log.warning("Ignoring a second RTP sender (ssrc %d) while another is active", packet.ssrc)
                return None
            self.reset()
        if self._ssrc is None:
            self._ssrc = packet.ssrc
            self._note_first_packet(address, spec, packet.payload_type)
            lead = np.zeros(int(0.6 * self._rate), dtype=np.float32)  # lets the VAD close the previous phrase

        if spec["codec"] in PYAV_CODECS:
            decoded = self._decoder_for(packet.payload_type, spec).decode(packet.payload)
        else:
            decoded = decode_audio_payload(spec["codec"], packet.payload, int(spec.get("channels", 1)))
        out = self._resample(int(spec["rate"]), decoded)

        fill = None
        if self._expected is not None:
            gap = (packet.seq - self._expected) & 0xFFFF
            if gap >= 0x8000:
                return None  # late or duplicate packet
            max_fill = int(self._max_gap_ms / 1000 * self._rate)
            if gap and self._last_len and gap * self._last_len <= max_fill:
                fill = np.zeros(gap * self._last_len, dtype=np.float32)  # short loss: keep the timing
        self._expected = (packet.seq + 1) & 0xFFFF
        self._last_len = len(out)
        self._last_packet = now

        parts = [p for p in (lead, fill, out) if p is not None]
        return np.concatenate(parts) if len(parts) > 1 else out

    _handle_datagram = handle_datagram

    def _note_first_packet(self, address, spec: dict, payload_type: int | None) -> None:
        if ("seen", address) in self._warned:
            return
        self._warned.add(("seen", address))
        pt = "" if payload_type is None else f"payload type {payload_type}, "
        log.info("Receiving audio from %s:%s (%s%s, %s Hz)", address[0], address[1], pt, spec["codec"], spec["rate"])


class FrameAssembler:
    """Cuts decoded audio into fixed-size frames, and feeds silence in real time when nothing arrives.

    The silence lets the voice detector close the last phrase, and keeps a listening loop responsive.
    """

    def __init__(self, decoder: RtpStreamDecoder, frame_samples: int, sample_rate: int, idle_after: float = 0.1):
        self._decoder = decoder
        self._fs = frame_samples
        self._frame_sec = frame_samples / sample_rate
        self._idle_after = idle_after
        self._buffer = np.zeros(0, dtype=np.float32)
        self._last_emit = time.monotonic()

    def feed(self, data: bytes, address, now: float) -> list[np.ndarray]:
        samples = self._decoder.handle_datagram(data, address, now)
        if samples is not None and len(samples):
            self._buffer = np.concatenate([self._buffer, samples])
        frames = []
        while len(self._buffer) >= self._fs:
            frames.append(self._buffer[: self._fs].copy())
            self._buffer = self._buffer[self._fs:]
            self._last_emit = time.monotonic()
        return frames

    def idle(self, now: float) -> np.ndarray | None:
        """Call when no packet arrived. Returns a silence frame (finishing any partial one) when it is due."""
        decoder = self._decoder
        if now - decoder.last_packet <= self._idle_after or now - self._last_emit < self._frame_sec:
            return None
        frame = np.zeros(self._fs, dtype=np.float32)
        frame[: len(self._buffer)] = self._buffer
        self._buffer = np.zeros(0, dtype=np.float32)
        self._last_emit = time.monotonic()
        if decoder.ssrc is not None and now - decoder.last_packet > decoder.switch_seconds:
            log.info("RTP stream ended")
            decoder.reset()
        return frame


# --------------------------------------------------------------------------- the server
class RtpSource(RtpStreamDecoder):
    """UDP/RTP server that behaves like a microphone: yields float32 frames at 16 kHz."""

    def __init__(
        self,
        host: str,
        port: int,
        mode: str = "rtp",
        codecs: dict[int, dict] | None = None,
        raw: dict | None = None,
        sample_rate: int = 16000,
        frame_samples: int = 512,
        receive_buffer_bytes: int = 1_048_576,
        stream_switch_seconds: float = 2.0,
        max_gap_fill_ms: int = 200,
        stop: threading.Event | None = None,
    ):
        super().__init__(mode, codecs, raw, sample_rate, stream_switch_seconds, max_gap_fill_ms)
        self._host, self._port = host, int(port)
        self._frame_samples = frame_samples
        self._rcvbuf = receive_buffer_bytes
        self._stop = stop or threading.Event()
        self._sock: socket.socket | None = None

    @classmethod
    def from_config(cls, cfg: Config, project: str | None = None, stop: threading.Event | None = None) -> "RtpSource":
        """Settings come from live.rtp; <project>.rtp (dial / transcribe) can override, e.g. the port."""
        section = dict(cfg.get("live.rtp", {}) or {})
        if project:
            section.update(cfg.get(f"{project}.rtp", {}) or {})
        for key in ("host", "port"):
            if key not in section:
                raise ValueError(f"Missing live.rtp.{key} in config/settings.yaml")
        return cls(
            host=str(section["host"]),
            port=int(section["port"]),
            mode=str(section.get("mode", "rtp")),
            codecs=section.get("codecs"),
            raw=section.get("raw"),
            sample_rate=int(cfg.get("live.sample_rate", 16000)),
            frame_samples=int(cfg.get("live.frame_samples", 512)),
            receive_buffer_bytes=int(section.get("receive_buffer_bytes", 1_048_576)),
            stream_switch_seconds=float(section.get("stream_switch_seconds", 2.0)),
            max_gap_fill_ms=int(section.get("max_gap_fill_ms", 200)),
            stop=stop,
        )

    # ---- socket
    def start(self) -> int:
        """Open the UDP port. Returns the port actually bound (useful when the port is 0)."""
        if self._sock is None:
            self.check_codecs()
            sock = open_udp_listener(self._host, self._port, self._rcvbuf, self._frame_samples / self._rate / 2)
            self._sock = sock
            self._port = sock.getsockname()[1]
            log.info("Listening for %s audio on UDP %s:%d", "RTP" if self._mode == "rtp" else "raw PCM", self._host, self._port)
        return self._port

    @property
    def port(self) -> int:
        return self._port

    def close(self) -> None:
        self._stop.set()
        sock, self._sock = self._sock, None
        if sock is not None:
            sock.close()

    # ---- frames
    def frames(self) -> Iterator[np.ndarray]:
        self.start()
        assembler = FrameAssembler(self, self._frame_samples, self._rate)
        while not self._stop.is_set():
            sock = self._sock
            if sock is None:
                return
            data = None
            try:
                data, address = sock.recvfrom(65535)
            except socket.timeout:
                pass
            except OSError:
                return  # socket closed
            now = time.monotonic()
            if data is not None:
                yield from assembler.feed(data, address, now)
            else:
                frame = assembler.idle(now)
                if frame is not None:
                    yield frame


def decoder_from_config(cfg: Config, section_override: str | None = None) -> RtpStreamDecoder:
    """A socket-less decoder with the codec settings of live.rtp (optionally overridden by another section)."""
    section = dict(cfg.get("live.rtp", {}) or {})
    if section_override:
        section.update(cfg.get(section_override, {}) or {})
    return RtpStreamDecoder(
        mode=str(section.get("mode", "rtp")),
        codecs=section.get("codecs"),
        raw=section.get("raw"),
        sample_rate=int(cfg.get("live.sample_rate", 16000)),
        stream_switch_seconds=float(section.get("stream_switch_seconds", 2.0)),
        max_gap_fill_ms=int(section.get("max_gap_fill_ms", 200)),
    )


def open_udp_listener(host: str, port: int, receive_buffer_bytes: int = 1_048_576, timeout: float | None = None) -> socket.socket:
    """Bind a UDP socket. Raises ValueError with a readable message if the port cannot be used."""
    family, socktype, proto, _, address = socket.getaddrinfo(host, port, type=socket.SOCK_DGRAM, flags=socket.AI_PASSIVE)[0]
    sock = socket.socket(family, socktype, proto)
    # No SO_REUSEADDR: UDP has no TIME_WAIT, and with it a second program (an old copy of this server, another
    # RTP tool) could bind the same port without any error and silently take the packets.
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, receive_buffer_bytes)
        sock.bind(address)
    except OSError as exc:
        sock.close()
        raise ValueError(f"Cannot listen on UDP {host}:{port}: {exc}") from exc
    if timeout is not None:
        sock.settimeout(timeout)
    return sock
