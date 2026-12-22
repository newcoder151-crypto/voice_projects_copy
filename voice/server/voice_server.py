"""The multi-threaded voice server.

One UDP socket receives the voice (RTP) of every OC. Threads:
  voice-recv           reads datagrams and hands each to the session of its sender (no decoding here)
  voice-session-<ip>   one per OC: decodes audio, finds phrases, runs speech recognition and the dial
                       protocol, and answers that OC (two threads per session: audio and recognition)
The speech model itself is shared; its calls are queued by the Transcriber, so sessions do not clash.
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from typing import Callable, Iterator

import numpy as np

from voice.config import Config
from voice.dial.service import DialService
from voice.live import build_segmenter, run_live
from voice.rtp import FrameAssembler, RtpStreamDecoder, decoder_from_config, open_udp_listener
from voice.server.responder import OcContext, ResponseSender
from voice.vad import build_streaming_vad

log = logging.getLogger(__name__)

PACKET_SECONDS = 0.02  # used only to estimate how much audio is waiting in a queue


class ServerBusy(RuntimeError):
    """The voice server already serves its maximum number of OCs."""


class QueueAudioSource:
    """Audio source fed by another thread (the receiver) instead of a socket of its own."""

    def __init__(self, decoder: RtpStreamDecoder, frame_samples: int, sample_rate: int,
                 stop: threading.Event, max_packets: int = 4000):
        self._decoder = decoder
        self._frame_samples = frame_samples
        self._rate = sample_rate
        self._stop = stop
        self._queue: queue.Queue = queue.Queue(maxsize=max_packets)
        self.dropped = 0

    def put(self, data: bytes, address, now: float) -> None:
        try:
            self._queue.put_nowait((data, address, now))
        except queue.Full:
            self.dropped += 1  # the session cannot keep up: better to lose packets than to grow without limit

    def backlog_seconds(self) -> float:
        return self._queue.qsize() * PACKET_SECONDS

    def drop_backlog(self) -> float:
        skipped = self.backlog_seconds()
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                return skipped

    def frames(self) -> Iterator[np.ndarray]:
        assembler = FrameAssembler(self._decoder, self._frame_samples, self._rate)
        timeout = self._frame_samples / self._rate / 2
        while not self._stop.is_set():
            try:
                data, address, arrived = self._queue.get(timeout=timeout)
            except queue.Empty:
                frame = assembler.idle(time.monotonic())
                if frame is not None:
                    yield frame
                continue
            yield from assembler.feed(data, address, arrived)

    def close(self) -> None:
        self._stop.set()


class OcOutput:
    """DialService output that answers the OC in IRS format."""

    def __init__(self, responder: ResponseSender, context: Callable[[], OcContext], dedupe_seconds: float,
                 clock: Callable[[], float] = time.monotonic):
        self._responder = responder
        self._context = context
        self._dedupe = dedupe_seconds
        self._clock = clock
        self._last_sent: dict[str, float] = {}
        self.numbers_sent = 0
        self.digits_sent = 0

    def _allowed(self, key: str) -> bool:
        now = self._clock()
        last = self._last_sent.get(key)
        if last is not None and now - last < self._dedupe:
            log.info("[OC %s] skipped duplicate %s (sent %.1fs ago)", self._context().oc_ip, key, now - last)
            return False
        self._last_sent[key] = now
        return True

    def dial(self, number: str, reason: str) -> str | None:
        if not self._allowed(f"dial:{number}"):
            return None
        if not self._responder.send_dial(self._context(), number):
            return None
        self.numbers_sent += 1
        return f"dial:{number}"

    def digit(self, digit: str, reason: str) -> str | None:
        """One digit, answered at once as a response with a one-digit number. Never de-duplicated (5 5 is two answers)."""
        if not self._responder.send_dial(self._context(), digit):
            return None
        self.digits_sent += 1
        return f"digit:{digit}"

    def disconnect(self, reason: str) -> str | None:
        allowed = self._allowed("disconnect")
        self._last_sent = {k: v for k, v in self._last_sent.items() if k == "disconnect"}  # the same number may be dialled again
        if not allowed:
            return None
        self._responder.send_disconnect(self._context())
        return "disconnect"

    def close(self) -> None:
        pass


class VoiceSession:
    """Everything that belongs to one OC: its audio decoder, phrase finder and dial protocol."""

    def __init__(self, ctx: OcContext, cfg: Config, transcriber, responder: ResponseSender, vad,
                 on_end: Callable[["VoiceSession"], None]):
        self.ctx = ctx
        self.started = self.last_audio = self.last_request = time.monotonic()
        self._stop = threading.Event()
        self._on_end = on_end
        self._max_lag = float(cfg.get("live.max_lag_seconds", 1.5))
        self._max_pending = int(cfg.get("live.max_pending_phrases", 8))
        decoder = decoder_from_config(cfg, "server.voice.rtp")
        decoder.check_codecs()
        self.source = QueueAudioSource(
            decoder, int(cfg.get("live.frame_samples", 512)), int(cfg.get("live.sample_rate", 16000)), self._stop
        )
        engine = transcriber if getattr(transcriber, "streaming", False) else None  # sherpa: decode while speaking
        # sherpa also reports the words while they are spoken, so every digit can be answered at once
        self.segmenter = build_segmenter(cfg, vad, "dial", engine,
                                         on_partial=lambda stream, text: self.service.handle_partial(stream, text))
        output = OcOutput(responder, lambda: self.ctx, float(cfg.get("dial.dedupe_seconds", 5)))
        self.packets = 0
        self.no_audio_warned = False
        self.output = output
        self.service = DialService(cfg, transcriber, output=output, tag=f"[OC {ctx.oc_ip}]")
        self._thread = threading.Thread(target=self._run, name=f"voice-session-{ctx.oc_ip}", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def feed(self, data: bytes, address, now: float) -> None:
        if self.packets == 0:
            log.info("[OC %s] first audio packet arrived %.0f ms after the start request", self.ctx.oc_ip,
                     max(0.0, now - self.last_request) * 1000)
        self.last_audio = now
        self.packets += 1
        self.source.put(data, address, now)

    def update(self, ctx: OcContext, retry: bool = False) -> None:
        """The OC asked again: use its newest details. A real new request forgets a half-heard number;
        a retry (the same request repeated a moment later) must not, or a number being spoken is lost."""
        self.ctx = ctx
        if not retry:
            self.service.cancel_pending()

    def _run(self) -> None:
        try:
            run_live(
                self.source, self.segmenter, self.service.handle_utterance, self._stop,
                max_lag_seconds=self._max_lag, max_pending=self._max_pending,
                interim=self.service.interim_hook(),
            )
        except Exception:
            log.exception("Voice session for OC %s failed", self.ctx.oc_ip)
        finally:
            self.service.close()
            self._on_end(self)

    def close(self) -> None:
        self._stop.set()
        if threading.current_thread() is not self._thread:
            self._thread.join(timeout=5)

    @property
    def alive(self) -> bool:
        return self._thread.is_alive()


class VoiceServer:
    def __init__(self, cfg: Config, transcriber, responder: ResponseSender,
                 stop: threading.Event | None = None, vad_factory: Callable[[], object] | None = None):
        self._cfg = cfg
        self._transcriber = transcriber
        self._responder = responder
        self._stop = stop or threading.Event()
        self._vad_factory = vad_factory or (lambda: build_streaming_vad(cfg, "dial"))
        self._host = str(cfg.get("server.voice.host"))
        self._port = int(cfg.get("server.voice.port"))
        self._max_sessions = int(cfg.get("server.voice.max_sessions", 8))
        self._session_timeout = float(cfg.get("server.voice.session_timeout_seconds", 300))
        self._close_when_idle = float(cfg.get("server.voice.close_when_idle_seconds", 0))
        self._no_audio_warning = float(cfg.get("server.voice.no_audio_warning_seconds", 3))
        self._duplicate_window = float(cfg.get("server.control.duplicate_request_seconds", 5))
        self._matching = str(cfg.get("server.voice.audio_matching", "sender_ip"))
        if self._matching not in ("sender_ip", "latest_session"):
            raise ValueError("server.voice.audio_matching must be sender_ip or latest_session")
        self._rcvbuf = int(cfg.get("live.rtp.receive_buffer_bytes", 1_048_576))
        self._sessions: dict[str, VoiceSession] = {}
        self._ip_to_key: dict[str, str] = {}
        self._latest: str | None = None
        self._lock = threading.RLock()
        self._sock = None
        self._thread: threading.Thread | None = None
        self._warned: set[str] = set()
        self._idle_since: float | None = None
        self.closed = False

    # ---- lifecycle
    def start(self) -> int:
        decoder_from_config(self._cfg, "server.voice.rtp").check_codecs()  # fail now, not on the first call
        self._sock = open_udp_listener(self._host, self._port, self._rcvbuf, timeout=0.5)
        self._port = self._sock.getsockname()[1]
        self._thread = threading.Thread(target=self._receive, name="voice-recv", daemon=True)
        self._thread.start()
        log.info("Voice server listening on UDP %s:%d", self._host, self._port)
        return self._port

    @property
    def port(self) -> int:
        return self._port

    def close(self) -> None:
        self.closed = True
        self._stop.set()
        with self._lock:
            sessions = list(self._sessions.values())
        for session in sessions:
            session.close()
        sock, self._sock = self._sock, None
        if sock is not None:
            sock.close()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=3)

    # ---- sessions
    def register(self, ctx: OcContext) -> VoiceSession:
        with self._lock:
            key = ctx.oc_ip
            session = self._sessions.get(key)
            now = time.monotonic()
            if session is not None:
                retry = now - session.last_request < self._duplicate_window
                session.last_request = now
                session.update(ctx, retry=retry)
                if retry:
                    log.debug("Repeated request from OC %s: session kept as it is", key)
            else:
                if len(self._sessions) >= self._max_sessions:
                    raise ServerBusy(f"already serving {self._max_sessions} OCs")
                session = VoiceSession(ctx, self._cfg, self._transcriber, self._responder, self._vad_factory(), self._ended)
                self._sessions[key] = session
                session.start()
                log.info("[OC %s] Voice session opened (%d active): send the RTP to UDP port %d", key, len(self._sessions), self._port)
            self._ip_to_key[ctx.oc_ip] = key
            self._ip_to_key[ctx.request_addr[0]] = key   # audio may come from the machine the request came from
            self._latest = key
            self._idle_since = None
            return session

    def unregister(self, oc_ip: str) -> bool:
        with self._lock:
            session = self._sessions.get(oc_ip)
        if session is None:
            return False
        session.close()
        return True

    def session_count(self) -> int:
        with self._lock:
            return len(self._sessions)

    def _ended(self, session: VoiceSession) -> None:
        with self._lock:
            key = session.ctx.oc_ip
            if self._sessions.get(key) is session:
                del self._sessions[key]
                self._ip_to_key = {ip: k for ip, k in self._ip_to_key.items() if k != key}
                if self._latest == key:
                    self._latest = next(iter(self._sessions), None)
                if not self._sessions:
                    self._idle_since = time.monotonic()
        if session.packets == 0:
            log.warning("[OC %s] Voice session closed: NO audio packets were received. Check that the OC sends RTP to "
                        "UDP port %d of this machine (firewall, port, IP).", key, self._port)
        else:
            digits = f", {session.output.digits_sent} single digit(s)" if session.output.digits_sent else ""
            log.info("[OC %s] Voice session closed: %d audio packets, %d phrases heard, %d number(s) sent%s (%d active)",
                     key, session.packets, session.service.phrases_heard, session.output.numbers_sent, digits,
                     self.session_count())

    def _lookup(self, ip: str) -> VoiceSession | None:
        with self._lock:
            key = self._latest if self._matching == "latest_session" else self._ip_to_key.get(ip)
            return self._sessions.get(key) if key else None

    # ---- the receiver thread
    def _receive(self) -> None:
        last_sweep = time.monotonic()
        while not self._stop.is_set():
            sock = self._sock
            if sock is None:
                return
            try:
                data, address = sock.recvfrom(65535)
            except TimeoutError:
                data = None
            except OSError:
                return  # socket closed
            now = time.monotonic()
            if data is not None:
                session = self._lookup(address[0])
                if session is not None:
                    session.feed(data, address, now)
                elif address[0] not in self._warned:
                    self._warned.add(address[0])
                    log.warning("Ignoring audio from %s: no OC start request came from this address", address[0])
            if now - last_sweep >= 1.0:
                last_sweep = now
                self._sweep(now)

    def _sweep(self, now: float) -> None:
        with self._lock:
            stale = [] if self._session_timeout <= 0 else [
                s for s in self._sessions.values() if now - s.last_audio > self._session_timeout]
            idle_for = None if self._sessions or self._idle_since is None else now - self._idle_since
            silent = [] if self._no_audio_warning <= 0 else [
                s for s in self._sessions.values()
                if s.packets == 0 and not s.no_audio_warned and now - s.started > self._no_audio_warning]
        for session in silent:
            session.no_audio_warned = True
            log.warning("[OC %s] %.0f s after the start request and NO audio has reached UDP port %d. To see where the OC "
                        "sends its RTP run: sudo tcpdump -ni any 'udp and src host %s' (the destination IP:port in that "
                        "output is where it goes; it must be this machine and port %d)",
                        session.ctx.oc_ip, self._no_audio_warning, self._port, session.ctx.oc_ip, self._port)
        for session in stale:
            log.info("[OC %s] No audio for %.0f s: closing the session", session.ctx.oc_ip, self._session_timeout)
            session.close()
        if self._close_when_idle > 0 and idle_for is not None and idle_for > self._close_when_idle:
            log.info("Voice server closed: no sessions for %.0f s (it reopens on the next request)", idle_for)
            threading.Thread(target=self.close, name="voice-close", daemon=True).start()
