"""The control server: receives OC_AI_MODULE_DIAL_REQUEST and opens the voice server for that OC."""
from __future__ import annotations

import logging
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

from voice.config import Config
from voice.protocol import Protocol, ProtocolError
from voice.rtp import open_udp_listener
from voice.server.responder import OcContext, ResponseSender
from voice.server.voice_server import ServerBusy, VoiceServer

log = logging.getLogger(__name__)


class ControlServer:
    def __init__(self, cfg: Config, protocol: Protocol, responder: ResponseSender,
                 voice_factory: Callable[[], VoiceServer], stop: threading.Event | None = None):
        self._protocol = protocol
        self._responder = responder
        self._voice_factory = voice_factory
        self._stop = stop or threading.Event()
        self._host = str(cfg.get("server.control.host"))
        self._port = int(cfg.get("server.control.port"))
        self._check_destination = bool(cfg.get("server.control.check_destination_id", True))
        self._ai_id = int(cfg.get("protocol.ids.ai_module"))
        self._actions = {int(k): str(v) for k, v in (cfg.get("server.control.request_actions") or {}).items()}
        self._ack_unknown = bool(cfg.get("server.response.ack_unknown_command", True))
        self._ack_requests = bool(cfg.get("server.response.ack_requests", False))
        self._workers = ThreadPoolExecutor(max_workers=int(cfg.get("server.control.workers", 4)), thread_name_prefix="control-worker")
        self._sock = None
        self._thread: threading.Thread | None = None
        self._voice: VoiceServer | None = None
        self._voice_lock = threading.Lock()

    # ---- lifecycle
    def start(self) -> int:
        self._sock = open_udp_listener(self._host, self._port, timeout=0.5)
        self._port = self._sock.getsockname()[1]
        self._thread = threading.Thread(target=self._receive, name="control-recv", daemon=True)
        self._thread.start()
        log.info("Control server listening on UDP %s:%d", self._host, self._port)
        return self._port

    @property
    def port(self) -> int:
        return self._port

    @property
    def voice_server(self) -> VoiceServer | None:
        return self._voice

    def close(self) -> None:
        self._stop.set()
        sock, self._sock = self._sock, None
        if sock is not None:
            sock.close()
        if self._thread is not None:
            self._thread.join(timeout=3)
        self._workers.shutdown(wait=False, cancel_futures=True)
        with self._voice_lock:
            voice, self._voice = self._voice, None
        if voice is not None:
            voice.close()

    # ---- the receiver thread: only reads datagrams, workers do the rest
    def _receive(self) -> None:
        while not self._stop.is_set():
            sock = self._sock
            if sock is None:
                return
            try:
                data, address = sock.recvfrom(65535)
            except TimeoutError:
                continue
            except OSError:
                return
            try:
                self._workers.submit(self._safe_handle, data, address)
            except RuntimeError:
                return  # shutting down

    def _safe_handle(self, data: bytes, address) -> None:
        try:
            self.handle(data, address)
        except Exception:
            log.exception("Could not handle a message from %s", address[0])

    # ---- one request
    def handle(self, data: bytes, address) -> None:
        try:
            header, payload = self._protocol.parse_header(data)              # step 1: the header
            if self._check_destination and header[self._protocol.destination_field] != self._ai_id:
                log.debug("Ignored a message for destination %s", header[self._protocol.destination_field])
                return
            name = self._protocol.message_name(header[self._protocol.message_id_field])
            if name != "dial_request":
                log.warning("Ignored message id %s from %s (not a dial request)", header[self._protocol.message_id_field], address[0])
                return
            message = self._protocol.parse_payload(header, payload)          # step 2: the payload for that message
        except ProtocolError as exc:
            log.warning("Ignored a bad message from %s: %s", address[0], exc)
            return

        ctx = OcContext(oc_ip=message.payload["oc_ip"], request_addr=tuple(address[:2]), request_header=header)
        command = message.payload["command"]
        action = self._actions.get(command)
        if action in ("start", "stop"):
            log.info("[OC %s] %s request  (command %02d)", ctx.oc_ip, action.upper(), command)
        else:
            log.warning("[OC %s] Unknown command %02d: expected 01 (start) or 02 (stop); answered not ok", ctx.oc_ip, command)
        if action == "start":
            self._start(ctx, command)
        elif action == "stop":
            self._stop_session(ctx, command)
        elif self._ack_unknown:
            self._responder.send_failure(ctx)

    def _start(self, ctx: OcContext, command: int) -> None:
        try:
            voice = self.ensure_voice_server()
            voice.register(ctx)
        except ServerBusy as exc:
            log.warning("[OC %s] START refused: %s", ctx.oc_ip, exc)
            self._responder.send_failure(ctx)
            return
        except (ValueError, OSError) as exc:
            log.error("Could not open the voice server: %s", exc)
            self._responder.send_failure(ctx)
            return
        if self._ack_requests:
            self._responder.send_ack(ctx)
        else:
            log.debug("[OC %s] no answer to the request (a response is sent when a number is dialled)", ctx.oc_ip)

    def _stop_session(self, ctx: OcContext, command: int) -> None:
        voice = self._voice
        stopped = voice.unregister(ctx.oc_ip) if voice is not None else False
        if not stopped:
            log.warning("[OC %s] STOP request but no session was running; answered not ok", ctx.oc_ip)
            self._responder.send_failure(ctx)          # there was nothing to stop
        elif self._ack_requests:
            self._responder.send_ack(ctx)

    def ensure_voice_server(self) -> VoiceServer:
        """Opens the voice server when the first request arrives (and again if it was closed)."""
        with self._voice_lock:
            if self._voice is None or self._voice.closed:
                voice = self._voice_factory()
                voice.start()
                self._voice = voice
            return self._voice
