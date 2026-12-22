"""Puts the two servers together: ControlServer (always listening) and VoiceServer (opened on demand)."""
from __future__ import annotations

import logging
import threading
from typing import Callable

from voice.config import Config
from voice.protocol import Protocol
from voice.server.control import ControlServer
from voice.server.responder import ResponseSender
from voice.server.voice_server import VoiceServer

log = logging.getLogger(__name__)


class ServerApp:
    def __init__(self, cfg: Config, transcriber, stop: threading.Event | None = None,
                 vad_factory: Callable[[], object] | None = None):
        self.stop = stop or threading.Event()
        self.protocol = Protocol.from_config(cfg)          # fails now if the protocol: section is wrong
        self.responder = ResponseSender(cfg, self.protocol)
        self._cfg, self._transcriber, self._vad_factory = cfg, transcriber, vad_factory
        self.control = ControlServer(cfg, self.protocol, self.responder, self._new_voice_server, self.stop)

    def _new_voice_server(self) -> VoiceServer:
        return VoiceServer(self._cfg, self._transcriber, self.responder, vad_factory=self._vad_factory)

    def start(self) -> int:
        """Starts listening for OC requests. Returns the control port."""
        return self.control.start()

    def wait(self) -> None:
        self.stop.wait()

    def close(self) -> None:
        self.stop.set()
        self.control.close()
        self.responder.close()


def run_server(cfg: Config, transcriber, stop: threading.Event) -> None:
    app = ServerApp(cfg, transcriber, stop)
    app.start()
    log.info("Waiting for OC requests (the voice server opens when the first one arrives)")
    try:
        app.wait()
    finally:
        app.close()
