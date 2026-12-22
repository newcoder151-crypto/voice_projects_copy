"""Sends dial-protocol messages as UDP datagrams to the host and port from config."""
from __future__ import annotations

import logging
import socket
import time
from typing import Callable

log = logging.getLogger(__name__)


class UdpSender:
    def __init__(
        self,
        host: str,
        port: int,
        encoding: str = "utf-8",
        dry_run: bool = False,
        dedupe_seconds: float = 0.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._encoding = encoding
        self._dry_run = dry_run
        self._dedupe = dedupe_seconds
        self._clock = clock
        self._last_sent: dict[str, float] = {}
        self._target = f"{host}:{port}"
        family, socktype, proto, _, address = socket.getaddrinfo(host, port, type=socket.SOCK_DGRAM)[0]
        self._address = address
        self._sock = None if dry_run else socket.socket(family, socktype, proto)

    def send(self, message: str, dedupe: bool = True) -> bool:
        """Send one message. Returns False if the same message was sent a moment ago.

        dedupe=False always sends (a number such as 55 sends the digit 5 twice in a row)."""
        now = self._clock()
        last = self._last_sent.get(message) if dedupe else None
        if last is not None and now - last < self._dedupe:
            log.info("Skipping duplicate message %s (sent %.1fs ago)", message, now - last)
            return False
        payload = message.encode(self._encoding)
        if self._dry_run:
            log.info("DRY RUN: would send %r to %s", payload, self._target)
        else:
            self._sock.sendto(payload, self._address)
            log.info("Sent %r to %s", payload, self._target)
        if dedupe:
            self._last_sent[message] = now
        return True

    def forget_recent(self) -> None:
        """Allow the same message to be sent again at once (used after a disconnect)."""
        self._last_sent.clear()

    def close(self) -> None:
        if self._sock is not None:
            self._sock.close()
