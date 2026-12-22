"""Builds AI_MODULE_OC_DIAL_RESPONSE messages and sends them to the OC."""
from __future__ import annotations

import logging
import socket
import threading
from dataclasses import dataclass, field

from voice.config import Config
from voice.protocol import Protocol

log = logging.getLogger(__name__)


@dataclass
class OcContext:
    """Who asked, and where answers go."""

    oc_ip: str                                   # "OC Self IP Address" from the request
    request_addr: tuple                          # (ip, port) the request datagram came from
    request_header: dict = field(default_factory=dict)


class ResponseSender:
    def __init__(self, cfg: Config, protocol: Protocol):
        self._protocol = protocol
        self._ai_id = int(cfg.get("protocol.ids.ai_module"))
        self._oc_id = int(cfg.get("protocol.ids.oc"))
        self.commands = {str(k): int(v) for k, v in (cfg.get("protocol.commands") or {}).items()}
        self.codes = {str(k): int(v) for k, v in (cfg.get("protocol.response_codes") or {}).items()}
        for table, name in ((self.commands, "protocol.commands"), (self.codes, "protocol.response_codes")):
            for key in ("ok", "not_ok"):
                if key not in table:
                    raise ValueError(f"{name} needs an '{key}' value")
        self._mode = str(cfg.get("server.response.destination", "payload_ip"))
        if self._mode not in ("payload_ip", "request_source"):
            raise ValueError("server.response.destination must be payload_ip or request_source")
        self._oc_port = int(cfg.get("server.response.oc_port"))
        self._id_from_request = bool(cfg.get("server.response.destination_id_from_request", True))
        self.disconnect_enabled = bool(cfg.get("server.response.send_disconnect", True))
        self._sockets: dict[int, socket.socket] = {}
        self._lock = threading.Lock()

    # ---- what is sent
    def build(self, ctx: OcContext, command: int, response_code: int, number: str = "") -> bytes:
        destination_id = self._oc_id
        if self._id_from_request and self._protocol.source_field in ctx.request_header:
            destination_id = ctx.request_header[self._protocol.source_field]
        header = {self._protocol.source_field: self._ai_id, self._protocol.destination_field: destination_id}
        payload = {"oc_ip": ctx.oc_ip, "command": command, "response_code": response_code, "dial_number": number}
        return self._protocol.build("dial_response", payload, header)

    def destination(self, ctx: OcContext) -> tuple:
        if self._mode == "request_source":
            return ctx.request_addr[0], ctx.request_addr[1]
        return ctx.oc_ip, self._oc_port

    # ---- sending
    def send(self, ctx: OcContext, command: int, response_code: int, number: str = "") -> bytes:
        datagram = self.build(ctx, command, response_code, number)
        self._verify(datagram, ctx, command, response_code, number)
        host, port = self.destination(ctx)
        family, socktype, proto, _, address = socket.getaddrinfo(host, port, type=socket.SOCK_DGRAM)[0]
        with self._lock:
            sock = self._sockets.get(family)
            if sock is None:
                sock = self._sockets[family] = socket.socket(family, socktype, proto)
            sock.sendto(datagram, address)
        what = f"DIAL NUMBER {number}" if number else "response without a number"
        log.info("[OC %s] SENT %s -> %s:%s", ctx.oc_ip, what, host, port)
        log.info("[OC %s]      command=%02d  response_code=%02d  dial_number_length=%02d (1 byte)  bytes=%s",
                 ctx.oc_ip, command, response_code, len(number), datagram.hex(" "))
        return datagram

    def _verify(self, datagram: bytes, ctx: OcContext, command: int, response_code: int, number: str) -> None:
        """Decode the datagram again and compare it with what was meant to be sent."""
        parsed = self._protocol.parse(datagram)
        sent = parsed.payload
        expected = {"command": command, "response_code": response_code, "dial_number": number,
                    "dial_number_length": len(number), "oc_ip": ctx.oc_ip}
        wrong = {k: (v, sent.get(k)) for k, v in expected.items() if sent.get(k) != v}
        if wrong or parsed.header[self._protocol.length_field] != len(datagram):
            log.error("[OC %s] The response does not match what was meant to be sent: %s", ctx.oc_ip, wrong)
            raise ValueError(f"response check failed: {wrong}")

    def _command(self, kind: str, fallback: str) -> int:
        return self.commands.get(kind, self.commands[fallback])

    def _code(self, kind: str, fallback: str) -> int:
        return self.codes.get(kind, self.codes[fallback])

    def send_dial(self, ctx: OcContext, number: str) -> bytes:
        """A number was dialled: command ok, response code ok, and the number.

        Never sends an empty or non-numeric number: to the OC that would look like a garbage response."""
        if not number or not number.isascii() or not number.isdigit():
            log.warning("Not sending a dial response to OC %s: %r is not a number", ctx.oc_ip, number)
            return b""
        return self.send(ctx, self._command("dial", "ok"), self._code("dial", "ok"), number)

    def send_disconnect(self, ctx: OcContext) -> bytes:
        """"Disconnect" was spoken: ok / ok and no number (give it its own values in protocol.commands / response_codes)."""
        if not self.disconnect_enabled:
            log.info("Disconnect heard from OC %s: no response sent (server.response.send_disconnect is false)", ctx.oc_ip)
            return b""
        return self.send(ctx, self._command("disconnect", "ok"), self._code("disconnect", "ok"), "")

    def send_ack(self, ctx: OcContext) -> bytes:
        """A start or stop request worked: ok / ok and no number."""
        return self.send(ctx, self.commands["ok"], self.codes["ok"], "")

    def send_failure(self, ctx: OcContext) -> bytes:
        """The request could not be done: not ok / not ok and no number."""
        return self.send(ctx, self.commands["not_ok"], self.codes["not_ok"], "")

    def close(self) -> None:
        with self._lock:
            for sock in self._sockets.values():
                sock.close()
            self._sockets.clear()
