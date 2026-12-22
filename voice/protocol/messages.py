"""The IRS messages between the OC and the AI module.

A datagram is read in two separate steps, so either part can change on its own:
  1. parse_header   -> the header values and the payload bytes
  2. parse_payload  -> the payload values, using the message id from the header to pick the layout
Everything (field order and sizes, ids, length rule) comes from `protocol:` in config/settings.yaml.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from voice.config import Config, ConfigError
from voice.protocol.codec import Codec, ProtocolError

log = logging.getLogger(__name__)

LENGTH_RULES = ("whole_message", "payload", "after_length_field")
MISMATCH_POLICIES = ("reject", "warn", "ignore")


@dataclass(frozen=True)
class MessageSpec:
    name: str
    id: int
    codec: Codec


@dataclass
class ParsedMessage:
    name: str
    header: dict[str, Any]
    payload: dict[str, Any]


class Protocol:
    def __init__(
        self,
        header: Codec,
        messages: list[MessageSpec],
        length_field: str = "message_length",
        message_id_field: str = "message_id",
        source_field: str = "source_id",
        destination_field: str = "destination_id",
        length_counts: str = "whole_message",
        on_length_mismatch: str = "warn",
    ):
        if header.fixed_size is None:
            raise ProtocolError("Every header field needs a fixed size")
        names = {f.name for f in header.fields}
        for role, name in (("message length", length_field), ("message id", message_id_field),
                           ("source id", source_field), ("destination id", destination_field)):
            if name not in names:
                raise ProtocolError(f"The header has no field '{name}' (used as the {role}); see protocol.header")
        if length_counts not in LENGTH_RULES:
            raise ProtocolError(f"protocol.length_counts must be one of {', '.join(LENGTH_RULES)}")
        if on_length_mismatch not in MISMATCH_POLICIES:
            raise ProtocolError(f"protocol.on_length_mismatch must be one of {', '.join(MISMATCH_POLICIES)}")
        ids = [m.id for m in messages]
        if len(ids) != len(set(ids)):
            raise ProtocolError("Two messages have the same id")
        self.header = header
        self._messages = {m.name: m for m in messages}
        self._by_id = {m.id: m for m in messages}
        self.length_field = length_field
        self.message_id_field = message_id_field
        self.source_field = source_field
        self.destination_field = destination_field
        self.length_counts = length_counts
        self.on_length_mismatch = on_length_mismatch

    @classmethod
    def from_config(cls, cfg: Config) -> "Protocol":
        try:
            order = str(cfg.get("protocol.byte_order", "big"))
            header = Codec.from_config(list(cfg.get("protocol.header.fields")), order)
            raw_messages = cfg.get("protocol.messages")
            messages = [
                MessageSpec(str(name), int(spec["id"]), Codec.from_config(list(spec["fields"]), order))
                for name, spec in raw_messages.items()
            ]
        except (ConfigError, KeyError, TypeError) as exc:
            raise ProtocolError(f"The protocol: section of config/settings.yaml is incomplete: {exc}") from exc
        return cls(
            header,
            messages,
            length_field=str(cfg.get("protocol.header.message_length_field", "message_length")),
            message_id_field=str(cfg.get("protocol.header.message_id_field", "message_id")),
            source_field=str(cfg.get("protocol.header.source_id_field", "source_id")),
            destination_field=str(cfg.get("protocol.header.destination_id_field", "destination_id")),
            length_counts=str(cfg.get("protocol.length_counts", "whole_message")),
            on_length_mismatch=str(cfg.get("protocol.on_length_mismatch", "warn")),
        )

    # ---- lookups
    def spec(self, name: str) -> MessageSpec:
        try:
            return self._messages[name]
        except KeyError:
            raise ProtocolError(f"No message called '{name}' in protocol.messages") from None

    def message_name(self, message_id: int) -> str | None:
        spec = self._by_id.get(message_id)
        return spec.name if spec else None

    # ---- the length rule
    def _length_overhead(self) -> int:
        """Bytes that are counted in the length besides the payload."""
        size = self.header.fixed_size
        if self.length_counts == "whole_message":
            return size
        if self.length_counts == "payload":
            return 0
        return size - (self.header.offset_of(self.length_field) + self.header.size_of(self.length_field))

    # ---- step 1: the header
    def parse_header(self, datagram: bytes) -> tuple[dict[str, Any], bytes]:
        header, payload = self.header.decode(datagram)
        declared = header[self.length_field]
        expected_payload = declared - self._length_overhead()
        if expected_payload != len(payload):
            message = (f"The message says it is {declared} bytes long ({self.length_counts.replace('_', ' ')}) "
                       f"but it carries {len(payload)} payload byte(s) after a {self.header.fixed_size}-byte header")
            if self.on_length_mismatch == "reject":
                raise ProtocolError(message)
            if self.on_length_mismatch == "warn":
                log.warning("%s; check protocol.length_counts", message)
            if 0 <= expected_payload < len(payload):
                payload = payload[:expected_payload]  # bytes after the stated end are not part of the message
        return header, payload

    # ---- step 2: the payload
    def parse_payload(self, header: dict[str, Any], payload: bytes) -> ParsedMessage:
        message_id = header[self.message_id_field]
        spec = self._by_id.get(message_id)
        if spec is None:
            raise ProtocolError(f"Unknown message id {message_id}")
        values, extra = spec.codec.decode(payload)
        if extra:
            log.debug("%s: %d extra byte(s) after the last field were ignored", spec.name, len(extra))
        return ParsedMessage(spec.name, header, values)

    def parse(self, datagram: bytes) -> ParsedMessage:
        header, payload = self.parse_header(datagram)
        return self.parse_payload(header, payload)

    # ---- building
    def build(self, name: str, payload: dict[str, Any], header: dict[str, Any] | None = None) -> bytes:
        """Header values you must give: the source and destination ids. The message id and the
        length are filled in here."""
        spec = self.spec(name)
        body = spec.codec.encode(payload)
        values = dict(header or {})
        values[self.message_id_field] = spec.id
        values[self.length_field] = len(body) + self._length_overhead()
        return self.header.encode(values) + body
