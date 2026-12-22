"""A small declarative binary codec: field definitions (from config) <-> a dict of values.

Field types
  uint    unsigned integer, `size` bytes (byte order from the codec, or `byte_order` on the field)
  ip4     IPv4 address, 4 bytes, as the text "a.b.c.d"
  digits  a number as text, `encoding: ascii` (one byte per digit) or `bcd` (two digits per byte,
          padded with 0xF) or `uint8` (one byte per digit holding its value 0-9: "123" -> 01 02 03).
          Variable length: `length_field` names an earlier field holding the length
          (`length_unit: digits` or `bytes`); without `length_field` and `size` it takes the rest.
  bytes   raw bytes (fixed `size`, `length_field`, or the rest)
  text    UTF-8 text (same sizing as bytes)
"""
from __future__ import annotations

import ipaddress
from dataclasses import dataclass
from typing import Any

BYTE_ORDERS = ("big", "little")
FIELD_TYPES = ("uint", "ip4", "digits", "bytes", "text")


class ProtocolError(ValueError):
    """Bytes (or values) that do not fit the configured message layout."""


@dataclass(frozen=True)
class Field:
    name: str
    type: str
    size: int | None = None
    byte_order: str | None = None
    length_field: str | None = None
    length_unit: str = "bytes"       # digits fields: what the length field counts (digits | bytes)
    encoding: str = "ascii"          # digits fields: ascii | bcd

    @classmethod
    def from_dict(cls, raw: dict) -> "Field":
        try:
            field = cls(
                name=str(raw["name"]),
                type=str(raw["type"]),
                size=None if raw.get("size") is None else int(raw["size"]),
                byte_order=raw.get("byte_order"),
                length_field=raw.get("length_field"),
                length_unit=str(raw.get("length_unit", "bytes")),
                encoding=str(raw.get("encoding", "ascii")),
            )
        except KeyError as exc:
            raise ProtocolError(f"A field definition needs {exc}: {raw}") from exc
        field.validate()
        return field

    def validate(self) -> None:
        if self.type not in FIELD_TYPES:
            raise ProtocolError(f"Field '{self.name}': type must be one of {', '.join(FIELD_TYPES)}, got '{self.type}'")
        if self.byte_order not in (None, *BYTE_ORDERS):
            raise ProtocolError(f"Field '{self.name}': byte_order must be big or little")
        if self.type == "uint" and not (self.size and 1 <= self.size <= 8):
            raise ProtocolError(f"Field '{self.name}': a uint needs a size of 1 to 8 bytes")
        if self.type == "ip4" and self.size not in (None, 4):
            raise ProtocolError(f"Field '{self.name}': an ip4 is always 4 bytes")
        if self.type == "digits":
            if self.encoding not in ("ascii", "bcd", "uint8"):
                raise ProtocolError(f"Field '{self.name}': encoding must be ascii, bcd or uint8")
            if self.length_unit not in ("digits", "bytes"):
                raise ProtocolError(f"Field '{self.name}': length_unit must be digits or bytes")

    @property
    def fixed_size(self) -> int | None:
        if self.type == "ip4":
            return 4
        if self.length_field:
            return None
        return self.size  # None = "the rest of the message"


class Codec:
    def __init__(self, fields: list[Field], byte_order: str = "big"):
        if byte_order not in BYTE_ORDERS:
            raise ProtocolError(f"byte_order must be big or little, got '{byte_order}'")
        self.fields = list(fields)
        self.byte_order = byte_order
        seen: dict[str, Field] = {}
        for position, field in enumerate(self.fields):
            if field.name in seen:
                raise ProtocolError(f"Field name '{field.name}' is used twice")
            if field.length_field:
                source = seen.get(field.length_field)
                if source is None or source.type != "uint":
                    raise ProtocolError(f"Field '{field.name}': length_field '{field.length_field}' must be an earlier uint field")
            if field.type in ("digits", "bytes", "text") and field.fixed_size is None and not field.length_field:
                if position != len(self.fields) - 1:
                    raise ProtocolError(f"Field '{field.name}' has no size, so it must be the last field")
            seen[field.name] = field

    @classmethod
    def from_config(cls, raw_fields: list[dict], byte_order: str = "big") -> "Codec":
        return cls([Field.from_dict(f) for f in raw_fields], byte_order)

    # ---- layout helpers
    @property
    def fixed_size(self) -> int | None:
        """Total size if every field has a fixed size, else None."""
        sizes = [f.fixed_size for f in self.fields]
        return None if any(s is None for s in sizes) else sum(sizes)

    def offset_of(self, name: str) -> int:
        """Byte offset of a field, when everything in front of it has a fixed size."""
        offset = 0
        for field in self.fields:
            if field.name == name:
                return offset
            if field.fixed_size is None:
                break
            offset += field.fixed_size
        raise ProtocolError(f"Cannot work out the offset of '{name}'")

    def size_of(self, name: str) -> int:
        for field in self.fields:
            if field.name == name:
                if field.fixed_size is None:
                    raise ProtocolError(f"'{name}' has no fixed size")
                return field.fixed_size
        raise ProtocolError(f"No field called '{name}'")

    # ---- encode
    def encode(self, values: dict[str, Any]) -> bytes:
        values = dict(values)
        for field in self.fields:  # length fields are filled in from the field they describe
            if field.length_field and field.length_field not in values:
                values[field.length_field] = self._count(field, values.get(field.name))
        out = bytearray()
        for field in self.fields:
            if field.name not in values:
                raise ProtocolError(f"No value given for field '{field.name}'")
            out += self._encode_field(field, values[field.name])
        return bytes(out)

    def _order(self, field: Field) -> str:
        return field.byte_order or self.byte_order

    def _count(self, field: Field, value: Any) -> int:
        if value is None:
            raise ProtocolError(f"No value given for field '{field.name}'")
        if field.type == "digits":
            text = str(value)
            if field.length_unit == "digits":
                return len(text)
            return (len(text) + 1) // 2 if field.encoding == "bcd" else len(text)
        return len(value.encode("utf-8")) if isinstance(value, str) else len(bytes(value))

    def _encode_field(self, field: Field, value: Any) -> bytes:
        try:
            if field.type == "uint":
                return int(value).to_bytes(field.size, self._order(field))
            if field.type == "ip4":
                return ipaddress.IPv4Address(str(value)).packed
            if field.type == "digits":
                return self._fit(field, self._encode_digits(field, str(value)), b"\xff" if field.encoding == "bcd" else b"\x00")
            data = value.encode("utf-8") if field.type == "text" else bytes(value)
            return self._fit(field, data, b"\x00")
        except (OverflowError, ValueError, TypeError) as exc:
            if isinstance(exc, ProtocolError):
                raise
            raise ProtocolError(f"Field '{field.name}': cannot encode {value!r}: {exc}") from exc

    @staticmethod
    def _fit(field: Field, data: bytes, filler: bytes) -> bytes:
        if field.size is None or field.length_field:
            return data
        if len(data) > field.size:
            raise ProtocolError(f"Field '{field.name}': {len(data)} bytes do not fit in {field.size}")
        return data + filler * (field.size - len(data))

    @staticmethod
    def _encode_digits(field: Field, text: str) -> bytes:
        if not text.isascii() or not text.isdigit():
            if text == "":
                return b""
            raise ProtocolError(f"Field '{field.name}': '{text}' is not a number")
        if field.encoding == "ascii":
            return text.encode("ascii")
        if field.encoding == "uint8":
            return bytes(int(c) for c in text)          # each digit is one byte holding its value (7 -> 0x07)
        nibbles = [int(c) for c in text] + ([0xF] if len(text) % 2 else [])
        return bytes((nibbles[i] << 4) | nibbles[i + 1] for i in range(0, len(nibbles), 2))

    # ---- decode
    def decode(self, data: bytes) -> tuple[dict[str, Any], bytes]:
        """Returns the values and whatever bytes are left over."""
        values: dict[str, Any] = {}
        position = 0
        for field in self.fields:
            size = self._size_to_read(field, values, len(data) - position)
            if position + size > len(data):
                raise ProtocolError(
                    f"The message is too short: field '{field.name}' needs {size} byte(s), only {len(data) - position} left"
                )
            chunk = data[position:position + size]
            position += size
            values[field.name] = self._decode_field(field, chunk, values)
        return values, data[position:]

    def _size_to_read(self, field: Field, values: dict, remaining: int) -> int:
        if field.type == "ip4":
            return 4
        if field.length_field:
            count = int(values[field.length_field])
            if field.type == "digits" and field.length_unit == "digits" and field.encoding == "bcd":
                return (count + 1) // 2
            return count
        return remaining if field.size is None else field.size

    def _decode_field(self, field: Field, chunk: bytes, values: dict) -> Any:
        if field.type == "uint":
            return int.from_bytes(chunk, self._order(field))
        if field.type == "ip4":
            return str(ipaddress.IPv4Address(chunk))
        if field.type == "bytes":
            return bytes(chunk)
        if field.type == "text":
            return chunk.decode("utf-8", errors="replace").rstrip("\x00")
        if field.encoding == "uint8":
            if any(b > 9 for b in chunk):
                raise ProtocolError(f"Field '{field.name}': a digit byte must be 0-9, got {chunk.hex(' ')}")
            return "".join(str(b) for b in chunk)        # a 0x00 byte is the digit 0, so nothing is stripped
        if field.encoding == "ascii":
            text = chunk.decode("ascii", errors="replace").rstrip("\x00")
        else:
            nibbles = [n for byte in chunk for n in (byte >> 4, byte & 0xF)]
            text = "".join(str(n) for n in nibbles if n <= 9) if all(n <= 9 or n == 0xF for n in nibbles) else "?"
        if field.length_field and field.length_unit == "digits":
            text = text[: int(values[field.length_field])]
        if text and not text.isdigit():
            raise ProtocolError(f"Field '{field.name}': '{text}' is not a number")
        return text
