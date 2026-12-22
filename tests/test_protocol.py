import ipaddress

import pytest

from voice.config import Config
from voice.protocol import Codec, Field, MessageSpec, Protocol, ProtocolError

HEADER = [
    {"name": "source_id", "type": "uint", "size": 1},
    {"name": "destination_id", "type": "uint", "size": 1},
    {"name": "message_length", "type": "uint", "size": 2},
    {"name": "message_id", "type": "uint", "size": 2},
]
REQUEST = [{"name": "oc_ip", "type": "ip4"}, {"name": "command", "type": "uint", "size": 1}]
RESPONSE = [
    {"name": "oc_ip", "type": "ip4"},
    {"name": "command", "type": "uint", "size": 1},
    {"name": "response_code", "type": "uint", "size": 1},
    {"name": "dial_number_length", "type": "uint", "size": 1},
    {"name": "dial_number", "type": "digits", "length_field": "dial_number_length", "length_unit": "digits"},
]


def protocol(header=HEADER, request=REQUEST, response=RESPONSE, order="big", **kw):
    return Protocol(
        Codec.from_config(header, order),
        [MessageSpec("dial_request", 1, Codec.from_config(request, order)),
         MessageSpec("dial_response", 2, Codec.from_config(response, order))],
        **kw,
    )


IDS = {"source_id": 2, "destination_id": 1}
VALUES = {"oc_ip": "10.0.0.5", "command": 1, "response_code": 0, "dial_number": "8783987359"}


# ------------------------------------------------------------------ the messages from the IRS, byte by byte
def test_dial_request_layout():
    data = protocol().build("dial_request", {"oc_ip": "10.0.0.5", "command": 1}, {"source_id": 1, "destination_id": 2})
    assert data == bytes([1, 2, 0, 11, 0, 1]) + bytes([10, 0, 0, 5]) + bytes([1])
    #                      src dst  length  id        OC self IP            command


def test_dial_response_layout():
    data = protocol().build("dial_response", VALUES, IDS)
    assert data == bytes([2, 1, 0, 23, 0, 2]) + bytes([10, 0, 0, 5]) + bytes([1, 0, 10]) + b"8783987359"
    #                      src dst  length  id        OC IP               cmd code len   dial number


def test_a_response_without_a_number():
    data = protocol().build("dial_response", {**VALUES, "dial_number": "", "command": 2}, IDS)
    assert data[-4:] == bytes([5, 2, 0, 0])                     # last IP byte, command 2, code 0, length 0, no digits
    parsed = protocol().parse(data)
    assert parsed.payload["dial_number"] == "" and parsed.payload["dial_number_length"] == 0


def test_the_shipped_config_has_the_irs_values(make_cfg):
    p = Protocol.from_config(make_cfg())
    request = p.build("dial_request", {"oc_ip": "10.0.0.5", "command": 1}, {"source_id": 221, "destination_id": 226})
    assert request == bytes([221, 226, 0, 10, 120]) + bytes([10, 0, 0, 5]) + bytes([1])
    #                        src  dst  length  id=120   OC self IP            command 1 = start
    response = p.build("dial_response", {"oc_ip": "10.0.0.5", "command": 1, "response_code": 1, "dial_number": "8783987359"},
                       {"source_id": 226, "destination_id": 221})
    assert response == bytes([226, 221, 0, 22, 121]) + bytes([10, 0, 0, 5]) + bytes([1, 1, 10]) + bytes([8, 7, 8, 3, 9, 8, 7, 3, 5, 9])
    #                  src  dst  length  id=121   OC IP             ok  ok  digits  number
    assert int.from_bytes(response[2:4], "big") == len(response)                 # Message Length = the entire message
    parsed = p.parse(request)
    assert parsed.name == "dial_request" and parsed.header["source_id"] == 221 and parsed.payload == {"oc_ip": "10.0.0.5", "command": 1}


# ------------------------------------------------------------------ header and payload are separate steps
def test_header_and_payload_are_parsed_one_after_the_other():
    p = protocol()
    data = p.build("dial_response", VALUES, IDS)
    header, payload = p.parse_header(data)
    assert header == {"source_id": 2, "destination_id": 1, "message_length": 23, "message_id": 2}
    assert payload == data[6:]                                    # the header step does not look into the payload
    message = p.parse_payload(header, payload)
    assert message.name == "dial_response" and message.payload["dial_number"] == "8783987359"
    assert message.header is header


def test_the_header_can_change_without_touching_the_payload_layouts():
    wider = [
        {"name": "source_id", "type": "uint", "size": 2},
        {"name": "destination_id", "type": "uint", "size": 2},
        {"name": "message_length", "type": "uint", "size": 4},
        {"name": "message_id", "type": "uint", "size": 4},
        {"name": "sequence", "type": "uint", "size": 1},
    ]
    p = protocol(header=wider)
    data = p.build("dial_response", VALUES, {**IDS, "sequence": 9})
    assert len(data) == 13 + 4 + 3 + 10                                         # 13-byte header, then the payload
    assert p.parse(data).payload == {**VALUES, "dial_number_length": 10}
    assert p.parse(data).header["sequence"] == 9
    assert data[13:] == protocol().build("dial_response", VALUES, IDS)[6:]      # the payload bytes are identical


def test_the_payload_can_change_without_touching_the_header():
    changed = [*RESPONSE[:3], {"name": "dial_number_length", "type": "uint", "size": 2},
               {"name": "dial_number", "type": "digits", "length_field": "dial_number_length", "length_unit": "digits"}]
    a, b = protocol(), protocol(response=changed)
    da, db = a.build("dial_response", VALUES, IDS), b.build("dial_response", VALUES, IDS)
    assert da[:2] == db[:2] and da[4:6] == db[4:6]                 # source, destination and message id are the same
    assert len(db) == len(da) + 1 and b.parse(db).payload["dial_number"] == "8783987359"


def test_byte_order_and_sizes_are_settings():
    p = protocol(order="little")
    data = p.build("dial_response", VALUES, IDS)
    assert data[2:4] == bytes([23, 0]) and data[4:6] == bytes([2, 0])
    assert p.parse(data).header["message_length"] == 23
    four = [{"name": "message_id", "type": "uint", "size": 4, "byte_order": "little"} if f["name"] == "message_id" else f for f in HEADER]
    assert protocol(header=four).build("dial_request", {"oc_ip": "1.2.3.4", "command": 1}, IDS)[4:8] == bytes([1, 0, 0, 0])


# ------------------------------------------------------------------ what Message Length counts
@pytest.mark.parametrize("rule, expected", [("whole_message", 23), ("payload", 17), ("after_length_field", 19)])
def test_length_rules(rule, expected):
    p = protocol(length_counts=rule)
    data = p.build("dial_response", VALUES, IDS)
    assert int.from_bytes(data[2:4], "big") == expected
    assert p.parse(data).payload["dial_number"] == "8783987359"       # and it is read back with the same rule


def test_a_wrong_length_is_handled_as_configured(caplog):
    good = protocol().build("dial_response", VALUES, IDS)
    bad = good[:2] + bytes([0, 99]) + good[4:]
    with pytest.raises(ProtocolError, match="99 bytes long"):
        protocol(on_length_mismatch="reject").parse(bad)
    with caplog.at_level("WARNING"):
        assert protocol(on_length_mismatch="warn").parse(bad).payload["dial_number"] == "8783987359"
    assert "check protocol.length_counts" in caplog.text
    assert protocol(on_length_mismatch="ignore").parse(bad).payload["dial_number"] == "8783987359"


def test_bytes_after_the_stated_end_are_ignored():
    p = protocol(on_length_mismatch="ignore")
    data = p.build("dial_request", {"oc_ip": "10.0.0.5", "command": 1}, IDS) + b"\xde\xad"
    assert p.parse(data).payload == {"oc_ip": "10.0.0.5", "command": 1}


# ------------------------------------------------------------------ dial numbers
@pytest.mark.parametrize("encoding", ["ascii", "bcd", "uint8"])
@pytest.mark.parametrize("number", ["8783987359", "112", "9", "0123456789012", ""])
def test_numbers_round_trip(encoding, number):
    field = {"name": "dial_number", "type": "digits", "length_field": "dial_number_length", "length_unit": "digits", "encoding": encoding}
    p = protocol(response=[*RESPONSE[:4], field])
    parsed = p.parse(p.build("dial_response", {**VALUES, "dial_number": number}, IDS))
    assert parsed.payload["dial_number"] == number and parsed.payload["dial_number_length"] == len(number)


def test_bcd_packs_two_digits_per_byte_and_pads_odd_counts():
    field = {"name": "dial_number", "type": "digits", "length_field": "dial_number_length", "length_unit": "bytes", "encoding": "bcd"}
    p = protocol(response=[*RESPONSE[:4], field])
    data = p.build("dial_response", {**VALUES, "dial_number": "87839"}, IDS)
    assert data[-4:] == bytes([3, 0x87, 0x83, 0x9F])                  # length 3 bytes, then 87 83 9F
    assert p.parse(data).payload["dial_number"] == "87839"


def test_the_length_field_can_count_bytes_or_digits():
    for unit, counted in (("digits", 10), ("bytes", 10)):
        field = {"name": "dial_number", "type": "digits", "length_field": "dial_number_length", "length_unit": unit}
        p = protocol(response=[*RESPONSE[:4], field])
        assert p.parse(p.build("dial_response", VALUES, IDS)).payload["dial_number_length"] == counted


def test_a_fixed_size_number_is_padded():
    field = {"name": "dial_number", "type": "digits", "size": 15}
    p = protocol(response=[*RESPONSE[:3], field])
    data = p.build("dial_response", VALUES, IDS)
    assert len(data) == 6 + 4 + 2 + 15 and p.parse(data).payload["dial_number"] == "8783987359"
    with pytest.raises(ProtocolError, match="do not fit"):
        p.build("dial_response", {**VALUES, "dial_number": "1" * 16}, IDS)


# ------------------------------------------------------------------ errors are clear
def test_bad_values_and_bad_bytes():
    p = protocol()
    with pytest.raises(ProtocolError, match="not a number"):
        p.build("dial_response", {**VALUES, "dial_number": "87x"}, IDS)
    with pytest.raises(ProtocolError, match="cannot encode"):
        p.build("dial_request", {"oc_ip": "10.0.0.5", "command": 300}, IDS)       # does not fit one byte
    with pytest.raises(ProtocolError, match="cannot encode"):
        p.build("dial_request", {"oc_ip": "10.0.0", "command": 1}, IDS)
    with pytest.raises(ProtocolError, match="No value given for field 'command'"):
        p.build("dial_request", {"oc_ip": "10.0.0.5"}, IDS)
    with pytest.raises(ProtocolError, match="No value given for field 'source_id'"):
        p.build("dial_request", {"oc_ip": "10.0.0.5", "command": 1}, {"destination_id": 1})
    with pytest.raises(ProtocolError, match="No message called"):
        p.build("nothing", {}, IDS)


def test_short_and_unknown_messages_are_rejected():
    p = protocol()
    good = p.build("dial_response", VALUES, IDS)
    with pytest.raises(ProtocolError, match="too short.*message_length|too short"):
        p.parse(good[:4])
    with pytest.raises(ProtocolError, match="too short"):
        p.parse_payload(p.parse_header(good)[0], good[6:12])                       # cut off inside the payload
    unknown = good[:4] + bytes([0, 77]) + good[6:]
    header, payload = p.parse_header(unknown)
    assert p.message_name(header["message_id"]) is None
    with pytest.raises(ProtocolError, match="Unknown message id 77"):
        p.parse_payload(header, payload)


def test_a_bad_layout_is_refused_when_the_config_is_read():
    with pytest.raises(ProtocolError, match="used twice"):
        Codec.from_config([{"name": "a", "type": "uint", "size": 1}, {"name": "a", "type": "uint", "size": 1}])
    with pytest.raises(ProtocolError, match="type must be"):
        Codec.from_config([{"name": "a", "type": "float"}])
    with pytest.raises(ProtocolError, match="size of 1 to 8"):
        Codec.from_config([{"name": "a", "type": "uint"}])
    with pytest.raises(ProtocolError, match="earlier uint"):
        Codec.from_config([{"name": "n", "type": "digits", "length_field": "later"}, {"name": "later", "type": "uint", "size": 1}])
    with pytest.raises(ProtocolError, match="must be the last"):
        Codec.from_config([{"name": "n", "type": "digits"}, {"name": "x", "type": "uint", "size": 1}])
    with pytest.raises(ProtocolError, match="Every header field needs a fixed size"):
        protocol(header=[*HEADER, {"name": "tail", "type": "bytes"}])
    with pytest.raises(ProtocolError, match="no field 'message_length'"):
        protocol(header=[f for f in HEADER if f["name"] != "message_length"])
    with pytest.raises(ProtocolError, match="same id"):
        Protocol(Codec.from_config(HEADER), [MessageSpec("a", 1, Codec.from_config(REQUEST)), MessageSpec("b", 1, Codec.from_config(REQUEST))])
    with pytest.raises(ProtocolError, match="length_counts"):
        protocol(length_counts="nonsense")


def test_an_incomplete_protocol_section_gives_a_clear_error(make_cfg):
    cfg = make_cfg()
    cfg._data["protocol"].pop("messages")
    with pytest.raises(ProtocolError, match="protocol: section"):
        Protocol.from_config(cfg)


def test_uint8_digits_are_one_byte_each_with_the_digit_value_and_zero_is_kept():
    field = {"name": "dial_number", "type": "digits", "length_field": "n", "length_unit": "digits", "encoding": "uint8"}
    codec = Codec.from_config([{"name": "n", "type": "uint", "size": 1}, field])
    data = codec.encode({"dial_number": "1090"})
    assert data == bytes([4, 1, 0, 9, 0])
    assert codec.decode(data)[0] == {"n": 4, "dial_number": "1090"}
    with pytest.raises(ProtocolError, match="0-9"):
        codec.decode(bytes([2, 0x31, 0x32]))                        # ASCII bytes are not valid digit values
