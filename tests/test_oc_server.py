"""The OC interface end to end over real UDP: control server, voice server, responses in IRS format."""
import ipaddress
import socket
import time
from pathlib import Path

import numpy as np
import pytest
import yaml

from conftest import FakeTranscriber
from test_live_robustness import ThresholdVAD
from voice.cli import parse_args
from voice.rtp import packetize
from voice.server.app import ServerApp

SETTINGS = yaml.safe_load((Path(__file__).parent / "test_settings.yaml").read_text())
PHRASE = "Dial 8783987359 connect"


def tone(seconds, rate=8000):
    t = np.arange(int(seconds * rate)) / rate
    return (0.4 * np.sin(2 * np.pi * 500 * t)).astype(np.float32)


def wait_for(condition, seconds=6.0):
    end = time.time() + seconds
    while time.time() < end:
        if condition():
            return True
        time.sleep(0.02)
    return False


class RtpSender:
    """A caller whose RTP sequence numbers continue from one burst of speech to the next."""

    def __init__(self, sock, host, port, ssrc=1234):
        self.sock, self.target, self.ssrc, self.seq, self.ts = sock, (host, port), ssrc, 0, 0

    def speak(self, seconds=3.0):
        audio = tone(seconds)
        for packet in packetize(audio, 8000, "pcmu", 0, ssrc=self.ssrc, seq=self.seq, timestamp=self.ts):
            self.sock.sendto(packet, self.target)
            time.sleep(0.0005)
        self.seq += -(-len(audio) // 160)
        self.ts += len(audio)


class Net:
    def __init__(self, host):
        self.host, self.oc_a, self.oc_b = host, SETTINGS["oc_ip_a"], SETTINGS["oc_ip_b"]
        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        probe.bind((self.oc_a, 0))
        self.oc_port = probe.getsockname()[1]
        probe.close()
        self.sockets = []

    def oc_socket(self, ip, port=None):
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.bind((ip, self.oc_port if port is None else port))
        sock.settimeout(6)
        self.sockets.append(sock)
        return sock


@pytest.fixture
def net(test_host):
    n = Net(test_host)
    yield n
    for sock in n.sockets:
        sock.close()


@pytest.fixture
def server(make_cfg, net):
    apps = []

    def start(transcriber, **overrides):
        cfg = make_cfg({
            "server.control.host": net.host, "server.control.port": 0,
            "server.voice.host": net.host, "server.voice.port": 0,
            "server.response.oc_port": net.oc_port,
            "server.response.ack_requests": False,          # most tests look at the dial answers only
            **overrides,
        })
        app = ServerApp(cfg, transcriber, vad_factory=lambda: ThresholdVAD())
        app.start()
        apps.append(app)
        return app, app.protocol

    yield start
    for app in apps:
        app.close()


def request(protocol, oc_ip, command=1, source=221, destination=226):
    return protocol.build("dial_request", {"oc_ip": oc_ip, "command": command},
                          {"source_id": source, "destination_id": destination})


def ask(net, app, protocol, sock, oc_ip, command=1, **kw):
    sock.sendto(request(protocol, oc_ip, command, **kw), (net.host, app.control.port))


def voice_ready(app, sessions=1):
    return wait_for(lambda: app.control.voice_server is not None and app.control.voice_server.session_count() >= sessions)


def get(sock, protocol):
    data, _ = sock.recvfrom(2048)
    return protocol.parse(data), data


def silence(sock, wait=0.8):
    sock.settimeout(wait)
    try:
        sock.recvfrom(2048)
    except socket.timeout:
        return True
    finally:
        sock.settimeout(6)
    return False


# ------------------------------------------------------------------ the main flow
def test_a_request_opens_the_voice_server_and_a_spoken_number_is_answered_in_irs_format(net, server):
    app, protocol = server(FakeTranscriber(PHRASE))
    oc = net.oc_socket(net.oc_a)
    assert app.control.voice_server is None                     # the second server is not open yet
    ask(net, app, protocol, oc, net.oc_a)
    assert voice_ready(app)                                     # ...the request opens it
    RtpSender(oc, net.host, app.control.voice_server.port).speak()

    message, data = get(oc, protocol)
    ip = ipaddress.IPv4Address(net.oc_a).packed
    assert data == bytes([226, 221, 0, 22, 121]) + ip + bytes([1, 1, 10]) + bytes([8, 7, 8, 3, 9, 8, 7, 3, 5, 9])
    #                src  dst  length id    OC IP     command ok, code ok, number length, one byte per digit (value 0-9)
    #                (226 = AI module, 221 = the Source ID the OC sent, 22 = whole message, 121 = response id)
    assert message.name == "dial_response" and message.payload["dial_number"] == "8783987359"
    assert message.header["message_length"] == len(data)


def test_a_spoken_disconnect_is_answered_with_ok_and_no_number(net, server):
    app, protocol = server(FakeTranscriber(script=[PHRASE, "Disconnect"]))
    oc = net.oc_socket(net.oc_a)
    ask(net, app, protocol, oc, net.oc_a)
    assert voice_ready(app)
    caller = RtpSender(oc, net.host, app.control.voice_server.port)
    caller.speak()
    assert get(oc, protocol)[0].payload["dial_number"] == "8783987359"
    caller.speak()
    message, data = get(oc, protocol)
    assert message.payload["command"] == 1 and message.payload["response_code"] == 1      # ok / ok ...
    assert message.payload["dial_number"] == "" and data[-3:] == bytes([1, 1, 0])          # ... with no number


def test_a_number_without_connect_is_answered_after_the_silence_timeout(net, server):
    app, protocol = server(FakeTranscriber("Dial 8783987359"), **{"dial.number_timeout_seconds": 0.3})
    oc = net.oc_socket(net.oc_a)
    ask(net, app, protocol, oc, net.oc_a)
    assert voice_ready(app)
    RtpSender(oc, net.host, app.control.voice_server.port).speak()
    assert get(oc, protocol)[0].payload["dial_number"] == "8783987359"


def test_ids_commands_and_codes_come_from_the_config(net, server):
    app, protocol = server(
        FakeTranscriber(PHRASE),
        **{"protocol.ids.ai_module": 7, "protocol.ids.oc": 9, "server.response.destination_id_from_request": False,
           "protocol.messages.dial_response.id": 300, "protocol.header.fields": [
               {"name": "source_id", "type": "uint", "size": 1}, {"name": "destination_id", "type": "uint", "size": 1},
               {"name": "message_length", "type": "uint", "size": 2}, {"name": "message_id", "type": "uint", "size": 4}],
           "protocol.messages.dial_request.id": 40, "protocol.commands.dial": 11, "protocol.response_codes.dial": 5},
    )
    oc = net.oc_socket(net.oc_a)
    oc.sendto(protocol.build("dial_request", {"oc_ip": net.oc_a, "command": 1}, {"source_id": 44, "destination_id": 7}), (net.host, app.control.port))
    assert voice_ready(app)
    RtpSender(oc, net.host, app.control.voice_server.port).speak()
    message, data = get(oc, protocol)
    assert message.header == {"source_id": 7, "destination_id": 9, "message_length": len(data), "message_id": 300}
    assert message.payload["command"] == 11 and message.payload["response_code"] == 5


# ------------------------------------------------------------------ requests that must not do anything
def test_an_unknown_command_is_answered_with_not_ok(net, server):
    app, protocol = server(FakeTranscriber(PHRASE))
    oc = net.oc_socket(net.oc_a)
    ask(net, app, protocol, oc, net.oc_a, command=9)
    message, data = get(oc, protocol)
    assert message.payload["command"] == 2 and message.payload["response_code"] == 2      # not ok / not ok
    assert message.payload["dial_number"] == "" and message.header["destination_id"] == 221
    assert app.control.voice_server is None                      # nothing was opened


def test_messages_for_another_destination_are_ignored(net, server):
    app, protocol = server(FakeTranscriber(PHRASE))
    oc = net.oc_socket(net.oc_a)
    ask(net, app, protocol, oc, net.oc_a, destination=5)
    assert silence(oc) and app.control.voice_server is None


def test_garbage_is_ignored_and_the_server_keeps_working(net, server):
    app, protocol = server(FakeTranscriber(PHRASE))
    oc = net.oc_socket(net.oc_a)
    for junk in (b"", b"\x01", b"\x01\x02\x00\x0b\x00\x01\x0a", b"\xff" * 40,
                 protocol.build("dial_response", {"oc_ip": "1.2.3.4", "command": 1, "response_code": 0, "dial_number": "1"}, {"source_id": 1, "destination_id": 2})):
        oc.sendto(junk, (net.host, app.control.port))
    assert silence(oc, 0.5) and app.control.voice_server is None
    ask(net, app, protocol, oc, net.oc_a)
    assert voice_ready(app)


def test_audio_from_a_machine_that_made_no_request_is_ignored(net, server):
    app, protocol = server(FakeTranscriber(PHRASE))
    a, b = net.oc_socket(net.oc_a), net.oc_socket(net.oc_b)
    ask(net, app, protocol, a, net.oc_a)
    assert voice_ready(app)
    RtpSender(b, net.host, app.control.voice_server.port).speak()
    assert silence(a) and silence(b)


def test_stop_ends_the_session_and_its_audio_is_no_longer_answered(net, server):
    app, protocol = server(FakeTranscriber(PHRASE))
    oc = net.oc_socket(net.oc_a)
    ask(net, app, protocol, oc, net.oc_a, command=1)
    assert voice_ready(app)
    voice = app.control.voice_server
    ask(net, app, protocol, oc, net.oc_a, command=2)
    assert wait_for(lambda: voice.session_count() == 0)
    RtpSender(oc, net.host, voice.port).speak()
    assert silence(oc)
    ask(net, app, protocol, oc, net.oc_a, command=2)                 # stopping what is not running
    message = get(oc, protocol)[0]
    assert message.payload["command"] == 2 and message.payload["response_code"] == 2


def test_accepted_requests_are_answered_with_ok_when_ack_requests_is_on(net, server):
    app, protocol = server(FakeTranscriber(PHRASE), **{"server.response.ack_requests": True})
    oc = net.oc_socket(net.oc_a)
    ask(net, app, protocol, oc, net.oc_a, command=1)
    message, data = get(oc, protocol)
    assert message.payload["command"] == 1 and message.payload["response_code"] == 1 and message.payload["dial_number"] == ""
    assert voice_ready(app)
    ask(net, app, protocol, oc, net.oc_a, command=2)                  # stop
    message, _ = get(oc, protocol)
    assert message.payload["command"] == 1 and message.payload["response_code"] == 1


def test_no_answer_to_a_good_request_when_ack_requests_is_off(net, server):
    app, protocol = server(FakeTranscriber(PHRASE), **{"server.response.ack_requests": False})
    oc = net.oc_socket(net.oc_a)
    ask(net, app, protocol, oc, net.oc_a)
    assert voice_ready(app) and silence(oc)


def test_a_disconnect_and_a_dialled_number_can_be_given_their_own_values(net, server):
    app, protocol = server(
        FakeTranscriber(script=[PHRASE, "Disconnect"]),
        **{"protocol.commands.disconnect": 7, "protocol.response_codes.disconnect": 9},
    )
    oc = net.oc_socket(net.oc_a)
    ask(net, app, protocol, oc, net.oc_a)
    assert voice_ready(app)
    caller = RtpSender(oc, net.host, app.control.voice_server.port)
    caller.speak()
    assert get(oc, protocol)[0].payload["command"] == 1
    caller.speak()
    message, _ = get(oc, protocol)
    assert message.payload["command"] == 7 and message.payload["response_code"] == 9


# ------------------------------------------------------------------ several OCs at once (the multi-threaded part)
def test_two_ocs_are_served_at_the_same_time_and_answered_separately(net, server):
    app, protocol = server(FakeTranscriber(PHRASE))
    a, b = net.oc_socket(net.oc_a), net.oc_socket(net.oc_b)
    ask(net, app, protocol, a, net.oc_a)
    ask(net, app, protocol, b, net.oc_b)
    assert voice_ready(app, sessions=2)
    port = app.control.voice_server.port
    caller_a, caller_b = RtpSender(a, net.host, port, ssrc=1), RtpSender(b, net.host, port, ssrc=2)
    caller_a.speak(2.0)
    caller_b.speak(2.0)
    message_a, message_b = get(a, protocol)[0], get(b, protocol)[0]
    assert message_a.payload["oc_ip"] == net.oc_a and message_b.payload["oc_ip"] == net.oc_b
    assert message_a.payload["dial_number"] == message_b.payload["dial_number"] == "8783987359"
    assert silence(a, 0.3) and silence(b, 0.3)                      # one answer each, nobody got the other's


def test_each_session_keeps_its_own_unfinished_number(net, server):
    app, protocol = server(FakeTranscriber(script=["Dial 87839", "Dial 11111 connect", "87359 connect"]))
    a, b = net.oc_socket(net.oc_a), net.oc_socket(net.oc_b)
    ask(net, app, protocol, a, net.oc_a)
    ask(net, app, protocol, b, net.oc_b)
    assert voice_ready(app, sessions=2)
    port = app.control.voice_server.port
    ca, cb = RtpSender(a, net.host, port, ssrc=1), RtpSender(b, net.host, port, ssrc=2)
    ca.speak(2.0)                                                    # A: first half of a number
    assert silence(a, 0.4)
    cb.speak(2.0)                                                    # B: a whole other number
    assert get(b, protocol)[0].payload["dial_number"] == "11111"
    ca.speak(2.0)                                                    # A: the rest
    assert get(a, protocol)[0].payload["dial_number"] == "8783987359"


def test_the_voice_server_refuses_more_ocs_than_max_sessions(net, server):
    app, protocol = server(FakeTranscriber(PHRASE), **{"server.voice.max_sessions": 1})
    a, b = net.oc_socket(net.oc_a), net.oc_socket(net.oc_b)
    ask(net, app, protocol, a, net.oc_a)
    assert voice_ready(app)
    ask(net, app, protocol, b, net.oc_b)
    message, _ = get(b, protocol)
    assert message.payload["command"] == 2 and message.payload["response_code"] == 2
    assert app.control.voice_server.session_count() == 1


def test_a_second_request_from_the_same_oc_reuses_its_session(net, server):
    app, protocol = server(FakeTranscriber(PHRASE))
    oc = net.oc_socket(net.oc_a)
    for _ in range(3):
        ask(net, app, protocol, oc, net.oc_a)
    assert voice_ready(app)
    time.sleep(0.3)
    assert app.control.voice_server.session_count() == 1


# ------------------------------------------------------------------ where answers go, and housekeeping
def test_answers_can_go_to_the_address_the_request_came_from(net, server):
    app, protocol = server(FakeTranscriber(PHRASE), **{"server.response.destination": "request_source", "server.response.oc_port": 9})
    oc = net.oc_socket(net.oc_a, port=0)                             # any port: the configured oc_port is not used
    ask(net, app, protocol, oc, net.oc_a)
    assert voice_ready(app)
    RtpSender(oc, net.host, app.control.voice_server.port).speak()
    assert get(oc, protocol)[0].payload["dial_number"] == "8783987359"


def test_audio_from_any_address_can_belong_to_the_newest_session(net, server):
    app, protocol = server(FakeTranscriber(PHRASE), **{"server.voice.audio_matching": "latest_session"})
    a, b = net.oc_socket(net.oc_a), net.oc_socket(net.oc_b)
    ask(net, app, protocol, a, net.oc_a)
    assert voice_ready(app)
    RtpSender(b, net.host, app.control.voice_server.port).speak()    # a phone, not the OC itself
    assert get(a, protocol)[0].payload["oc_ip"] == net.oc_a          # the answer goes to the OC that asked


def test_a_session_without_audio_is_closed(net, server):
    app, protocol = server(FakeTranscriber(PHRASE), **{"server.voice.session_timeout_seconds": 1})
    oc = net.oc_socket(net.oc_a)
    ask(net, app, protocol, oc, net.oc_a)
    assert voice_ready(app)
    assert wait_for(lambda: app.control.voice_server.session_count() == 0, 6)


def test_the_voice_server_closes_when_idle_and_reopens_on_the_next_request(net, server):
    app, protocol = server(FakeTranscriber(PHRASE), **{"server.voice.close_when_idle_seconds": 1})
    oc = net.oc_socket(net.oc_a)
    ask(net, app, protocol, oc, net.oc_a, command=1)
    assert voice_ready(app)
    first = app.control.voice_server
    ask(net, app, protocol, oc, net.oc_a, command=2)
    assert wait_for(lambda: first.closed, 8)
    ask(net, app, protocol, oc, net.oc_a, command=1)
    assert wait_for(lambda: app.control.voice_server is not first and app.control.voice_server.session_count() == 1)
    RtpSender(oc, net.host, app.control.voice_server.port).speak()
    assert get(oc, protocol)[0].payload["dial_number"] == "8783987359"


def test_the_server_command_exists():
    args = parse_args(["server"])
    assert args.project == "server" and args.mode is None
    assert parse_args(["--config", "c.yaml", "server"]).config == "c.yaml"


def test_a_broken_protocol_section_stops_the_server_at_start(make_cfg):
    cfg = make_cfg()
    cfg._data["protocol"]["header"]["fields"] = cfg._data["protocol"]["header"]["fields"][:2]    # no length / id fields
    with pytest.raises(ValueError, match="header has no field"):
        ServerApp(cfg, FakeTranscriber())


# ------------------------------------------------------------------ the real workflow, with the SHIPPED config
# The `server` fixture above switches ack_requests off, which once hid the fact that the shipped config had it on.
# These tests change only the network ports/addresses and leave every protocol setting as shipped.
@pytest.fixture
def shipped_server(make_cfg, net):
    apps = []

    def start(transcriber, **overrides):
        cfg = make_cfg({
            "server.control.host": net.host, "server.control.port": 0,
            "server.voice.host": net.host, "server.voice.port": 0,
            "server.response.oc_port": net.oc_port,
            **overrides,
        })
        app = ServerApp(cfg, transcriber, vad_factory=lambda: ThresholdVAD())
        app.start()
        apps.append(app)
        return app, app.protocol

    yield start
    for app in apps:
        app.close()


def test_shipped_config_start_requests_get_no_answer_then_the_voice_gets_exactly_one_number_answer(net, shipped_server):
    """OC: one start request (it may repeat), then RTP with the number, then ONE response carrying the number."""
    app, protocol = shipped_server(FakeTranscriber(PHRASE))
    oc = net.oc_socket(net.oc_a)
    for _ in range(5):                                           # what the OC did in the field: a burst of requests
        ask(net, app, protocol, oc, net.oc_a)
        time.sleep(0.05)
    assert voice_ready(app)
    assert silence(oc, 0.8), "a start request must not be answered with an empty response"
    assert app.control.voice_server.session_count() == 1

    RtpSender(oc, net.host, app.control.voice_server.port).speak()
    message, data = get(oc, protocol)
    assert message.payload["dial_number"] == "8783987359" and message.payload["command"] == 1
    assert data[-13:] == bytes([1, 1, 10]) + bytes([8, 7, 8, 3, 9, 8, 7, 3, 5, 9])
    assert silence(oc, 0.6), "exactly one response per dialled number"


def test_shipped_config_a_repeated_start_request_does_not_forget_a_half_heard_number(net, shipped_server):
    app, protocol = shipped_server(FakeTranscriber(script=["Dial 87839", "87359 connect"]))
    oc = net.oc_socket(net.oc_a)
    ask(net, app, protocol, oc, net.oc_a)
    assert voice_ready(app)
    caller = RtpSender(oc, net.host, app.control.voice_server.port)
    caller.speak(2.0)                                            # first half of the number
    assert silence(oc, 0.4)
    ask(net, app, protocol, oc, net.oc_a)                        # the OC repeats its request in the middle of the call
    time.sleep(0.2)
    caller.speak(2.0)                                            # the rest
    assert get(oc, protocol)[0].payload["dial_number"] == "8783987359"


def test_shipped_config_the_voice_may_start_long_after_the_one_request(net, shipped_server):
    """The OC asks once; with no audio for a while the session must still be there (no idle timeout by default)."""
    app, protocol = shipped_server(FakeTranscriber(PHRASE))
    oc = net.oc_socket(net.oc_a)
    ask(net, app, protocol, oc, net.oc_a)
    assert voice_ready(app)
    time.sleep(2.5)                                              # the receiver sweeps once a second
    assert app.control.voice_server.session_count() == 1
    RtpSender(oc, net.host, app.control.voice_server.port).speak()
    assert get(oc, protocol)[0].payload["dial_number"] == "8783987359"


def test_a_request_that_is_not_a_retry_still_forgets_a_half_heard_number(net, shipped_server):
    app, protocol = shipped_server(FakeTranscriber(script=["Dial 87839", "87359 connect"]),
                                   **{"server.control.duplicate_request_seconds": 0})
    oc = net.oc_socket(net.oc_a)
    ask(net, app, protocol, oc, net.oc_a)
    assert voice_ready(app)
    caller = RtpSender(oc, net.host, app.control.voice_server.port)
    caller.speak(2.0)
    ask(net, app, protocol, oc, net.oc_a)                        # a genuinely new request: a new call starts
    time.sleep(0.2)
    caller.speak(2.0)
    assert silence(oc, 0.8)                                      # "87359" alone is not a number to dial


def test_disconnect_answer_can_be_switched_off(net, shipped_server):
    app, protocol = shipped_server(FakeTranscriber(script=[PHRASE, "Disconnect"]),
                                   **{"server.response.send_disconnect": False})
    oc = net.oc_socket(net.oc_a)
    ask(net, app, protocol, oc, net.oc_a)
    assert voice_ready(app)
    caller = RtpSender(oc, net.host, app.control.voice_server.port)
    caller.speak()
    assert get(oc, protocol)[0].payload["dial_number"] == "8783987359"
    caller.speak()
    assert silence(oc, 0.8)


def test_the_responder_never_sends_an_empty_or_non_numeric_dial_response(make_cfg, net):
    from voice.protocol import Protocol
    from voice.server.responder import OcContext, ResponseSender
    cfg = make_cfg({"server.response.oc_port": net.oc_port})
    responder = ResponseSender(cfg, Protocol.from_config(cfg))
    ctx = OcContext(oc_ip=net.oc_a, request_addr=(net.oc_a, 1234), request_header={"source_id": 221})
    receiver = net.oc_socket(net.oc_a)
    for bad in ("", "12ab", "+9187", "٣٤٥"):
        assert responder.send_dial(ctx, bad) == b""
    assert silence(receiver, 0.4)
    responder.close()


def test_the_shipped_settings_do_not_answer_requests_and_have_no_idle_timeout(make_cfg):
    cfg = make_cfg()
    assert cfg.get("server.response.ack_requests") is False
    assert cfg.get("server.voice.session_timeout_seconds") == 0


# ------------------------------------------------------------------ what the terminal shows, and the checks on what is sent
def test_the_terminal_shows_the_spoken_number_the_opcodes_and_the_sent_bytes(net, shipped_server, caplog):
    import logging
    caplog.set_level(logging.INFO)
    app, protocol = shipped_server(FakeTranscriber("Dial 12345 connect"))
    oc = net.oc_socket(net.oc_a)
    ask(net, app, protocol, oc, net.oc_a, command=1)
    assert voice_ready(app)
    RtpSender(oc, net.host, app.control.voice_server.port).speak()
    message, data = get(oc, protocol)
    ask(net, app, protocol, oc, net.oc_a, command=2)
    assert wait_for(lambda: app.control.voice_server.session_count() == 0)
    time.sleep(0.2)
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert f"[OC {net.oc_a}] START request  (command 01)" in text
    assert f"[OC {net.oc_a}] STOP request  (command 02)" in text
    assert 'Heard: "Dial 12345 connect"' in text
    assert "DIAL NUMBER 12345" in text
    assert "dial_number_length=05 (1 byte)" in text and data.hex(" ") in text
    assert "1 audio packets" not in text and "1 number(s) sent" in text


def test_dial_number_length_is_one_byte_in_front_of_the_number(net, shipped_server):
    app, protocol = shipped_server(FakeTranscriber("Dial 12345 connect"))
    oc = net.oc_socket(net.oc_a)
    ask(net, app, protocol, oc, net.oc_a)
    assert voice_ready(app)
    RtpSender(oc, net.host, app.control.voice_server.port).speak()
    _, data = get(oc, protocol)
    assert data[-6:] == bytes([5, 1, 2, 3, 4, 5])                  # one length byte, then one byte per digit (value, not ASCII)
    assert data[2:4] == len(data).to_bytes(2, "big")               # Message Length = whole message


def test_an_unknown_command_is_logged_with_the_expected_opcodes(net, shipped_server, caplog):
    import logging
    caplog.set_level(logging.INFO)
    app, protocol = shipped_server(FakeTranscriber(PHRASE))
    oc = net.oc_socket(net.oc_a)
    ask(net, app, protocol, oc, net.oc_a, command=5)
    get(oc, protocol)
    assert "Unknown command 05: expected 01 (start) or 02 (stop)" in "\n".join(r.getMessage() for r in caplog.records)


def test_a_session_that_never_received_audio_says_so_when_it_ends(net, shipped_server, caplog):
    import logging
    caplog.set_level(logging.INFO)
    app, protocol = shipped_server(FakeTranscriber(PHRASE))
    oc = net.oc_socket(net.oc_a)
    ask(net, app, protocol, oc, net.oc_a, command=1)
    assert voice_ready(app)
    ask(net, app, protocol, oc, net.oc_a, command=2)
    assert wait_for(lambda: app.control.voice_server.session_count() == 0)
    time.sleep(0.2)
    assert "NO audio packets were received" in "\n".join(r.getMessage() for r in caplog.records)


def test_a_session_with_no_audio_is_warned_about_with_the_command_to_find_out_why(net, shipped_server, caplog):
    import logging
    caplog.set_level(logging.INFO)
    app, protocol = shipped_server(FakeTranscriber(PHRASE), **{"server.voice.no_audio_warning_seconds": 1})
    oc = net.oc_socket(net.oc_a)
    ask(net, app, protocol, oc, net.oc_a)
    assert voice_ready(app)
    assert wait_for(lambda: any("NO audio has reached UDP port" in r.getMessage() for r in caplog.records), 5)
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert f"tcpdump -ni any 'udp and src host {net.oc_a}'" in text
    assert sum("NO audio has reached" in r.getMessage() for r in caplog.records) == 1     # once, not every second


def test_a_port_already_used_by_another_program_is_an_error_not_a_silent_share(test_host):
    from voice.rtp import open_udp_listener
    first = open_udp_listener(test_host, 0)
    try:
        with pytest.raises(ValueError, match="Cannot listen on UDP"):
            open_udp_listener(test_host, first.getsockname()[1])
    finally:
        first.close()


def test_each_digit_is_sent_as_one_byte_holding_its_value_not_its_ascii_code(net, shipped_server):
    app, protocol = shipped_server(FakeTranscriber("Dial 1234567 connect"))
    oc = net.oc_socket(net.oc_a)
    ask(net, app, protocol, oc, net.oc_a)
    assert voice_ready(app)
    RtpSender(oc, net.host, app.control.voice_server.port).speak()
    message, data = get(oc, protocol)
    assert data[-8:] == bytes([7, 1, 2, 3, 4, 5, 6, 7])            # 1 is 01 (not 31), 7 is 07 (not 37)
    assert message.payload["dial_number"] == "1234567" and len(data) == 19
    assert data[2:4] == (19).to_bytes(2, "big")


def test_the_digit_encoding_can_be_switched_back_to_ascii_in_the_config(net, shipped_server):
    fields = [{"name": "oc_ip", "type": "ip4"}, {"name": "command", "type": "uint", "size": 1},
              {"name": "response_code", "type": "uint", "size": 1}, {"name": "dial_number_length", "type": "uint", "size": 1},
              {"name": "dial_number", "type": "digits", "length_field": "dial_number_length", "encoding": "ascii", "length_unit": "digits"}]
    app, protocol = shipped_server(FakeTranscriber("Dial 12 345 connect"), **{"protocol.messages.dial_response.fields": fields})
    oc = net.oc_socket(net.oc_a)
    ask(net, app, protocol, oc, net.oc_a)
    assert voice_ready(app)
    RtpSender(oc, net.host, app.control.voice_server.port).speak()
    _, data = get(oc, protocol)
    assert data[-6:] == bytes([5]) + b"12345"
