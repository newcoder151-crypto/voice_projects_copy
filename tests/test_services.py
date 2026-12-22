import json
import socket
import threading
import time

import numpy as np
import pytest

from conftest import FakeTranscriber
from voice.dial.service import DialService
from voice.files import ProcessedState, list_audio_files, watch_directory
from voice.models import Segment, Utterance
from voice.transcribe.service import TranscribeService


def utt(seconds=4.0, start=0.0):
    return Utterance(np.zeros(int(16000 * seconds), dtype=np.float32), start, start + seconds)


@pytest.fixture
def dial(make_cfg, receiver):
    """Builds a DialService that sends to the test receiver. Returns (build, receiver socket)."""
    sock, host, port = receiver
    services = []

    def build(transcriber, **overrides):
        cfg = make_cfg({"dial.udp.host": host, "dial.udp.port": port, **overrides})
        service = DialService(cfg, transcriber)
        services.append(service)
        return service

    yield build, sock
    for service in services:
        service.close()


def drain(sock, wait=0.3):
    """All datagrams that arrive within `wait` seconds."""
    sock.settimeout(wait)
    messages = []
    try:
        while True:
            messages.append(sock.recvfrom(1024)[0])
    except socket.timeout:
        return messages


def test_dial_file_sends_opcode_01_and_the_number(dial):
    build, sock = dial
    transcriber = FakeTranscriber("Dial 8783987359 connect")
    service = build(transcriber)
    assert service.process_file("call.wav") == ["018783987359"]
    assert drain(sock) == [b"018783987359"]
    assert transcriber.calls[0][2:] == ("en", "dial")     # English, and the dial filter profile


def test_connect_is_optional_in_a_file(dial):
    build, sock = dial
    service = build(FakeTranscriber("Dial 8783987359"))
    assert service.process_file("call.wav") == ["018783987359"]


def test_live_number_in_pieces_with_connect(dial):
    build, sock = dial
    service = build(FakeTranscriber(script=["Dial 87839", "87359 connect"]))
    assert service.handle_utterance(utt()) == []
    assert service.handle_utterance(utt(start=5)) == ["018783987359"]
    assert drain(sock) == [b"018783987359"]


def test_live_number_without_connect_is_sent_after_the_silence_timeout(dial):
    build, sock = dial
    service = build(FakeTranscriber("Dial 8783987359"), **{"dial.number_timeout_seconds": 0.2})
    assert service.handle_utterance(utt()) == []          # nothing yet
    assert drain(sock, wait=1.5) == [b"018783987359"]     # the timer finished the number


def test_disconnect_sends_opcode_02(dial):
    build, sock = dial
    service = build(FakeTranscriber("Disconnect"))
    assert service.handle_utterance(utt()) == ["02"]
    assert drain(sock) == [b"02"]


def test_dial_then_disconnect_then_the_same_number_again(dial):
    build, sock = dial
    service = build(FakeTranscriber(script=["Dial 8783987359 connect", "Disconnect", "Dial 8783987359 connect"]))
    for n in range(3):
        service.handle_utterance(utt(start=n * 5))
    assert drain(sock) == [b"018783987359", b"02", b"018783987359"]   # the redial is not treated as a duplicate


def test_the_same_number_twice_in_a_row_is_sent_once(dial):
    build, sock = dial
    service = build(FakeTranscriber("Dial 8783987359 connect"))
    service.handle_utterance(utt())
    service.handle_utterance(utt(start=5))
    assert drain(sock) == [b"018783987359"]


def test_noise_hallucinations_never_dial(dial):
    """What Whisper invented from silence and noise on a phone line must not do anything."""
    build, sock = dial
    invented = ["Look look look!", "Thanks for watching!", "Good morning.", "Good night.",
                "Dial the number and tell them that you are not in touch. Dial the number and tell them that you are not in touch.",
                "Thank you."]
    service = build(FakeTranscriber(script=invented))
    for n in range(len(invented)):
        assert service.handle_utterance(utt(start=n * 5)) == []
    assert drain(sock) == []


def test_counting_noise_is_not_a_number(dial):
    build, sock = dial
    # "1, 2, 3, 4, 5, 6, 7, 8" without a dial command, and with one but spoken impossibly fast
    service = build(FakeTranscriber(script=[
        "1, 2, 3, 4, 5, 6, 7, 8",
        [Segment(0.0, 1.0, "Dial 1 2 3 4 5 6 7 8 connect", 0.9, "en")],
    ]))
    service.handle_utterance(utt())
    service.handle_utterance(utt(start=5))
    assert drain(sock) == []


def test_a_doubtful_dial_command_is_ignored(dial):
    build, sock = dial
    service = build(FakeTranscriber("Dial 8783987359 connect", confidence=0.3))
    assert service.handle_utterance(utt()) == []
    assert drain(sock) == []


def test_closing_does_not_send_an_unfinished_number_when_send_pending_on_stop_is_off(dial):
    build, sock = dial
    service = build(FakeTranscriber("Dial 8783987359"), **{"dial.number_timeout_seconds": 5, "dial.send_pending_on_stop": False})
    service.handle_utterance(utt())
    service.close()
    assert drain(sock, wait=0.8) == []


def test_a_number_without_connect_is_sent_when_the_stop_comes_before_the_silence_timeout(dial):
    build, sock = dial
    service = build(FakeTranscriber("Dial 8783987359"), **{"dial.number_timeout_seconds": 5})
    service.handle_utterance(utt())
    assert drain(sock, wait=0.3) == []          # still waiting for connect / the silence timeout
    service.close()                             # the STOP request
    assert drain(sock, wait=0.5) == [b"018783987359"]


def test_opcodes_and_templates_come_from_the_config(dial):
    build, sock = dial
    service = build(
        FakeTranscriber(script=["Dial 8783987359 connect", "Disconnect"]),
        **{"dial.opcodes.dial": "A1", "dial.opcodes.disconnect": "B2",
           "dial.udp.dial_template": "{opcode}:{number}", "dial.udp.disconnect_template": "{opcode}!"},
    )
    service.handle_utterance(utt())
    service.handle_utterance(utt(start=5))
    assert drain(sock) == [b"A1:8783987359", b"B2!"]


def test_transcribe_file_writes_txt_and_json(make_cfg, tmp_path):
    cfg = make_cfg()
    service = TranscribeService(cfg, FakeTranscriber("hello world"))
    txt, js = service.process_file(tmp_path / "meeting.mp3")
    assert txt.read_text().strip() == "[00:00:00.000 --> 00:00:02.500] hello world"
    doc = json.loads(js.read_text())
    assert doc["source"] == "meeting.mp3" and doc["text"] == "hello world"
    assert doc["segments"][0]["end"] == 2.5 and doc["language"] == "en"


def test_transcribe_live_session_appends(make_cfg):
    cfg = make_cfg({"transcribe.timestamps_in_txt": False})
    service = TranscribeService(cfg, FakeTranscriber("good morning"))
    service.handle_utterance(Utterance(np.zeros(16000, dtype=np.float32), 10.0, 11.0))
    service.handle_utterance(Utterance(np.zeros(16000, dtype=np.float32), 20.0, 21.0))
    session = service._session
    service.close()
    assert session.txt_path.read_text() == "good morning\ngood morning\n"
    lines = [json.loads(l) for l in session.jsonl_path.read_text().splitlines()]
    assert [l["start"] for l in lines] == [10.0, 20.0]


def test_watcher_processes_once_and_retries_failures(tmp_path):
    import os, time
    inbox = tmp_path / "in"
    inbox.mkdir()
    good, bad = inbox / "a.wav", inbox / "b.mp3"
    for f in (good, bad, inbox / "notes.txt"):
        f.write_bytes(b"x")
        os.utime(f, (time.time() - 60,) * 2)
    state = ProcessedState(tmp_path / "state" / "p.json")
    stop = threading.Event()
    calls = []

    def handler(path):
        calls.append(path.name)
        if path.name == "b.mp3":
            raise RuntimeError("bad audio")
        if calls.count("a.wav") >= 1 and calls.count("b.mp3") >= 2:
            stop.set()

    def run():
        watch_directory(inbox, [".wav", ".mp3"], state, handler, 0.01, 0, 2, stop)

    t = threading.Thread(target=run)
    t.start()
    time.sleep(0.5)
    stop.set()
    t.join(2)
    assert calls.count("a.wav") == 1          # done once, never repeated
    assert calls.count("b.mp3") == 2          # retried up to max_retries then skipped
    assert "notes.txt" not in calls
    assert ProcessedState(tmp_path / "state" / "p.json").is_done(good)
    assert [p.name for p in list_audio_files(inbox, [".wav"])] == ["a.wav"]
