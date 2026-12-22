"""The digit thread (dial.digits): every digit leaves the moment it is recognised, as its own message, next to the
usual whole-number message. Nothing waits for "connect"."""
import socket
import threading
import time

import numpy as np

from conftest import FakeTranscriber
from test_oc_server import RtpSender, ask, get, net, server, voice_ready  # noqa: F401  (fixtures)
from test_dial_session import Clock, make
from tests.test_live import EnergyVAD, FRAME, silence, tone
from voice.asr_sherpa import SherpaStream
from voice.dial.service import DialService
from voice.live import LiveSegmenter, StreamingLiveSegmenter, run_live
from voice.models import Segment, Utterance


def digits(actions):
    return [a.number for a in actions if a.kind == "digit"]


# ---------------------------------------------------------------- the protocol
def test_every_digit_is_its_own_action_and_connect_sends_nothing():
    s = make(Clock(), send_each_digit=True)
    actions = s.feed("Dial 8 7 8 connect")
    assert [(a.kind, a.number) for a in actions] == [("digit", "8"), ("digit", "7"), ("digit", "8")]
    assert not s.collecting                                 # connect only ended the number


def test_connect_is_optional_and_the_digits_do_not_wait_for_the_silence_timeout():
    clock = Clock()
    s = make(clock, send_each_digit=True)
    assert digits(s.feed("Dial 5 5")) == ["5", "5"]         # sent at once, no connect, no waiting
    clock.now = 10
    assert s.tick() == [] and s.flush() == []              # the silence timeout has nothing left to send


def test_digits_arriving_in_pieces_are_sent_as_they_come():
    s = make(Clock(), send_each_digit=True)
    assert digits(s.feed("Dial 8 7")) == ["8", "7"]
    assert digits(s.feed("9 4 connect")) == ["9", "4"]


def test_a_number_written_as_one_token_and_double_are_split_into_digits():
    s = make(Clock(), send_each_digit=True)
    assert digits(s.feed("dial 8783987359")) == list("8783987359")
    s = make(Clock(), send_each_digit=True)
    assert digits(s.feed("dial double five six")) == ["5", "5", "6"]


def test_digits_without_dial_are_still_ignored_and_disconnect_still_works():
    s = make(Clock(), send_each_digit=True)
    assert s.feed("1 2 3 4") == []
    s.feed("dial 1 2")
    actions = s.feed("disconnect")
    assert [a.kind for a in actions] == ["disconnect"] and not s.collecting


def test_digits_after_another_word_are_not_sent():
    s = make(Clock(), send_each_digit=True)
    assert digits(s.feed("dial 1 2 3 hello 4 5")) == ["1", "2", "3"]


def test_no_more_than_max_digits_are_sent():
    s = make(Clock(), send_each_digit=True, max_digits=4)
    assert digits(s.feed("dial 1 2 3 4 5 6 7")) == ["1", "2", "3", "4"]


def test_send_after_digits_ends_the_number_but_all_digits_were_already_sent():
    s = make(Clock(), send_each_digit=True, send_after_digits=3)
    assert digits(s.feed("dial 1 2 3 4 5")) == ["1", "2", "3"]


# ---------------------------------------------------------------- UDP (dial live / file)
def drain(sock, wait=0.3):
    sock.settimeout(wait)
    out = []
    try:
        while True:
            out.append(sock.recvfrom(1024)[0])
    except socket.timeout:
        return out


DIGITS_ON = {"dial.digits.enabled": True}


def test_udp_keeps_the_whole_number_message_and_also_sends_every_digit_on_its_own(make_cfg, receiver):
    sock, host, port = receiver
    cfg = make_cfg({"dial.udp.host": host, "dial.udp.port": port, **DIGITS_ON})
    service = DialService(cfg, FakeTranscriber("Dial 5 5 7 connect"))
    try:
        assert service.process_file("call.wav") == ["01557"]          # the usual message, unchanged
        assert service.wait_digits()
        messages = drain(sock)
        assert b"01557" in messages
        assert [m for m in messages if m != b"01557"] == [b"015", b"015", b"017"]   # in order; 5 twice is not a duplicate
    finally:
        service.close()


def test_digits_can_be_switched_off(make_cfg, receiver):
    sock, host, port = receiver
    cfg = make_cfg({"dial.udp.host": host, "dial.udp.port": port, "dial.digits.enabled": False})
    service = DialService(cfg, FakeTranscriber("Dial 5 5 7 connect"))
    try:
        service.process_file("call.wav")
        assert drain(sock) == [b"01557"]
    finally:
        service.close()


def test_digit_opcode_and_template_come_from_the_config(make_cfg, receiver):
    sock, host, port = receiver
    cfg = make_cfg({"dial.udp.host": host, "dial.udp.port": port, **DIGITS_ON,
                    "dial.opcodes.digit": "09", "dial.udp.digit_template": "{opcode}-{digit}"})
    service = DialService(cfg, FakeTranscriber("Dial 4 2 connect"))
    try:
        service.process_file("call.wav")
        service.wait_digits()
        assert [m for m in drain(sock) if m != b"0142"] == [b"09-4", b"09-2"]
    finally:
        service.close()


def test_the_whole_number_always_goes_out_after_its_digits(make_cfg):
    class SlowDigits(Recorder):
        def digit(self, digit, reason):
            time.sleep(0.05)                                     # the digit thread is slower than the number
            return super().digit(digit, reason)

    for text in ("Dial 1 2 3 connect", "Dial 1 2 3"):             # with connect, and ended by the silence timer
        out = SlowDigits()
        service = DialService(make_cfg({**DIGITS_ON, "dial.number_timeout_seconds": 0.2}), FakeTranscriber(text), output=out)
        try:
            service.process_file("call.wav")
            time.sleep(0.5)
            assert out.sent == [("digit", "1"), ("digit", "2"), ("digit", "3"), ("dial", "123")]
        finally:
            service.close()


def test_a_stuck_digit_send_delays_the_whole_number_only_up_to_max_wait_seconds(make_cfg):
    release = threading.Event()

    class Stuck(Recorder):
        def digit(self, digit, reason):
            release.wait(3)
            return super().digit(digit, reason)

    out = Stuck()
    service = DialService(make_cfg({**DIGITS_ON, "dial.digits.max_wait_seconds": 0.3}), FakeTranscriber("Dial 1 2 3 connect"), output=out)
    try:
        started = time.monotonic()
        assert service.process_file("call.wav") == ["123"]
        assert 0.25 < time.monotonic() - started < 2.0           # waited a little, then sent the number anyway
        assert ("dial", "123") in out.sent
    finally:
        release.set()
        service.close()


# ---------------------------------------------------------------- digits while the phrase is still being spoken
class Recorder:
    def __init__(self):
        self.sent = []

    def dial(self, number, reason):
        self.sent.append(("dial", number))
        return number

    def digit(self, digit, reason):
        self.sent.append(("digit", digit))
        return digit

    def disconnect(self, reason):
        self.sent.append(("disconnect",))
        return "dc"

    def close(self):
        pass


def digits_sent(out):
    return [v for k, v in out.sent if k == "digit"]


class FinishingEngine:
    def __init__(self, text):
        self.text = text

    def finish(self, stream, offset=0.0, audio_seconds=None, marks=None):
        return [Segment(offset, offset + 2.0, self.text, 0.9, "en")]


def audio(seconds=2.0):
    return np.zeros(int(16000 * seconds), np.float32)


def test_interim_decodes_send_a_digit_once_two_decodes_agree_and_the_end_sends_the_rest(make_cfg):
    out = Recorder()
    script = ["Dial 5", "Dial 5 5 6", "Dial 5 5 6 7 8", "Dial 5 5 6 7 8 connect"]
    service = DialService(make_cfg(DIGITS_ON), FakeTranscriber(script=script), output=out)
    try:
        service.handle_interim(1, audio())
        service.wait_digits()
        assert digits_sent(out) == []                           # one decode is not enough
        service.handle_interim(1, audio())                      # "dial 5" agrees with the decode before it
        service.wait_digits()
        assert digits_sent(out) == ["5"]
        service.handle_interim(1, audio())                      # "dial 5 5 6" agrees, "7 8" is new
        service.wait_digits()
        assert digits_sent(out) == ["5", "5", "6"]
        service.handle_utterance(Utterance(audio=audio(), start=0.0, end=2.0, phrase=1))   # the end of the phrase
        service.wait_digits()
        assert digits_sent(out) == list("55678")                # only 7 and 8 were added; nothing twice
        assert ("dial", "55678") in out.sent                    # and the whole number went out as before
    finally:
        service.close()


def test_a_wrong_early_word_is_not_sent_because_two_decodes_did_not_agree(make_cfg):
    out = Recorder()
    script = ["Dial 9 1", "Dial 5 5", "Dial 5 5 7"]
    service = DialService(make_cfg(DIGITS_ON), FakeTranscriber(script=script), output=out)
    try:
        for _ in range(3):
            service.handle_interim(1, audio())
        service.wait_digits()
        assert digits_sent(out) == ["5", "5"]                   # the 9 1 of the first decode never left
    finally:
        service.close()


def test_a_doubtful_interim_decode_is_ignored(make_cfg):
    out = Recorder()
    service = DialService(make_cfg(DIGITS_ON), FakeTranscriber("Dial 5 5 5", confidence=0.1), output=out)
    try:
        for _ in range(3):
            service.handle_interim(1, audio())
        service.wait_digits()
        assert digits_sent(out) == []
    finally:
        service.close()


def test_an_interim_decode_that_finishes_after_the_phrase_ended_is_dropped(make_cfg):
    out = Recorder()
    service = DialService(make_cfg(DIGITS_ON), FakeTranscriber("Dial 5 5 5 connect"), output=out)
    try:
        service.handle_utterance(Utterance(audio=audio(), start=0.0, end=2.0, phrase=1))
        service.handle_interim(1, audio())
        service.handle_interim(1, audio())
        service.wait_digits()
        assert digits_sent(out) == ["5", "5", "5"]              # from the end of the phrase only
    finally:
        service.close()


def test_short_audio_is_not_decoded_for_interim_digits(make_cfg):
    transcriber = FakeTranscriber("Dial 5 5 5")
    service = DialService(make_cfg(DIGITS_ON), transcriber, output=Recorder())
    try:
        service.handle_interim(1, audio(0.3))
        assert transcriber.calls == []
    finally:
        service.close()


def test_the_interim_hook_is_for_whisper_only_and_can_be_turned_off(make_cfg):
    on = DialService(make_cfg(DIGITS_ON), FakeTranscriber(), output=Recorder())
    off = DialService(make_cfg({**DIGITS_ON, "dial.digits.interim_seconds": 0}), FakeTranscriber(), output=Recorder())
    disabled = DialService(make_cfg({"dial.digits.enabled": False}), FakeTranscriber(), output=Recorder())
    try:
        assert on.interim_hook() == (on.handle_interim, 0.4)
        assert off.interim_hook() is None and disabled.interim_hook() is None
    finally:
        for service in (on, off, disabled):
            service.close()


def test_the_live_loop_calls_the_interim_hook_while_a_phrase_is_spoken():
    seen = []
    seg = LiveSegmenter(vad=EnergyVAD(), sample_rate=16000, frame_samples=FRAME, pre_roll_ms=64, min_speech_ms=100,
                        max_utterance_sec=20, trailing_silence_ms=160)

    class Source:
        def frames(self):
            for frame in silence(4) + tone(10):
                yield frame
                time.sleep(0.01)

        def close(self):
            pass

    run_live(Source(), seg, lambda u: None, threading.Event(), interim=(lambda phrase, audio: seen.append((phrase, len(audio))), 0.03))
    assert seen and all(phrase == 1 for phrase, _ in seen)
    assert seen == sorted(seen, key=lambda x: x[1])         # the audio grows from one look to the next


def test_the_end_of_a_phrase_carries_its_number(make_cfg):
    seg = LiveSegmenter(vad=EnergyVAD(), sample_rate=16000, frame_samples=FRAME, pre_roll_ms=64, min_speech_ms=100,
                        max_utterance_sec=20, trailing_silence_ms=160)
    out = []
    for frame in silence(4) + tone(8) + silence(8) + tone(8) + silence(8):
        out += seg.feed(frame)
    assert [u.phrase for u in out] == [1, 2]


# ---------------------------------------------------------------- streaming recogniser (sherpa) keeps working too
def test_partial_text_sends_the_stable_digits_at_once_and_the_end_of_the_phrase_only_the_rest(make_cfg):
    out = Recorder()
    service = DialService(make_cfg(DIGITS_ON), FinishingEngine("DIAL FIVE FIVE SIX SEVEN"), output=out)
    stream = SherpaStream(handle=object())
    try:
        service.handle_partial(stream, "DIAL FIVE")             # the last word may still change: held back
        service.wait_digits()
        assert digits_sent(out) == []
        service.handle_partial(stream, "DIAL FIVE FIVE SI")     # "five five" are certain, "si" is not
        service.wait_digits()
        assert digits_sent(out) == ["5", "5"]
        service.handle_utterance(Utterance(audio=audio(), start=0.0, end=2.0, stream=stream))
        service.wait_digits()
        assert digits_sent(out) == list("5567")
    finally:
        service.close()


class PartialEngine:
    streaming = True

    def __init__(self):
        self.text = ""

    def begin(self):
        return SherpaStream(handle=object())

    def feed(self, stream, audio):
        return True

    def partial_text(self, stream):
        return self.text

    def discard(self, stream):
        pass


def test_the_segmenter_reports_the_text_so_far_while_the_phrase_is_still_being_spoken():
    engine, heard = PartialEngine(), []
    seg = StreamingLiveSegmenter(vad=EnergyVAD(), sample_rate=16000, frame_samples=FRAME, pre_roll_ms=64,
                                 min_speech_ms=100, max_utterance_sec=20, trailing_silence_ms=160, engine=engine,
                                 on_partial=lambda stream, text: heard.append(text))
    engine.text = "DIAL ONE TWO"
    for frame in silence(4) + tone(10):
        seg.feed(frame)
    assert seg.speaking and heard and heard[-1] == "DIAL ONE TWO"


def test_an_error_in_the_partial_handler_does_not_stop_the_audio():
    engine = PartialEngine()
    engine.text = "x"

    def boom(stream, text):
        raise RuntimeError("boom")

    seg = StreamingLiveSegmenter(vad=EnergyVAD(), sample_rate=16000, frame_samples=FRAME, pre_roll_ms=64,
                                 min_speech_ms=100, max_utterance_sec=20, trailing_silence_ms=160, engine=engine,
                                 on_partial=boom)
    for frame in silence(4) + tone(10) + silence(8):
        seg.feed(frame)


# ---------------------------------------------------------------- OC server: the usual response plus one response per digit
def test_the_oc_gets_the_whole_number_and_one_response_per_digit(net, server):  # noqa: F811
    app, protocol = server(FakeTranscriber("Dial 5 5 7 connect"), **DIGITS_ON)
    oc = net.oc_socket(net.oc_a)
    ask(net, app, protocol, oc, net.oc_a)
    assert voice_ready(app)
    RtpSender(oc, net.host, app.control.voice_server.port).speak()
    answers = [get(oc, protocol)[0].payload["dial_number"] for _ in range(4)]
    assert answers[-1] == "557" and answers.count("557") == 1          # the usual response, once, AFTER the digits
    assert [a for a in answers if a != "557"] == ["5", "5", "7"]       # and the digits, in order, the repeated 5 included


# ---------------------------------------------------------------- regressions
def test_interim_words_split_differently_from_the_final_text_do_not_lose_digits(make_cfg):
    out = Recorder()
    script = ["Dial 8 7", "Dial 8 7 8 3 9", "Dial 8 7 8 3 9 8 7 3 5 9", "Dial 8783987359"]
    service = DialService(make_cfg(DIGITS_ON), FakeTranscriber(script=script), output=out)
    try:
        for _ in range(3):
            service.handle_interim(1, audio())
        service.handle_utterance(Utterance(audio=audio(), start=0.0, end=2.0, phrase=1))   # the final writes one big number
        service.wait_digits()
        assert digits_sent(out) == list("8783987359")
    finally:
        service.close()


def test_a_failing_digit_path_never_stops_the_whole_number_or_its_timer(make_cfg):
    out = Recorder()
    service = DialService(make_cfg({**DIGITS_ON, "dial.number_timeout_seconds": 0.3}), FakeTranscriber("Dial 5 5 7"), output=out)
    service._digit_session.feed_tokens = lambda *a, **k: 1 / 0
    try:
        service.handle_utterance(Utterance(audio=audio(), start=0.0, end=2.0, phrase=1))
        time.sleep(0.8)
        assert ("dial", "557") in out.sent                      # sent by the silence timer
    finally:
        service.close()


def test_stop_before_the_silence_timeout_sends_the_whole_number_and_the_digits(make_cfg):
    out = Recorder()
    service = DialService(make_cfg({**DIGITS_ON, "dial.number_timeout_seconds": 30}), FakeTranscriber("Dial 5 5 7"), output=out)
    service.handle_utterance(Utterance(audio=audio(), start=0.0, end=2.0, phrase=1))
    service.close()                                             # STOP
    assert ("dial", "557") in out.sent and digits_sent(out) == ["5", "5", "7"]


def test_the_oc_gets_the_whole_number_when_its_stop_request_comes_before_the_silence_timeout(net, server):  # noqa: F811
    app, protocol = server(FakeTranscriber("Dial 5 5 7"), **{"dial.number_timeout_seconds": 30})
    oc = net.oc_socket(net.oc_a)
    ask(net, app, protocol, oc, net.oc_a)
    assert voice_ready(app)
    RtpSender(oc, net.host, app.control.voice_server.port).speak()
    time.sleep(0.5)                                             # the phrase was heard; "connect" never comes
    ask(net, app, protocol, oc, net.oc_a, command=2)            # STOP
    assert get(oc, protocol)[0].payload["dial_number"] == "557"
