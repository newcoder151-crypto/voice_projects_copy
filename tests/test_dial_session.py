import pytest

from voice.dial.parser import Lexer
from voice.dial.session import DialSession

FILLERS = ["the", "number", "to", "please", "uh", "um", "is"]


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


@pytest.fixture
def clock():
    return Clock()


def make(clock, **kw):
    lexer = Lexer(["dial"], ["connect"], ["disconnect"], fuzzy_cutoff=0.8)
    defaults = dict(filler_words=FILLERS, number_timeout_seconds=3, dial_timeout_seconds=8, clock=clock)
    defaults.update(kw)
    return DialSession(lexer, **defaults)


def numbers(actions):
    return [a.number for a in actions if a.kind == "dial"]


def test_dial_digits_connect(clock):
    actions = make(clock).feed("Dial 8783987359 connect")
    assert [(a.kind, a.number) for a in actions] == [("dial", "8783987359")]
    assert actions[0].reason == "connect spoken"


def test_the_number_from_the_bug_report(clock):
    assert numbers(make(clock).feed("Dial 9 3 7 5 6 8 9 0 connect")) == ["93756890"]


def test_number_spoken_over_several_phrases(clock):
    s = make(clock)
    assert s.feed("Dial 87839") == []
    assert s.pending_number == "87839"
    assert s.feed("87359") == []
    assert numbers(s.feed("connect")) == ["8783987359"]
    assert not s.collecting


def test_dial_word_alone_then_the_number(clock):
    s = make(clock)
    assert s.feed("Dial.") == [] and s.collecting
    assert numbers(s.feed("8783987359 connect")) == ["8783987359"]


def test_connect_is_optional_the_number_is_sent_after_silence(clock):
    s = make(clock)
    assert s.feed("Dial 8783987359") == []
    assert s.seconds_until_timeout() == pytest.approx(3.0)
    clock.now = 2.0
    assert s.tick() == []                      # not yet
    clock.now = 3.1
    actions = s.tick()
    assert numbers(actions) == ["8783987359"] and "connect was not spoken" in actions[0].reason
    assert s.seconds_until_timeout() is None


def test_each_new_digit_restarts_the_silence_timer(clock):
    s = make(clock)
    s.feed("dial 87839")
    clock.now = 2.5
    s.feed("87359")
    clock.now = 5.0                            # 2.5 s after the last digits
    assert s.tick() == []
    clock.now = 5.6
    assert numbers(s.tick()) == ["8783987359"]


def test_other_speech_ends_the_number(clock):
    s = make(clock)
    s.feed("dial 8783987359")
    assert numbers(s.feed("okay thank you")) == ["8783987359"]


def test_disconnect(clock):
    actions = make(clock).feed("Disconnect")
    assert [(a.kind, a.number) for a in actions] == [("disconnect", None)]


def test_disconnect_drops_a_number_that_was_not_finished(clock):
    s = make(clock)
    s.feed("dial 87839")
    actions = s.feed("disconnect")
    assert [a.kind for a in actions] == ["disconnect"] and not s.collecting
    clock.now = 99
    assert s.tick() == []


def test_a_second_dial_finishes_the_first_number(clock):
    s = make(clock)
    actions = s.feed("dial 123456 dial 987654 connect")
    assert numbers(actions) == ["123456", "987654"]


def test_dial_followed_by_ordinary_talk_is_forgotten(clock):
    s = make(clock)
    assert s.feed("Dial the number and tell them that you are not in touch") == []
    assert not s.collecting


def test_filler_words_between_dial_and_digits(clock):
    assert numbers(make(clock).feed("dial the number 8783987359 please connect")) == ["8783987359"]
    assert numbers(make(clock).feed("dial uh 8783987359 connect")) == ["8783987359"]


def test_dial_with_no_digits_expires(clock):
    s = make(clock)
    s.feed("dial")
    clock.now = 8.1
    assert s.tick() == [] and not s.collecting


def test_digits_and_connect_without_dial_are_ignored(clock):
    s = make(clock)
    assert s.feed("8783987359") == []
    assert s.feed("8783987359 connect") == []
    assert s.feed("connect") == []


def test_number_validation(clock):
    assert make(clock).feed("dial 12 connect") == []                              # too short
    assert make(clock, max_digits=10).feed("dial 12345678901 connect") == []       # too long
    s = make(clock, max_digits=10)
    s.feed("dial 12345678901")
    assert not s.collecting                                                        # dropped as soon as it is too long
    assert make(clock, number_pattern=r"^[0-9]{10}$").feed("dial 123456789 connect") == []
    assert numbers(make(clock, number_pattern=r"^[0-9]{10}$").feed("dial 1234567890 connect")) == ["1234567890"]


def test_low_confidence_commands_are_ignored(clock):
    s = make(clock, min_confidence=0.5)
    assert s.feed("dial 8783987359 connect", confidence=0.3) == []
    assert s.feed("disconnect", confidence=0.3) == []        # a made-up "disconnect" must not hang up a call
    assert not s.collecting
    assert numbers(s.feed("dial 8783987359 connect", confidence=0.8)) == ["8783987359"]


def test_digits_faster_than_speech_are_noise(clock):
    s = make(clock, max_digits_per_second=6)
    assert s.feed("1, 2, 3, 4, 5, 6, 7, 8", 1.0) == []
    assert s.feed("dial 1 2 3 4 5 6 7 8 connect", 1.0) == []                 # 8 digits in 1 s
    assert numbers(s.feed("dial 1 2 3 4 5 6 7 8 connect", 3.0)) == ["12345678"]
    assert numbers(s.feed("dial 1 2 3 4 5 6 7 8 connect")) == ["12345678"]    # no timing known: not judged


def test_rate_check_adds_up_a_number_spoken_in_pieces(clock):
    s = make(clock, max_digits_per_second=6)
    s.feed("dial 1 2 3 4", 0.8)
    assert numbers(s.feed("5 6 7 8 connect", 1.0)) == ["12345678"]           # 8 digits in 1.8 s


def test_send_after_digits(clock):
    s = make(clock, send_after_digits=10)
    assert s.feed("dial 87839") == []
    assert numbers(s.feed("87359")) == ["8783987359"]
    assert s.feed("12345") == []                                              # not collecting any more


def test_flush_sends_a_pending_number_at_the_end_of_a_file(clock):
    s = make(clock)
    s.feed("dial 8783987359")
    assert numbers(s.flush()) == ["8783987359"]
    assert s.flush() == []


def test_cancel(clock):
    s = make(clock)
    s.feed("dial 8783987359")
    s.cancel()
    assert not s.collecting and s.seconds_until_timeout() is None


def test_the_shipped_config_builds_a_working_session(make_cfg):
    """Guards against YAML surprises (a bare `on` in a word list is read as true)."""
    from voice.dial.service import build_session

    cfg = make_cfg()
    assert all(isinstance(w, str) for w in cfg.get("dial.filler_words"))
    session = build_session(cfg)
    assert [a.number for a in session.feed("dial the number on 8783987359 connect")] == ["8783987359"]
