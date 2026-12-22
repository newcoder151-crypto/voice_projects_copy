import pytest

from voice.dial.parser import Lexer


def lexer(**kw):
    return Lexer(["dial"], ["connect"], ["disconnect"], **kw)


def kinds(text, lx=None):
    return [(t.kind, t.value) for t in (lx or lexer()).tokens(text)]


def test_the_protocol_sentence():
    assert kinds("Dial 9 3 7 5 6 8 9 0 connect") == (
        [("dial", "dial")] + [("digits", d) for d in "93756890"] + [("connect", "connect")]
    )


@pytest.mark.parametrize(
    "text, digits",
    [
        ("nine eight seven six", "9876"),
        ("98765 43210", "9876543210"),
        ("987-654", "987654"),
        ("double nine triple five", "99555"),
        ("oh one one", "011"),
        ("zero eight", "08"),
        ("९८७६", "9876"),                   # Devanagari numerals
    ],
)
def test_digits_in_every_spoken_form(text, digits):
    assert "".join(t.value for t in lexer().tokens(text) if t.kind == "digits") == digits


def test_multiplier_applies_only_to_the_next_single_digit():
    assert kinds("double hello nine") == [("word", "hello"), ("digits", "9")]


@pytest.mark.parametrize(
    "word, kind",
    [("Dial", "dial"), ("dials", "dial"), ("dialed", "dial"), ("dialing", "dial"),
     ("connect", "connect"), ("connected", "connect"),
     ("disconnect", "disconnect"), ("disconnected", "disconnect"), ("Disconnect!", "disconnect")],
)
def test_keywords_and_regular_inflections(word, kind):
    assert kinds(word)[0][0] == kind


def test_disconnect_and_connect_are_never_confused():
    for cutoff in (0.0, 0.5, 0.75, 0.8):
        lx = lexer(fuzzy_cutoff=cutoff)
        assert kinds("disconnect", lx)[0][0] == "disconnect"
        assert kinds("connect", lx)[0][0] == "connect"
        assert kinds("disconnects", lx)[0][0] == "disconnect"


def test_fuzzy_cutoff_controls_misspellings():
    assert kinds("dyal", lexer(fuzzy_cutoff=0.7))[0][0] == "dial"
    assert kinds("dyal", lexer(fuzzy_cutoff=0.8))[0][0] == "word"
    assert kinds("deal", lexer(fuzzy_cutoff=0.8))[0][0] == "word"
    assert kinds("dialz", lexer(fuzzy_cutoff=0))[0][0] == "word"


def test_accent_variants_can_be_listed_explicitly():
    lx = Lexer(["dial", "dyal"], ["connect"], ["disconnect"], fuzzy_cutoff=0)
    assert kinds("dyal", lx)[0][0] == "dial"


def test_ordinary_words_stay_words():
    assert kinds("hello there")[0] == ("word", "hello")
    assert kinds("the number is")[1] == ("word", "number")
