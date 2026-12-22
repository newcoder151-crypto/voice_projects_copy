import pytest

from voice.filters import SegmentFilter, is_repetition_loop, normalize


@pytest.mark.parametrize(
    "text, loop",
    [
        ("Look look look look", True),
        ("no no no no no", True),
        ("Dial the number and tell them that you are not in touch. Dial the number and tell them that you are not in touch.", True),
        ("Look look look!", False),                       # three times is still speech
        ("Thank you.", False),
        ("nine nine nine nine", False),                   # spoken digits repeat legitimately
        ("9 9 9 9 9 9", False),
        ("five six seven five six seven", False),
        ("double five five five five", False),
        ("1, 2, 3, 4, 5, 6, 7, 8", False),
        ("I said what I said and I mean what I said", False),
    ],
)
def test_repetition_loops(text, loop):
    assert is_repetition_loop(text) is loop


def test_normalize():
    assert normalize("  Thanks, for   WATCHING!! ") == "thanks for watching"


def test_thresholds():
    f = SegmentFilter(max_no_speech_prob=0.5, min_avg_logprob=-1.0, max_compression_ratio=2.4)
    assert f.reject_reason("hello", no_speech_prob=0.9).startswith("no-speech")
    assert f.reject_reason("hello", avg_logprob=-1.4).startswith("low confidence")
    assert f.reject_reason("hello", compression_ratio=3.0).startswith("repetitive")
    assert f.reject_reason("hello", 0.01, -0.3, 1.2) is None
    assert f.reject_reason("hello") is None                      # statistics not available: judged on text only
    assert f.reject_reason("  !!  ") == "empty"


def test_blocklist_matches_whole_phrases_not_innocent_words():
    f = SegmentFilter(blocklist=["thanks for watching", "=thank you", "bye"])
    assert "known hallucination" in f.reject_reason("Thanks for watching!")
    assert "known hallucination" in f.reject_reason("ok and thanks for watching everyone")   # multi-word: may be inside
    assert "known hallucination" in f.reject_reason("Thank you.")                           # "=": the whole segment only
    assert f.reject_reason("Thank you for the number") is None
    assert "known hallucination" in f.reject_reason("Bye.")                                 # one word: whole segment only
    assert f.reject_reason("bye the way I want to watch it") is None


def test_loop_filter_can_be_switched_off():
    assert SegmentFilter(loop_filter=False).reject_reason("look look look look look") is None
    assert SegmentFilter(loop_filter=True).reject_reason("look look look look look") == "repetition loop"


def test_profiles_come_from_the_config(make_cfg):
    dial = SegmentFilter.from_config(make_cfg(), "dial")
    transcribe = SegmentFilter.from_config(make_cfg(), "transcribe")
    assert dial.reject_reason("hello", no_speech_prob=0.6) is not None       # strict for commands
    assert transcribe.reject_reason("hello", no_speech_prob=0.6) is None     # gentler for transcripts
    assert transcribe.reject_reason("Thanks for watching!") is not None
    assert dial.reject_reason("Thanks for watching!") is None                # dial relies on its grammar instead
    unknown = SegmentFilter.from_config(make_cfg(), "nothing")
    assert unknown.reject_reason("hello", 0.99, -9.0, 99.0) is None          # unknown profile filters nothing
