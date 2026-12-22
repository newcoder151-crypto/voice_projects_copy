"""scripts/check_transcript.py: how complete and consistent is a transcript compared with its audio."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import check_transcript as ct  # noqa: E402

RATE = 16000


def radio_audio():
    """30 s: three 'transmissions' (2-6 s, 10-14 s, 20-26 s) separated by digital silence."""
    audio = np.zeros(30 * RATE, dtype=np.float32)
    for start, end in ((2, 6), (10, 14), (20, 26)):
        t = np.arange((end - start) * RATE) / RATE
        audio[start * RATE:end * RATE] = 0.2 * np.sin(2 * np.pi * 300 * t) + 0.01
    return audio


def line(start, end, speaker, text="words here"):
    return {"start": start, "end": end, "speaker": speaker, "text": text}


def test_transmissions_are_the_stretches_between_digital_silence():
    found = ct.transmissions(radio_audio())
    assert [(round(a), round(b)) for a, b in found] == [(2, 6), (10, 14), (20, 26)]


def test_a_short_pause_inside_a_transmission_does_not_split_it():
    audio = radio_audio()
    audio[4 * RATE:int(4.3 * RATE)] = 0.0  # a 0.3 s gap inside the first transmission
    assert len(ct.transmissions(audio)) == 3


def test_report_numbers_for_a_known_transcript():
    speech = [(2.0, 6.0), (10.0, 14.0), (20.0, 26.0)]
    lines = [line(2.0, 6.0, 1),                       # first transmission fully covered, one speaker
             line(20.0, 23.0, 2), line(23.0, 26.0, 3)]  # third transmission split between two speakers; second missing
    r = ct.analyse(radio_audio(), lines, speech)
    assert r["transmissions"] == 3 and abs(r["active_s"] - 14.0) < 0.3
    assert r["covered_s"] == 10.0 and r["speech_s"] == 14.0            # 4 s + 6 s of 14 s
    assert r["missing"] == [(10.0, 14.0)]                              # the whole second transmission has no text
    assert r["speakers"] == 3 and r["lines"] == 3
    assert (r["multi_speaker_transmissions"], r["labelled_transmissions"]) == (1, 2)


def test_lines_over_silence_are_found():
    lines = [line(6.5, 12.5, 1)]  # 6 s line that starts in silence and only touches the second transmission at its end
    r = ct.analyse(radio_audio(), lines, [])
    assert r["long_lines"] == 1 and len(r["over_silence"]) == 1


def test_short_lines_are_counted():
    r = ct.analyse(radio_audio(), [line(2.0, 2.4, 1), line(3.0, 5.0, 2)], [])
    assert r["short_lines"] == 1


def test_one_label_per_line_is_not_enough_to_flag_when_the_net_is_not_gated():
    continuous = 0.1 * np.sin(2 * np.pi * 300 * np.arange(20 * RATE) / RATE).astype(np.float32)
    r = ct.analyse(continuous, [line(1, 3, 1), line(3, 5, 2)], [])
    assert r["labelled_transmissions"] == 0  # no silences: "transmissions" mean nothing, so the check is skipped


def test_parse_text_and_json_transcripts(tmp_path):
    txt = tmp_path / "a.txt"
    txt.write_text("[00:02:23.990 --> 00:02:26.750] Speaker 1: I request inject some targets.\n"
                   "[00:03:05.000 --> 00:03:06.000] plain line without a speaker\nnot a transcript line\n", encoding="utf-8")
    rows = ct.parse_transcript(txt)
    assert rows[0] == {"start": 143.99, "end": 146.75, "speaker": 1, "text": "I request inject some targets."}
    assert rows[1]["speaker"] is None and len(rows) == 2
    js = tmp_path / "a.json"
    js.write_text(json.dumps({"segments": [{"start": 1.0, "end": 2.0, "speaker": "Speaker 3", "text": "hi"},
                                           {"start": 2.0, "end": 3.0, "text": "no speaker"}]}), encoding="utf-8")
    assert [r["speaker"] for r in ct.parse_transcript(js)] == [3, None]


def test_report_reads_like_a_summary():
    r = ct.analyse(radio_audio(), [line(2.0, 6.0, 1), line(20.0, 23.0, 2), line(23.0, 26.0, 3)],
                   [(2.0, 6.0), (10.0, 14.0), (20.0, 26.0)])
    text = ct.report(r, 0.5)
    assert "Speech covered by the transcript:   71%" in text
    assert "Speech chunks with no text:         1" in text
    assert "Transmissions labelled with 2+ speakers" in text and "1 of 2 (50%)" in text
