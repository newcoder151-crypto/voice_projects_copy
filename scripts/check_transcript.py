"""How complete and consistent is a transcript? Compares it with the audio it came from.

    python scripts/check_transcript.py recording.wav recording.txt           (or the .json the program writes)
    python scripts/check_transcript.py recording.wav recording.txt --vad-threshold 0.35

It reports what the transcript is missing (speech the voice detector hears but no line covers), lines whose times
lie over silence, and speaker labels that cannot be right. Run it before and after changing a setting.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

LINE = re.compile(r"\[(\d+):(\d+):(\d+(?:\.\d+)?) --> (\d+):(\d+):(\d+(?:\.\d+)?)\] (?:Speaker (\d+): )?(.*)")
RATE = 16000
FRAME_S = 0.1
SILENCE_DB = -70.0  # digital silence is far below this; anything audible is above


def parse_transcript(path: Path) -> list[dict]:
    """Lines as {start, end, speaker (int or None), text} from the .txt or the .json the program writes."""
    if path.suffix.lower() == ".json":
        rows = json.loads(path.read_text(encoding="utf-8"))["segments"]
        return [{"start": r["start"], "end": r["end"], "text": r["text"],
                 "speaker": int(re.sub(r"\D", "", r["speaker"])) if r.get("speaker") else None} for r in rows]
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        m = LINE.match(line)
        if m:
            h1, m1, s1, h2, m2, s2, speaker, text = m.groups()
            rows.append({"start": int(h1) * 3600 + int(m1) * 60 + float(s1), "end": int(h2) * 3600 + int(m2) * 60 + float(s2),
                         "speaker": int(speaker) if speaker else None, "text": text})
    return rows


def transmissions(audio: np.ndarray, bridge_s: float = 0.6, min_s: float = 0.4) -> list[tuple[float, float]]:
    """(start, end) of every stretch with audible sound, joining pauses shorter than `bridge_s`."""
    n = len(audio) // int(RATE * FRAME_S)
    frames = audio[: n * int(RATE * FRAME_S)].reshape(n, -1)
    active = 20 * np.log10(np.sqrt((frames ** 2).mean(1)) + 1e-9) > SILENCE_DB
    bridge = int(bridge_s / FRAME_S)
    runs, i = [], 0
    while i < n:
        if active[i]:
            j = i
            while j < n and (active[j] or active[j:j + bridge].any()):
                j += 1
            runs.append((i * FRAME_S, j * FRAME_S))
            i = j
        else:
            i += 1
    return [(a, b) for a, b in runs if b - a >= min_s]


def _overlap(a0, a1, b0, b1) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def analyse(audio: np.ndarray, lines: list[dict], speech: list[tuple[float, float]]) -> dict:
    """The numbers of the report. `speech` = (start, end) chunks the voice detector found in the audio."""
    seconds = len(audio) / RATE
    bursts = transmissions(audio)
    active_s = sum(b - a for a, b in bursts)
    speech_s = sum(e - s for s, e in speech)
    covered = lambda s, e: sum(_overlap(s, e, line["start"], line["end"]) for line in lines)
    missing = [(s, e) for s, e in speech if covered(s, e) < 0.3 * (e - s)]
    inside = sum(min(e - s, covered(s, e)) for s, e in speech)
    frame = np.abs(audio[: int(seconds / FRAME_S) * int(RATE * FRAME_S)]).reshape(-1, int(RATE * FRAME_S)).max(1) > 1e-4
    long_lines = [line for line in lines if line["end"] - line["start"] >= 5]
    over_silence = [line for line in long_lines
                    if frame[int(line["start"] / FRAME_S):int(line["end"] / FRAME_S)].mean() < 0.5]
    multi = labelled = 0
    if len(bursts) >= 3:
        for b0, b1 in bursts:
            inside_lines = [line for line in lines if _overlap(line["start"], line["end"], b0, b1) > 0.15]
            labelled += bool(inside_lines)
            multi += len({line["speaker"] for line in inside_lines if line["speaker"] is not None}) >= 2
    return {
        "seconds": seconds, "active_s": active_s, "transmissions": len(bursts), "speech_s": speech_s,
        "covered_s": inside, "missing": missing, "lines": len(lines), "words": sum(len(x["text"].split()) for x in lines),
        "speakers": len({x["speaker"] for x in lines if x["speaker"] is not None}),
        "long_lines": len(long_lines), "over_silence": over_silence,
        "short_lines": sum(1 for x in lines if x["end"] - x["start"] < 1.0),
        "multi_speaker_transmissions": multi, "labelled_transmissions": labelled,
    }


def clock(seconds: float) -> str:
    return f"{int(seconds // 60):02d}:{seconds % 60:04.1f}"


def report(r: dict, threshold: float) -> str:
    pct = lambda a, b: f"{100 * a / b:.0f}%" if b else "n/a"
    out = [
        f"Recording: {r['seconds'] / 60:.1f} min | sound present {r['active_s'] / 60:.1f} min in {r['transmissions']} transmissions "
        f"| digital silence {pct(r['seconds'] - r['active_s'], r['seconds'])}",
        f"Speech (voice detector, threshold {threshold}): {r['speech_s'] / 60:.1f} min",
        "",
        f"Transcript: {r['lines']} lines, {r['words']} words, {r['speakers']} speaker labels",
        f"  Speech covered by the transcript:   {pct(r['covered_s'], r['speech_s'])}  ({r['covered_s'] / 60:.1f} of {r['speech_s'] / 60:.1f} min)",
        f"  Speech chunks with no text:         {len(r['missing'])}  ({sum(e - s for s, e in r['missing']) / 60:.1f} min)",
    ]
    if r["missing"]:
        largest = sorted(r["missing"], key=lambda m: m[0] - m[1])[:6]
        out.append("     largest: " + ", ".join(f"{clock(s)} ({e - s:.1f} s)" for s, e in largest))
    out.append(f"  Lines of 5 s or more mostly over silence (times unreliable): {len(r['over_silence'])} of {r['long_lines']}")
    for line in r["over_silence"][:4]:
        out.append(f"     {clock(line['start'])} --> {clock(line['end'])} ({line['end'] - line['start']:.0f} s): {line['text'][:48]}")
    out.append(f"  Lines under 1 s (short fragments are where speaker labels go wrong): {r['short_lines']} ({pct(r['short_lines'], r['lines'])})")
    if r["labelled_transmissions"]:
        out.append(f"  Transmissions labelled with 2+ speakers (one person talks per transmission on a radio net): "
                   f"{r['multi_speaker_transmissions']} of {r['labelled_transmissions']} ({pct(r['multi_speaker_transmissions'], r['labelled_transmissions'])})")
    return "\n".join(out)


def main() -> int:
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    from voice.config import Config
    from voice.diarize import load_audio

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("audio", type=Path)
    parser.add_argument("transcript", type=Path, help=".txt or .json written by `transcribe`")
    parser.add_argument("--vad-threshold", type=float, default=None, help="default: asr.file_vad.threshold")
    parser.add_argument("--config", default="config/settings.yaml")
    args = parser.parse_args()
    cfg = Config.load(args.config)
    vad = dict(cfg.get("transcribe.asr.file_vad", None) or cfg.get("asr.file_vad", {}) or {})
    if args.vad_threshold is not None:
        vad["threshold"] = args.vad_threshold
    audio = load_audio(args.audio)
    chunks = get_speech_timestamps(audio, VadOptions(**vad), sampling_rate=RATE)
    speech = [(c["start"] / RATE, c["end"] / RATE) for c in chunks]
    print(report(analyse(audio, parse_transcript(args.transcript), speech), vad.get("threshold", 0.5)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
