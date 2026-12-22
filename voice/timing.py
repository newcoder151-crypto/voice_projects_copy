"""Stage-by-stage timing of one spoken command: where do the milliseconds go?

Every stage stores a time.monotonic() value under a name (a "mark"). When a number is dialled the
marks are sorted and printed as one timeline, for example:

    [OC 10.0.0.5] LATENCY  DIAL 8783987359  (connect spoken)
        total 5840 ms from the end of speech  (target 1000 ms: OVER TARGET)
        stages (ms): silence-wait 500 | queue-wait 2 | model-wait 0 | prepare 45 | decode 5290 | decide 1 | send 2
              0 ms  +     0  you stopped speaking (estimated)
            500 ms  +   500  silence confirmed, phrase closed (voice detector wait)
            ...

"you stopped speaking" is an estimate: the voice detector needs a short silence (live.vad /
dial.live.min_silence_ms) before it can tell that the phrase is over, and that silence is subtracted
again. The marks come from live.py (speech), asr.py (Whisper) and dial/service.py (protocol, send).
"""
from __future__ import annotations

# name of a mark -> text of the timeline line. The ORDER here is only used to sort marks that have the same time.
LABELS: dict[str, str] = {
    "speech_start": "voice detector heard the phrase start",
    "speech_end_est": "you stopped speaking (estimated)",
    "vad_end": "silence confirmed, phrase closed (voice detector wait)",
    "queued": "phrase handed to speech recognition",
    "dequeued": "recognition thread picked the phrase up (waited behind an earlier phrase)",
    "asr_lock": "speech model was free (waited for another recognition to finish)",
    "asr_setup": "Whisper prepared the audio (features, language)",
    "asr_done": "Whisper finished decoding",
    "timer_fired": "silence timer ran out (the number was not closed by 'connect')",
    "decision": "dial protocol decided what to send",
    "sent": "message sent on the network",
}

# name of the stage that ENDS at this mark -> short name for the one-line summary
STAGES: dict[str, str] = {
    "vad_end": "silence-wait",
    "queued": "hand-over",
    "dequeued": "queue-wait",
    "asr_lock": "model-wait",
    "asr_setup": "prepare",
    "asr_done": "decode",
    "timer_fired": "waited-for-connect",
    "decision": "decide",
    "sent": "send",
}

_ORDER = {name: index for index, name in enumerate(LABELS)}


def format_timeline(
    title: str,
    marks: dict[str, float],
    notes: dict[str, str] | None = None,
    target_ms: float | None = None,
    prefix: str = "",
) -> str:
    """Return a multi-line text that shows each stage, its duration and the slowest one.

    marks: name -> time.monotonic() seconds (names not in LABELS are ignored)
    notes: name -> extra text added to that line (for example what Whisper heard)
    """
    notes = notes or {}
    steps = sorted(
        ((name, at) for name, at in marks.items() if name in LABELS and at is not None),
        key=lambda item: (item[1], _ORDER[item[0]]),
    )
    if len(steps) < 2:
        return f"{prefix}{title}"
    start = steps[0][1]
    deltas = [0.0] + [(steps[i][1] - steps[i - 1][1]) * 1000.0 for i in range(1, len(steps))]
    total_ms = (steps[-1][1] - start) * 1000.0
    slowest = max(range(1, len(steps)), key=lambda i: deltas[i])

    origin = "the end of speech" if steps[0][0] == "speech_end_est" else LABELS[steps[0][0]]
    verdict = ""
    if target_ms:
        verdict = f"  (target {target_ms:.0f} ms: {'OVER TARGET' if total_ms > target_ms else 'within target'})"
    summary = " | ".join(
        f"{STAGES.get(name, name)} {deltas[i]:.0f}" for i, (name, _) in enumerate(steps) if i > 0
    )

    lines = [
        f"{prefix}{title}",
        f"{prefix}    total {total_ms:.0f} ms from {origin}{verdict}",
        f"{prefix}    stages (ms): {summary}",
    ]
    for i, (name, at) in enumerate(steps):
        text = LABELS[name]
        if name in notes:
            text += f" - {notes[name]}"
        flag = "   <-- slowest" if i == slowest else ""
        lines.append(f"{prefix}    {(at - start) * 1000.0:8.0f} ms  +{deltas[i]:7.0f}  {text}{flag}")
    return "\n".join(lines)
