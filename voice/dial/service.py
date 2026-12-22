"""Project 1: voice dial.

Speech:  "Dial 8783987359 Connect"   ->  UDP message  018783987359   (opcode 01 + number)
         "Disconnect"                ->  UDP message  02             (opcode 02)
"Connect" is optional: a number that is not followed by it is sent after a short silence.

On top of that (dial.digits.enabled) a SECOND thread sends the digits one by one, as they are recognised:
        "Dial 8 7 8 ..."   ->  UDP 018, 017, 018 ...   (opcode + one digit each)
With Whisper the phrase that is still being spoken is decoded every dial.digits.interim_seconds on its own thread, and a
digit is sent when two decodes in a row agree on it. The whole number is still sent in the usual format afterwards.
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from pathlib import Path

from voice.config import Config
from voice.dial.parser import Lexer, Token
from voice.dial.sender import UdpSender
from voice.dial.session import DialAction, DialSession
from voice.models import Segment, Utterance
from voice.timing import format_timeline

log = logging.getLogger(__name__)


def build_session(cfg: Config, each_digit: bool = False) -> DialSession:
    words = cfg.get("dial.words")
    lexer = Lexer(
        dial_words=words["dial"],
        connect_words=words["connect"],
        disconnect_words=words["disconnect"],
        fuzzy_cutoff=float(cfg.get("dial.fuzzy_cutoff", 0.8)),
    )
    send_after = cfg.get("dial.send_after_digits", None)
    fillers = [w for w in (cfg.get("dial.filler_words", []) or []) if isinstance(w, str)]
    if len(fillers) != len(cfg.get("dial.filler_words", []) or []):
        log.warning("dial.filler_words: a word was read as true/false by YAML; put words such as \"on\" in quotes")
    return DialSession(
        lexer,
        min_digits=int(cfg.get("dial.min_digits", 3)),
        max_digits=int(cfg.get("dial.max_digits", 15)),
        number_pattern=cfg.get("dial.number_pattern", None),
        filler_words=fillers,
        number_timeout_seconds=float(cfg.get("dial.number_timeout_seconds", 3)),
        dial_timeout_seconds=float(cfg.get("dial.dial_timeout_seconds", 8)),
        send_after_digits=int(send_after) if send_after else None,
        max_digits_per_second=float(cfg.get("dial.max_digits_per_second", 6)),
        min_confidence=float(cfg.get("dial.min_confidence", 0.5)),
        send_each_digit=each_digit,
    )


def build_sender(cfg: Config) -> UdpSender:
    return UdpSender(
        host=str(cfg.get("dial.udp.host")),
        port=int(cfg.get("dial.udp.port")),
        encoding=str(cfg.get("dial.udp.encoding", "utf-8")),
        dry_run=bool(cfg.get("dial.udp.dry_run", False)),
        dedupe_seconds=float(cfg.get("dial.dedupe_seconds", 5)),
    )


class UdpMessageOutput:
    """Sends the dial protocol as raw UDP messages: opcode + number, and the disconnect opcode."""

    def __init__(self, cfg: Config, sender: UdpSender | None = None):
        self._sender = sender or build_sender(cfg)
        self._opcode_dial = str(cfg.get("dial.opcodes.dial", "01"))
        self._opcode_disconnect = str(cfg.get("dial.opcodes.disconnect", "02"))
        self._opcode_digit = str(cfg.get("dial.opcodes.digit", self._opcode_dial))
        self._digit_template = str(cfg.get("dial.udp.digit_template", "{opcode}{digit}"))
        self._dial_template = str(cfg.get("dial.udp.dial_template", "{opcode}{number}"))
        self._disconnect_template = str(cfg.get("dial.udp.disconnect_template", "{opcode}"))

    def dial(self, number: str, reason: str) -> str | None:
        message = self._dial_template.format(opcode=self._opcode_dial, number=number)
        return message if self._sender.send(message) else None

    def digit(self, digit: str, reason: str) -> str | None:
        """One digit, sent at once. Never de-duplicated: 5 5 must send the 5 twice."""
        message = self._digit_template.format(opcode=self._opcode_digit, digit=digit)
        return message if self._sender.send(message, dedupe=False) else None

    def disconnect(self, reason: str) -> str | None:
        message = self._disconnect_template.format(opcode=self._opcode_disconnect)
        sent = self._sender.send(message)
        self._sender.forget_recent()  # the same number may be dialled again right away
        return message if sent else None

    def close(self) -> None:
        self._sender.close()


class DialService:
    """Turns transcribed speech into dial / disconnect actions and hands them to an output.

    The output is UdpMessageOutput by default; the OC server passes one that replies in IRS format.
    """

    PROFILE = "dial"  # selects asr.filters.dial

    def __init__(self, cfg: Config, transcriber, session: DialSession | None = None,
                 sender: UdpSender | None = None, output=None, tag: str = "",
                 digit_session: DialSession | None = None):
        self._transcriber = transcriber
        self._session = session or build_session(cfg)
        # second protocol state machine: sends every digit on its own, on its own thread (dial.digits)
        self._digit_session = digit_session or (build_session(cfg, each_digit=True)
                                                if cfg.get("dial.digits.enabled", True) else None)
        self._interim_seconds = float(cfg.get("dial.digits.interim_seconds", 0.4))
        self._digit_wait = float(cfg.get("dial.digits.max_wait_seconds", 1.0))
        self._min_interim_audio = float(cfg.get("dial.digits.min_audio_seconds", 0.8))
        self._min_confidence = cfg.get("dial.min_confidence", None)
        self._send_pending_on_stop = bool(cfg.get("dial.send_pending_on_stop", True))
        self._sent: dict = {}                  # phrase (or stream) -> tokens whose digits were already sent
        self._interim_prev: dict[int, list] = {}
        self._last_final_phrase = 0
        self._digit_queue: queue.Queue = queue.Queue()
        self._digit_thread = threading.Thread(target=self._digit_worker, name="dial-digits", daemon=True)
        self._digit_thread.start()
        self._output = output or UdpMessageOutput(cfg, sender)
        self._language = cfg.get("dial.language", None)
        self._prompt = cfg.get("dial.initial_prompt", None)
        self._lock = threading.RLock()
        self._timer: threading.Timer | None = None
        self._tag = f"{tag} " if tag else ""
        self._show_heard = bool(tag)       # the OC server shows every phrase heard; dial live keeps it for DEBUG
        self.phrases_heard = 0
        # latency timeline (see voice/timing.py): printed every time a number or a disconnect is sent
        self._timing_enabled = bool(cfg.get("timing.enabled", True))
        self._target_ms = cfg.get("timing.target_ms", 1000)
        self._number_timeout = float(cfg.get("dial.number_timeout_seconds", 3))
        self._trace: dict | None = None    # marks and notes of the phrase heard last

    # ---- turning protocol actions into output messages
    def _execute(self, actions: list[DialAction], extra_marks: dict[str, float] | None = None) -> list[str]:
        sent = []
        for action in actions:
            decided = time.monotonic()
            if action.kind in ("dial", "disconnect") and self._digit_session is not None:
                # the whole number (or the hang-up) always goes out AFTER the digits that were already heard
                if not self.wait_digits(self._digit_wait):
                    log.warning("%sThe digits were not all sent after %.1f s; sending the %s anyway", self._tag,
                                self._digit_wait, action.kind)
            if action.kind == "dial":
                log.info("%sDIAL NUMBER %s  (%s)", self._tag, action.number, action.reason)
                message = self._output.dial(action.number, action.reason)
            elif action.kind == "digit":
                self._digit_queue.put((action.number, action.reason))
                continue
            else:
                log.info("%sDISCONNECT  (%s)", self._tag, action.reason)
                message = self._output.disconnect(action.reason)
            if message is not None:
                sent.append(message)
                self._log_timeline(action, decided, time.monotonic(), extra_marks)
        return sent

    def _log_timeline(self, action: DialAction, decided: float, sent_at: float, extra_marks: dict[str, float] | None) -> None:
        """Show what happened between the end of the speech and the message leaving, stage by stage."""
        trace = self._trace
        if not self._timing_enabled or trace is None:
            return
        marks = dict(trace["marks"])
        marks.update(extra_marks or {})
        marks["decision"], marks["sent"] = decided, sent_at
        notes = {"asr_done": f'heard "{trace["heard"]}"'}
        if "timer_fired" in marks:
            notes["timer_fired"] = (f"'connect' was not heard, so the number waits dial.number_timeout_seconds "
                                    f"({self._number_timeout:g} s) of silence")
        asr = trace.get("asr") or {}
        if asr.get("audio_seconds") is not None:
            notes["asr_setup"] = (f"{asr['audio_seconds']:.1f} s of audio, beam_size={asr.get('beam_size')}, "
                                  f"device={asr.get('device')}, compute_type={asr.get('compute_type')}")
        if trace.get("backlog_s", 0.0) > 0.1:
            notes["vad_end"] = f"WARNING: {trace['backlog_s'] * 1000:.0f} ms of audio was waiting, processing is behind real time"
        what = {"dial": f"DIAL {action.number}", "digit": f"DIGIT {action.number}"}.get(action.kind, "DISCONNECT")
        log.info("%s", format_timeline(f"{self._tag}LATENCY  {what}  ({action.reason})", marks, notes,
                                       self._target_ms, prefix=""))

    def handle_segments(self, segments: list[Segment], already: list | None = None) -> list[str]:
        """Feed transcribed phrases to the protocol and send what they trigger.

        The whole-number protocol always gets the full text. The digit protocol gets only the words that the
        interim decoder has not acted on yet (`already` = its tokens). The digit protocol can never stop the
        whole number from being sent or its silence timer from being armed."""
        with self._lock:
            sent: list[str] = []
            try:
                for seg in segments:
                    duration = seg.end - seg.start
                    self._feed_digit_session(seg, duration, already)   # digits first: they are queued before the number
                    already = None  # only the first segment continues the interim phrase
                    sent += self._execute(self._session.feed(seg.text, duration, seg.confidence))
            finally:
                self._arm_timer()
            return sent

    def _feed_digit_session(self, seg: Segment, duration: float, already: list | None) -> None:
        if self._digit_session is None:
            return
        try:
            tokens = self._digit_tokens_of(seg.text)
            if already and tokens[:len(already)] != already:
                log.warning("%sThe final text differs from words already acted on: sent %s, final text %r",
                            self._tag, [t.value for t in already], seg.text)
            self._execute([a for a in self._digit_session.feed_tokens(tokens[len(already or []):], duration, seg.confidence)
                           if a.kind == "digit"])
        except Exception:  # noqa: BLE001
            log.exception("%sThe digit-by-digit sending failed; the whole number is not affected", self._tag)

    def _digit_tokens_of(self, text: str) -> list:
        """Tokens of `text` with every digit as its own token: "8783" and "8 7 8 3" give the same tokens, so the words
        acted on while the phrase was spoken can be compared with the final text one by one."""
        out = []
        for token in self._digit_session.tokens(text):
            if token.kind == "digits" and len(token.value) > 1:
                out += [Token("digits", d) for d in token.value]
            else:
                out.append(token)
        return out

    # ---- digits while the phrase is still being spoken
    def _digit_tokens(self, key, tokens: list) -> None:
        """Send the digits of `tokens` that were not sent yet for this phrase. Call with the lock held."""
        done = self._sent.get(key, [])
        if len(tokens) <= len(done):
            return
        self._sent[key] = tokens
        if len(self._sent) > 32:                       # phrases that never reached their end (dropped): forget the oldest
            self._sent.pop(next(iter(self._sent)))
        self._trace = None                             # nothing to measure from: the speech has not even ended
        self._execute([a for a in self._digit_session.feed_tokens(tokens[len(done):]) if a.kind == "digit"])
        self._arm_timer()

    def handle_partial(self, stream, text: str) -> list[str]:
        """Streaming recogniser (sherpa): the text so far. The last word is held back, it may still change."""
        if self._digit_session is None or stream is None:
            return []
        words = text.split()
        if len(words) < 2:
            return []
        with self._lock:
            self._digit_tokens(stream, self._digit_tokens_of(" ".join(words[:-1])))
        return []

    def handle_interim(self, phrase: int, audio) -> None:
        """Whisper: decode the phrase that is still being spoken (own thread) and send the digits two decodes agree on."""
        if self._digit_session is None or len(audio) / 16000 < self._min_interim_audio:
            return
        with self._lock:
            if phrase <= self._last_final_phrase:
                return
        segments = self._transcriber.transcribe_array(audio, offset=0.0, language=self._language,
                                                      initial_prompt=self._prompt, profile=self.PROFILE)
        confidences = [s.confidence for s in segments if s.confidence is not None]
        if self._min_confidence is not None and confidences and min(confidences) < float(self._min_confidence):
            return
        tokens = self._digit_tokens_of(" ".join(s.text for s in segments))
        with self._lock:
            if phrase <= self._last_final_phrase:      # the phrase ended while this was decoding: its end result handles it
                return
            previous = self._interim_prev.get(phrase, [])
            self._interim_prev[phrase] = tokens
            agreed = 0
            while agreed < min(len(tokens), len(previous)) and tokens[agreed] == previous[agreed]:
                agreed += 1
            log.debug("%sInterim text %r: %d of %d words confirmed", self._tag, " ".join(t.value for t in tokens), agreed, len(tokens))
            self._digit_tokens(phrase, tokens[:agreed])

    def interim_hook(self):
        """(callback, seconds) for run_live(interim=...): Whisper only; the streaming recogniser reports on its own."""
        if self._digit_session is None or self._interim_seconds <= 0 or hasattr(self._transcriber, "partial_text"):
            return None
        return self.handle_interim, self._interim_seconds

    # ---- the digit thread: digits leave in order, and never wait for recognition or for the number to end
    def _digit_worker(self) -> None:
        while True:
            item = self._digit_queue.get()
            try:
                if item is None:
                    return
                digit, reason = item
                log.info("%sDIGIT %s  (%s)", self._tag, digit, reason)
                self._output.digit(digit, reason)
            except Exception:  # noqa: BLE001
                log.exception("%sCould not send a digit", self._tag)
            finally:
                self._digit_queue.task_done()

    def wait_digits(self, timeout: float = 5.0) -> bool:
        """Wait until every queued digit was sent (used by tests and when a file is finished)."""
        end = time.monotonic() + timeout
        while self._digit_queue.unfinished_tasks and time.monotonic() < end:
            time.sleep(0.005)
        return not self._digit_queue.unfinished_tasks

    # ---- a number that is not followed by "connect" is finished by silence
    def _arm_timer(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        waits = [w for w in (self._session.seconds_until_timeout(),
                             self._digit_session.seconds_until_timeout() if self._digit_session else None) if w is not None]
        wait = min(waits) if waits else None
        if wait is not None:
            self._timer = threading.Timer(wait + 0.05, self._on_timer)
            self._timer.daemon = True
            self._timer.start()

    def _on_timer(self) -> None:
        with self._lock:
            self._execute(self._session.tick(), {"timer_fired": time.monotonic()})
            if self._digit_session is not None:
                self._digit_session.tick()      # only ends the number: its digits were sent as they were heard
            self._arm_timer()

    # ---- inputs
    def process_file(self, path: Path) -> list[str]:
        segments = self._transcriber.transcribe_file(
            path, language=self._language, initial_prompt=self._prompt, profile=self.PROFILE
        )
        log.info("%s: %s", Path(path).name, " ".join(s.text for s in segments) or "(no speech)")
        with self._lock:
            self._trace = None  # files have no end-of-speech moment to measure from
            sent = self.handle_segments(segments)
            sent += self._execute(self._session.flush())
            if self._digit_session is not None:
                self._digit_session.flush()
            self._arm_timer()
        if not sent:
            log.info("%s: no dial or disconnect command found", Path(path).name)
        return sent

    def handle_utterance(self, utterance: Utterance) -> list[str]:
        started = time.monotonic()
        if getattr(utterance, "stream", None) is not None and hasattr(self._transcriber, "finish"):
            # streaming recognition: the phrase was already decoded while it was spoken; only the end is left
            segments = self._transcriber.finish(utterance.stream, offset=utterance.start,
                                                audio_seconds=len(utterance.audio) / 16000)
        else:
            segments = self._transcriber.transcribe_array(
                utterance.audio, offset=utterance.start, language=self._language,
                initial_prompt=self._prompt, profile=self.PROFILE,
            )
        finished = time.monotonic()
        last_timing = getattr(self._transcriber, "last_timing", None)
        asr = last_timing() if callable(last_timing) else None
        marks = dict(utterance.marks)
        marks.update((asr or {}).get("marks", {}))
        detail = self._stage_summary(marks)
        for seg in segments:
            self.phrases_heard += 1
            log.log(logging.INFO if self._show_heard else logging.DEBUG,
                    '%sHeard: "%s"  (confidence %.2f, recognised in %.0f ms%s)',
                    self._tag, seg.text.strip(), seg.confidence or 0.0, (finished - started) * 1000, detail)
        marks.setdefault("asr_done", finished)
        trace = {"marks": marks, "asr": asr, "backlog_s": utterance.backlog_s,
                 "heard": " ".join(s.text.strip() for s in segments)}
        key = utterance.stream if utterance.stream is not None else (utterance.phrase or None)
        with self._lock:
            if utterance.phrase:
                self._last_final_phrase = max(self._last_final_phrase, utterance.phrase)   # no more interim digits for it
                self._interim_prev.pop(utterance.phrase, None)
            self._trace = trace
            return self.handle_segments(segments, already=self._sent.pop(key, None) if key is not None else None)

    @staticmethod
    def _stage_summary(marks: dict[str, float]) -> str:
        """': waited in queue 0, model-wait 0, prepare 40, decode 4600' (ms) for the Heard line."""
        parts = []
        for label, first, last in (("waited in queue", "queued", "dequeued"), ("model-wait", "asr_start", "asr_lock"),
                                   ("prepare", "asr_lock", "asr_setup"), ("decode", "asr_setup", "asr_done")):
            if first in marks and last in marks:
                parts.append(f"{label} {(marks[last] - marks[first]) * 1000:.0f}")
        return ": " + ", ".join(parts) if parts else ""

    def cancel_pending(self) -> None:
        """Forget a number that was only partly heard."""
        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
            self._session.cancel()
            if self._digit_session is not None:
                self._digit_session.cancel()

    def close(self) -> None:
        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
            if self._send_pending_on_stop and self._session.pending_number:
                # the STOP request / shutdown came before the silence timer ran out: "connect" is optional, so the
                # stop ends the number (otherwise a number spoken just before the stop would never be sent)
                self._execute(self._session.flush())
            self._session.cancel()
            if self._digit_session is not None:
                self._digit_session.cancel()
        self._digit_queue.put(None)
        self._digit_thread.join(timeout=2)
        self._output.close()
