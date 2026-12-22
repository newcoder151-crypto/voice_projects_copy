import importlib.metadata
import logging
import time

import numpy as np

from conftest import FakeTranscriber
from voice.asr import Transcriber
from voice.dial.service import DialService
from voice.live import LiveSegmenter, run_live
from voice.models import Utterance
from voice.timing import format_timeline
from voice.vad import min_silence_ms

FRAME = 512


# ------------------------------------------------------------------ the timeline text
def test_timeline_is_sorted_shows_each_stage_and_flags_the_slowest():
    marks = {"sent": 5.9, "speech_end_est": 0.0, "vad_end": 0.5, "asr_done": 5.8, "decision": 5.85, "queued": 0.5}
    text = format_timeline("LATENCY  DIAL 123", marks, {"asr_done": 'heard "dial 123"'}, target_ms=1000)
    lines = text.splitlines()
    assert lines[0] == "LATENCY  DIAL 123"
    assert "total 5900 ms from the end of speech" in lines[1] and "OVER TARGET" in lines[1]
    assert "silence-wait 500" in lines[2] and "decode 5300" in lines[2] and "send 50" in lines[2]
    stage_lines = lines[3:]
    assert [l for l in stage_lines if "<-- slowest" in l][0].endswith("Whisper finished decoding - heard \"dial 123\"   <-- slowest")
    assert stage_lines[0].lstrip().startswith("0 ms") and "you stopped speaking" in stage_lines[0]
    assert stage_lines[-1].lstrip().startswith("5900 ms")


def test_timeline_within_target_and_without_target():
    marks = {"speech_end_est": 0.0, "vad_end": 0.3, "asr_done": 0.8, "sent": 0.85}
    assert "within target" in format_timeline("t", marks, target_ms=1000).splitlines()[1]
    assert "target" not in format_timeline("t", marks).splitlines()[1]


def test_timeline_with_too_few_marks_is_just_the_title():
    assert format_timeline("title", {"sent": 1.0}) == "title"


# ------------------------------------------------------------------ marks made by the live segmenter and run_live
class _EnergyVAD:
    def __init__(self, quiet_frames=5):
        self.quiet_frames, self.active, self.quiet = quiet_frames, False, 0

    def process(self, frame):
        loud = float(np.abs(frame).mean()) > 0.1
        if not self.active:
            if loud:
                self.active, self.quiet = True, 0
                return "start"
            return None
        self.quiet = 0 if loud else self.quiet + 1
        if self.quiet >= self.quiet_frames:
            self.active = False
            return "end"
        return None

    def reset(self):
        self.active, self.quiet = False, 0


def _segment(clock):
    return LiveSegmenter(vad=_EnergyVAD(), sample_rate=16000, frame_samples=FRAME, pre_roll_ms=64, min_speech_ms=100,
                         max_utterance_sec=20, trailing_silence_ms=160, clock=clock)


def test_segmenter_marks_the_end_of_speech_before_the_silence_that_confirmed_it():
    now = [100.0]
    seg = _segment(lambda: now[0])
    loud, quiet = np.full(FRAME, 0.5, dtype=np.float32), np.zeros(FRAME, dtype=np.float32)
    out = []
    for frame in [quiet] * 3 + [loud] * 10 + [quiet] * 6:
        now[0] += 0.032
        out += seg.feed(frame)
    assert len(out) == 1
    marks = out[0].marks
    assert marks["vad_end"] > marks["speech_end_est"] > marks["speech_start"]
    assert abs((marks["vad_end"] - marks["speech_end_est"]) - 5 * (FRAME / 16000)) < 1e-6  # 160 ms of trailing silence


def test_run_live_adds_queue_marks_and_the_backlog():
    class Source:
        def frames(self):
            yield from [np.zeros(FRAME, dtype=np.float32)] * 3 + [np.full(FRAME, 0.5, dtype=np.float32)] * 10
            yield from [np.zeros(FRAME, dtype=np.float32)] * 8

        def close(self):
            pass

    seen = []
    import threading
    run_live(Source(), _segment(time.monotonic), seen.append, threading.Event())
    assert len(seen) == 1
    marks = seen[0].marks
    assert marks["vad_end"] <= marks["queued"] <= marks["dequeued"]
    assert seen[0].backlog_s == 0.0


# ------------------------------------------------------------------ the dial service prints the timeline
def _service(make_cfg, transcriber, **overrides):
    return DialService(make_cfg({"dial.udp.dry_run": True, **overrides}), transcriber, tag="[OC 1.2.3.4]")


def _utterance(base=1000.0):
    return Utterance(np.zeros(64000, dtype=np.float32), 0.0, 4.0, marks={
        "speech_end_est": base, "vad_end": base + 0.3, "queued": base + 0.3, "dequeued": base + 0.31})


def test_a_dialled_number_logs_the_latency_timeline(make_cfg, caplog):
    caplog.set_level(logging.INFO)
    service = _service(make_cfg, FakeTranscriber("Dial 8783987359 connect"))
    try:
        assert service.handle_utterance(_utterance(time.monotonic() - 0.4)) == ["018783987359"]
    finally:
        service.close()
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "[OC 1.2.3.4] LATENCY  DIAL 8783987359  (connect spoken)" in text
    assert "total " in text and "stages (ms):" in text and "<-- slowest" in text
    assert 'heard "Dial 8783987359 connect"' in text
    assert "message sent on the network" in text


def test_a_number_closed_by_the_silence_timer_shows_the_wait_for_connect(make_cfg, caplog):
    caplog.set_level(logging.INFO)
    service = _service(make_cfg, FakeTranscriber("Dial 8783987359"), **{"dial.number_timeout_seconds": 0.2})
    try:
        service.handle_utterance(_utterance(time.monotonic() - 0.4))
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline and not any("LATENCY" in r.getMessage() for r in caplog.records):
            time.sleep(0.05)
    finally:
        service.close()
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "no more digits (connect was not spoken)" in text
    assert "waited-for-connect" in text and "'connect' was not heard" in text


def test_timeline_can_be_switched_off(make_cfg, caplog):
    caplog.set_level(logging.INFO)
    service = _service(make_cfg, FakeTranscriber("Dial 8783987359 connect"), **{"timing.enabled": False})
    try:
        service.handle_utterance(_utterance())
    finally:
        service.close()
    assert not any("LATENCY" in r.getMessage() for r in caplog.records)


def test_heard_line_shows_how_long_recognition_took(make_cfg, caplog):
    caplog.set_level(logging.INFO)
    service = _service(make_cfg, FakeTranscriber("Dial 12345 connect"))
    try:
        service.handle_utterance(_utterance())
    finally:
        service.close()
    heard = [r.getMessage() for r in caplog.records if "Heard:" in r.getMessage()]
    assert heard and 'Heard: "Dial 12345 connect"' in heard[0] and "recognised in" in heard[0]


# ------------------------------------------------------------------ the Whisper wrapper
class _Info:
    language = "en"
    duration = 3.0


class _Seg:
    def __init__(self, text="dial 1"):
        self.start, self.end, self.text, self.avg_logprob = 0.0, 1.0, text, -0.1


class _Model:
    def __init__(self, fail=False):
        self.calls, self.fail = [], fail

    def transcribe(self, audio, **kwargs):
        self.calls.append(kwargs)
        if self.fail:
            raise RuntimeError("boom")
        return iter([_Seg()]), _Info()


def _transcriber(monkeypatch, make_cfg, tmp_path, model, overrides=None):
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "16.1.0")
    (tmp_path / "m").mkdir(exist_ok=True)
    cfg = make_cfg({"asr.model_path": str(tmp_path / "m"), "asr.beam_size": 5, **(overrides or {})})
    monkeypatch.setattr(Transcriber, "_create_model", lambda self: model)
    return Transcriber(cfg)


def test_transcription_records_when_the_model_was_free_and_when_decoding_finished(monkeypatch, make_cfg, tmp_path):
    model = _Model()
    asr = _transcriber(monkeypatch, make_cfg, tmp_path, model)
    assert asr.last_timing() is None
    asr.transcribe_array(np.zeros(32000, dtype=np.float32), profile="dial")
    timing = asr.last_timing()
    marks = timing["marks"]
    assert marks["asr_start"] <= marks["asr_lock"] <= marks["asr_setup"] <= marks["asr_done"]
    assert timing["audio_seconds"] == 2.0 and timing["beam_size"] == 1


def test_the_dial_profile_decodes_with_its_own_beam_size_others_keep_the_global_one(monkeypatch, make_cfg, tmp_path):
    model = _Model()
    asr = _transcriber(monkeypatch, make_cfg, tmp_path, model)
    audio = np.zeros(16000, dtype=np.float32)
    asr.transcribe_array(audio, profile="dial")
    asr.transcribe_array(audio, profile="transcribe")
    asr.transcribe_array(audio)
    assert [c["beam_size"] for c in model.calls] == [1, 5, 5]


def test_the_profile_setting_is_ignored_after_an_out_of_memory_step_down(monkeypatch, make_cfg, tmp_path):
    asr = _transcriber(monkeypatch, make_cfg, tmp_path, _Model(), {"asr.decode": {"dial": {"beam_size": 3}}})
    assert asr._decode_settings("dial")[0] == 3
    asr._stepped_down = True
    assert asr._decode_settings("dial")[0] == 5


def test_timing_is_kept_per_thread(monkeypatch, make_cfg, tmp_path):
    import threading
    asr = _transcriber(monkeypatch, make_cfg, tmp_path, _Model())
    asr.transcribe_array(np.zeros(16000, dtype=np.float32), profile="dial")
    other = []
    thread = threading.Thread(target=lambda: other.append(asr.last_timing()))
    thread.start()
    thread.join()
    assert other == [None] and asr.last_timing() is not None


def test_warm_up_runs_the_model_and_reports_each_run(monkeypatch, make_cfg, tmp_path, caplog):
    caplog.set_level(logging.INFO)
    model = _Model()
    asr = _transcriber(monkeypatch, make_cfg, tmp_path, model)
    durations = asr.warm_up(language="en", profile="dial", seconds=1.0, runs=2)
    assert len(durations) == 2 and len(model.calls) == 2
    assert model.calls[0]["language"] == "en" and model.calls[0]["beam_size"] == 1
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "ASR warm-up run 1/2" in text and "ASR warm-up run 2/2" in text


def test_a_failing_warm_up_never_stops_the_program(monkeypatch, make_cfg, tmp_path):
    asr = _transcriber(monkeypatch, make_cfg, tmp_path, _Model(fail=True))
    assert asr.warm_up(seconds=1.0, runs=2) == []


# ------------------------------------------------------------------ shorter silence for the dial only
def test_dial_silence_overrides_the_global_one_only_for_the_dial(make_cfg):
    cfg = make_cfg({"live.vad.min_silence_ms": 500, "dial.live.min_silence_ms": 300})
    assert min_silence_ms(cfg, "dial") == 300
    assert min_silence_ms(cfg, "transcribe") == 500
    assert min_silence_ms(cfg) == 500


def test_shipped_settings_have_a_dial_silence_longer_than_a_pause_inside_a_number(make_cfg):
    cfg = make_cfg()
    assert min_silence_ms(cfg, "dial") >= 700  # a shorter wait cut "1800 ... 4038" into two phrases on the target machine
    assert min_silence_ms(cfg, "transcribe") == 500
    assert cfg.get("asr.decode.dial.beam_size") == 1
    assert cfg.get("asr.warmup.enabled") is True and cfg.get("timing.enabled") is True


# ------------------------------------------------------------------ a number split into two phrases (real log from the target machine)
def _segments(text, confidence):
    from voice.models import Segment
    return [Segment(0.0, 2.0, text, confidence, "en")]


def test_a_number_split_in_two_phrases_with_confidence_047_is_dialled_with_the_shipped_settings(make_cfg):
    fake = FakeTranscriber(script=[_segments("dial 1800", 0.47), _segments("4038 connect", 0.51)])
    service = DialService(make_cfg({"dial.udp.dry_run": True}), fake)
    try:
        sent = service.handle_utterance(_utterance()) + service.handle_utterance(_utterance())
    finally:
        service.close()
    assert sent == ["0118004038"]


def test_a_dropped_low_confidence_dial_command_is_logged_not_silent(make_cfg, caplog):
    caplog.set_level(logging.INFO)
    fake = FakeTranscriber(script=[_segments("dial 1800", 0.47), _segments("4038 connect", 0.51)])
    service = DialService(make_cfg({"dial.udp.dry_run": True, "dial.min_confidence": 0.5}), fake)
    try:
        sent = service.handle_utterance(_utterance()) + service.handle_utterance(_utterance())
    finally:
        service.close()
    assert sent == []
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "Ignored a phrase with a dial command: Whisper was only 0.47 sure (dial.min_confidence is 0.50)" in text


def test_heard_line_splits_the_recognition_time_into_stages(make_cfg, caplog):
    caplog.set_level(logging.INFO)

    class Timed(FakeTranscriber):
        def last_timing(self):
            return {"marks": {"asr_start": 10.0, "asr_lock": 10.0, "asr_setup": 10.04, "asr_done": 14.64}}

    service = _service(make_cfg, Timed("Dial 12345 connect"))
    try:
        utterance = _utterance()
        utterance.marks.update(queued=5.0, dequeued=5.25)
        service.handle_utterance(utterance)
    finally:
        service.close()
    heard = [r.getMessage() for r in caplog.records if "Heard:" in r.getMessage()][0]
    assert "waited in queue 250, model-wait 0, prepare 40, decode 4600" in heard
