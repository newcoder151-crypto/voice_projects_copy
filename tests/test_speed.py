"""Faster file transcription (batched decoding) and the neat GPU / CPU readout."""
import importlib.metadata
import logging
import sys
import threading
import time
import types
from functools import partial

import pytest

from voice.asr import Transcriber
from voice.progress import FileProgress
from voice.resources import ResourceMonitor, describe_device, read_cpu_times


# ---------------------------------------------------------------- device description and live load

def test_start_up_line_names_the_gpu_or_the_cpu():
    gpu = describe_device("cuda", 0, query=lambda fields, index: ["NVIDIA GeForce RTX 3050", "4096"])
    assert gpu == "GPU 0 (NVIDIA GeForce RTX 3050, 4.0 GB)"
    assert describe_device("cuda", 1, query=lambda fields, index: None) == "GPU 1"  # nvidia-smi not available
    assert describe_device("cpu").startswith("CPU (") and "core" in describe_device("cpu")


def test_gpu_status_is_percent_and_memory():
    monitor = ResourceMonitor("cuda", 0, query=lambda fields, index: ["91", "3482", "6144"])
    assert monitor.status() == "GPU 91% · 3.4/6.0 GB"


def test_gpu_status_falls_back_to_the_word_gpu_when_nothing_can_be_read():
    assert ResourceMonitor("cuda", 0, query=lambda fields, index: None).status() == "GPU"
    assert ResourceMonitor("cuda", 0, query=lambda fields, index: ["n/a", "x", "y"]).status() == "GPU"


def test_status_is_read_at_most_once_a_second():
    calls, now = [], [0.0]
    monitor = ResourceMonitor("cuda", 0, query=lambda f, i: (calls.append(1), ["50", "1024", "4096"])[1], clock=lambda: now[0])
    monitor.status(); monitor.status()
    assert len(calls) == 1
    now[0] = 1.5
    monitor.status()
    assert len(calls) == 2


def test_cpu_status_is_the_load_since_the_last_reading():
    readings = iter([(100.0, 1000.0), (150.0, 1100.0), (150.0, 1100.0)])
    now = [0.0]
    monitor = ResourceMonitor("cpu", cpu_times=lambda: next(readings), clock=lambda: now[0])
    assert monitor.status() == "CPU 50%"  # 50 busy of 100 passed
    now[0] = 2.0
    assert monitor.status() == "CPU"  # no time passed between the two readings: nothing to report


def test_cpu_counters_are_read_from_proc_stat(tmp_path):
    stat = tmp_path / "stat"
    stat.write_text("cpu  100 0 50 800 50 0 0 0 0 0\ncpu0 1 2 3 4 5 6 7 8 9 10\n")
    assert read_cpu_times(str(stat)) == (150.0, 1000.0)  # busy = everything but idle and iowait
    assert read_cpu_times(str(tmp_path / "missing")) is None


# ---------------------------------------------------------------- the bar shows the status

def test_bar_status_is_refreshed_and_stops_with_the_bar():
    seen = []
    bar = FileProgress("a.m4a", enabled=True, min_seconds=1, status=lambda: (seen.append(1), "GPU 80%")[1])
    bar.begin(100)
    deadline = time.monotonic() + 8
    while not seen and time.monotonic() < deadline:
        time.sleep(0.02)
    assert seen, "the status was never read"
    bar.close(finished=True)
    count = len(seen)
    time.sleep(2.2)
    assert len(seen) <= count + 1  # the refresh thread has stopped


def test_a_status_that_fails_never_disturbs_the_bar():
    def broken():
        raise OSError("no nvidia-smi")

    bar = FileProgress("a.m4a", enabled=True, min_seconds=1, status=broken)
    bar.begin(100)
    bar.update_to(50)
    bar.close(finished=True)  # no exception


# ---------------------------------------------------------------- batched decoding

class _Model:
    class model:
        device = "cuda"


class _Seg:
    def __init__(self, start, end, text):
        self.start, self.end, self.text, self.avg_logprob = start, end, text, -0.1


class _Info:
    language, language_probability, duration = "hi", 0.99, 120.0


class _PlainModel(_Model):
    def __init__(self):
        self.calls = []

    def transcribe(self, audio, **kwargs):
        self.calls.append(kwargs)
        return iter([_Seg(0.0, 2.0, "plain")]), _Info()


class _FakeBatched:
    """Stands in for faster_whisper.BatchedInferencePipeline."""

    instances, fail_above, script = [], None, []

    def __init__(self, model):
        self.model, self.calls = model, []
        _FakeBatched.instances.append(self)

    def transcribe(self, audio, batch_size=16, **kwargs):
        self.calls.append({"batch_size": batch_size, **kwargs})
        if _FakeBatched.script:  # errors to raise on the next calls, in order
            raise _FakeBatched.script.pop(0)
        if _FakeBatched.fail_above is not None and batch_size > _FakeBatched.fail_above:
            raise RuntimeError("CUDA failed with error out of memory")
        return iter([_Seg(0.0, 2.0, "batched")]), _Info()


def all_calls():
    return [call for pipeline in _FakeBatched.instances for call in pipeline.calls]


def _transcriber(monkeypatch, make_cfg, tmp_path, **overrides):
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "16.1.0")
    (tmp_path / "m").mkdir(exist_ok=True)
    cfg = make_cfg({"asr.model_path": str(tmp_path / "m"), "asr.device": "cuda", "asr.batch_size": 8, **overrides})
    model = _PlainModel()
    created = []
    monkeypatch.setattr(Transcriber, "_create_model", lambda self: (created.append(self._compute_type), model)[1])
    _FakeBatched.instances, _FakeBatched.fail_above, _FakeBatched.script = [], None, []
    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(BatchedInferencePipeline=_FakeBatched))
    transcriber = Transcriber(cfg)
    transcriber.created = created  # the compute type of every model load, in order
    return transcriber, model


def test_files_are_decoded_in_batches_on_the_gpu(monkeypatch, make_cfg, tmp_path):
    transcriber, model = _transcriber(monkeypatch, make_cfg, tmp_path)
    segments = transcriber.transcribe_file(tmp_path / "a.wav", profile="transcribe", show_progress=False)
    assert [s.text for s in segments] == ["batched"] and model.calls == []
    call = _FakeBatched.instances[0].calls[0]
    assert call["batch_size"] == 8 and call["without_timestamps"] is False and call["vad_filter"] is True


def test_batched_mode_keeps_word_timestamps_for_speaker_labels(monkeypatch, make_cfg, tmp_path):
    transcriber, _ = _transcriber(monkeypatch, make_cfg, tmp_path)
    transcriber.transcribe_file(tmp_path / "a.wav", profile="transcribe", show_progress=False, word_timestamps=True)
    assert _FakeBatched.instances[0].calls[0]["word_timestamps"] is True


def test_live_phrases_and_dial_never_use_batches(monkeypatch, make_cfg, tmp_path):
    import numpy as np

    transcriber, model = _transcriber(monkeypatch, make_cfg, tmp_path)
    transcriber.transcribe_array(np.zeros(16000, dtype=np.float32), profile="dial")
    assert _FakeBatched.instances == [] and len(model.calls) == 1


@pytest.mark.parametrize("overrides", [{"asr.batch_size": 0}, {"asr.batch_size": 1}])
def test_batching_can_be_turned_off(monkeypatch, make_cfg, tmp_path, overrides):
    transcriber, model = _transcriber(monkeypatch, make_cfg, tmp_path, **overrides)
    assert [s.text for s in transcriber.transcribe_file(tmp_path / "a.wav", show_progress=False)] == ["plain"]
    assert _FakeBatched.instances == []


def test_out_of_memory_first_halves_the_batch_and_reloads_the_model_each_time(monkeypatch, make_cfg, tmp_path, caplog):
    transcriber, _ = _transcriber(monkeypatch, make_cfg, tmp_path)
    _FakeBatched.fail_above = 2
    with caplog.at_level(logging.WARNING):
        segments = transcriber.transcribe_file(tmp_path / "a.wav", profile="transcribe", show_progress=False)
    assert [s.text for s in segments] == ["batched"]
    assert [c["batch_size"] for c in all_calls()] == [8, 4, 2]
    assert len(transcriber.created) == 3  # a model that just failed is never reused: reloaded after each error
    assert transcriber._compute_type == "float32" and transcriber._device == "cuda"  # precision untouched
    assert caplog.text.count("GPU out of memory") == 2 and "continuing with" not in caplog.text


def test_the_reported_crash_cuda_error_after_out_of_memory_steps_down_instead_of_stopping(monkeypatch, make_cfg, tmp_path, caplog):
    transcriber, _ = _transcriber(monkeypatch, make_cfg, tmp_path)
    _FakeBatched.script = [RuntimeError("CUDA failed with error out of memory"),
                           RuntimeError("parallel_for failed: cudaErrorInvalidDevice: invalid device ordinal")]
    with caplog.at_level(logging.WARNING):
        segments = transcriber.transcribe_file(tmp_path / "a.wav", profile="transcribe", show_progress=False)
    assert [s.text for s in segments] == ["batched"]
    assert transcriber.created == ["float32", "float32", "int8"]  # reloaded; the 2nd error moved to the next setting
    assert "GPU error: continuing with device=cuda compute_type=int8" in caplog.text


def test_a_cuda_error_without_a_previous_out_of_memory_is_not_hidden(monkeypatch, make_cfg, tmp_path):
    transcriber, _ = _transcriber(monkeypatch, make_cfg, tmp_path)
    _FakeBatched.script = [RuntimeError("parallel_for failed: cudaErrorInvalidDevice: invalid device ordinal")]
    with pytest.raises(RuntimeError, match="invalid device ordinal"):
        transcriber.transcribe_file(tmp_path / "a.wav", profile="transcribe", show_progress=False)


def test_batch_of_one_means_the_normal_mode_before_any_precision_change(monkeypatch, make_cfg, tmp_path):
    transcriber, model = _transcriber(monkeypatch, make_cfg, tmp_path, **{"asr.batch_size": 2})
    _FakeBatched.fail_above = 0
    segments = transcriber.transcribe_file(tmp_path / "a.wav", profile="transcribe", show_progress=False)
    assert [s.text for s in segments] == ["plain"] and len(model.calls) == 1


def test_ready_line_says_gpu_or_cpu_neatly(monkeypatch, make_cfg, tmp_path, caplog):
    transcriber, _ = _transcriber(monkeypatch, make_cfg, tmp_path, **{"asr.compute_type": "int8_float16"})
    monkeypatch.setattr("voice.asr.describe_device", lambda device, index: "GPU 0 (NVIDIA GeForce RTX 3050, 4.0 GB)")
    with caplog.at_level(logging.INFO):
        transcriber.load()
    assert "ASR model ready: GPU 0 (NVIDIA GeForce RTX 3050, 4.0 GB), int8_float16, beam 5, batch 8" in caplog.text


# ---------------------------------------------------------------- batch size from the free GPU memory

@pytest.mark.parametrize("used, total, beam, reserve, expected", [
    (2600, 4096, 1, 700, 1),    # the 4 GB card: after the model and the speaker model there is room for one piece
    (2600, 8192, 1, 700, 10),
    (2600, 8192, 5, 700, 2),    # a beam search needs several times the memory per piece
    (1000, 24576, 1, 0, 16),    # never more than 16
])
def test_auto_batch_follows_the_free_gpu_memory(monkeypatch, make_cfg, tmp_path, used, total, beam, reserve, expected):
    transcriber, _ = _transcriber(monkeypatch, make_cfg, tmp_path, **{"asr.batch_size": "auto", "asr.batch_reserve_mb": reserve})
    monkeypatch.setattr("voice.asr.gpu_memory_mb", lambda index: (used, total))
    assert transcriber._resolve_batch(beam) == expected


def test_auto_batch_without_nvidia_smi_is_a_modest_four(monkeypatch, make_cfg, tmp_path):
    transcriber, _ = _transcriber(monkeypatch, make_cfg, tmp_path, **{"asr.batch_size": "auto"})
    monkeypatch.setattr("voice.asr.gpu_memory_mb", lambda index: None)
    assert transcriber._resolve_batch(1) == 4


def test_a_lowered_batch_is_remembered_for_the_next_files(monkeypatch, make_cfg, tmp_path):
    transcriber, _ = _transcriber(monkeypatch, make_cfg, tmp_path)
    _FakeBatched.fail_above = 2
    transcriber.transcribe_file(tmp_path / "a.wav", profile="transcribe", show_progress=False)
    before = len(all_calls())
    transcriber.transcribe_file(tmp_path / "b.wav", profile="transcribe", show_progress=False)
    assert [c["batch_size"] for c in all_calls()[before:]] == [2]  # starts at the size that worked, no new out-of-memory


# ---------------------------------------------------------------- warm-up for audio files

def test_file_warm_up_runs_one_batched_pass_of_the_real_size(monkeypatch, make_cfg, tmp_path, caplog):
    transcriber, model = _transcriber(monkeypatch, make_cfg, tmp_path)
    with caplog.at_level(logging.INFO):
        transcriber.warm_up(language="hi", profile="transcribe", seconds=1.0, runs=1, for_files=True)
    (call,) = all_calls()
    assert call["batch_size"] == 8 and call["vad_filter"] is False and call["language"] == "hi"
    assert len(call["clip_timestamps"]) == 8 and call["clip_timestamps"][1] == {"start": 30.0, "end": 60.0}
    assert call["max_new_tokens"] == 24
    assert [r.getMessage() for r in caplog.records if "warm-up" in r.getMessage()][0].startswith("ASR warm-up done in")
    assert len(model.calls) == 1  # the one short plain run that starts the GPU kernels


def test_file_warm_up_is_skipped_when_only_one_piece_fits(monkeypatch, make_cfg, tmp_path):
    transcriber, _ = _transcriber(monkeypatch, make_cfg, tmp_path, **{"asr.batch_size": 1})
    transcriber.warm_up(profile="transcribe", seconds=1.0, runs=1, for_files=True)
    assert _FakeBatched.instances == []


def test_warm_up_finds_a_batch_that_fits_before_the_real_file(monkeypatch, make_cfg, tmp_path):
    transcriber, _ = _transcriber(monkeypatch, make_cfg, tmp_path)
    _FakeBatched.fail_above = 4
    transcriber.warm_up(profile="transcribe", seconds=1.0, runs=1, for_files=True)
    assert [c["batch_size"] for c in all_calls()] == [8, 4]
    before = len(all_calls())
    transcriber.transcribe_file(tmp_path / "a.wav", profile="transcribe", show_progress=False)
    assert [c["batch_size"] for c in all_calls()[before:]] == [4]  # the file starts at the size the warm-up proved


def test_a_failing_file_warm_up_never_stops_the_program(monkeypatch, make_cfg, tmp_path, caplog):
    transcriber, _ = _transcriber(monkeypatch, make_cfg, tmp_path)
    _FakeBatched.script = [ValueError("something unexpected")]
    with caplog.at_level(logging.WARNING):
        transcriber.warm_up(profile="transcribe", seconds=1.0, runs=1, for_files=True)
    assert "Batched warm-up failed" in caplog.text


def test_cli_asks_for_the_file_warm_up_only_for_transcribe(make_cfg):
    from voice.cli import _warm_up

    calls = []

    class Recorder:
        def warm_up(self, **kwargs):
            calls.append(kwargs)

    _warm_up(make_cfg(), Recorder(), "transcribe", for_files=True)
    assert calls[0]["for_files"] is True and calls[0]["runs"] == 1 and calls[0]["profile"] == "transcribe"
    calls.clear()
    _warm_up(make_cfg(), Recorder(), "dial")
    assert "for_files" not in calls[0] and calls[0]["runs"] == 2  # dial keeps its own warm-up exactly as before
