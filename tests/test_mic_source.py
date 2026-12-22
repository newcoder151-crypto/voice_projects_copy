import logging
import sys
import threading
import time
import types

import numpy as np
import pytest

from voice.audio_sources import MicrophoneSource, build_source


class Status:
    def __init__(self, overflow=False):
        self.input_overflow = overflow

    def __bool__(self):
        return self.input_overflow


class FakeStream:
    def __init__(self, kwargs):
        self.kwargs = kwargs
        self.callback = kwargs["callback"]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeSoundDevice(types.ModuleType):
    def __init__(self, native_rate):
        super().__init__("sounddevice")
        self.native_rate = native_rate
        self.streams = []
        self.queried = []

    def query_devices(self, device=None, kind=None):
        self.queried.append((device, kind))
        return {"name": "Fake microphone", "default_samplerate": self.native_rate}

    def InputStream(self, **kwargs):
        stream = FakeStream(kwargs)
        self.streams.append(stream)
        return stream


def install(monkeypatch, native_rate):
    fake = FakeSoundDevice(native_rate)
    monkeypatch.setitem(sys.modules, "sounddevice", fake)
    return fake


def tone(seconds, rate, amp=0.4, freq=440):
    t = np.arange(int(seconds * rate)) / rate
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def start_reader(source):
    frames = []
    thread = threading.Thread(target=lambda: frames.extend(source.frames()), daemon=True)
    thread.start()
    return frames, thread


def wait_for(condition, seconds=3.0):
    end = time.time() + seconds
    while time.time() < end:
        if condition():
            return True
        time.sleep(0.01)
    return False


def push(stream, audio, block, status=None):
    for i in range(0, len(audio), block):
        chunk = audio[i:i + block].reshape(-1, 1)
        stream.callback(chunk, len(chunk), None, status or Status())


def test_device_is_opened_at_its_own_rate_with_safe_settings_and_converted_to_16k(monkeypatch):
    fake = install(monkeypatch, 48000)
    stop = threading.Event()
    source = MicrophoneSource(16000, 512, None, latency="high", stop=stop)
    frames, thread = start_reader(source)
    assert wait_for(lambda: fake.streams)
    stream = fake.streams[0]
    assert stream.kwargs["samplerate"] == 48000 and stream.kwargs["latency"] == "high"
    assert stream.kwargs["blocksize"] == 0 and stream.kwargs["channels"] == 1 and stream.kwargs["dtype"] == "float32"
    assert fake.queried == [(None, "input")]

    push(stream, tone(1.0, 48000), block=960)                      # one second in 20 ms blocks
    assert wait_for(lambda: len(frames) >= 30)
    stop.set()
    thread.join(3)
    audio = np.concatenate(frames)
    assert all(len(f) == 512 for f in frames)
    assert 15000 < len(audio) <= 16100                            # one second at 16 kHz
    assert 0.35 < np.abs(audio[1000:]).max() < 0.45               # level preserved by the conversion


def test_a_device_that_already_runs_at_16k_is_not_converted(monkeypatch):
    fake = install(monkeypatch, 16000)
    stop = threading.Event()
    source = MicrophoneSource(16000, 512, None, stop=stop)
    frames, thread = start_reader(source)
    assert wait_for(lambda: fake.streams)
    audio = tone(0.5, 16000)
    push(fake.streams[0], audio, block=700)
    assert wait_for(lambda: len(frames) >= 15)
    stop.set()
    thread.join(3)
    expected = audio[: len(frames) * 512]
    assert np.array_equal(np.concatenate(frames), expected)


def test_lost_microphone_audio_is_reported(monkeypatch, caplog):
    fake = install(monkeypatch, 16000)
    stop = threading.Event()
    source = MicrophoneSource(16000, 512, None, stop=stop)
    with caplog.at_level(logging.WARNING):
        frames, thread = start_reader(source)
        assert wait_for(lambda: fake.streams)
        push(fake.streams[0], tone(0.2, 16000), block=512, status=Status(overflow=True))
        assert wait_for(lambda: "dropped audio" in caplog.text)
        stop.set()
        thread.join(3)
    assert source.overflows > 0


def test_backlog_is_measured_and_can_be_dropped(monkeypatch):
    source = MicrophoneSource(16000, 512, None)
    source._native_rate = 48000
    source._on_audio(tone(0.5, 48000).reshape(-1, 1), 24000, None, Status())
    source._on_audio(tone(0.5, 48000).reshape(-1, 1), 24000, None, Status())
    assert source.backlog_seconds() == pytest.approx(1.0)
    assert source.drop_backlog() == pytest.approx(1.0)
    assert source.backlog_seconds() == 0.0


def test_stopping_ends_the_stream_even_without_audio(monkeypatch):
    install(monkeypatch, 16000)
    stop = threading.Event()
    frames, thread = start_reader(MicrophoneSource(16000, 512, None, stop=stop))
    time.sleep(0.2)
    stop.set()
    thread.join(3)
    assert not thread.is_alive() and frames == []


def test_build_source_passes_the_microphone_settings(make_cfg):
    cfg = make_cfg({"live.source": "microphone", "live.microphone_device": 3, "live.microphone_latency": "low"})
    source = build_source(cfg)
    assert isinstance(source, MicrophoneSource) and source._device == 3 and source._latency == "low"
