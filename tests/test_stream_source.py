import functools
import http.server
import shutil
import socket
import subprocess
import threading
import time
import wave

import numpy as np
import pytest

av = pytest.importorskip("av")

from voice.audio_sources import PyAvStreamSource, StreamSource, build_source, _hide_password  # noqa: E402


def write_tone_wav(path, seconds=1.0, rate=8000, freq=500, amp=0.4):
    t = np.arange(int(seconds * rate)) / rate
    pcm = (amp * np.sin(2 * np.pi * freq * t) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())


@pytest.fixture
def http_server(tmp_path, test_host):
    write_tone_wav(tmp_path / "tone.wav")
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(tmp_path))
    handler.log_message = lambda *a, **k: None
    server = http.server.ThreadingHTTPServer((test_host, 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://{test_host}:{server.server_address[1]}/tone.wav"
    server.shutdown()


def collect(source):
    return list(source.frames())


def closed_port(host):
    sock = socket.socket()
    sock.bind((host, 0))
    port = sock.getsockname()[1]
    sock.close()  # nothing listens on this port any more
    return port


def test_reads_an_http_stream_and_resamples_to_16k(http_server):
    frames = collect(PyAvStreamSource(http_server, 16000, 512, reconnect_seconds=0))
    audio = np.concatenate(frames)
    assert all(len(f) == 512 and f.dtype == np.float32 for f in frames)
    assert 14500 < len(audio) < 16500                      # 1 s of 8 kHz audio became 16 kHz
    assert 0.3 < np.abs(audio[1000:]).max() < 0.5


def test_unreachable_stream_gives_a_clear_error(test_host):
    url = f"http://{test_host}:{closed_port(test_host)}/x.wav"
    with pytest.raises(ValueError, match="Cannot read audio stream"):
        collect(PyAvStreamSource(url, 16000, 512, reconnect_seconds=0, timeout_seconds=2))


def test_reconnects_after_a_failure_until_stopped(test_host):
    stop = threading.Event()
    url = f"http://{test_host}:{closed_port(test_host)}/x.wav"
    source = PyAvStreamSource(url, 16000, 512, reconnect_seconds=0.05, timeout_seconds=2, stop=stop)
    threading.Timer(0.6, stop.set).start()
    assert collect(source) == []                            # kept retrying quietly, then stopped


def test_empty_url_is_rejected():
    with pytest.raises(ValueError, match="stream_url is empty"):
        PyAvStreamSource("", 16000, 512)


def test_passwords_are_hidden_in_logs():
    assert _hide_password("rtsp://admin:secret@host:554/live") == "rtsp://***@host:554/live"
    assert _hide_password("rtsp://host:554/live") == "rtsp://host:554/live"


def test_build_source_picks_the_backend(make_cfg):
    cfg = make_cfg({"live.source": "stream", "live.stream_url": "rtsp://example/stream"})
    assert isinstance(build_source(cfg), PyAvStreamSource)
    cfg = make_cfg({"live.source": "stream", "live.stream_url": "rtsp://example/stream", "live.stream_backend": "ffmpeg"})
    assert isinstance(build_source(cfg), StreamSource)
    cfg = make_cfg({"live.source": "stream", "live.stream_backend": "gstreamer"})
    with pytest.raises(ValueError, match="stream_backend"):
        build_source(cfg)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs the ffmpeg program only to act as the sender")
def test_reads_mpegts_over_udp_from_a_real_sender(tmp_path, test_host):
    write_tone_wav(tmp_path / "t.wav", seconds=2.0)
    url = f"udp://{test_host}:{closed_port(test_host)}"
    frames = []
    # small probe sizes make a live UDP stream usable after a fraction of a second
    options = {"probesize": "32768", "analyzeduration": "500000", "fflags": "nobuffer"}
    source = PyAvStreamSource(url, 16000, 512, options=options, container_format="mpegts", reconnect_seconds=0, timeout_seconds=2)
    reader = threading.Thread(target=lambda: frames.extend(source.frames()), daemon=True)
    reader.start()
    time.sleep(0.5)
    sender = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-re", "-i", str(tmp_path / "t.wav"), "-c:a", "mp2", "-f", "mpegts", url],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    sender.wait(timeout=15)
    reader.join(timeout=15)   # ends by itself: a stream that goes silent after delivering audio is a normal end
    assert not reader.is_alive()
    source.close()
    audio = np.concatenate(frames)
    assert len(audio) > 20000 and np.abs(audio).max() > 0.3
