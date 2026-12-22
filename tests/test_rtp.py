import socket
import struct
import threading
import time

import numpy as np
import pytest

from conftest import FakeTranscriber
from test_live import EnergyVAD, make  # noqa: F401
from voice.dial.service import DialService
from voice.live import run_live
from voice.rtp import (
    RtpSource,
    StreamResampler,
    decode_audio_payload,
    encode_l16,
    encode_pcmu,
    packetize,
    parse_rtp,
)


def rtp(payload=b"\x00" * 160, pt=0, seq=0, ts=0, ssrc=7, b0=0x80, marker=False):
    return struct.pack("!BBHII", b0, pt | (0x80 if marker else 0), seq, ts, ssrc) + payload


def tone(seconds, rate, freq=440, amp=0.5):
    t = np.arange(int(seconds * rate)) / rate
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


# ------------------------------------------------------------------ parsing
def test_parse_basic_packet():
    p = parse_rtp(rtp(b"abc", pt=8, seq=65535, ts=123456, ssrc=99, marker=True))
    assert (p.payload_type, p.seq, p.timestamp, p.ssrc, p.marker, p.payload) == (8, 65535, 123456, 99, True, b"abc")


def test_parse_skips_csrc_extension_and_padding():
    csrc = struct.pack("!II", 1, 2)
    ext = struct.pack("!HH", 0xBEDE, 1) + b"\x00\x00\x00\x00"
    padding = b"\x00\x00\x03"
    data = rtp(csrc + ext + b"AUDIO" + padding, b0=0x80 | 0x20 | 0x10 | 2)
    assert parse_rtp(data).payload == b"AUDIO"


@pytest.mark.parametrize(
    "data",
    [b"", b"\x80" * 5, rtp(b0=0x40), struct.pack("!BBHII", 0x80, 200, 0, 0, 0) + b"x" * 20],  # short, v1, RTCP
)
def test_parse_rejects_non_rtp(data):
    assert parse_rtp(data) is None


# ------------------------------------------------------------------ codecs
def test_g711_reference_values():
    mulaw = (decode_audio_payload("pcmu", bytes([0xFF, 0x00, 0x80])) * 32768).round().astype(int)
    alaw = (decode_audio_payload("pcma", bytes([0xD5, 0x55, 0xAA, 0x2A])) * 32768).round().astype(int)
    assert list(mulaw) == [0, -32124, 32124]
    assert list(alaw) == [8, -8, 32256, -32256]


def test_pcmu_roundtrip_and_l16_byte_order():
    x = tone(0.5, 8000)
    assert np.abs(decode_audio_payload("pcmu", encode_pcmu(x)) - x).max() < 0.02
    assert np.allclose(decode_audio_payload("l16", encode_l16(x)), x, atol=1e-4)
    little = np.array([1000, -1000], dtype="<i2").tobytes()
    assert list(decode_audio_payload("pcm_s16le", little) * 32768) == [1000, -1000]
    stereo = np.array([1000, 3000, -2000, -4000], dtype=">i2").tobytes()
    assert list(decode_audio_payload("l16", stereo, channels=2) * 32768) == [2000, -3000]


# ------------------------------------------------------------------ resampling
def test_resampler_length_and_chunk_independence():
    x = tone(1.0, 8000, freq=300)
    whole = StreamResampler(8000, 16000).process(x)
    assert abs(len(whole) - 16000) <= 2
    r = StreamResampler(8000, 16000)
    chunked = np.concatenate([r.process(x[i:i + 160]) for i in range(0, len(x), 160)])
    n = min(len(whole), len(chunked))
    assert np.allclose(whole[:n], chunked[:n], atol=1e-5)
    # a 300 Hz tone must still be a 300 Hz tone: compare with a tone generated at 16 kHz
    ref = tone(1.0, 16000, freq=300)
    assert np.abs(chunked[100:15000] - ref[100:15000]).max() < 0.02


def test_downsampling_filters_high_frequencies():
    low = StreamResampler(16000, 8000).process(tone(1.0, 16000, freq=1000))
    high = StreamResampler(16000, 8000).process(tone(1.0, 16000, freq=7000))  # would alias to 1 kHz
    assert np.abs(low[500:]).max() > 0.4
    assert np.abs(high[500:]).max() < 0.05


def test_resampler_passthrough_same_rate():
    x = tone(0.1, 16000)
    assert np.array_equal(StreamResampler(16000, 16000).process(x), x)


def test_packetize_then_parse_roundtrip():
    x = tone(0.1, 8000)
    packets = list(packetize(x, 8000, "pcmu", 0, packet_ms=20, seq=65534))
    assert len(packets) == 5
    parsed = [parse_rtp(p) for p in packets]
    assert [p.seq for p in parsed] == [65534, 65535, 0, 1, 2]
    assert [p.timestamp for p in parsed] == [0, 160, 320, 480, 640]
    audio = np.concatenate([decode_audio_payload("pcmu", p.payload) for p in parsed])
    assert np.abs(audio - x).max() < 0.02


# ------------------------------------------------------------------ source logic (no sockets)
CODECS = {0: {"codec": "pcmu", "rate": 8000}, 8: {"codec": "pcma", "rate": 8000}, 96: {"codec": "l16", "rate": 16000}}


def source(**kw):
    return RtpSource("localhost", 0, codecs=CODECS, **kw)


ADDR = ("sender", 4000)


def feed(src, packet, now=100.0):
    return src._handle_datagram(packet, ADDR, now)


def test_unknown_payload_type_is_ignored():
    assert feed(source(), rtp(pt=101)) is None  # e.g. telephone-event / DTMF


def test_first_packet_gets_lead_silence_then_audio():
    out = feed(source(), rtp(encode_pcmu(tone(0.02, 8000)), seq=10))
    lead = int(0.6 * 16000)
    assert len(out) > lead and not out[:lead].any() and out[lead:].any()


def test_late_and_duplicate_packets_are_dropped_and_gaps_filled():
    src = source()
    audio = encode_pcmu(tone(0.02, 8000))
    first = feed(src, rtp(audio, seq=5), 100.0)
    assert first is not None
    assert len(feed(src, rtp(audio, seq=6), 100.02)) == 320          # 20 ms at 16 kHz
    assert feed(src, rtp(audio, seq=6), 100.03) is None              # duplicate
    assert feed(src, rtp(audio, seq=4), 100.03) is None              # late
    filled = feed(src, rtp(audio, seq=9), 100.06)                    # packets 7 and 8 were lost
    assert len(filled) == 320 * 3 and not filled[:640].any()


def test_sequence_wraparound_is_continuous():
    src = source()
    audio = encode_pcmu(tone(0.02, 8000))
    feed(src, rtp(audio, seq=65535), 100.0)
    out = feed(src, rtp(audio, seq=0), 100.02)
    assert len(out) == 320  # no gap fill, not dropped


def test_large_jump_is_not_filled():
    src = source(max_gap_fill_ms=200)
    audio = encode_pcmu(tone(0.02, 8000))
    feed(src, rtp(audio, seq=1), 100.0)
    assert len(feed(src, rtp(audio, seq=500), 100.02)) == 320


def test_second_sender_ignored_until_first_stops():
    src = source(stream_switch_seconds=2.0)
    audio = encode_pcmu(tone(0.02, 8000))
    feed(src, rtp(audio, seq=1, ssrc=1), 100.0)
    assert feed(src, rtp(audio, seq=1, ssrc=2), 100.5) is None
    out = feed(src, rtp(audio, seq=1, ssrc=2), 103.0)   # first sender silent for 3 s: switch
    assert out is not None and len(out) > 9000          # includes lead silence


def test_payload_type_can_change_mid_stream():
    src = source()
    feed(src, rtp(encode_pcmu(tone(0.02, 8000)), pt=0, seq=1), 100.0)
    out = feed(src, rtp(encode_l16(tone(0.02, 16000)), pt=96, seq=2), 100.02)
    assert len(out) == 320


def test_raw_mode_accepts_bare_pcm():
    src = RtpSource("localhost", 0, mode="raw", raw={"codec": "pcm_s16le", "rate": 8000})
    data = (tone(0.02, 8000) * 32767).astype("<i2").tobytes()
    out = src._handle_datagram(data, ADDR, 100.0)
    assert 300 <= len(out) <= 320


def test_bad_settings_give_clear_errors():
    with pytest.raises(ValueError, match="Unsupported codec"):
        RtpSource("localhost", 0, codecs={0: {"codec": "amr", "rate": 8000}})
    with pytest.raises(ValueError, match="codecs is empty"):
        RtpSource("localhost", 0, codecs={})
    with pytest.raises(ValueError, match="mode"):
        RtpSource("localhost", 0, mode="tcp", codecs=CODECS)


def test_port_in_use_is_reported(test_host):
    first = RtpSource(test_host, 0, codecs=CODECS)
    port = first.start()
    try:
        # SO_REUSEADDR lets UDP share a port on some systems, so only check the message when it fails
        try:
            RtpSource(test_host, port, codecs=CODECS).start()
        except ValueError as exc:
            assert "Cannot listen on UDP" in str(exc)
    finally:
        first.close()


def test_from_config_project_override(make_cfg):
    cfg = make_cfg({"live.rtp.host": "localhost", "live.rtp.port": 7000, "dial.rtp.port": 7002, "transcribe.rtp.port": 7004})
    assert RtpSource.from_config(cfg, "dial")._port == 7002
    assert RtpSource.from_config(cfg, "transcribe")._port == 7004
    assert RtpSource.from_config(cfg, None)._port == 7000


# ------------------------------------------------------------------ real UDP, end to end
def send_all(packets, host, port, pause=0.0):
    sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    for p in packets:
        sender.sendto(p, (host, port))
        if pause:
            time.sleep(pause)
    sender.close()


def test_server_receives_rtp_and_idles_with_silence(make_cfg, test_host):
    stop = threading.Event()
    cfg = make_cfg({"live.rtp.host": test_host, "live.rtp.port": 0, "dial.rtp.port": 0})
    src = RtpSource.from_config(cfg, "dial", stop)
    port = src.start()
    frames = []
    reader = threading.Thread(target=lambda: [frames.append(f) for f in src.frames()], daemon=True)
    reader.start()
    send_all(packetize(tone(1.0, 8000), 8000, "pcmu", 0), test_host, port)
    time.sleep(0.8)
    stop.set()
    reader.join(2)
    assert not reader.is_alive()
    audio = np.concatenate(frames)
    loud = np.abs(audio) > 0.1
    assert loud.sum() > 12000                       # about 1 s of tone arrived (16 kHz)
    assert len(audio) > loud.sum()                  # idle silence frames followed
    assert all(len(f) == 512 for f in frames)
    src.close()


def test_rtp_to_dial_udp_end_to_end(make_cfg, receiver, test_host):
    """Audio sent as RTP -> VAD -> (fake) Whisper -> dial protocol -> UDP message to the receiver."""
    out_sock, out_host, out_port = receiver
    stop = threading.Event()
    cfg = make_cfg({
        "live.rtp.host": test_host, "live.rtp.port": 0, "dial.rtp.port": 0,
        "dial.udp.host": out_host, "dial.udp.port": out_port,
    })
    src = RtpSource.from_config(cfg, "dial", stop)
    port = src.start()
    service = DialService(cfg, FakeTranscriber("Dial nine eight seven six five four three two one zero connect"))
    worker = threading.Thread(target=run_live, args=(src, make(), service.handle_utterance, stop), daemon=True)
    worker.start()
    send_all(packetize(tone(3.0, 8000), 8000, "pcmu", 0), test_host, port, pause=0.001)
    data, _ = out_sock.recvfrom(1024)
    stop.set()
    worker.join(3)
    assert data == b"019876543210"          # opcode 01 + the spoken number
    assert not worker.is_alive()
    service.close()


# ------------------------------------------------------------------ Opus and G.722 (decoded through PyAV)
def av_packets(codec, rate, layout, seconds=1.0, freq=500):
    """Encode a tone into raw codec packets, the way a sender would put them into RTP."""
    av = pytest.importorskip("av")
    ctx = av.CodecContext.create(codec, "w")
    ctx.sample_rate, ctx.layout, ctx.format = rate, layout, av.AudioFormat("s16")
    ctx.bit_rate = 32000 if codec == "libopus" else 64000
    ctx.open()
    pcm = (tone(seconds, rate, freq=freq, amp=0.4) * 32767).astype(np.int16)
    size = ctx.frame_size or 320
    packets = []
    for i in range(0, len(pcm) - size, size):
        chunk = pcm[i:i + size]
        if layout == "stereo":
            chunk = np.repeat(chunk, 2)  # packed stereo: left and right samples interleaved
        frame = av.AudioFrame.from_ndarray(chunk.reshape(1, -1), format="s16", layout=layout)
        frame.sample_rate, frame.pts = rate, i
        packets += [bytes(p) for p in ctx.encode(frame) if p.size]
    return packets


def run_packets(src, packets, pt, step=0.02):
    out = []
    for n, payload in enumerate(packets):
        result = src._handle_datagram(rtp(payload, pt=pt, seq=n, ts=n * 960), ADDR, 100.0 + n * step)
        if result is not None:
            out.append(result)
    return np.concatenate(out)


@pytest.mark.parametrize("layout", ["stereo", "mono"])
def test_opus_over_rtp(layout):
    src = RtpSource("localhost", 0, codecs={97: {"codec": "opus", "rate": 48000, "channels": 2 if layout == "stereo" else 1}})
    audio = run_packets(src, av_packets("libopus", 48000, layout), 97)[int(0.6 * 16000):]  # skip the lead silence
    assert 14500 < len(audio) < 16500            # 1 s at 16 kHz
    assert 0.3 < np.abs(audio[2000:]).max() < 0.5


def test_g722_over_rtp():
    src = RtpSource("localhost", 0, codecs={9: {"codec": "g722", "rate": 16000}})
    audio = run_packets(src, av_packets("g722", 16000, "mono"), 9)[int(0.6 * 16000):]
    assert 14500 < len(audio) < 16500
    assert 0.3 < np.abs(audio[2000:]).max() < 0.5


def test_pyav_codec_state_is_reset_between_calls():
    src = RtpSource("localhost", 0, codecs={97: {"codec": "opus", "rate": 48000, "channels": 1}}, stream_switch_seconds=1.0)
    packets = av_packets("libopus", 48000, "mono", seconds=0.2)
    run_packets(src, packets, 97)
    assert src._decoders
    src._reset_stream()
    assert not src._decoders


def test_raw_mode_rejects_opus():
    with pytest.raises(ValueError, match="packet boundaries"):
        RtpSource("localhost", 0, mode="raw", raw={"codec": "opus", "rate": 48000})


def test_unusable_codec_is_skipped_with_a_warning(monkeypatch, test_host, caplog):
    import voice.rtp as rtp_module

    def broken(*args, **kwargs):
        raise ValueError("This PyAV build cannot decode opus: test")

    monkeypatch.setattr(rtp_module, "PyavDecoder", broken)
    src = RtpSource(test_host, 0, codecs={0: {"codec": "pcmu", "rate": 8000}, 97: {"codec": "opus", "rate": 48000}})
    with caplog.at_level("WARNING"):
        src.start()
    src.close()
    assert "Payload type 97 (opus) will be ignored" in caplog.text
    assert list(src._codecs) == [0]


def test_start_fails_if_no_codec_is_usable(monkeypatch, test_host):
    import voice.rtp as rtp_module

    def broken(*args, **kwargs):
        raise ValueError("This PyAV build cannot decode opus: test")

    monkeypatch.setattr(rtp_module, "PyavDecoder", broken)
    src = RtpSource(test_host, 0, codecs={97: {"codec": "opus", "rate": 48000}})
    with pytest.raises(ValueError, match="None of the codecs"):
        src.start()


def test_rtp_audio_goes_through_the_real_voice_activity_model(make_cfg, test_host):
    """Real speech sent as G.711 over RTP is cut into phrases by the real VAD, silence and hiss are not."""
    pytest.importorskip("onnxruntime")
    pytest.importorskip("faster_whisper")
    import wave
    from pathlib import Path

    from voice.live import build_segmenter

    with wave.open(str(Path(__file__).parent / "data" / "speech_sample.wav")) as w:
        speech = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
    rng = np.random.default_rng(3)
    hiss = (0.004 * rng.standard_normal(16000 * 2)).astype(np.float32)
    telephone = StreamResampler(16000, 8000).process(np.concatenate([np.zeros(16000, np.float32), speech, hiss]))

    stop = threading.Event()
    cfg = make_cfg({"live.rtp.host": test_host, "live.rtp.port": 0, "dial.rtp.port": 0})
    src = RtpSource.from_config(cfg, "dial", stop)
    port = src.start()
    heard = []
    worker = threading.Thread(
        target=run_live, args=(src, build_segmenter(make_cfg({"live.min_loudness_db": None})), heard.append, stop), daemon=True
    )
    worker.start()
    send_all(packetize(telephone, 8000, "pcmu", 0), test_host, port, pause=0.0005)
    deadline = time.time() + 10
    while time.time() < deadline and not heard:
        time.sleep(0.05)
    time.sleep(1.0)
    stop.set()
    worker.join(3)
    assert 1 <= len(heard) <= 4
    assert all(float(np.abs(u.audio).max()) > 0.05 for u in heard)           # phrases with real speech, not hiss
