"""Test tool: play an audio file as RTP packets to the project's RTP/UDP server.

    python scripts/send_rtp.py call.wav --project dial
    python scripts/send_rtp.py talk.ogg --project transcribe --host <machine> --fast

Any audio format works (it is decoded the same way as the main program). Host, port, codec and
packet size default to config/settings.yaml (rtp_test_sender and <project>.rtp.port).
"""
import argparse
import socket
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from voice.config import Config  # noqa: E402
from voice.rtp import StreamResampler, packetize  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", type=Path)
    parser.add_argument("--config", default="config/settings.yaml")
    parser.add_argument("--project", choices=["dial", "transcribe"], required=True,
                        help="which project's RTP port to send to")
    parser.add_argument("--host", help="receiver address (default: rtp_test_sender.host)")
    parser.add_argument("--port", type=int, help="receiver port (default: <project>.rtp.port)")
    parser.add_argument("--fast", action="store_true", help="send as fast as possible instead of in real time")
    parser.add_argument("--tail-silence", type=float, default=1.5, help="seconds of silence sent after the audio")
    args = parser.parse_args()

    cfg = Config.load(args.config)
    host = args.host or str(cfg.get("rtp_test_sender.host"))
    port = args.port or int(cfg.get(f"{args.project}.rtp.port", cfg.get("live.rtp.port")))
    codec = str(cfg.get("rtp_test_sender.codec", "pcmu"))
    rate = int(cfg.get("rtp_test_sender.rate", 8000))
    payload_type = int(cfg.get("rtp_test_sender.payload_type", 0))
    packet_ms = int(cfg.get("rtp_test_sender.packet_ms", 20))

    from faster_whisper import decode_audio  # same decoder the main program uses; gives 16 kHz mono

    audio = decode_audio(str(args.audio))
    if rate != 16000:
        audio = StreamResampler(16000, rate).process(audio)
    audio = np.concatenate([audio, np.zeros(int(args.tail_silence * rate), dtype=np.float32)])

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    target = (host, port)
    print(f"Sending {len(audio) / rate:.1f} s of {codec} audio at {rate} Hz to {host}:{port}")
    next_time = time.monotonic()
    count = 0
    for packet in packetize(audio, rate, codec, payload_type, packet_ms, ssrc=int(time.time()) & 0xFFFFFFFF):
        sock.sendto(packet, target)
        count += 1
        if not args.fast:
            next_time += packet_ms / 1000
            time.sleep(max(0.0, next_time - time.monotonic()))
    print(f"Done, {count} packets sent.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
