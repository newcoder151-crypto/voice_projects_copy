"""Write a noise-cleaned copy of a recording (16 kHz mono WAV): to listen to it, or to compare transcripts.

    python scripts/clean_audio.py talk.m4a talk_clean.wav
    python scripts/clean_audio.py talk.m4a talk_clean.wav --method highpass

The settings are the audio_cleanup section of config/settings.yaml (the file need not be switched on there).
"""
import argparse
import sys
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from voice.audio_cleanup import METHODS, build_chain, clean_array  # noqa: E402
from voice.config import Config  # noqa: E402
from voice.diarize import SAMPLE_RATE, load_audio  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("source", type=Path, help="audio file to clean")
    parser.add_argument("target", type=Path, help="WAV file to write")
    parser.add_argument("--method", choices=METHODS, default=None, help="default: audio_cleanup.method")
    parser.add_argument("--config", default="config/settings.yaml")
    args = parser.parse_args()
    cfg = Config.load(args.config)
    cleaned = clean_array(load_audio(args.source), build_chain(cfg, args.method))
    pcm = (np.clip(cleaned, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(args.target), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(SAMPLE_RATE)
        out.writeframes(pcm.tobytes())
    print(f"Wrote {args.target} ({len(pcm) / SAMPLE_RATE:.1f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
