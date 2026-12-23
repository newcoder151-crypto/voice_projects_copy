"""Pre-flight check. Run on the TARGET machine before starting (works with the network unplugged).

    python scripts/check_offline.py [--config config/settings.yaml]
"""
import argparse
import importlib
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from voice.config import Config  # noqa: E402

failures = 0


def report(ok: bool, label: str, detail: str = "") -> None:
    global failures
    failures += 0 if ok else 1
    print(f"[{'OK' if ok else 'FAIL'}] {label}" + (f" - {detail}" if detail else ""))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/settings.yaml")
    args = parser.parse_args()
    cfg = Config.load(args.config)

    ok_python = sys.version_info >= (3, 10)
    report(ok_python, "Python 3.10 or newer", sys.version.split()[0] + ("" if ok_python else "  (RHEL: install python3.12)"))

    for module in ("faster_whisper", "onnxruntime", "numpy", "yaml", "av"):
        try:
            importlib.import_module(module)
            report(True, f"import {module}")
        except Exception as exc:  # noqa: BLE001
            report(False, f"import {module}", str(exc))

    try:
        from voice.asr import check_av_version

        check_av_version()
        report(True, "PyAV version is compatible")
    except Exception as exc:  # noqa: BLE001
        report(False, "PyAV version", str(exc))

    try:  # the voice activity model that ships inside faster-whisper
        from voice.vad import build_streaming_vad

        build_streaming_vad(cfg)
        report(True, "voice activity model loads")
    except Exception as exc:  # noqa: BLE001
        report(False, "voice activity model", str(exc))

    if str(cfg.get("asr.backend", "whisper")) == "sherpa":
        try:
            import sherpa_onnx  # noqa: F401

            report(True, "import sherpa_onnx", str(getattr(sherpa_onnx, "__version__", "")))
        except Exception as exc:  # noqa: BLE001
            report(False, "import sherpa_onnx", str(exc))
        sherpa_dir = cfg.path("asr.sherpa.model_dir")
        names = [str(cfg.get(f"asr.sherpa.{key}")) for key in ("tokens", "encoder", "decoder", "joiner")]
        absent = [n for n in names if not (sherpa_dir / n).is_file()]
        report(sherpa_dir.is_dir() and not absent, "sherpa-onnx model folder", str(sherpa_dir) + (f"  missing: {absent}" if absent else ""))
        if not sherpa_dir.is_dir() or absent:
            print("       fix: run  python scripts/download_models.py  (needs internet once), "
                  "or copy bundle/models into models/")
    model_path = cfg.path("asr.model_path")
    model_ok = model_path.is_dir() and (model_path / "model.bin").is_file()
    if str(cfg.get("asr.backend", "whisper")) != "sherpa":  # with sherpa the Whisper model is only needed by `transcribe`
        report(model_ok, "ASR model folder", str(model_path))
        if not model_ok:
            print("       fix: run  python scripts/download_models.py  (needs internet once), "
                  "or copy bundle/models into models/")

    if str(cfg.get("transcribe.mode", "standard")).lower() == "radio" and bool(cfg.get("diarization.enabled", False)):
        voice_model = cfg.path("diarization.embedding_model")  # radio mode: one voice fingerprint per transmission
        report(voice_model.is_file(), "speaker voice model (radio mode)", str(voice_model))
        if not voice_model.is_file():
            print("       fix: run  python scripts/download_models.py  (needs internet once), or copy bundle/models into models/")

    if cfg.get("transcribe.asr.model_path", None):  # the Whisper model of the transcribe project
        transcribe_model = cfg.path("transcribe.asr.model_path")
        report((transcribe_model / "model.bin").is_file(), "transcribe Whisper model (transcribe.asr.model_path)",
               str(transcribe_model))
        if not (transcribe_model / "model.bin").is_file():
            print("       fix: set transcribe.asr.model_path to your Whisper large folder (the one with model.bin), "
                  "or run  python scripts/download_models.py")

    if bool(cfg.get("diarization.enabled", False)):  # speaker labels for `transcribe file` / `transcribe watch`
        backend = str(cfg.get("diarization.backend", "pyannote")).strip().lower()
        if backend == "pyannote":
            for module in ("torch", "pyannote.audio"):
                try:
                    imported = __import__(module, fromlist=["__version__"])
                    report(True, f"import {module} (speaker labels)", str(getattr(imported, "__version__", "")))
                except Exception as exc:  # noqa: BLE001
                    report(False, f"import {module} (speaker labels)", str(exc))
                    print("       fix: pip install -r requirements-diarization.txt  (or diarization.backend: sherpa)")
            model = cfg.path("diarization.pyannote_model")
            report((model / "config.yaml").is_file(), "speaker model: diarization.pyannote_model", str(model))
            if not (model / "config.yaml").is_file():
                print("       fix: python scripts/download_models.py --hf-token <token>  (needs internet once), "
                      "or copy bundle/models into models/")
        else:
            try:
                import sherpa_onnx  # noqa: F401

                report(True, "import sherpa_onnx (speaker labels)", str(getattr(sherpa_onnx, "__version__", "")))
            except Exception as exc:  # noqa: BLE001
                report(False, "import sherpa_onnx (speaker labels)", str(exc))
            for key in ("segmentation_model", "embedding_model"):
                model = cfg.path(f"diarization.{key}")
                report(model.is_file(), f"speaker model: diarization.{key}", str(model))
                if not model.is_file():
                    print("       fix: run  python scripts/download_models.py  (needs internet once), "
                          "or copy bundle/models into models/")

    device = str(cfg.get("asr.device"))
    try:
        import ctranslate2

        count = ctranslate2.get_cuda_device_count()
        if device == "cuda":
            report(count > 0, "CUDA devices visible to CTranslate2", str(count))
        elif device == "auto":
            report(True, "GPU detection (asr.device is auto)",
                   f"{count} CUDA device(s)" + ("" if count else ", will run on CPU: use a smaller model"))
    except Exception as exc:  # noqa: BLE001
        report(False, "GPU detection", str(exc))

    source = str(cfg.get("live.source"))
    if source == "rtp":
        from voice.rtp import RtpSource

        for project in ("dial", "transcribe"):
            try:
                server = RtpSource.from_config(cfg, project)
                port = server.start()
                server.close()
                report(True, f"UDP port for {project} audio can be opened", str(port))
            except Exception as exc:  # noqa: BLE001
                report(False, f"UDP port for {project} audio", str(exc))
        try:  # optional codecs that are decoded by the FFmpeg libraries inside PyAV
            from voice.rtp import PyavDecoder

            for codec, rate in (("opus", 48000), ("g722", 16000)):
                try:
                    PyavDecoder(codec, rate, 1)
                    report(True, f"{codec} decoder available (PyAV)")
                except ValueError as exc:
                    report(True, f"{codec} not decodable here, packets of that type will be ignored", str(exc)[:80])
        except Exception as exc:  # noqa: BLE001
            report(False, "PyAV codec check", str(exc))
    elif source == "stream":
        report(bool(cfg.get("live.stream_url")), "live.stream_url is set")
        if str(cfg.get("live.stream_backend", "pyav")) == "ffmpeg":
            ffmpeg = str(cfg.get("live.ffmpeg_path"))
            report(shutil.which(ffmpeg) is not None, "ffmpeg program available", ffmpeg)
        else:
            report(True, "stream backend is pyav", "no ffmpeg program needed")
    else:
        try:
            import sounddevice as sd

            inputs = [d for d in sd.query_devices() if d["max_input_channels"] > 0]
            report(bool(inputs), "microphone input device", f"{len(inputs)} found")
        except Exception as exc:  # noqa: BLE001
            report(False, "microphone input device", str(exc))

    # OC interface (./start.sh server)
    try:
        from voice.protocol import Protocol

        Protocol.from_config(cfg)
        report(True, "protocol: section is valid (OC interface)")
    except Exception as exc:  # noqa: BLE001
        report(False, "protocol: section (OC interface)", str(exc))
    from voice.rtp import open_udp_listener

    for label, key in (("control", "server.control"), ("voice", "server.voice")):
        try:
            open_udp_listener(str(cfg.get(f"{key}.host")), int(cfg.get(f"{key}.port"))).close()
            report(True, f"UDP port of the OC {label} server can be opened", str(cfg.get(f"{key}.port")))
        except Exception as exc:  # noqa: BLE001
            report(False, f"UDP port of the OC {label} server", str(exc))

    print("\nAll checks passed." if not failures else f"\n{failures} check(s) failed.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
