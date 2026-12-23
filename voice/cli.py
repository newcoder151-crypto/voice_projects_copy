"""Command line entry point.

  python -m voice dial file <audio file or folder>
  python -m voice dial watch
  python -m voice dial live
  python -m voice transcribe file|watch|live      (same modes)
  python -m voice transcribe file talk.mp3 --speakers 2     label who speaks: "Speaker 1: ...", "Speaker 2: ..."
  python -m voice server                          OC interface: control server + voice server
"""
from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
import threading
from pathlib import Path

from voice.config import Config, ConfigError
from voice.files import ProcessedState, list_audio_files, watch_directory
from voice.logging_setup import setup_logging

log = logging.getLogger("voice")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="voice", description="Offline voice dial and transcription")
    parser.add_argument("--config", default="config/settings.yaml", help="path to settings.yaml")
    projects = parser.add_subparsers(dest="project", required=True)
    for name, helptext in (("dial", "voice dial: send the spoken number over UDP"),
                           ("transcribe", "speech to text files")):
        sub = projects.add_parser(name, help=helptext).add_subparsers(dest="mode", required=True)
        file_cmd = sub.add_parser("file", help="process one audio file or every audio file in a folder")
        file_cmd.add_argument("path", type=Path)
        watch_cmd = sub.add_parser("watch", help="process new files in the input folder as they appear")
        live_cmd = sub.add_parser("live", help="listen to live audio")
        if name == "transcribe":
            for any_cmd in (file_cmd, watch_cmd, live_cmd):
                any_cmd.add_argument("--language", default=None, metavar="CODE",
                                     help="language spoken, e.g. hi, en (default: transcribe.language, else detected)")
                any_cmd.add_argument("--denoise", choices=("highpass", "fft"), default=None,
                                     help="clean the audio first (default: audio_cleanup.enabled in settings.yaml)")
                any_cmd.add_argument("--no-denoise", action="store_true", help="no noise cleanup (overrides the settings)")
            for files_cmd in (file_cmd, watch_cmd):
                files_cmd.add_argument("--radio", action="store_true", help="push-to-talk radio recording: one line and one "
                                       "speaker per transmission (default: transcribe.mode in settings.yaml)")
                files_cmd.add_argument("--no-radio", action="store_true", help="standard mode (overrides transcribe.mode)")
            for files_cmd in (file_cmd, watch_cmd):  # speaker labels apply to audio files, not to live audio
                files_cmd.add_argument("--speakers", type=int, default=None, metavar="N",
                                       help="label who is speaking; N = how many people talk (0 = find out by itself)")
                files_cmd.add_argument("--no-speakers", action="store_true",
                                       help="no speaker labels (overrides diarization.enabled)")
    server = projects.add_parser("server", help="OC interface: listen for OC requests, open the voice server, answer in IRS format")
    server.set_defaults(mode=None)
    return parser.parse_args(argv)


def build_service(project: str, cfg: Config, transcriber):
    if project == "dial":
        from voice.dial.service import DialService
        return DialService(cfg, transcriber)
    from voice.transcribe.service import TranscribeService
    return TranscribeService(cfg, transcriber)


def main(argv: list[str] | None = None) -> int:
    # Make sure nothing tries to reach the internet to download a model.
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    args = parse_args(argv)
    try:
        return _run(args)
    except (ConfigError, FileNotFoundError, ValueError) as exc:
        # Expected set-up problems (missing model, bad config) get a short message, not a traceback.
        print(f"voice: error: {exc}", file=sys.stderr)
        return 1


def _warm_up(cfg: Config, transcriber, project: str, for_files: bool = False) -> None:
    """Run the model once before the first real phrase (asr.warmup) so the first command is not slow."""
    if not cfg.get("asr.warmup.enabled", True):
        return
    dial = project in ("dial", "server")
    language = cfg.get("dial.language" if dial else "transcribe.language", None) or cfg.get("asr.language", None)
    extra = {"for_files": True} if for_files else {}  # transcribe, audio files: Whisper only
    transcriber.warm_up(
        language=language, profile="dial" if dial else "transcribe",
        seconds=float(cfg.get("asr.warmup.seconds", 3)), runs=1 if for_files else int(cfg.get("asr.warmup.runs", 2)),
        **extra,
    )


def _cleanup_method(args: argparse.Namespace, cfg: Config) -> str | None:
    """Noise cleanup for the transcribe project: --no-denoise, else --denoise METHOD, else audio_cleanup.* settings."""
    if args.project != "transcribe" or getattr(args, "no_denoise", False):
        return None
    if getattr(args, "denoise", None):
        return args.denoise
    return str(cfg.get("audio_cleanup.method", "fft")) if cfg.get("audio_cleanup.enabled", False) else None


def _radio_mode(args: argparse.Namespace, cfg: Config) -> bool:
    """Radio mode for audio files: --no-radio, else --radio, else transcribe.mode."""
    if args.project != "transcribe" or args.mode not in ("file", "watch") or getattr(args, "no_radio", False):
        return False
    return bool(getattr(args, "radio", False)) or str(cfg.get("transcribe.mode", "standard")).strip().lower() == "radio"


def _whisper_config(project: str, cfg: Config, radio: bool = False) -> Config:
    """The settings the Whisper model is built from: `transcribe.asr` overrides `asr` for the transcribe project only."""
    overrides = cfg.get("transcribe.asr", None) or {}
    overrides = {key: value for key, value in overrides.items() if key != "model_name"}  # model_name: download script only
    if radio:
        overrides["batch_size"] = 0  # radio mode decodes its own 28 s windows one after the other
    return cfg.with_overrides("asr", overrides) if project == "transcribe" and overrides else cfg


def _warn_if_english_only(whisper_cfg: Config, language: str | None) -> None:
    model = Path(str(whisper_cfg.get("asr.model_path"))).name
    if model.lower().endswith(".en") and (language or "").lower() != "en":
        log.warning("%s is an English-only model: it cannot transcribe Hindi or other languages (and always reports "
                    "'en'). Use a multilingual model in transcribe.asr.model_path, or set transcribe.language: en.", model)


def _run(args: argparse.Namespace) -> int:
    cfg = Config.load(args.config)
    setup_logging(cfg)

    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())

    if str(cfg.get("asr.backend", "whisper")) == "sherpa" and args.project in ("dial", "server"):
        from voice.asr_sherpa import SherpaTranscriber  # streaming recognition, see asr.sherpa in settings.yaml
        transcriber = SherpaTranscriber(cfg)
    else:  # Whisper (also used by the transcribe project, which needs real sentences and timestamps)
        from voice.asr import Transcriber
        whisper_cfg = _whisper_config(args.project, cfg, _radio_mode(args, cfg))
        if args.project == "transcribe":
            _warn_if_english_only(whisper_cfg, getattr(args, "language", None) or cfg.get("transcribe.language", None))
        transcriber = Transcriber(whisper_cfg)
    transcriber.load()
    files_mode = args.project == "transcribe" and args.mode in ("file", "watch")
    if not files_mode and (args.project == "server" or args.mode in ("live", "watch")):
        _warm_up(cfg, transcriber, args.project)
    if args.project == "server":
        from voice.server.app import run_server
        run_server(cfg, transcriber, stop)
        return 0
    service = build_service(args.project, cfg, transcriber)
    cleanup = _cleanup_method(args, cfg)
    if args.project == "transcribe" and getattr(args, "language", None):
        service.configure(language=args.language)
    if args.project == "transcribe":
        service.configure(cleanup=cleanup or False, radio=_radio_mode(args, cfg))
        if _radio_mode(args, cfg):
            log.info("Radio mode on: one line and one speaker per transmission")
        if cleanup:
            log.info("Noise cleanup on: %s", cleanup)
    if args.project == "transcribe" and args.mode in ("file", "watch"):
        if getattr(args, "no_speakers", False):
            service.configure(speakers=False)
        elif getattr(args, "speakers", None) is not None:
            service.configure(speakers=True, num_speakers=args.speakers)
        service.prepare()  # a missing speaker model stops here, before any file is transcribed
        _warm_up(cfg, transcriber, args.project, for_files=True)  # after the speaker model took its GPU memory
    extensions = list(cfg.get("files.extensions"))

    try:
        if args.mode == "file":
            targets = list_audio_files(args.path, extensions) if args.path.is_dir() else [args.path]
            if not targets:
                log.error("No audio files found at %s", args.path)
                return 1
            for number, target in enumerate(targets, start=1):
                if len(targets) > 1:
                    log.info("[%d/%d] %s", number, len(targets), target.name)
                service.process_file(target)
        elif args.mode == "watch":
            state = ProcessedState(cfg.path("paths.state_dir") / f"{args.project}_processed.json")
            watch_directory(
                directory=cfg.path(f"{args.project}.input_dir"),
                extensions=extensions,
                state=state,
                handler=service.process_file,
                poll_seconds=float(cfg.get("files.poll_seconds", 5)),
                settle_seconds=float(cfg.get("files.settle_seconds", 2)),
                max_retries=int(cfg.get("files.max_retries", 3)),
                stop=stop,
            )
        else:
            from voice.live import run_live_from_config
            extra = {}
            if args.project == "transcribe" and cleanup:  # live noise cleanup: transcribe only, dial stays as it is
                from voice.audio_cleanup import AudioCleaner, build_chain
                extra["cleaner"] = AudioCleaner(build_chain(cfg, cleanup), int(cfg.get("live.sample_rate", 16000))).process
            run_live_from_config(cfg, service.handle_utterance, stop, args.project,
                                 engine=transcriber if getattr(transcriber, "streaming", False) else None,
                                 on_partial=getattr(service, "handle_partial", None),
                                 interim=service.interim_hook() if hasattr(service, "interim_hook") else None, **extra)
    finally:
        service.close()
    return 0
