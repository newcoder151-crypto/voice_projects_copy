from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler

from voice import progress
from voice.config import Config


class _ConsoleHandler(logging.StreamHandler):
    """Console output that keeps the progress bar / live meter on the last line."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            message = self.format(record)
            if progress.write_through_bar(message, self.stream):
                return  # printed above the bar, which is redrawn underneath
            meter = progress.active_meter()
            if meter is not None:
                meter.clear()  # the meter redraws itself a moment later
            self.stream.write(message + self.terminator)
            self.flush()
        except Exception:  # noqa: BLE001
            self.handleError(record)


def setup_logging(cfg: Config) -> None:
    level = getattr(logging, str(cfg.get("logging.level", "INFO")).upper(), logging.INFO)
    log_dir = cfg.path("paths.log_dir")
    log_dir.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    console_formatter = logging.Formatter("%(asctime)s.%(msecs)03d  %(levelname)-7s %(message)s", datefmt="%H:%M:%S")

    root = logging.getLogger()
    root.setLevel(level)
    for handler in list(root.handlers):
        root.removeHandler(handler)

    console = _ConsoleHandler()
    console.setFormatter(console_formatter)
    root.addHandler(console)

    file_handler = RotatingFileHandler(
        log_dir / "voice.log",
        maxBytes=int(cfg.get("logging.max_bytes", 5_000_000)),
        backupCount=int(cfg.get("logging.backup_count", 5)),
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)

    # Library chatter ("Processing audio...", "VAD filter removed...") would clutter the display.
    library_level = getattr(logging, str(cfg.get("logging.library_level", "WARNING")).upper(), logging.WARNING)
    for name in ("faster_whisper",):
        logging.getLogger(name).setLevel(library_level)
