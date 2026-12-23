"""Project 2: transcribe audio files and live audio into text files.

Audio files can also get speaker labels ("Speaker 1: ...", "Speaker 2: ..."): see the `diarization:` section of
config/settings.yaml. Live transcription is not labelled (a phrase at a time has no view of who else is talking).
"""
from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

from voice.config import Config
from voice.filters import SegmentFilter
from voice.models import Segment, Utterance
from voice.progress import FileProgress
from voice.resources import ResourceMonitor
from voice.transcribe import radio
from voice.transcribe.speakers import _join, assign_speakers, speaker_label
from voice.transcribe.writer import LiveSession, write_file_transcript

log = logging.getLogger(__name__)

HEARTBEAT_SECONDS = 60.0  # a log line this often while speakers are found with no progress bar (not a terminal)


class _TurnsJob:
    """Finds the speaker turns of one file in a background thread.

    The thread is a daemon on purpose: the model cannot be interrupted in the middle of a computation, so a normal
    thread would keep the program alive after Ctrl+C. `cancel` stops it at the model's next step.
    """

    def __init__(self, work):
        self.cancel = threading.Event()
        self.has_bar = False  # set by the work when a progress bar shows the progress (then no log lines are needed)
        self._done = threading.Event()
        self._result = None
        self._error: BaseException | None = None
        self._work = work
        self._thread = threading.Thread(target=self._run, name="diarize", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def _run(self) -> None:
        try:
            self._result = self._work(self)
        except BaseException as exc:  # noqa: BLE001  handed to whoever waits
            self._error = exc
        finally:
            self._done.set()

    def wait(self, name: str, heartbeat: float = HEARTBEAT_SECONDS):
        """The turns, or the error the thread ended with. Without a progress bar it logs a line every `heartbeat` s."""
        started = time.monotonic()
        while not self._done.wait(heartbeat):
            if not self.has_bar:
                log.info("Identifying speakers in %s (%d s so far)", name, time.monotonic() - started)
        if self._error is not None:
            raise self._error
        return self._result


class TranscribeService:
    PROFILE = "transcribe"  # selects asr.filters.transcribe

    def __init__(self, cfg: Config, transcriber, diarizer=None):
        self._cfg = cfg
        self._transcriber = transcriber
        self._out_dir = cfg.path("transcribe.output_dir")
        self._language = cfg.get("transcribe.language", None)
        self._prompt = cfg.get("transcribe.initial_prompt", None)
        self._with_times = bool(cfg.get("transcribe.timestamps_in_txt", True))
        self._session: LiveSession | None = None
        self._diarize = bool(cfg.get("diarization.enabled", False))
        self._num_speakers = int(cfg.get("diarization.num_speakers", 0) or 0)
        self._cleanup = str(cfg.get("audio_cleanup.method", "fft")) if cfg.get("audio_cleanup.enabled", False) else None
        self._radio = str(cfg.get("transcribe.mode", "standard")).strip().lower() == "radio"
        self._parallel = bool(cfg.get("diarization.parallel", False))
        self._merge_gap = float(cfg.get("diarization.merge_gap_seconds", 1.5))
        self._max_turn = float(cfg.get("diarization.max_turn_seconds", 30))
        self._diarizer = diarizer  # built on first use (SherpaDiarizer), or passed in (tests)

    # ---- speaker labels

    def configure(self, speakers: bool | None = None, num_speakers: int | None = None,
                  language: str | None = None, cleanup: str | bool | None = None, radio: bool | None = None) -> None:
        """Command-line overrides of diarization.enabled / num_speakers / transcribe.language / audio_cleanup
        (cleanup: a method name, False = off, None = keep the setting)."""
        if language:
            self._language = language
        if cleanup is not None:
            self._cleanup = cleanup or None
        if radio is not None:
            self._radio = radio
        if speakers is not None:
            self._diarize = speakers
        if num_speakers is not None:
            self._num_speakers = max(int(num_speakers), 0)

    def _get_diarizer(self):
        if self._diarizer is None:
            from voice.diarize import build_diarizer

            self._diarizer = build_diarizer(self._cfg)
        return self._diarizer

    def prepare(self) -> None:
        """Load what file mode needs before the first file, so a missing model stops the program at once."""
        if self._radio:  # radio mode labels speakers with its own voice fingerprints: no pyannote model needed
            if self._diarize:
                model = self._cfg.path("diarization.embedding_model")
                if not model.is_file():
                    raise FileNotFoundError(
                        f"Speaker voice model not found: {model}\n"
                        "  On a machine with internet, download it once:  python scripts/download_models.py\n"
                        "  On an offline machine, copy it from the bundle (bundle/models) into models/.\n"
                        "  Or turn speaker labels off:  --no-speakers")
            return
        if self._diarize:
            self._get_diarizer().load()

    def _label_speakers(self, path: Path, segments: list[Segment], job: _TurnsJob) -> list[Segment]:
        try:
            turns = job.wait(Path(path).name)
            labelled = assign_speakers(segments, turns, self._merge_gap, self._max_turn)
        except Exception:  # noqa: BLE001  a diarization problem must not lose the transcript
            log.exception("Speaker labelling failed for %s: writing the transcript WITHOUT speaker labels", Path(path).name)
            return list(segments)
        spoken: dict[int, float] = {}
        for seg in labelled:
            if seg.speaker is not None:
                spoken[seg.speaker] = spoken.get(seg.speaker, 0.0) + max(seg.end - seg.start, 0.0)
        if spoken:
            log.info("Speakers found: %d (%s)", len(spoken),
                     ", ".join(f"{speaker_label(n)} {sec:.0f} s" for n, sec in sorted(spoken.items())))
        else:
            log.warning("No speaker turns were found in %s: transcript has no speaker labels", Path(path).name)
        return labelled

    # ---- project 2

    def _cleaned_audio(self, path: Path) -> dict:
        """{"audio": samples} with the noise cleanup applied when it is on, else {} (Whisper then reads the file itself)."""
        if not self._cleanup:
            return {}
        from voice.audio_cleanup import build_chain, clean_array
        from voice.diarize import load_audio

        started = time.monotonic()
        audio = clean_array(load_audio(path), build_chain(self._cfg, self._cleanup))
        log.debug("Noise cleanup (%s): %.1f s of audio in %.1f s", self._cleanup, len(audio) / 16000, time.monotonic() - started)
        return {"audio": audio}

    def process_file(self, path: Path) -> tuple[Path, Path]:
        segments = self._transcribe_radio(Path(path)) if self._radio else None
        if segments is None:  # not radio mode, or the recording has no transmissions to split at
            segments = self._transcribe_standard(Path(path))
        txt_path, json_path = write_file_transcript(self._out_dir, Path(path), segments, self._with_times)
        log.info("%s -> %s (%d segments)", Path(path).name, txt_path.name, len(segments))
        return txt_path, json_path

    def _transcribe_standard(self, path: Path) -> list[Segment]:
        if self._diarize:
            return self._transcribe_with_speakers(path)
        return self._transcriber.transcribe_file(
            path, language=self._language, initial_prompt=self._prompt, profile=self.PROFILE,
            **self._cleaned_audio(path),
        )

    def _transcribe_radio(self, path: Path) -> list[Segment] | None:
        """Radio mode: a line per transmission, one speaker per transmission. None = not a gated recording."""
        from voice.diarize import load_audio

        audio = load_audio(path)
        if self._cleanup:
            from voice.audio_cleanup import build_chain, clean_array

            audio = clean_array(audio, build_chain(self._cfg, self._cleanup))
        get = lambda key, default: float(self._cfg.get(f"transcribe.radio.{key}", default))  # noqa: E731
        transmissions = radio.find_transmissions(audio, get("silence_db", -70), get("bridge_seconds", 0.6),
                                                 get("min_seconds", 0.4), get("pad_seconds", 0.15))
        seconds = len(audio) / radio.RATE
        sound = sum(t.duration for t in transmissions)
        if len(transmissions) < 3 or sound > 0.9 * seconds:
            log.warning("%s has no silence between transmissions: using the standard mode", path.name)
            return None
        # every transmission is decoded: the voice detector misses real speech on a radio link, so nothing is filtered
        log.info("Radio mode: %d transmissions (%.1f min of sound)", len(transmissions), sound / 60)
        bar = FileProgress(f"{path.name} (radio)", enabled=bool(self._cfg.get("progress.enabled", True)),
                           min_seconds=float(self._cfg.get("progress.min_audio_seconds", 60)),
                           status=getattr(self._transcriber, "_device_status", None))
        bar.begin(seconds)
        finished = False
        try:
            found = radio.transcribe_transmissions(
                self._transcriber, audio, transmissions, language=self._language, prompt=self._prompt,
                profile=self.PROFILE, capacity_s=get("pack_seconds", 28), on_progress=bar.update_to)
            finished = True
        finally:
            bar.close(finished=finished)
        language = self._language or next((s.language for s in found if s is not None), None)
        screen = SegmentFilter.from_config(self._cfg, self.PROFILE)  # blocklist and loop check for the second try
        segments = radio.recover_missing(self._transcriber, audio, transmissions, found, language=language,
                                         accept=lambda text: screen.reject_reason(text) is None)
        if self._diarize and segments:
            segments = self._radio_speakers(audio, transmissions, segments)
        return segments

    def _radio_speakers(self, audio, transmissions, segments: list[Segment]) -> list[Segment]:
        """One speaker per transmission from its voice fingerprint; neighbouring lines of one speaker are joined."""
        from dataclasses import replace

        try:
            embeddings = radio.embed_transmissions(audio, transmissions, str(self._cfg.path("diarization.embedding_model")))
            labels = radio.label_speakers(
                embeddings, [t.duration for t in transmissions], self._num_speakers,
                int(self._cfg.get("diarization.min_speakers", 0) or 0), int(self._cfg.get("diarization.max_speakers", 0) or 8))
        except Exception:  # noqa: BLE001  a speaker problem must not lose the transcript
            log.exception("Speaker labelling failed: writing the transcript WITHOUT speaker labels")
            return segments
        merged: list[Segment] = []
        for segment, label in zip(segments, labels):
            segment = replace(segment, speaker=label)
            last = merged[-1] if merged else None
            if (last is not None and last.speaker == label and segment.start - last.end <= self._merge_gap
                    and segment.end - last.start <= self._max_turn):
                merged[-1] = _join(last, segment)
            else:
                merged.append(segment)
        spoken: dict[int, float] = {}
        for seg in merged:
            spoken[seg.speaker] = spoken.get(seg.speaker, 0.0) + max(seg.end - seg.start, 0.0)
        log.info("Speakers found: %d (%s)", len(spoken), ", ".join(f"{speaker_label(n)} {sec:.0f} s" for n, sec in sorted(spoken.items())))
        return merged

    def _transcribe_with_speakers(self, path: Path) -> list[Segment]:
        diarizer = self._get_diarizer()
        diarizer.load()  # raises FileNotFoundError with the fix if a model file is missing

        def find_turns(job: _TurnsJob):
            from voice.diarize import SAMPLE_RATE, load_audio

            audio = load_audio(path)
            seconds = len(audio) / SAMPLE_RATE
            bar = None
            if not self._parallel:  # with the speaker model next to Whisper, two bars would fight over the terminal
                bar = FileProgress(f"{path.name} (speakers)", enabled=bool(self._cfg.get("progress.enabled", True)),
                                   min_seconds=float(self._cfg.get("progress.min_audio_seconds", 60)),
                                   status=ResourceMonitor(getattr(diarizer, "device", "cpu")).status)
                bar.begin(seconds)
                job.has_bar = bar.visible
            finished = False
            try:
                turns = diarizer.diarize(audio, self._num_speakers or None, cancel=job.cancel,
                                         on_progress=(lambda fraction: bar.update_to(fraction * seconds)) if bar else None)
                finished = True
                return turns
            finally:
                if bar:
                    bar.close(finished=finished)

        job = _TurnsJob(find_turns)
        try:
            if self._parallel:  # speaker model and Whisper at the same time: faster, but both need GPU memory
                job.start()
            segments = self._transcriber.transcribe_file(
                path, language=self._language, initial_prompt=self._prompt, profile=self.PROFILE,
                word_timestamps=True, **self._cleaned_audio(path),
            )
            if not segments:
                job.cancel.set()
                return segments
            if not self._parallel:
                job.start()
            return self._label_speakers(path, segments, job)
        except BaseException:  # includes Ctrl+C: stop the speaker model too
            job.cancel.set()
            raise

    def handle_utterance(self, utterance: Utterance) -> None:
        segments = self._transcriber.transcribe_array(
            utterance.audio, offset=utterance.start, language=self._language,
            initial_prompt=self._prompt, profile=self.PROFILE,
        )
        if not segments:
            return
        if self._session is None:
            self._session = LiveSession(self._out_dir, self._with_times)
            log.info("Live transcript: %s", self._session.txt_path)
        self._session.add(segments)
        for seg in segments:
            log.info("Heard: %s", seg.text)

    def close(self) -> None:
        if self._session is not None:
            self._session.close()
            self._session = None
