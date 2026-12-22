"""Optional noise cleanup: filter chains, time alignment, live frames, and how it is wired into transcribe."""
import numpy as np
import pytest

from voice.audio_cleanup import AudioCleaner, build_chain, clean_array, delay_samples
from voice.cli import _cleanup_method, parse_args
from voice.live import run_live
from voice.models import Segment
from voice.transcribe.service import TranscribeService

RATE = 16000


def tone(freq, seconds=2.0, amplitude=0.3):
    return (amplitude * np.sin(2 * np.pi * freq * np.arange(int(RATE * seconds)) / RATE)).astype(np.float32)


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


# ---------------------------------------------------------------- the filter chains

def test_chains_follow_the_settings(make_cfg):
    cfg = make_cfg({"audio_cleanup.highpass_hz": 100, "audio_cleanup.fft_strength_db": 25, "audio_cleanup.fft_noise_floor_db": -40})
    assert build_chain(cfg, "highpass") == "highpass=f=100"
    assert build_chain(cfg, "fft") == "highpass=f=100,afftdn=nr=25:nf=-40"
    assert build_chain(make_cfg({"audio_cleanup.fft_track_noise": True}), "fft") == "highpass=f=80,afftdn=nr=20:nf=-35:tn=1"
    assert build_chain(make_cfg({"audio_cleanup.highpass_hz": 0}), "highpass") == "anull"  # nothing to do


def test_unknown_method_is_refused(make_cfg):
    with pytest.raises(ValueError, match="highpass, fft"):
        build_chain(make_cfg(), "magic")


def test_rumble_is_removed_and_speech_band_is_kept(make_cfg):
    chain = build_chain(make_cfg(), "highpass")
    assert rms(clean_array(tone(20), chain)[RATE // 2:]) < 0.1 * rms(tone(20))       # engine rumble
    assert rms(clean_array(tone(1000), chain)[RATE // 2:]) > 0.9 * rms(tone(1000))   # the voice range


def test_steady_noise_is_turned_down_by_the_fft_method(make_cfg):
    rng = np.random.default_rng(0)
    hiss = (0.05 * rng.standard_normal(RATE * 4)).astype(np.float32)
    strong = make_cfg({"audio_cleanup.fft_strength_db": 40, "audio_cleanup.fft_noise_floor_db": -30})  # the noise here is -26 dBFS
    assert rms(clean_array(hiss, build_chain(strong, "fft"))[RATE:]) < 0.6 * rms(hiss[RATE:])
    assert rms(clean_array(hiss, build_chain(make_cfg(), "fft"))[RATE:]) < 0.95 * rms(hiss[RATE:])  # the default: moderate


# ---------------------------------------------------------------- timing must not move

@pytest.mark.parametrize("method", ["highpass", "fft"])
def test_cleaned_audio_is_aligned_with_the_original(make_cfg, method):
    """Word times come from the cleaned audio but are laid over the speaker labels of the original: no shift allowed."""
    click = np.zeros(RATE * 3, dtype=np.float32)
    click[RATE + 100], click[RATE + 101] = 0.5, -0.5
    click += 1e-4 * np.random.default_rng(1).standard_normal(len(click)).astype(np.float32)
    cleaned = clean_array(click, build_chain(make_cfg(), method))
    assert len(cleaned) == len(click)
    assert abs(int(np.argmax(np.abs(cleaned))) - (RATE + 100)) <= 2


def test_the_fft_denoiser_has_a_small_known_delay(make_cfg):
    assert 300 <= delay_samples(build_chain(make_cfg(), "fft")) <= 600
    assert delay_samples(build_chain(make_cfg(), "highpass")) <= 5


def test_empty_audio_passes_through(make_cfg):
    assert len(clean_array(np.zeros(0, dtype=np.float32), build_chain(make_cfg(), "fft"))) == 0


# ---------------------------------------------------------------- live frames

def test_live_cleaner_keeps_frame_size_and_removes_rumble(make_cfg):
    cleaner = AudioCleaner(build_chain(make_cfg(), "highpass"), RATE)
    signal = tone(20, 3.0)
    out = np.concatenate([cleaner.process(signal[i:i + 512]) for i in range(0, len(signal) - 511, 512)])
    assert len(out) == (len(signal) // 512) * 512
    assert rms(out[RATE:]) < 0.1 * rms(signal)
    assert all(len(cleaner.process(signal[:512])) == 512 for _ in range(5))


def test_live_cleaner_output_is_delayed_but_never_runs_dry(make_cfg):
    cleaner = AudioCleaner(build_chain(make_cfg(), "fft"), RATE)
    voice = tone(1000, 2.0)
    out = np.concatenate([cleaner.process(voice[i:i + 512]) for i in range(0, len(voice) - 511, 512)])
    assert rms(out[:512]) < 1e-3          # the first frame is silence (the fixed delay) ...
    assert rms(out[RATE:]) > 0.5 * rms(voice)  # ... and then the voice comes through


class _Source:
    def __init__(self, frames):
        self._frames = frames

    def frames(self):
        yield from self._frames

    def close(self):
        pass


class _Segmenter:
    speaking = False

    def __init__(self):
        self.fed = []

    def feed(self, frame):
        self.fed.append(frame)
        return []

    def flush(self):
        return []

    def vad_probability(self):
        return None


def test_run_live_feeds_the_voice_detector_with_the_cleaned_frame():
    import threading

    frames = [np.full(512, 0.1, dtype=np.float32), np.full(512, 0.2, dtype=np.float32)]
    segmenter = _Segmenter()
    run_live(_Source(frames), segmenter, lambda u: None, threading.Event(), cleaner=lambda f: f * 2)
    assert [float(f[0]) for f in segmenter.fed] == pytest.approx([0.2, 0.4])


def test_run_live_without_a_cleaner_is_unchanged():
    import threading

    frames = [np.full(512, 0.1, dtype=np.float32)]
    segmenter = _Segmenter()
    run_live(_Source(frames), segmenter, lambda u: None, threading.Event())
    assert segmenter.fed[0] is frames[0]


# ---------------------------------------------------------------- settings and command line

def test_cleanup_is_off_by_default_and_for_dial(make_cfg):
    assert _cleanup_method(parse_args(["transcribe", "file", "a.wav"]), make_cfg()) is None
    on = make_cfg({"audio_cleanup.enabled": True, "audio_cleanup.method": "highpass"})
    assert _cleanup_method(parse_args(["transcribe", "file", "a.wav"]), on) == "highpass"
    assert _cleanup_method(parse_args(["dial", "file", "a.wav"]), on) is None  # dial is never touched


def test_command_line_overrides_the_setting(make_cfg):
    on = make_cfg({"audio_cleanup.enabled": True, "audio_cleanup.method": "highpass"})
    assert _cleanup_method(parse_args(["transcribe", "file", "a.wav", "--denoise", "fft"]), on) == "fft"
    assert _cleanup_method(parse_args(["transcribe", "file", "a.wav", "--no-denoise"]), on) is None
    assert _cleanup_method(parse_args(["transcribe", "live", "--denoise", "fft"]), make_cfg()) == "fft"
    with pytest.raises(SystemExit):
        parse_args(["dial", "file", "a.wav", "--denoise", "fft"])


# ---------------------------------------------------------------- wired into transcribe

class _Recorder:
    def __init__(self):
        self.audio = "not called"

    def transcribe_file(self, path, language=None, initial_prompt=None, show_progress=True, profile=None,
                        word_timestamps=False, audio=None):
        self.audio = audio
        return [Segment(0.0, 1.0, "hello", 0.9, "en")]


def test_whisper_gets_the_cleaned_samples_only_when_cleanup_is_on(make_cfg, tmp_path, monkeypatch):
    monkeypatch.setattr("voice.diarize.load_audio", lambda path, rate=16000: tone(1000, 1.0))
    recorder = _Recorder()
    service = TranscribeService(make_cfg(), recorder)
    service.process_file(tmp_path / "a.wav")
    assert recorder.audio is None  # off: Whisper reads the file itself, exactly as before
    service.configure(cleanup="highpass")
    service.process_file(tmp_path / "a.wav")
    assert isinstance(recorder.audio, np.ndarray) and len(recorder.audio) == RATE
    service.configure(cleanup=False)
    service.process_file(tmp_path / "a.wav")
    assert recorder.audio is None
