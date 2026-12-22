"""The transcribe project has its own Whisper model (multilingual), language choice and a guard against .en models."""
import importlib.metadata
import logging
import sys
from pathlib import Path

import pytest

from voice.asr import Transcriber
from voice.cli import _warn_if_english_only, _whisper_config, parse_args
from voice.transcribe.service import TranscribeService


def test_with_overrides_returns_a_changed_copy(make_cfg):
    cfg = make_cfg()
    changed = cfg.with_overrides("asr", {"compute_type": "int8"})
    assert changed.get("asr.compute_type") == "int8" and cfg.get("asr.compute_type") == "float32"
    assert changed.get("asr.device") == cfg.get("asr.device")  # everything else is kept


def test_transcribe_gets_its_own_whisper_model_and_dial_keeps_the_original(make_cfg):
    cfg = make_cfg({"asr.model_path": "models/asr/faster-whisper-small.en",
                    "transcribe.asr.model_path": "models/asr/my-large", "transcribe.asr.compute_type": "float16"})
    transcribe = _whisper_config("transcribe", cfg)
    assert transcribe.get("asr.model_path") == "models/asr/my-large" and transcribe.get("asr.compute_type") == "float16"
    for project in ("dial", "server"):
        assert _whisper_config(project, cfg) is cfg
        assert cfg.get("asr.model_path") == "models/asr/faster-whisper-small.en"


def test_without_a_transcribe_model_section_nothing_changes(make_cfg):
    cfg = make_cfg({"transcribe.asr": {}})
    assert _whisper_config("transcribe", cfg) is cfg


def test_an_absolute_path_to_the_downloaded_model_works(make_cfg, tmp_path):
    cfg = make_cfg({"transcribe.asr.model_path": str(tmp_path / "whisper-large")})
    assert _whisper_config("transcribe", cfg).path("asr.model_path") == tmp_path / "whisper-large"


@pytest.mark.parametrize("model, language, warns", [
    ("faster-whisper-small.en", None, True),     # the reported case: Hindi audio, English-only model, auto-detect
    ("faster-whisper-small.en", "hi", True),
    ("faster-whisper-small.en", "en", False),    # English audio on purpose: fine
    ("faster-whisper-large-v3", None, False),
])
def test_english_only_model_warning(make_cfg, caplog, model, language, warns):
    cfg = make_cfg({"asr.model_path": f"models/asr/{model}"})
    with caplog.at_level(logging.WARNING, logger="voice"):
        _warn_if_english_only(cfg, language)
    assert ("English-only model" in caplog.text) is warns


def test_language_flag_for_every_transcribe_mode_but_not_for_dial():
    for mode in (["file", "a.wav"], ["watch"], ["live"]):
        assert parse_args(["transcribe", *mode, "--language", "hi"]).language == "hi"
    assert parse_args(["transcribe", "file", "a.wav"]).language is None
    with pytest.raises(SystemExit):
        parse_args(["dial", "file", "a.wav", "--language", "hi"])


def test_language_from_the_command_line_reaches_whisper(make_cfg, tmp_path):
    from conftest import FakeTranscriber

    transcriber = FakeTranscriber("namaste")
    service = TranscribeService(make_cfg({"transcribe.language": None}), transcriber)
    service.configure(language="hi")
    service.process_file(tmp_path / "a.wav")
    assert transcriber.calls[0][2] == "hi"  # ("file", path, language, profile)


def test_missing_model_folder_names_the_models_that_are_there(make_cfg, tmp_path, monkeypatch):
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "16.1.0")
    (tmp_path / "faster-whisper-large-v3").mkdir()
    (tmp_path / "faster-whisper-large-v3" / "model.bin").write_bytes(b"x")
    cfg = make_cfg({"asr.model_path": str(tmp_path / "typo-folder")})
    with pytest.raises(FileNotFoundError, match="faster-whisper-large-v3.*transcribe.asr.model_path"):
        Transcriber(cfg).load()


def test_download_script_skips_a_model_that_is_already_there(make_cfg, tmp_path, capsys):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import download_models

    (tmp_path / "large").mkdir()
    (tmp_path / "large" / "model.bin").write_bytes(b"x")
    cfg = make_cfg({"transcribe.asr.model_path": str(tmp_path / "large")})
    assert download_models.download_whisper(cfg, "transcribe.asr") == 0
    assert "already there" in capsys.readouterr().out


# ---------------------------------------------------------------- GPU too full to even load the model

class _Loaded:
    class model:  # what faster-whisper's WhisperModel exposes
        device = "cuda"


def _loader(monkeypatch, make_cfg, tmp_path, fail_until, **overrides):
    """A Transcriber whose model 'does not fit' until compute_type / device is lowered enough."""
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "16.1.0")
    (tmp_path / "m").mkdir(exist_ok=True)
    cfg = make_cfg({"asr.model_path": str(tmp_path / "m"), "asr.device": "cuda", "asr.compute_type": "float16",
                    "asr.oom_fallback": [{"compute_type": "int8_float16"}, {"compute_type": "int8"},
                                         {"device": "cpu", "compute_type": "int8"}], **overrides})
    transcriber = Transcriber(cfg)
    attempts = []

    def create(self):
        attempts.append((self._device, self._compute_type))
        if fail_until(self._device, self._compute_type):
            raise RuntimeError("CUDA failed with error out of memory")
        return _Loaded()

    monkeypatch.setattr(Transcriber, "_create_model", create)
    return transcriber, attempts


def test_model_that_does_not_fit_is_loaded_with_lower_memory_settings(monkeypatch, make_cfg, tmp_path, caplog):
    transcriber, attempts = _loader(monkeypatch, make_cfg, tmp_path,
                                    fail_until=lambda device, compute: compute in ("float16", "int8_float16"))
    with caplog.at_level(logging.WARNING):
        transcriber.load()
    assert attempts == [("cuda", "float16"), ("cuda", "int8_float16"), ("cuda", "int8")]
    assert caplog.text.count("GPU out of memory: continuing") == 2 and "compute_type=int8" in caplog.text


def test_loading_falls_back_to_the_cpu_as_the_last_resort(monkeypatch, make_cfg, tmp_path):
    transcriber, attempts = _loader(monkeypatch, make_cfg, tmp_path, fail_until=lambda device, compute: device == "cuda")

    class OnCpu(_Loaded):
        class model:
            device = "cpu"

    monkeypatch.setattr(Transcriber, "_create_model", lambda self: (attempts.append((self._device, self._compute_type)),
                                                                     OnCpu() if self._device == "cpu" else (_ for _ in ()).throw(
                                                                         RuntimeError("CUDA failed with error out of memory")))[1])
    transcriber.load()
    assert attempts[-1] == ("cpu", "int8")


def test_loading_gives_up_when_nothing_lower_is_left(monkeypatch, make_cfg, tmp_path):
    transcriber, attempts = _loader(monkeypatch, make_cfg, tmp_path, fail_until=lambda device, compute: True,
                                    **{"asr.oom_fallback": [{"compute_type": "int8"}]})
    with pytest.raises(RuntimeError, match="out of memory"):
        transcriber.load()
    assert len(attempts) == 2  # the configured setting, then the one fallback


def test_loading_errors_other_than_memory_are_not_retried(monkeypatch, make_cfg, tmp_path):
    transcriber, attempts = _loader(monkeypatch, make_cfg, tmp_path, fail_until=lambda device, compute: False)
    monkeypatch.setattr(Transcriber, "_create_model", lambda self: (_ for _ in ()).throw(RuntimeError("cuDNN not found")))
    with pytest.raises(RuntimeError, match="cuDNN"):
        transcriber.load()


def test_transcribe_uses_its_own_memory_fallback_ladder(make_cfg):
    cfg = make_cfg({"asr.oom_fallback": [{"compute_type": "int8", "beam_size": 1}],
                    "transcribe.asr.oom_fallback": [{"compute_type": "int8"}, {"device": "cpu", "compute_type": "int8"}]})
    assert len(_whisper_config("transcribe", cfg).get("asr.oom_fallback")) == 2
    assert len(_whisper_config("dial", cfg).get("asr.oom_fallback")) == 1
