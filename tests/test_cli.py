import pytest

from voice.cli import parse_args
from voice.config import Config, ConfigError


def test_parse_modes():
    a = parse_args(["dial", "file", "x.wav"])
    assert (a.project, a.mode, str(a.path)) == ("dial", "file", "x.wav")
    assert parse_args(["transcribe", "live"]).mode == "live"
    assert parse_args(["--config", "c.yaml", "dial", "watch"]).config == "c.yaml"


def test_requires_project():
    with pytest.raises(SystemExit):
        parse_args([])


def test_config_paths_and_missing_keys(make_cfg):
    cfg = make_cfg()
    assert cfg.path("asr.model_path").is_absolute()
    assert cfg.get("nope.nothing", "fallback") == "fallback"
    with pytest.raises(ConfigError):
        cfg.get("nope.nothing")


def test_config_load_missing_file(tmp_path):
    with pytest.raises(ConfigError):
        Config.load(tmp_path / "missing.yaml")


@pytest.mark.parametrize("backend, message", [("whisper", "ASR model folder not found"),
                                              ("sherpa", "sherpa-onnx model folder not found")])
def test_missing_model_gives_clean_message(tmp_path, capsys, backend, message):
    import yaml
    from voice.cli import main

    root = tmp_path / "proj"
    (root / "config").mkdir(parents=True)
    from pathlib import Path
    data = yaml.safe_load((Path(__file__).resolve().parent.parent / "config" / "settings.yaml").read_text())
    data["asr"]["backend"] = backend
    cfg_file = root / "config" / "settings.yaml"
    cfg_file.write_text(yaml.safe_dump(data))
    assert main(["--config", str(cfg_file), "dial", "live"]) == 1
    err = capsys.readouterr().err
    assert message in err and "download_models.py" in err
    assert "Traceback" not in err
