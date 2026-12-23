"""Run on the STAGING machine (with internet). Downloads the speech model(s) into models/.

    python scripts/download_models.py [--config config/settings.yaml] [--whisper]

asr.backend: sherpa   downloads the sherpa-onnx streaming model (asr.sherpa.model_name, about 300 MB; only the
                      int8 files are needed on the target) and, if the `sentencepiece` package is installed
                      (pip install sentencepiece), creates bpe.vocab for the optional hotwords.
asr.backend: whisper  downloads the faster-whisper model (asr.model_name; large-v3 is about 3 GB).
--whisper             also downloads the Whisper model when the backend is sherpa (needed for `transcribe`).
--diarization         also downloads the speaker-labelling model even if diarization.enabled is false. With
                      diarization.enabled: true it is always downloaded: pyannote community-1 (about 40 MB, needs a
                      free Hugging Face token, see --hf-token) or, for backend sherpa, two small ONNX files.
--radio               also downloads the voice model radio mode needs (one file, about 40 MB, no token).
--hf-token TOKEN      Hugging Face access token for the pyannote model (or set HF_TOKEN, or run `huggingface-cli login`).
                      One-time setup: make a free account at huggingface.co, open
                      https://huggingface.co/pyannote/speaker-diarization-community-1 and accept the conditions,
                      then create a read token at https://huggingface.co/settings/tokens.

If it is interrupted, run it again: Whisper downloads resume. The Silero VAD model needs no download: it ships
inside the faster-whisper package.
"""
import argparse
import os
import sys
import tarfile
import urllib.request
from pathlib import Path

# This script is the one place that needs the internet, so lift any offline switch.
os.environ.pop("HF_HUB_OFFLINE", None)
os.environ.pop("TRANSFORMERS_OFFLINE", None)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from voice.config import Config  # noqa: E402

# Same files faster-whisper itself fetches for a model.
ALLOW_PATTERNS = ["config.json", "preprocessor_config.json", "model.bin", "tokenizer.json", "vocabulary.*"]
SHERPA_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/{name}.tar.bz2"
# Speaker diarization models (the release tag really is spelled "recongition").
DIARIZATION_SEGMENTATION_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/{name}.tar.bz2"
DIARIZATION_EMBEDDING_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/{name}"


def download_whisper(cfg: Config, section: str = "asr") -> int:
    """Whisper model of `asr` (dial, server) or of `transcribe.asr` (the transcribe project)."""
    name = str(cfg.get(f"{section}.model_name"))
    target = cfg.path(f"{section}.model_path")
    if (target / "model.bin").is_file():
        print(f"Whisper model already there: {target}")
        return 0
    target.mkdir(parents=True, exist_ok=True)

    import huggingface_hub
    from faster_whisper.utils import _MODELS  # model name -> Hugging Face repo

    repo_id = name if "/" in name else _MODELS.get(name)
    if repo_id is None:
        print(f"ERROR: unknown model '{name}'. Choose one of: {', '.join(_MODELS)}", file=sys.stderr)
        return 1

    print(f"Downloading {repo_id} to {target}")
    print("Progress bars appear below; large-v3 is about 3 GB. Re-run if interrupted (it resumes).")
    huggingface_hub.snapshot_download(repo_id, local_dir=str(target), allow_patterns=ALLOW_PATTERNS)

    files = sorted(p.name for p in target.iterdir() if p.is_file())
    print("Done. Files:", ", ".join(files))
    if "model.bin" not in files:
        print("ERROR: model.bin is missing, the download did not complete. Run the script again.", file=sys.stderr)
        return 1
    return 0


def download_sherpa(cfg: Config) -> int:
    name = str(cfg.get("asr.sherpa.model_name"))
    target = cfg.path("asr.sherpa.model_dir")
    url = SHERPA_URL.format(name=name)
    archive = target.parent / f"{name}.tar.bz2"
    target.parent.mkdir(parents=True, exist_ok=True)

    print(f"Downloading {url}")

    def progress(blocks: int, size: int, total: int) -> None:
        if total > 0:
            print(f"\r  {min(blocks * size, total) / 1e6:6.1f} / {total / 1e6:.1f} MB", end="", flush=True)

    urllib.request.urlretrieve(url, archive, progress)
    print()
    with tarfile.open(archive, "r:bz2") as tar:
        if sys.version_info >= (3, 12):
            tar.extractall(target.parent, filter="data")
        else:
            tar.extractall(target.parent)
    archive.unlink()
    extracted = target.parent / name
    if extracted != target and extracted.is_dir():
        if target.exists():
            print(f"ERROR: {target} already exists; remove it and run again", file=sys.stderr)
            return 1
        extracted.rename(target)

    missing = [str(cfg.get(f"asr.sherpa.{key}")) for key in ("tokens", "encoder", "decoder", "joiner")
               if not (target / str(cfg.get(f"asr.sherpa.{key}"))).is_file()]
    if missing:
        print(f"ERROR: missing in {target}: {', '.join(missing)} (check asr.sherpa.* file names)", file=sys.stderr)
        return 1
    for big in target.glob("*.onnx"):   # the target only needs the files named in settings.yaml
        if not big.name.endswith(".int8.onnx") and big.name not in {str(cfg.get(f"asr.sherpa.{k}")) for k in ("encoder", "decoder", "joiner")}:
            big.unlink()

    bpe_model = target / "bpe.model"
    if bpe_model.is_file():
        try:
            import sentencepiece as spm

            sp = spm.SentencePieceProcessor(model_file=str(bpe_model))
            with open(target / str(cfg.get("asr.sherpa.bpe_vocab", "bpe.vocab")), "w", encoding="utf-8") as handle:
                for index in range(sp.get_piece_size()):
                    handle.write(f"{sp.id_to_piece(index)}\t{sp.get_score(index)}\n")
            print("Created bpe.vocab (needed only for asr.sherpa.hotwords)")
        except ImportError:
            print("Note: pip install sentencepiece, then run again, if you want asr.sherpa.hotwords (bpe.vocab)")
    print("Done. Files:", ", ".join(sorted(p.name for p in target.iterdir() if p.is_file())))
    return 0


def _fetch(url: str, target: Path) -> None:
    print(f"Downloading {url}")

    shown = [-1]

    def progress(blocks: int, size: int, total: int) -> None:
        done = min(blocks * size, total)
        if total > 0 and (int(done / 1e6) != shown[0] or done >= total):  # once per MB, not once per block
            shown[0] = int(done / 1e6)
            print(f"\r  {done / 1e6:6.1f} / {total / 1e6:.1f} MB", end="", flush=True)

    target.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, target, progress)
    print()


PYANNOTE_REPO = "pyannote/speaker-diarization-community-1"


def download_pyannote(cfg: Config, token: str | None) -> int:
    """pyannote community-1 pipeline (config, segmentation, embedding and PLDA files) into diarization.pyannote_model."""
    target = cfg.path("diarization.pyannote_model")
    if (target / "config.yaml").is_file():
        print(f"Speaker model already there: {target}")
        return 0
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("ERROR: huggingface_hub is missing (pip install -r requirements.txt)", file=sys.stderr)
        return 1
    token = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None
    print(f"Downloading {PYANNOTE_REPO} -> {target}")
    try:
        snapshot_download(repo_id=PYANNOTE_REPO, local_dir=str(target), token=token)
    except Exception as exc:  # noqa: BLE001
        gated = any(word in f"{type(exc).__name__} {exc}".lower() for word in ("gated", "401", "403", "token", "login", "restricted"))
        print(f"ERROR: could not download {PYANNOTE_REPO}: {exc}", file=sys.stderr)
        if gated:
            print("  This model needs a free Hugging Face account (one time, on the machine with internet):\n"
                  f"   1. open https://huggingface.co/{PYANNOTE_REPO} while logged in and accept the conditions\n"
                  "   2. create a read token at https://huggingface.co/settings/tokens\n"
                  "   3. run again:  python scripts/download_models.py --hf-token <token>   (or set HF_TOKEN)",
                  file=sys.stderr)
        return 1
    if not (target / "config.yaml").is_file():
        print(f"ERROR: {target / 'config.yaml'} is missing after the download", file=sys.stderr)
        return 1
    print("Speaker model ready:", target)
    return 0


def download_diarization(cfg: Config, token: str | None = None) -> int:
    """Speaker-labelling model for `transcribe`, for the backend chosen in diarization.backend."""
    if str(cfg.get("diarization.backend", "pyannote")).strip().lower() == "pyannote":
        return download_pyannote(cfg, token)
    return download_sherpa_diarization(cfg)


def download_speaker_embedding(cfg: Config) -> int:
    """The voice-fingerprint model (a single small file) named in diarization.embedding_model."""
    embedding = cfg.path("diarization.embedding_model")
    if not embedding.is_file():
        _fetch(DIARIZATION_EMBEDDING_URL.format(name=embedding.name), embedding)
    if not embedding.is_file():
        print(f"ERROR: {embedding} is missing after the download (check diarization.embedding_model)", file=sys.stderr)
        return 1
    print("Speaker voice model ready:", embedding.name)
    return 0


def download_sherpa_diarization(cfg: Config) -> int:
    """Sherpa backend: the file names come from diarization.* in settings.yaml."""
    segmentation = cfg.path("diarization.segmentation_model")
    embedding = cfg.path("diarization.embedding_model")

    if not segmentation.is_file():
        folder = segmentation.parent  # models/diarization/<model name>/model.onnx
        archive = folder.parent / f"{folder.name}.tar.bz2"
        _fetch(DIARIZATION_SEGMENTATION_URL.format(name=folder.name), archive)
        with tarfile.open(archive, "r:bz2") as tar:
            if sys.version_info >= (3, 12):
                tar.extractall(folder.parent, filter="data")
            else:
                tar.extractall(folder.parent)
        archive.unlink()
        for extra in folder.iterdir():  # keep the model file that settings.yaml names, and the licence
            if extra.is_file() and extra.name not in (segmentation.name, "LICENSE"):
                extra.unlink()
    if not embedding.is_file():
        _fetch(DIARIZATION_EMBEDDING_URL.format(name=embedding.name), embedding)

    missing = [str(p) for p in (segmentation, embedding) if not p.is_file()]
    if missing:
        print(f"ERROR: missing after download: {', '.join(missing)} (check diarization.* file names)", file=sys.stderr)
        return 1
    print("Speaker models ready:", segmentation.name, "+", embedding.name)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/settings.yaml")
    parser.add_argument("--whisper", action="store_true", help="also download the Whisper model")
    parser.add_argument("--diarization", action="store_true", help="also download the speaker-labelling model")
    parser.add_argument("--hf-token", default=None, help="Hugging Face token (pyannote speaker model)")
    parser.add_argument("--radio", action="store_true", help="also download the voice model that radio mode needs (about 40 MB, no token)")
    args = parser.parse_args()

    cfg = Config.load(args.config)
    sherpa = str(cfg.get("asr.backend", "whisper")) == "sherpa"
    status = download_sherpa(cfg) if sherpa else download_whisper(cfg)
    if status == 0 and sherpa and args.whisper:
        status = download_whisper(cfg)
    transcribe_model = cfg.get("transcribe.asr.model_path", None)
    if status == 0 and transcribe_model and cfg.path("transcribe.asr.model_path") != cfg.path("asr.model_path"):
        status = download_whisper(cfg, "transcribe.asr")  # the Whisper model of the transcribe project
    if status == 0 and (args.radio or str(cfg.get("transcribe.mode", "standard")).lower() == "radio"):
        status = download_speaker_embedding(cfg)  # radio mode: one voice fingerprint per transmission
    if status == 0 and (args.diarization or bool(cfg.get("diarization.enabled", False))):
        status = download_diarization(cfg, args.hf_token)
    if status == 0:
        print("Next: python scripts/check_offline.py, then ./start.sh --help")
    return status


if __name__ == "__main__":
    sys.exit(main())