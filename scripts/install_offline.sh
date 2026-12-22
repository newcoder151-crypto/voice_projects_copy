#!/usr/bin/env bash
# Run on the TARGET machine (RHEL, no internet). Expects ./<BUNDLE_DIR> next to the project files.
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck source=../config/bundle.conf
source config/bundle.conf

if [ ! -d "$BUNDLE_DIR" ]; then
  cat >&2 <<MSG
Bundle folder '$BUNDLE_DIR' not found.
This script is only for the offline target machine. Either:
  - build the bundle first on a machine with internet:  ./scripts/build_bundle.sh   and copy it here, or
  - if THIS machine has internet and you just want to run the project here:
      pip install -r requirements.txt -r requirements-gpu.txt -r requirements-diarization.txt
      python scripts/download_models.py
MSG
  exit 1
fi

echo "== Verifying checksums =="
(cd "$BUNDLE_DIR" && sha256sum -c SHA256SUMS --quiet)
cat "$BUNDLE_DIR/BUNDLE_INFO.txt"

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  if compgen -G "$BUNDLE_DIR/rpms/*.rpm" >/dev/null; then
    echo "== $PYTHON_BIN not found: installing the RPMs from the bundle (needs root) =="
    SUDO=""; [ "$(id -u)" -eq 0 ] || SUDO="sudo"
    $SUDO dnf install -y --disablerepo='*' "$BUNDLE_DIR"/rpms/*.rpm
  else
    echo "$PYTHON_BIN is not installed and the bundle has no RPMs. Install it (RHEL: dnf install python3.12)" \
         "or set PYTHON_BIN in config/bundle.conf." >&2
    exit 1
  fi
fi
"$PYTHON_BIN" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' \
  || { echo "$PYTHON_BIN is older than Python 3.10; the pinned packages need 3.10 or newer." >&2; exit 1; }

echo "== Creating virtual environment =="
"$PYTHON_BIN" -m venv "$VENV_DIR"
# shellcheck disable=SC1091
. "$VENV_DIR/bin/activate"

echo "== Installing from the wheelhouse (no network) =="
pip install --no-index --find-links "$BUNDLE_DIR/wheelhouse" -r requirements.txt
if [ "${INCLUDE_GPU_LIBS:-0}" = "1" ]; then
  pip install --no-index --find-links "$BUNDLE_DIR/wheelhouse" -r requirements-gpu.txt
fi
if [ "${INCLUDE_PYANNOTE:-0}" = "1" ]; then
  pip install --no-index --find-links "$BUNDLE_DIR/wheelhouse" -r requirements-diarization.txt
fi

echo "== Copying model files =="
mkdir -p models
# copy files that are not there yet (portable across coreutils versions)
(cd "$BUNDLE_DIR/models" && find . -type f -print0) | while IFS= read -r -d '' file; do
  if [ ! -e "models/$file" ]; then
    mkdir -p "models/$(dirname "$file")"
    cp "$BUNDLE_DIR/models/$file" "models/$file"
  fi
done

echo "Installed. Next: python scripts/check_offline.py, then ./start.sh --help"
