#!/usr/bin/env bash
# Run on the STAGING machine (internet). Produces ./<BUNDLE_DIR> with wheels, the Whisper model,
# optional RPMs and SHA-256 checksums to carry to the offline RHEL target.
# DRY_RUN=1 prints the commands instead of running them.
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck source=../config/bundle.conf
source config/bundle.conf

run() {
  if [ "${DRY_RUN:-0}" = "1" ]; then printf '+ '; printf '%q ' "$@"; printf '\n'; else "$@"; fi
}

WHEELS="$BUNDLE_DIR/wheelhouse"
run rm -rf "$BUNDLE_DIR"
run mkdir -p "$WHEELS"

# Wheels for the target platform (cross-download), or for this machine if TARGET_PLATFORMS is empty.
PIP_TARGET=()
if [ -n "${TARGET_PLATFORMS:-}" ]; then
  PIP_TARGET=(--only-binary=:all: --python-version "$TARGET_PYTHON_VERSION" --implementation cp)
  for platform in $TARGET_PLATFORMS; do PIP_TARGET+=(--platform "$platform"); done
else
  "$STAGING_PYTHON" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' \
    || { echo "The staging Python must be 3.10 or newer (the pinned packages need it)." >&2; exit 1; }
fi

echo "== Python wheels (runtime) =="
run "$STAGING_PYTHON" -m pip download -r requirements.txt "${PIP_TARGET[@]}" -d "$WHEELS"

if [ "${INCLUDE_GPU_LIBS:-0}" = "1" ]; then
  echo "== CUDA 12 runtime wheels =="
  run "$STAGING_PYTHON" -m pip download -r requirements-gpu.txt "${PIP_TARGET[@]}" -d "$WHEELS"
fi

if [ "${INCLUDE_PYANNOTE:-0}" = "1" ]; then
  echo "== torch + pyannote.audio (speaker labels) =="
  run "$STAGING_PYTHON" -m pip download -r requirements-diarization.txt "${PIP_TARGET[@]}" -d "$WHEELS"
fi

echo "== Whisper model (and the speaker-label model; needs HF_TOKEN for pyannote, see README) =="
run "$STAGING_PYTHON" scripts/download_models.py
run mkdir -p "$BUNDLE_DIR/models"
run cp -r models/. "$BUNDLE_DIR/models/"

if [ -n "${RPM_PACKAGES:-}" ]; then
  echo "== RPM packages =="
  if command -v dnf >/dev/null 2>&1; then
    run mkdir -p "$BUNDLE_DIR/rpms"
    # shellcheck disable=SC2086
    run dnf download --resolve --alldeps --destdir "$BUNDLE_DIR/rpms" $RPM_PACKAGES
  else
    echo "dnf not found here, so RPMs are skipped. Download these on a RHEL machine and copy them to" \
         "$BUNDLE_DIR/rpms/: $RPM_PACKAGES" >&2
  fi
fi

echo "== Bundle info and checksums =="
if [ "${DRY_RUN:-0}" != "1" ]; then
  {
    echo "built: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "staging python: $("$STAGING_PYTHON" --version 2>&1)"
    echo "staging platform: $(uname -sm)"
    echo "target platforms: ${TARGET_PLATFORMS:-same as staging} (python ${TARGET_PYTHON_VERSION})"
  } > "$BUNDLE_DIR/BUNDLE_INFO.txt"
  (cd "$BUNDLE_DIR" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
  echo "Bundle ready in $BUNDLE_DIR ($(du -sh "$BUNDLE_DIR" | cut -f1)). Copy it, with the project, to the target."
fi
