#!/usr/bin/env bash
# Native CUDA on the current Linux host. Run from a Wizza source checkout.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p bin cache
command -v flock >/dev/null || { echo "Install util-linux (flock)." >&2; exit 1; }
exec 9>cache/linux-build.lock
flock -n 9 || { echo "Another Linux build is in progress." >&2; exit 1; }
for tool in python3 git curl nvcc cmake ninja tar c++ nvidia-smi; do
    command -v "$tool" >/dev/null || { echo "Missing build prerequisite: $tool" >&2; exit 1; }
done
if [[ ! -x .venv/bin/python3 ]]; then
    "${WIZZA_PYTHON:-python3}" -m venv .venv
fi
py=.venv/bin/python3
"$py" -c 'import sys; assert sys.version_info >= (3,11), "Python 3.11+ required"'
if ! "$py" -c 'import jinja2,numpy,regex,PIL.Image' 2>/dev/null; then
    if [[ -d cache/linux-wheels ]]; then
        "$py" -m pip install --no-index --find-links=cache/linux-wheels -r requirements.txt
    else
        "$py" -m pip install -r requirements.txt
    fi
fi
if [[ -z "${JOBS:-}" ]]; then
    JOBS=$(nproc)
    if (( JOBS > 6 )); then JOBS=6; fi
fi
[[ "$JOBS" =~ ^[1-9][0-9]*$ ]] || { echo "JOBS must be a positive integer" >&2; exit 1; }
export JOBS
export PYTHONUTF8=1
exec "$py" -B tools/build_linux.py "$@"
