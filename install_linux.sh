#!/usr/bin/env bash
# RhodopSIN - Linux installation (creates .venv in the project folder)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
"$PY" -c "import sys; assert sys.version_info >= (3, 11), 'Python 3.11+ required'"
"$PY" -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
command -v ffmpeg >/dev/null || echo "WARNING: ffmpeg not found (e.g. sudo apt install ffmpeg)"
command -v ffprobe >/dev/null || echo "WARNING: ffprobe not found (part of the ffmpeg package)"
# Qt on minimal desktops may need: sudo apt install libxcb-cursor0 libegl1 libxkbcommon-x11-0
echo "Installation complete. Start with ./run_rhodopsin.sh"
