#!/usr/bin/env bash
# RhodopSIN installer for Linux Mint (21.x "Virginia/Vera/Victoria/Vanessa" and 22.x "Wilma/Xia" and newer)
# Installs system packages (FFmpeg, Qt runtime libraries, Python venv support), creates .venv,
# installs Python dependencies, and adds a desktop menu entry.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
APP_DIR="$(pwd)"

echo "== RhodopSIN installer for Linux Mint =="
if [ -r /etc/os-release ]; then . /etc/os-release; echo "Detected: ${PRETTY_NAME:-unknown}"; fi

# ---- choose a Python >= 3.11 -------------------------------------------------------------
PY=""
for cand in python3.13 python3.12 python3.11 python3; do
    if command -v "$cand" >/dev/null 2>&1 && "$cand" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)'; then
        PY="$cand"; break
    fi
done

# ---- system packages -------------------------------------------------------------------------
PKGS="ffmpeg libxcb-cursor0 libxkbcommon-x11-0 libxcb-xinerama0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 \
libxcb-randr0 libxcb-render-util0 libxcb-shape0 libegl1 libgl1 libfontconfig1 libdbus-1-3"
if [ -z "$PY" ]; then
    # Mint 21.x ships Python 3.10; Ubuntu 22.04 (its base) provides python3.11 in the universe repository
    PKGS="$PKGS python3.11 python3.11-venv"
    PY=python3.11
else
    PYV=$("$PY" -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')
    PKGS="$PKGS python${PYV}-venv"
fi
echo "Installing system packages (sudo password may be requested):"
echo "  $PKGS"
sudo apt-get update
# shellcheck disable=SC2086
sudo apt-get install -y $PKGS

"$PY" -c 'import sys; assert sys.version_info >= (3, 11), "Python 3.11+ required"'
echo "Using $("$PY" --version)"

# ---- virtual environment + Python packages -----------------------------------------------
"$PY" -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt

# ---- desktop menu entry ---------------------------------------------------------------------
chmod +x run_rhodopsin.sh
mkdir -p "$HOME/.local/share/applications"
sed "s|@APP_DIR@|$APP_DIR|g" linux/rhodopsin.desktop > "$HOME/.local/share/applications/rhodopsin.desktop"
chmod +x "$HOME/.local/share/applications/rhodopsin.desktop"
update-desktop-database "$HOME/.local/share/applications" >/dev/null 2>&1 || true

# ---- report -----------------------------------------------------------------------------------
echo
echo "FFmpeg: $(command -v ffmpeg) - $(ffmpeg -hide_banner -version | head -1)"
if command -v nvidia-smi >/dev/null 2>&1; then
    echo "NVIDIA GPU: $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"
    if ffmpeg -hide_banner -loglevel error -f lavfi -i testsrc2=size=256x144:rate=30 -frames:v 2 -c:v h264_nvenc -f null - 2>/dev/null; then
        echo "NVENC H.264: working (hardware encoding available in RhodopSIN)"
    else
        echo "NVENC H.264: not usable with this FFmpeg/driver (RhodopSIN will use CPU encoding; see README_LINUX_MINT.md)"
    fi
else
    echo "No NVIDIA driver detected (CPU encoding will be used)."
fi
echo
echo "Installation complete."
echo "Start RhodopSIN from the menu (Graphics/Science: RhodopSIN) or with:  ./run_rhodopsin.sh"
echo "Optional self-test:  .venv/bin/python -m pip install pytest && .venv/bin/python -m pytest"
