# RhodopSIN on Linux Mint

This package contains the same RhodopSIN source code as the Windows package, plus a Mint installer, a
desktop menu entry and these notes. The application, the Blind Recognition Laboratory, the command-line
interface and the test suite are platform-independent Python (PySide6 / NumPy / SciPy / PyAV / FFmpeg).

## Install

```bash
unzip RhodopSINSourceNewLINUX.zip
cd RhodopSIN
./install_linux_mint.sh
```

The installer will:

1. Install the system packages: `ffmpeg`, Qt 6 runtime libraries (`libxcb-cursor0`, `libxkbcommon-x11-0`
   and others), and Python venv support. It uses `sudo apt-get`.
2. Use Python 3.11 or newer. On **Mint 22.x** that is the system Python 3.12. On **Mint 21.x** (system
   Python 3.10) it installs `python3.11` from the Ubuntu 22.04 base repositories.
3. Create `.venv` and install the Python packages from `requirements.txt`.
4. Add **RhodopSIN** to the application menu.
5. Report the FFmpeg version and whether NVIDIA hardware encoding works.

## Run

* From the menu: **RhodopSIN**.
* From a terminal: `./run_rhodopsin.sh`.
* Command line: `./run_rhodopsin.sh run examples/configs/01_alpha_luma_basic.json` (see README.md).
* Participant Mode (Blind Recognition Lab): `./run_rhodopsin.sh participant <BRL-experiment-dir>`.

Example videos and reports are not included, to keep the package small. Regenerate them with
`.venv/bin/python examples/make_examples.py` (this takes a few minutes).

## Self-test

```bash
.venv/bin/python -m pip install pytest
.venv/bin/python -m pytest
```

All tests use synthetic data. The two real-GPU NVENC tests are skipped automatically when no usable NVENC
encoder is present.

## FFmpeg and NVIDIA hardware encoding

* RhodopSIN uses the `ffmpeg`/`ffprobe` on PATH by default. A different build can be chosen in
  **Tools > Hardware & FFmpeg** (the setting is saved in `~/.rhodopsin/settings.json`) or with
  `RHODOPSIN_FFMPEG=/path/to/ffmpeg`.
* NVENC needs the proprietary NVIDIA driver (Mint's **Driver Manager**). Each FFmpeg build requires a minimum
  NVENC API, and therefore a minimum driver version:
  * FFmpeg 6.x/7.x, as shipped by Mint 21/22: driver 520–550 or newer; GTX 10-series and later are fine;
  * FFmpeg 8.0: NVENC API 13.0, so a 580-series driver;
  * FFmpeg 8.1 or newer: API 13.1, so driver 610 or newer. **Pascal GPUs such as the GTX 1070 are not supported
    by drivers ≥ 610**, so do not use FFmpeg 8.1+ for NVENC on those cards.
* RhodopSIN never assumes an encoder works: it test-encodes each one. In **Auto** mode it falls back to the CPU
  when NVENC is unusable, and the decision is written into every export report.
* NVENC accelerates video encoding only. Modulation, preservation, safety analysis and verification run on the
  CPU (NumPy).

## Linux-specific notes

* The Windows FFmpeg path in a settings file copied from Windows will not exist on Linux. RhodopSIN then falls
  back to PATH, or you can reset it in Tools > Hardware & FFmpeg.
* Profiles (`*.json`) are portable, but they store absolute source-video paths. Edit `source_path` (or use
  `run --source`) when moving a profile between machines.
* Settings and logs live in `~/.rhodopsin/`.
* **Wayland:** Mint's default Cinnamon session uses X11, which is what has been considered here. If Qt has
  trouble under a Wayland session, start with `QT_QPA_PLATFORM=xcb ./run_rhodopsin.sh`.
* **High-refresh testing** (e.g. 120 fps exports): set the display refresh rate in *System Settings > Display*;
  the video frame rate does not change the monitor's refresh rate.

## Not verified

This package was prepared on Windows 10. The source code passed its full test suite there and was checked for
platform-specific calls, and the shell scripts were syntax-checked. It has **not** been run on a Linux Mint
machine. If anything fails, the installer output and `~/.rhodopsin/logs/rhodopsin.log` show the cause.
