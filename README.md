<p align="center">
  <img src="docs/images/rhodopsin_banner.png" alt="RhodopSIN" width="760">
</p>

<h3 align="center">Spectral Video Modulation and Frequency Analysis Research System</h3>

<p align="center">
  Python 3.11+ · Windows 10/11 and Linux · PySide6 desktop app and CLI · no network calls
</p>

---

> [!WARNING]
> **Photosensitivity and seizure risk.** RhodopSIN creates flicker: rapid changes in brightness and colour.
> Rapid luminance or saturated-red changes can **trigger seizures in people with photosensitive epilepsy** and
> cause headaches, nausea or discomfort in others. Subtle or "minimally perceptible" modulation is **not**
> automatically harmless.
>
> * Keep the safety features on. Hazardous exports are blocked by default; do not turn that off.
> * Prefer offline analysis to watching modulated output directly.
> * Never show modulated material to anyone without their informed consent, and stop at once if anyone feels unwell.
> * The flash analysis is an engineering safeguard modelled on WCAG 2.x. It is **not** medical clearance.
> * RhodopSIN does not measure any physiological or perceptual effect. The preset names Delta, Theta, Alpha,
>   Beta and Gamma are labels for frequency ranges only.

---

## Contents

1. [What RhodopSIN is](#what-rhodopsin-is)
2. [Screenshots](#screenshots)
3. [Requirements](#requirements)
4. [Installation (Windows)](#installation-windows)
5. [Installation (Linux)](#installation-linux)
6. [Quick start: GUI](#quick-start-gui)
7. [Quick start: command line](#quick-start-command-line)
8. [Feature guide](#feature-guide)
   * [Oscillators](#oscillators) · [Targets and colour modes](#targets-and-colour-modes) · [Regions](#regions)
   * [Modulation domains](#modulation-domains) · [Preservation guards](#preservation-guards)
   * [Safety and photosensitive flash analysis](#safety-and-photosensitive-flash-analysis)
   * [Frame-rate (sampling) checks](#frame-rate-sampling-checks) · [Verification and statuses](#verification-and-statuses)
   * [Encoding and hardware](#encoding-and-hardware) · [Reports and output files](#reports-and-output-files)
   * [Flicker Designer](#flicker-designer) · [Blind Recognition Lab](#blind-recognition-lab)
9. [Profiles (JSON schema)](#profiles-json-schema)
10. [Example profiles](#example-profiles)
11. [Worked example: the bundled report](#worked-example-the-bundled-report)
12. [Typical workflow](#typical-workflow)
13. [Tests](#tests)
14. [Limitations and tips](#limitations-and-tips)
15. [Project layout](#project-layout)
16. [Further documentation](#further-documentation)
17. [License](#license)

---

## What RhodopSIN is

RhodopSIN is a desktop research instrument. It embeds precisely controlled, low-amplitude **temporal and chromatic
modulation** (flicker) into existing video files while keeping the original appearance as close as possible. It then
**decodes every export again and independently verifies** how much of the requested modulation actually landed in the
encoded pixels: frequency, amplitude and phase, plus anything unexpected.

In one pass it:

1. reads a source video (any format FFmpeg can decode) with exact presentation timestamps;
2. synthesises one or more oscillators (sine, square, sweeps, steps, composites…) on chosen colour components and
   screen regions;
3. limits the change with preservation guards so the video still looks like the original;
4. checks the result against safety limits and a WCAG-style flash analysis;
5. encodes the output (lossless by default) with FFmpeg, keeping audio in sync;
6. reopens the encoded file, recovers the signal spectrally, and writes a status (`VERIFIED`, `DEGRADED`, …) together
   with an HTML/JSON/CSV report.

It is a personal experimental research tool, not a product or a medical device.

---

## Screenshots

| | |
|---|---|
| ![Video workspace](docs/images/gui_video.png) | ![Modulation workspace](docs/images/gui_modulation.png) |
| **Video**: import, inspect metadata, compare original and modified previews, set IN/OUT. | **Modulation**: presets, oscillator matrix, detail editor, live waveform/spectrum and sampling validation. |
| ![Flicker Designer](docs/images/gui_flicker_designer.png) | ![Analysis workspace](docs/images/gui_analysis.png) |
| **Flicker Designer**: build flicker types visually and save them as `.flk` presets. | **Analysis**: intended vs applied vs recovered signals, spectra, channels, frame inspector. |
| ![Export workspace](docs/images/gui_export.png) | ![Blind Recognition Lab](docs/images/gui_blind_recognition_lab.png) |
| **Export**: experiment options, encoding preset and every encoder/verification setting. | **Blind Recognition Lab**: operator workspace for blinded audio-to-visual experiments. |

<sub>GUI screenshots were taken on Linux with a synthetic test clip (`python -m rhodopsin generate motion …`) and the
`01_alpha_luma_basic.json` profile.</sub>

---

## Requirements

| Requirement | Notes |
|---|---|
| **Python 3.11 or newer** | Checked by the installers. Developed and tested on 3.12–3.13. |
| **FFmpeg and ffprobe** | Must be on `PATH`, or set `RHODOPSIN_FFMPEG` / `RHODOPSIN_FFPROBE`, or pick a build in *Tools > Hardware & FFmpeg*. |
| Python packages | `numpy>=1.26`, `scipy>=1.11`, `av>=12.0` (PyAV), `PySide6>=6.6`, `pyqtgraph>=0.13`, `cryptography>=41`; `pytest>=7.4` for the tests. All listed in `requirements.txt` / `pyproject.toml`. |
| OS | Windows 10/11, or Linux with a desktop session (X11; see the Wayland tip below). |
| Optional: NVIDIA GPU | For NVENC hardware *encoding* only (detected and test-encoded at start-up). Without it, the CPU encoders are used automatically. |
| Optional: `sentence-transformers` | `pip install .[semantic]`. Optional semantic scoring in the Blind Recognition Lab. |

Disk space: lossless 16-bit masters are very large (roughly 1.7 GB for a 2-second 4K clip). Plan accordingly.

---

## Installation (Windows)

### 1. Install the prerequisites

1. **Python 3.11+** from <https://www.python.org/downloads/>. Tick *Add python.exe to PATH* (the `py` launcher also works).
2. **FFmpeg**: download a build (for example the "release full" build from <https://www.gyan.dev/ffmpeg/builds/>),
   unzip it (e.g. to `C:\ffmpeg`), and add its `bin` folder to `PATH`
   (*Settings > System > About > Advanced system settings > Environment Variables > Path > Edit > New*).
   Check in a new terminal:
   ```bat
   ffmpeg -version
   ffprobe -version
   ```

### 2. Get the source

Clone the repository (GitHub Desktop: *File > Clone repository*; or `git clone <repo-url>`), then open a terminal in
the `RhodopSIN` folder.

### 3a. One-click install

```bat
install_windows.bat
```

This creates `.venv`, installs `requirements.txt`, warns if FFmpeg is missing, and adds **RhodopSIN** shortcuts to the
Desktop and the Start Menu. Start the app from the shortcut, or:

```bat
run_rhodopsin.bat                 :: GUI
run_rhodopsin.bat probe my.mp4    :: any CLI command
```

### 3b. Manual install

```bat
py -3 -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m rhodopsin            :: launches the GUI
```

Optional, to get a `rhodopsin` command: `.venv\Scripts\python -m pip install -e .[dev]`.

---

## Installation (Linux)

### Generic Linux (Debian/Ubuntu shown)

```bash
sudo apt install python3 python3-venv ffmpeg
# Qt runtime libraries that minimal desktops may lack:
sudo apt install libxcb-cursor0 libegl1 libxkbcommon-x11-0

git clone <repo-url> RhodopSIN && cd RhodopSIN
chmod +x install_linux.sh run_rhodopsin.sh
./install_linux.sh          # creates .venv and installs requirements.txt
./run_rhodopsin.sh          # GUI; ./run_rhodopsin.sh <command> for the CLI
```

Use a specific interpreter with `PYTHON=python3.12 ./install_linux.sh`.

### Linux Mint

`install_linux_mint.sh` also installs the system packages with `sudo apt-get` (FFmpeg, Qt 6 libraries, venv support;
Python 3.11 on Mint 21.x), creates `.venv`, adds **RhodopSIN** to the application menu (from `linux/rhodopsin.desktop`)
and reports the FFmpeg version and NVENC status. See [docs/LINUX_MINT.md](docs/LINUX_MINT.md).

### Manual install (any distro)

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m rhodopsin
```

Settings and logs are stored in `~/.rhodopsin/` (`settings.json`, `logs/rhodopsin.log`, saved profiles and flicker
presets) on both operating systems.

---

## Quick start: GUI

Launch with `python -m rhodopsin` (or `python -m rhodopsin gui`, the shortcut, or the run script).

1. **Video**: *Import video…* (Ctrl+I) or drag a file onto the window. Check the metadata table, scrub frames, set
   IN/OUT points and the audio mode. Comparison modes: side by side, amplified difference heatmap, split wipe, A/B.
   Playing a modulated preview asks for confirmation and shows the safety notice; **STOP** or **Esc** halts playback.
2. **Modulation**: tick a frequency preset and click **+ oscillator**, then edit it in the matrix (frequency, amplitude,
   phase, waveform, target, region, combine) or in the detail editor below. Set *Visual Preservation Strength* and the
   safety controls. The right panel shows the continuous vs sampled waveform, the spectrum with the Nyquist marker,
   and live sampling warnings and frame-rate recommendations.
3. **Flicker Designer** (optional): design a flicker visually and *Apply to current video*.
4. **Export**: choose an encoding preset (*Analytical lossless* is recommended for research), tick *control*,
   *baseline* or *blinded names* if needed, then **Validate configuration** (F7) and
   **Process, export and verify** (F5). Shift+F5 cancels.
5. **Analysis** opens automatically when the run finishes: status, intended vs recovered table, integrity scores,
   probe plots, spectrogram, phase and retention, frame inspector (click a pixel for its trajectory), optical layers,
   *Re-verify* with another window or reference, and *Open HTML report*.
6. **Experiments**: save, load, duplicate and compare profiles; keep notes per profile.

Menus: *File* (new/open/save profile, import video, open experiment), *Run* (validate F7, run F5, cancel Shift+F5),
*Tools > Hardware & FFmpeg*, *Blind Recognition*, *Help* (documentation F1, safety notice, about).

---

## Quick start: command line

All commands are `python -m rhodopsin <command>` (or `rhodopsin <command>` after `pip install -e .`, or
`run_rhodopsin.bat` / `./run_rhodopsin.sh <command>`). Add `-v` before the command for debug logging.

| Command | What it does | Exit code |
|---|---|---|
| *(none)* or `gui` | Launch the desktop app. | — |
| `probe VIDEO` | Print source metadata as JSON (size, fps, VFR, bit depth, colour, audio, timestamp jitter). | 0 |
| `validate PROFILE [--source V]` | Sampling (Nyquist/alias/display) and safety checks only; no processing. | **1 if the configuration is hazardous**, else 0 (sampling errors are printed but do not change the exit code) |
| `run PROFILE [--source V] [--out DIR] [--control] [--baseline] [--blind]` | Full pipeline: process, export, decode, verify, report. Prints a JSON summary with status and paths. | **0 only for `VERIFIED`** or a clean control (`CONTROL …`); **2** for anything else, including `DEGRADED` |
| `reverify DIR [--window W] [--reference source\|control]` | Re-run verification on an existing experiment directory with different analysis settings. | 0 |
| `generate KIND OUT [--size WxH] [--fps F] [--duration S] [--audio] [--flicker-hz HZ] [--flicker-amp A]` | Write a synthetic reference video. `KIND` is `flat`, `bars`, `motion`, `scene_cuts`, `known_flicker` or `noise`. Defaults: 320x180, 30 fps, 4 s. | 0 |
| `participant DIR [--windowed]` | Blind Recognition Lab Participant Mode (full screen unless `--windowed`). | — |
| `judge [PACKET.json]` | Blind Recognition Lab independent blind-judging tool. | — |
| `brl-check DIR` | Integrity check of a Blind Recognition Lab experiment directory. | 1 if any check fails |

Flag details for `run`:

* `--source` overrides `source_path` in the profile (profiles store absolute paths, so use this when moving between machines).
* `--out` overrides `output_dir`. The experiment folder `<id>_<name>/` is created inside it.
* `--control` also exports an unmodulated control through the identical pipeline (best verification reference).
* `--baseline` exports with zero modulation (must verify as "no modulation").
* `--blind` uses random `SPECIMEN-XXXXXX` file names, with the key stored separately.

`reverify --window` accepts `rectangular`, `hann`, `hamming`, `blackman`, `blackmanharris`, `flattop` or `kaiser`.

Example session:

```bash
python -m rhodopsin generate motion demo/motion.mkv --size 640x360 --fps 30 --duration 6 --audio
python -m rhodopsin probe demo/motion.mkv
python -m rhodopsin validate examples/configs/01_alpha_luma_basic.json --source demo/motion.mkv
python -m rhodopsin run examples/configs/01_alpha_luma_basic.json --source demo/motion.mkv --out demo/runs --control
python -m rhodopsin reverify demo/runs/EXAMPLE-01_01_Alpha_luminance_basic --window blackmanharris
```

The `run` above prints, for example:

```json
{
  "status": "VERIFIED",
  "directory": "demo/runs/EXAMPLE-01_01_Alpha_luminance_basic",
  "video": "demo/runs/EXAMPLE-01_01_Alpha_luminance_basic/01_Alpha_luminance_basic_modulated.mkv",
  "report": "demo/runs/EXAMPLE-01_01_Alpha_luminance_basic/report.html"
}
```

---

## Feature guide

### Oscillators

An oscillator is one modulation signal `M(t) = A · g(t) · w(p(t))`: amplitude `A`, envelope `g`, waveform `w` and
analytically integrated phase `p` (so phase is continuous and bit-reproducible). Any number can be combined.

| Setting | Values | Notes |
|---|---|---|
| `waveform` | `sine`, `triangle`, `square` (with `duty`), `sawtooth`, `composite`, `data` | `composite` uses `harmonics` as `[n, amplitude, phase°]` rows, normalised so the peak is ≤ 1. |
| `bandlimited` | `true` (default) | Non-sine waves are built from harmonics below 0.95 × Nyquist, preventing harmonic aliasing. |
| `frequency_mode` | `fixed`, `linear_sweep`, `log_sweep`, `steps` | Sweeps use `sweep_start/end_freq` and `sweep_start/end_time`; `steps` is a list of (time, frequency) with an optional `glide` (s). 0.001 Hz precision. |
| `amplitude` | e.g. `0.01` | Fraction of full scale (0–1 code range). Capped by the safety amplitude cap (0.04 default). |
| `phase_deg`, `phase_reference` | `video` / `onset` | `video` shares one clock across oscillators; `onset` restarts phase at the oscillator's start. |
| `clock_rate`, `clock_offset` | e.g. `1.0001` | Independent clocks, e.g. to model drift. |
| `start_time`, `end_time` | seconds / `null` | Time window. |
| `fade_in`, `fade_out`, `fade_shape` | `linear` / `cosine` | With *gradual transitions* on, fades are at least `min_fade_s` (1 s). |
| `amplitude_keyframes` | `[[t, gain], …]` | Time-varying depth, linearly interpolated. |
| `combine` | `add` / `multiply` | `multiply` amplitude-modulates the additive signal on the same target (AM; sidebands at f ± fm in the pixel values). |
| `preset` | `delta` 0.5–4 Hz (2), `theta` 4–8 (6), `alpha` 8–13 (10), `beta` 13–30 (20), `gamma` 30–80 (40) | Labels for frequency ranges only. |

### Targets and colour modes

| Mode | `target` values | Effect |
|---|---|---|
| A. RGB channel | `red`, `green`, `blue`, `rgb` | One channel, or all three linked. Channels can be set independent or linked in the GUI. |
| B. Luminance | `luma` | Changes BT.709 Y′ by exactly the field value; Cb/Cr unchanged. |
| C. Chromatic (luma-constant) | `cb`, `cr`, `rg_opponent`, `by_opponent` | Colour changes with Y′ held constant by construction. |
| D. Perceptual | `oklab_L`, `oklab_a`, `oklab_b`, `lab_L`, `lab_a`, `lab_b` | Offsets in OKLab or CIELAB (D65), converted back to RGB. |

### Regions

Each oscillator references a region `id`. Shapes (`shape`):

| Shape | Parameters (normalised 0–1) |
|---|---|
| `full` | whole frame |
| `rect`, `ellipse` | `x`, `y`, `w`, `h` |
| `circle` | `cx`, `cy`, `radius` (× min dimension) |
| `edges` | `border` thickness |
| `center` | `center_fraction` |
| `gradient` | `gradient_type` `linear` (`gradient_angle_deg`) or radial, `gradient_start`/`gradient_end` |
| `custom` | `mask_path`: greyscale PNG/JPG/TIFF/BMP or `.npy`, resized to the frame |

All shapes support `feather`, `invert` and `weight`. The GUI shows a mask preview with its coverage.

### Modulation domains

Set in the `modulation` section:

* `domain`: `gamma` (default) applies the change to encoded code values. `linear` applies RGB/luma targets in linear
  light (sRGB transfer) and converts back.
* `application`: `additive` (default) adds the same delta everywhere. `proportional` scales the delta by the pixel
  value (relative modulation, so dark areas change less).

### Preservation guards

The preservation engine only ever **scales the delta down**; it never rotates it (so luma-constant modulation stays
luma-constant). One master control, **Visual Preservation Strength** `s` (0–1, `preservation.strength`), tightens the
limits. Stages, in order:

1. **Scene-change ducking** (`scene_change_detection`, `scene_change_threshold`, `scene_change_duck_s`): after a cut the
   gain ramps from 0 back to 1.
2. **Adaptive gain map**: highlight/shadow protection (`protection_knee`), optional texture masking
   (`texture_masking`, `texture_floor`, `texture_scale`), and temporal smoothing (`smoothing_alpha`), which smooths the
   *gain map only*, never the signal.
3. **Adaptive amplitude limit** (`adaptive_limit`): per-pixel limit interpolated between `limit_at_zero_strength` and
   `limit_at_full_strength`, never above the safety cap.
4. **Perceptual constraint** (`perceptual_constraint`): per-pixel OKLab ΔE limit between
   `delta_e_limit_at_zero_strength` and `delta_e_limit_at_full_strength`.
5. **Gamut protection** (`gamut_protection`): keeps every channel inside [0, 1].
6. **Frame-level safety limits**: brightness, contrast and saturation change caps from the `safety` section.

Nothing is changed silently: `preservation_log.csv` records every reduction per frame, and verification attributes
amplitude errors to the stage that caused them. Busy or high-contrast footage therefore lowers the effective amplitude;
check *retention* in the report.

### Safety and photosensitive flash analysis

| Control (`safety.*`) | Default | Effect |
|---|---|---|
| `amplitude_cap` | 0.04 | Hard per-channel limit. |
| `override_amplitude_cap` | false | Only via a GUI checkbox that asks for confirmation; the override is recorded in every report. |
| `max_brightness_change`, `max_contrast_change`, `max_saturation_change` | 0.03 | Frame-level scaling of the whole delta. |
| `max_spatial_coverage` | 1.0 | Configuration is hazardous if the modulated area exceeds this. |
| `gradual_transitions`, `min_fade_s` | true, 1.0 s | Enforced minimum fade-in/out. |
| `flash_analysis` | true | Analyses the actual processed output frames. |
| `flash_area_threshold` | 0.10 | Fraction of the frame. |
| `flash_luminance_delta` | 0.10 | Relative-luminance change that counts as a transition. |
| `max_flashes_per_second` | 3 | WCAG general-flash limit. |
| `block_hazardous_export` | **true** | Refuses hazardous configurations and **deletes outputs whose flash analysis fails**. Keep it on. |

There are two checks:

* **Before processing** (`validate`, *Validate configuration*): predicts the peak-to-peak luminance excursion of
  oscillators with energy in the 3–60 Hz hazard band over the modulated area, and warns about red/red-green flicker
  and abrupt waveforms.
* **On every output frame**: a WCAG 2.x-style analyser. A transition is an opposing relative-luminance change
  ≥ 0.10 with the darker state < 0.80; a flash is a pair of transitions; a frame is flagged when the area with more than
  3 flashes in the preceding second reaches the area threshold. Saturated-red flashes are tracked separately
  (red ratio ≥ 0.8, change ≥ 20 on the WCAG red scale).

The report's **Safety** section lists frames analysed, `general_flash_hazard`, `red_flash_hazard`, hazard frame counts,
the first hazard frame and the maximum flash area.

### Frame-rate (sampling) checks

With output frame rate *fs*, the highest representable frequency is the Nyquist frequency *fs/2* (30 fps → 15 Hz,
60 fps → 30 Hz). The validator, shown live in the Modulation tab and in the report, gives:

* **Errors**: a frequency at or above Nyquist, with the alias it will become (40 Hz at 60 fps → 20 Hz), or a sweep that crosses Nyquist.
* **Warnings**: fewer than 4 samples per cycle (step-like waveform), aliasing harmonics, too few cycles in the clip,
  oscillators too close to separate, and **display refresh** problems: a video frame rate above the monitor refresh
  (`timeline.display_refresh_hz`) drops frames, and a frequency above the display's Nyquist cannot be shown.
  Raising the file's frame rate does **not** raise the monitor's refresh rate.
* **Quantisation**: the predicted error at the output bit depth (8-bit sources quantise identically in every pixel;
  use the 16-bit pipeline or TPDF dither).
* **Info and recommendations**: VFR input, frame duplication/dropping, and recommended frame rates with ≥ 4 samples per cycle.

### Verification and statuses

After export the file is decoded again and compared, at identical timestamps, with the source (or the control export
when `verification.reference` is `control`). For each probe (target component × region) RhodopSIN computes FFT and
least-squares fits, recovered frequency with uncertainty, amplitude and phase error, THD, leakage, signal-to-background
ratio, unexpected components with their likely origin (preservation, quantisation, codec) and crosstalk.

Verification settings: `window`, `kaiser_beta`, `reference`, `detrend`, `detection_z` (default 6), `amplitude_tolerance`
(10%), `phase_tolerance_deg` (15°), `unexpected_peak_db`, `analysis_max_width`, `metrics_stride`, `harmonics`, `probes`,
`external_measurement`.

| Per-oscillator status | Meaning |
|---|---|
| `VERIFIED` | Detected (z ≥ detection_z) with frequency, amplitude and phase inside tolerance. |
| `DEGRADED` | Detected, but outside a tolerance; causes are listed. |
| `ALIASED` | Detected, but the requested frequency is at or above Nyquist. |
| `NOT DETECTED` | Not found although it should have been detectable. |
| `INCONCLUSIVE` | Not found and the measurement is not sensitive enough, or too few frames matched. |
| `NOT EXPECTED` | The oscillator does not couple to any probe. |

**Overall status**: `FAILED` if any oscillator is NOT DETECTED, otherwise `INCONCLUSIVE`, then `DEGRADED`, then
`VERIFIED`. Baseline/control runs report `CONTROL - NO MODULATION DETECTED` or `CONTROL - UNEXPECTED SIGNAL PRESENT`.

Also reported: seven 0–100 **signal-integrity scores** (frequency, amplitude, phase, waveform similarity, temporal
sampling, compression fidelity, frame timing) and their weighted aggregate; **visual-preservation metrics** PSNR, SSIM,
OKLab ΔE, CIEDE2000 and added temporal energy; frame timing (dropped/duplicated frames, jitter) and audio sync.

An **external optical measurement** (e.g. a photodiode CSV) can be imported to compare with what the screen actually emitted.

### Encoding and hardware

Encoding presets (Export tab): *Analytical lossless – FFV1 RGB (MKV)*, *Analytical lossless 16-bit – FFV1 RGB (MKV)*
(the default for profiles: `ffv1`, `gbrp16le`), *Lossless H.264 RGB (MKV)*, *Near-lossless H.264 4:4:4 (MP4)*,
*Delivery H.264 4:2:0 CRF 18 (MP4)*, *Delivery HEVC 10-bit CRF 18 (MP4)* and *ProRes 4444 (MOV)*. Containers: MP4, MOV, MKV.
Audio: `auto`, `copy`, `aac` or `none`, trimmed to the same range. Optional reproducible TPDF `dither`.

**Hardware:** the export backend is *Auto*, *NVIDIA NVENC H.264*, *NVENC HEVC* or *CPU*. RhodopSIN test-encodes each
encoder rather than assuming it works, falls back to the CPU automatically, and records the decision in the report.
NVENC only speeds up encoding; modulation, safety analysis and verification run on the CPU (NumPy). Each FFmpeg build
needs a minimum NVIDIA driver (FFmpeg 8.0 → 580-series; 8.1+ → 610+, which no longer supports Pascal GPUs such as the
GTX 10-series). Choose a different FFmpeg in *Tools > Hardware & FFmpeg* if needed.

### Reports and output files

Each run creates `<output_dir>/<id>_<name>/` containing:

| File | Content |
|---|---|
| `<name>_modulated.<ext>` or `SPECIMEN-XXXXXX.<ext>` | The export (blinded name when enabled). |
| `<name>_control.<ext>` | Optional unmodulated control. |
| `report.html` | Self-contained report with plots (open it in any browser). |
| `report.json` | Complete machine-readable report (metadata, configuration, sampling, safety, preservation, metrics, timing, verification, software versions). |
| `frames.csv` (+ `frames_columns.json`), `intended_signal.csv`, `preservation_log.csv` | Per-frame data. |
| `signals.npz` | Signal layers used by the Analysis tab. |
| `profile.json` | The frozen configuration used. |
| `summary.csv` | One-row summary. |
| `run.log`, `ffmpeg_output.log`, `ffmpeg_control.log` | Run and encoder logs. |

Optional run modes: **control export**, **baseline only** (zero modulation) and **blinded file names**.

### Flicker Designer

A visual front end for creating flicker types without typing numbers. A design (`.flk` preset) has one or more layers:

* **Wave shape** from thumbnails: smooth, soft pulse, sharp pulse, ramp, double beat, breathe;
* **Feel** sliders: *Rate* (0.5–40 Hz), *Depth* (a fraction of the amplitude cap), *Softness*;
* **Colour mood**: Neutral (luma), Warm (Cr), Cool (Cb), Rainbow (phased R/G/B);
* **Placement**: whole frame, centre, edges, vignette;
* **Shape over time**: a draggable curve that becomes amplitude keyframes.

*Auto-blend* measures the visible colour difference on the loaded video and sets the depth for a barely-visible result.
*Apply to current video* turns the design into ordinary oscillators, so every preservation, safety and verification step
still applies. Starter presets ship in `rhodopsin/assets/flickers/`; your own are saved in `~/.rhodopsin/flickers`.

### Blind Recognition Lab

A separate experiment module (tab **Blind Recognition Lab**, menu *Blind Recognition*) that tests, rather than assumes,
whether features of recorded single words, encoded as visual modulation in a neutral video, can be identified by an
observer more often than under matched controls.

* **Operator Mode** (passphrase-protected): recordings and target words, the answer key and the trial key are stored in
  an **AES-256-GCM encrypted vault** with scrypt key derivation.
* Tabs: 1 Recordings → 2 Neutral background → 3 Encoding → 4 Design & stimuli → 5 Testing & integrity → 6 Evaluation & results.
* **Encoding methods**: A amplitude envelope; B multi-band spectral; C spectrotemporal; D composite; E custom mapping.
* **Conditions**: encoded, unmodified control, scrambled (IAAFT surrogate) and matched non-speech, all on one base video,
  with seeded balanced randomisation and mandatory per-stimulus signal verification.
* **Participant Mode**: `python -m rhodopsin participant <dir>`, a separate full-screen process with hash-chained, locked
  responses that never reveals words, conditions or correctness.
* **Blind judging**: `python -m rhodopsin judge [packet.json]`, anonymised responses with shuffled candidates.
* **Statistics**: pre-specified confirmatory analysis against controls; reproducible archives.
* **Integrity**: `python -m rhodopsin brl-check <dir>`.

All safety limits apply to BRL stimuli too. Full design, cryptography and statistics: [docs/BLIND_RECOGNITION_LAB.md](docs/BLIND_RECOGNITION_LAB.md).

---

## Profiles (JSON schema)

An experiment is a JSON profile (`schema_version: 1`). Top-level keys:

| Key | Purpose |
|---|---|
| `id`, `name`, `created`, `notes`, `schema_version` | Identity and notes. |
| `source_path`, `source_info` | Source video (override with `run --source`). |
| `active_presets` | Frequency presets in use. |
| `oscillators` | List of oscillators ([Oscillators](#oscillators)). |
| `regions` | List of regions ([Regions](#regions)). |
| `modulation` | `domain`, `application`. |
| `preservation` | Preservation guards. |
| `safety` | Safety limits and flash analysis. |
| `timeline` | `start`, `end`, `output_fps` (e.g. `"60"`, `"30000/1001"`, `"source"`), `frame_selection` (`hold`, `nearest`, `blend`), `display_refresh_hz`. |
| `encoding` | `container`, `codec`, `pix_fmt`, `crf`, `bitrate`, `preset`, `lossless`, `width`, `height`, `bit_depth`, `dither`, `audio`, `audio_bitrate`, `extra_args`. |
| `verification` | Verification settings. |
| `output_dir`, `control_export`, `baseline_only`, `blinded_names`, `random_seed` | Run options. |

Abridged from `examples/configs/01_alpha_luma_basic.json` (a 10 Hz sine on luma, 60 fps, 16-bit lossless):

```json
{
  "id": "EXAMPLE-01",
  "name": "01 Alpha luminance basic",
  "schema_version": 1,
  "source_path": "examples/videos/motion_320x180_30fps_6s_audio.mkv",
  "oscillators": [{
    "id": "alpha10", "preset": "alpha", "enabled": true,
    "waveform": "sine", "frequency_mode": "fixed", "frequency": 10.0,
    "amplitude": 0.01, "phase_deg": 0.0, "target": "luma", "region": "full",
    "combine": "add", "fade_in": 0.0, "fade_out": 0.0, "fade_shape": "cosine"
  }],
  "regions": [{ "id": "full", "shape": "full", "feather": 0.0, "invert": false, "weight": 1.0 }],
  "modulation": { "domain": "gamma", "application": "additive" },
  "preservation": { "strength": 0.5, "adaptive_limit": true, "highlight_shadow_protection": true,
                    "gamut_protection": true, "scene_change_detection": true,
                    "temporal_smoothing": true, "perceptual_constraint": true },
  "safety": { "amplitude_cap": 0.04, "override_amplitude_cap": false,
              "max_brightness_change": 0.03, "max_contrast_change": 0.03, "max_saturation_change": 0.03,
              "gradual_transitions": true, "min_fade_s": 1.0, "flash_analysis": true,
              "flash_area_threshold": 0.1, "flash_luminance_delta": 0.1,
              "max_flashes_per_second": 3, "block_hazardous_export": true },
  "timeline": { "output_fps": "60", "frame_selection": "hold", "display_refresh_hz": 60.0 },
  "encoding": { "container": "mkv", "codec": "ffv1", "pix_fmt": "gbrp16le", "lossless": true,
                "bit_depth": 16, "audio": "auto" },
  "verification": { "window": "hann", "reference": "source", "detrend": true, "detection_z": 6.0,
                    "amplitude_tolerance": 0.1, "phase_tolerance_deg": 15.0, "harmonics": 5 },
  "output_dir": "examples/reports",
  "control_export": false, "baseline_only": false, "blinded_names": false, "random_seed": 0
}
```

Omitted keys take their defaults. The easiest way to make a profile is to configure it in the GUI and *File > Save
profile*, or copy an example and edit it.

---

## Example profiles

`examples/configs/` holds ten profiles that cover every processing mode:

| File | Demonstrates |
|---|---|
| `01_alpha_luma_basic.json` | 10 Hz sine on BT.709 luma, full frame, 16-bit lossless, 60 fps. |
| `02_rgb_independent.json` | Independent R/G/B oscillators at 7, 9 and 11 Hz; crosstalk reported per probe. |
| `03_chromatic_luma_constant.json` | Cr axis at 6 Hz and blue-yellow opponent at 4 Hz with luma held constant. |
| `04_perceptual_oklab_regions.json` | OKLab a* in a feathered circle and OKLab L on the edges; scene-change ducking. |
| `05_sweep_steps_composite.json` | Linear 1→12 Hz sweep, a stepped theta→alpha→beta sequence with glides, and a composite wave. |
| `06_multi_frequency_am.json` | 12 Hz carrier amplitude-modulated by 1 Hz (sidebands at 11 and 13 Hz). |
| `07_gamma40_at_60fps_aliasing.json` | 40 Hz at 60 fps: flagged by sampling validation and verified as `ALIASED` at 20 Hz. |
| `08_gamma40_at_240fps.json` | The same 40 Hz at 240 fps (needs a 240 Hz display to present). |
| `09_baseline_control_blinded.json` | Baseline mode, control export and blinded names; must report no modulation. |
| `10_delivery_h264_compression.json` | Chromatic modulation through a lossy H.264 4:2:0 delivery encode. |

The profiles point to synthetic videos in `examples/videos/`, which are **not committed** (to keep the repo small).
Regenerate them, plus their reports, with:

```bash
python examples/make_examples.py     # takes a few minutes
```

or pass any clip with `--source`.

---

## Worked example: the bundled report

`examples/example_report_redacted.html` is a real report from a run on a 16.9 s, 2160×3840, 60 fps phone clip, exported
at 120 fps with HEVC (NVENC). Five 40 Hz sine oscillators (amplitude 0.01) were applied to luma, OKLab a, red, green and
blue over the full frame. Personal paths and names were redacted; the video itself is not included in the repository.

<p align="center"><img src="docs/images/example_frame_1.jpg" alt="Example source frame" height="320">
&nbsp;<img src="docs/images/example_frame_2.jpg" alt="Example source frame" height="320"></p>
<p align="center"><sub>Frames from the exported example video (low-amplitude modulation is not visible in still frames).</sub></p>

**Summary.** The overall status is `DEGRADED`: four oscillators are `VERIFIED` (recovered 39.9998 ± 0.0006 Hz for a
40 Hz request) and the OKLab-a oscillator came back with a −12.7% amplitude error. Leakage between channels and
codec-related side peaks are listed under *Detected limitations and anomalies*.

![Report summary](docs/images/report_summary.png)

**Time and frequency domain.** Intended, applied and recovered signals, and the amplitude spectrum with a clear peak at 40 Hz:

![Report time domain](docs/images/report_time_domain.png)
![Report spectrum](docs/images/report_spectrum.png)

**Sampling and safety.** The sampling validator warned that 40 Hz at 120 fps is only 3 frames per cycle and that a
60 Hz display cannot present it. The flash analyser flagged **general flash hazard = True** (884 of 2032 frames).

![Report sampling and safety](docs/images/report_sampling_safety.png)

> [!CAUTION]
> This example was exported with `block_hazardous_export` turned **off**, which is why a flagged output exists at all.
> With the default settings RhodopSIN would have deleted it. Treat it as a demonstration of the analyser, do not view
> such output, and keep blocking enabled.

---

## Typical workflow

1. **Probe** the source: `python -m rhodopsin probe input.mp4`. Note fps, VFR, bit depth, duration.
   (iPhone `.mov`: strip extra streams first, see the tips.)
2. **Create a profile**: copy one from `examples/configs/` or build it in the GUI and save it.
3. **Choose the output frame rate** so every frequency has at least 4 samples per cycle and fits your display's refresh rate.
4. **Validate**: `python -m rhodopsin validate my_profile.json --source input.mp4`. Fix every sampling error and safety issue.
5. **Run with a control**: `python -m rhodopsin run my_profile.json --source input.mp4 --out runs --control`.
6. **Read `report.html`**: status, anomalies, retention (how much the preservation guards reduced the signal), safety section.
7. **Re-verify** with other analysis settings if needed: `python -m rhodopsin reverify runs/<id>_<name> --window blackmanharris`.
8. **Delivery**: transcode the lossless master to a delivery codec (or use a delivery preset) and run again to measure how
   much modulation survives compression (see example 10).

---

## Tests

```bash
python -m pip install pytest      # included in requirements.txt
python -m pytest
```

The suite uses synthetic videos and synthetic speech-like recordings with known content and checks that verification
catches both correct and incorrect modulation (frequency, sweep and phase accuracy, channel independence, timing, audio
sync, colour transforms, zero-modulation bit-exactness, aliasing, compression, quantisation, VFR input, safety blocking,
the Blind Recognition Lab and an offscreen GUI test). The two real-GPU NVENC tests are skipped when no usable NVENC
encoder is present. On Linux without a display, run with `QT_QPA_PLATFORM=offscreen`.

---

## Limitations and tips

* **Speed**: processing is NumPy frame by frame; long or 4K clips are slow (the bundled 17 s 4K example took about 2.5 hours).
  Trim with IN/OUT or test on a downscaled copy first.
* **Disk**: 16-bit lossless masters are huge (≈1.7 GB for 2 s of 4K).
* **Nyquist**: the maximum frequency is fps/2, and ≥ 4 samples per cycle are recommended. The display refresh rate limits
  what a viewer can actually see, whatever the file's frame rate.
* **Short clips** cannot resolve low frequencies (frequency resolution ≈ 1/duration; e.g. 0.5 Hz in a 2.3 s clip comes back `DEGRADED`).
* **iPhone `.mov`** files carry extra data streams that can break export. Keep only video and audio first:
  ```bash
  ffmpeg -i input.mov -map 0:v:0 -map 0:a:0 -c copy clean.mov
  ```
* **VFR** sources are conformed to constant frame rate (`frame_selection`: hold, nearest or blend).
* **Busy or high-contrast footage** makes the guards reduce the effective amplitude; check retention in the report.
* **8-bit** delivery quantises small amplitudes; use the 16-bit pipeline or dither for measurement work.
* **Profiles store absolute source paths**; use `--source` when moving between machines.
* **Wayland**: if Qt misbehaves, start with `QT_QPA_PLATFORM=xcb ./run_rhodopsin.sh`.
* **Exit codes**: `run` returns 2 for anything other than `VERIFIED`/clean control, so scripts can detect `DEGRADED` runs.
* RhodopSIN **does not measure physiological effects**. Use informed consent and keep the safety features on.
* It makes no network calls.

---

## Project layout

```
RhodopSIN/
├── rhodopsin/                  Python package
│   ├── __main__.py, cli.py     entry points (python -m rhodopsin)
│   ├── core/                   GUI-independent engine: signals, colorspace, spatial, modulation,
│   │                           preservation, safety, sampling, media (FFmpeg/PyAV), timeline,
│   │                           recovery, spectral, verification, metrics, pipeline, report,
│   │                           profiles, external, synthetic, hardware, flicker, parallel
│   ├── brl/                    Blind Recognition Lab engine (vault, audio, encoding, design,
│   │                           experiment, responses, scoring, stats, analysis, report)
│   ├── gui/                    PySide6 + pyqtgraph workspaces and windows
│   └── assets/                 icons, logo, starter flicker presets (.flk)
├── tests/                      pytest suite
├── examples/
│   ├── configs/                ten example profiles
│   ├── make_examples.py        regenerates example videos and reports
│   └── example_report_redacted.html
├── docs/
│   ├── TECHNICAL_DOCUMENTATION.md
│   ├── BLIND_RECOGNITION_LAB.md
│   ├── LINUX_MINT.md
│   └── images/                 logo, screenshots, report captures
├── linux/rhodopsin.desktop     menu entry template (used by install_linux_mint.sh)
├── install_windows.bat, run_rhodopsin.bat
├── install_linux.sh, install_linux_mint.sh, run_rhodopsin.sh
├── pyproject.toml, requirements.txt
└── README.md
```

---

## Further documentation

* [docs/TECHNICAL_DOCUMENTATION.md](docs/TECHNICAL_DOCUMENTATION.md): every control, formula, analysis method, GUI
  element and known limitation.
* [docs/BLIND_RECOGNITION_LAB.md](docs/BLIND_RECOGNITION_LAB.md): Blind Recognition Lab design, cryptography and statistics.
* [docs/LINUX_MINT.md](docs/LINUX_MINT.md): Linux Mint installation and NVIDIA/FFmpeg notes.

---

## License

No license has been chosen yet. Until a `LICENSE` file is added, all rights are reserved by the author.

<p align="center"><img src="docs/images/rhodopsin_icon_256.png" alt="RhodopSIN icon" width="96"></p>
