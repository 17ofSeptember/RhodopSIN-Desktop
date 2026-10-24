# RhodopSIN: Technical Documentation

Version 1.0.0. This document describes every control, transformation, analysis method, file format and
known limitation of RhodopSIN.

---

## 1. Purpose and measurement philosophy

RhodopSIN adds a configured temporal and/or chromatic modulation to a video. It then **measures what
is actually in the exported file**. Generating the mathematical signal proves nothing about the export,
because frame sampling, preservation limits, quantisation, chroma subsampling, compression and timing
all change it.

Every experiment therefore records these measurement layers and never assumes they are identical:

| Layer | Name | Definition |
|---|---|---|
| 0 | **Mathematical** | M_k(t) of each oscillator, evaluated at the exact output timestamps and stored independently of the video (`intended_signal.csv`). |
| 1 | **Intended (probe)** | Read-out of *source + requested delta*, before any preservation limit, clipping or quantisation. |
| 1b | **Limited** | After preservation and safety limits, before quantisation. |
| 2a | **Applied** | Read-out of the quantised frame actually sent to the encoder. |
| 2b | **Recovered** | Read-out of the *decoded export* minus the reference decoded at the same timestamp. |
| 3 | **Optical** (optional) | An external photodiode or luminance-meter recording of a physical display. |

The differences between consecutive layers attribute each deviation to its cause:

* layer 1 → 1b: preservation and safety limits
* layer 1b → 2a: quantisation to the output bit depth
* layer 2a → 2b: encoding and decoding
* layer 2b → 3: the display and the sensor

## 2. Architecture

```
GUI (PySide6/pyqtgraph)  ──►  core.pipeline.ExperimentRunner
                                  │
 1 import ── media.probe (ffprobe + PyAV packet timestamps)
 2 metadata ─ VideoInfo (fps, VFR detection, colour metadata, audio)
 3 configure ─ config.ExperimentProfile
 4 validate ── sampling.analyze, safety.assess_configuration, media.validate_encoding
 5 intended ── signals.evaluate → intended_signal.csv
 6 process ─── timeline.SourceSampler → modulation.ModulationEngine.frame_delta
 7 preserve ── preservation.PreservationEngine.apply  (+ FlashAnalyzer on output)
 8 encode ──── media.VideoEncoder (FFmpeg subprocess, background writer thread)
 9 audio ───── FFmpeg second input, same range (copy or AAC)
10 reopen ──── recovery.recover (PyAV decode of export, indexed by timestamp)
11 recover ─── ProbeReader read-outs: export − reference
12 compare ─── verification.verify
13 metrics ─── integrity scores, metrics.VisualMetricsAccumulator
14 reports ─── report.write_* (CSV, JSON, HTML)
15 save ────── experiment directory
```

All `core` modules are importable without Qt and are covered by the unit tests. Long operations in the
GUI run on `QThread` workers and can be cancelled. Per-pixel stages run on row stripes in a thread pool
(`core.parallel`). Their results are bit-identical to single-threaded processing; set `RHODOPSIN_THREADS=1`
to disable threading.

## 3. Experiment model and units

A profile (`ExperimentProfile`, JSON) contains: id, name, creation date, notes, source path and metadata,
active presets, oscillators, regions, modulation settings, preservation, safety, timeline, encoding,
verification, output directory, control/baseline/blinding flags and the random seed.

* **Times** are seconds on the *output* timeline. t = 0 is the first output frame, which is the IN point.
* **Frequencies** are in Hz, with 0.001 Hz resolution in the GUI. Internally they are float64.
* **Amplitude** is expressed in the target component's units, normalised so that 1.0 is full scale:
  * RGB / luma / Cb / Cr / opponent targets: fraction of the 0–1 code range (0.01 = 2.55 8-bit code values).
  * OKLab targets: OKLab units.
  * CIELAB targets: Lab units / 100 (0.01 = 1 ΔE76).
* **Spatial coordinates** are normalised (0–1). Radii and feathering are fractions of min(width, height).

### Frequency presets

| Preset | Range | Default |
|---|---|---|
| Delta | 0.5–4 Hz | 2 Hz |
| Theta | 4–8 Hz | 6 Hz |
| Alpha | 8–13 Hz | 10 Hz |
| Beta | 13–30 Hz | 20 Hz |
| Gamma | 30–80 Hz | 40 Hz |
| Custom | user-defined | 1 Hz |

A preset sets the default frequency when an oscillator is created. Any exact frequency can then be entered.
If a frequency lies outside its preset's range, the status bar says so, because the preset is only a label.
Several presets can be active at once.

## 4. Signal-generation engine (`core/signals.py`)

    M(t) = A · g(t) · w(p(t))
    p(t) = Φ(τ(t)) + φ₀/360            (phase in cycles)
    τ(t) = clock_rate · (t − t_ref) + clock_offset
    Φ(τ) = ∫₀^τ f(u) du

* **Phase reference**: `video` uses t_ref = 0, so all oscillators share one clock and are phase-synchronised.
  `onset` uses t_ref = oscillator start time, so phase restarts at the oscillator's onset.
* **Independent clocks**: `clock_rate` (e.g. 1.0001 to model drift) and `clock_offset` are set per oscillator.
* **Frequency modes**, all integrated *analytically*, which makes phase continuous and bit-reproducible:
  * `fixed`: Φ = f·τ.
  * `linear_sweep`: piecewise-linear f between (t₀, f₀) and (t₁, f₁). It holds f₀ before t₀ and f₁ after t₁,
    and Φ is the exact quadratic integral.
  * `log_sweep`: f(τ) = f₀·(f₁/f₀)^((τ−t₀)/T), with Φ = f₀T/ln k · (k^((τ−t₀)/T) − 1) inside the sweep.
  * `steps`: a list of (time, frequency). Each step is a linear glide of `glide` seconds (0 = instant jump),
    and phase stays continuous across steps.
* **Waveforms**: sine; triangle; square (duty cycle, DC removed); sawtooth; composite (a list of
  harmonics `n:amplitude:phase°`, normalised by Σ|amplitude| so the peak is at most 1).
* **Band-limiting** (default on): non-sinusoidal waveforms are synthesised from their Fourier series, keeping
  only harmonics whose *instantaneous* frequency is below 0.95 × Nyquist. This prevents harmonic aliasing.
  Band-limited square and saw waves show the Gibbs overshoot (≈ 9%), which the amplitude cap accounts for.
* **Envelope g(t)**: 0 outside [start, end]. It applies linear or raised-cosine fade-in and fade-out,
  multiplied by linearly interpolated amplitude keyframes (time-varying modulation depth). With the safety
  setting *gradual transitions*, fades are at least `min_fade_s`, and the fade-out also applies at the end of
  the video.
* **Timestamps**: output frames are CFR, with t_n = n · den/num computed from the exact rational frame rate
  (for example 30000/1001).

## 5. Colour and pixel modulation (`core/modulation.py`, `core/colorspace.py`)

Each oscillator has a **target**. For every frame the engine builds one field per target:

    field_T(x,t) = [ Σ_{additive k} M_k(t)·mask_k(x) ] · Π_{multiplicative j} (1 + M_j(t)·mask_j(x))

Multiplicative oscillators amplitude-modulate the additive signal of the same target, with modulation
depth equal to their amplitude. This creates sidebands at f ± f_m in the *pixel values*. RhodopSIN does
**not** assume that mathematically generated difference frequencies exist as independent optical components.

| Mode | Target | RGB delta per unit field (gamma domain) | Property |
|---|---|---|---|
| A | `red`, `green`, `blue` | unit vector on that channel | channel-independent |
| A | `rgb` | (1, 1, 1) | linked channels |
| B | `luma` | (1, 1, 1) | changes BT.709 Y′ by exactly the field value; Cb/Cr unchanged |
| C | `cb` | (0, −2K_B(1−K_B)/K_G, 2(1−K_B)) | Y′ constant |
| C | `cr` | (2(1−K_R), −2K_R(1−K_R)/K_G, 0) | Y′ constant |
| C | `rg_opponent` | (2K_G, −2K_R, 0)/(K_R+K_G) | Y′ constant; read-out (R−G)/2 |
| C | `by_opponent` | (−2K_B, −2K_B, 2(1−K_B)) | Y′ constant; read-out (B−(R+G)/2)/2 |
| D | `oklab_L/a/b` | convert → offset component → convert back | perceptual |
| D | `lab_L/a/b` | CIELAB (D65), offset in Lab/100 units | perceptual |

K_R = 0.2126, K_G = 0.7152, K_B = 0.0722 (BT.709). Each linear vector changes its own read-out component
by exactly 1.0 per unit field; the unit tests check this.

* **Domain** (`gamma` | `linear`): in linear mode, RGB and luma targets are applied in linear light
  (sRGB transfer) and converted back.
* **Application** (`additive` | `proportional`): proportional scales the delta by the pixel value, giving
  relative modulation.
* Fields from different targets are summed into one requested delta.

## 6. Spatial regions (`core/spatial.py`)

| Shape | Parameters |
|---|---|
| `full` | none |
| `rect`, `ellipse` | x, y, w, h (normalised) |
| `circle` | cx, cy, radius (× min dimension) |
| `edges` | border thickness (× min dimension) |
| `center` | centre_fraction of each dimension |
| `gradient` | linear (angle, 0→1 positions) or radial (centre, 0→1 radii) |
| `custom` | greyscale image (PNG/JPG/TIFF/BMP via PyAV) or `.npy` array, resized to the frame |

Common parameters are `feather` (Gaussian σ), `invert` and `weight` (0–1). Every oscillator references one
region, and any number of regions can be defined. The Spatial Regions tab previews each mask over the
current source frame and reports its weighted coverage.

## 7. Visual preservation engine (`core/preservation.py`)

The engine only ever *scales the delta down*. It never rotates the RGB delta vector, so luma-constant
chromatic modulation stays luma-constant. The stages are:

1. **Scene-change ducking**: a cut is flagged when the mean |ΔY′| between consecutive source frames
   (96 px wide analysis) exceeds the threshold. The gain then ramps 0 → 1 (raised cosine) over `duck_s`.
2. **Adaptive gain map**:
   * highlight/shadow protection: gain = clip(min(Y′, 1−Y′) / knee, 0, 1), with knee = `protection_knee`·(0.5+s);
   * optional texture masking: gain = floor + (1−floor)·clip(local σ(Y′, 7×7)/scale, 0, 1);
   * temporal smoothing: an EMA with coefficient α is applied **to the gain map only, never to the signal**.
3. **Adaptive amplitude limit**: per-pixel max|Δ| ≤ L, with L = lerp(L₀, L₁, s), never above the safety cap.
4. **Perceptual constraint**: per-pixel ΔE_OK×100 ≤ lerp(E₀, E₁, s). Frames above 1 MP are evaluated on a
   2×2-decimated grid and the scale is applied per 2×2 block.
5. **Gamut protection**: the largest s ≤ 1 such that src + s·Δ stays inside [0, 1] in every channel.
6. **Frame-level safety limits** (at ≤ 240 px width): the change of mean Y′ (brightness), of std Y′ (contrast)
   and the increase of mean OKLab chroma (saturation) are each capped by scaling the whole frame's delta.

**Visual Preservation Strength** s (0–1) interpolates stages 3 and 4 and widens the stage-2 knee.

Nothing is changed silently. `preservation_log.csv` records, per frame: scene cut and gain, gain-map mean,
the fraction of pixels limited by each stage, the frame-level scales, requested and applied RMS, retention
(applied/requested) and max |Δ|. The report summarises the frames with any reduction, and verification
attributes amplitude errors to the stage that caused them.

## 8. Operational safety (`core/safety.py`)

| Control | Default | Effect |
|---|---|---|
| Amplitude cap | 0.04 | Hard per-channel |Δ| limit. An override needs explicit confirmation and is recorded in every report. |
| Max brightness / contrast / saturation change | 0.03 | Frame-level scaling (stage 6). |
| Max spatial coverage | 1.0 | The configuration is classified hazardous if the modulated area exceeds it. |
| Gradual transitions / min fade | on / 1 s | Enforced minimum fade-in and fade-out. |
| Flash analysis | on | Analyses the actual processed output (see below). |
| Block hazardous export | on | Refuses configurations classified hazardous, and deletes outputs whose flash analysis fails. |

**Configuration assessment** (before processing): it predicts the peak-to-peak relative-luminance excursion
of luminance-affecting oscillators with energy in 3–60 Hz. A hazard is raised when the excursion is at least
the flash luminance threshold over at least the flash area. It also warns about red/red-green flicker and
abrupt waveforms.

**Flash analyser** (on every processed frame, at 96 px analysis width). It follows the WCAG 2.x general-flash
and red-flash definitions:

* A transition is an opposing change in relative luminance ≥ 0.10, with the darker state < 0.80, tracked
  with per-pixel hysteresis.
* A flash is a pair of transitions.
* A frame is flagged when the fraction of the frame with more than 3 flashes in the preceding second
  reaches the area threshold (default 10%, roughly 25% of a 10° field on a typical screen).
* Red flashes are tracked separately: red ratio ≥ 0.8 and a change ≥ 20 on the WCAG red scale.

**Playback**: the Video workspace asks for confirmation before playing a modulated preview, showing the
safety notice and the assessment. Playback is disabled for hazardous configurations. **STOP** and **Esc**
halt playback at any time.

These are engineering safeguards, not medical clearance.

## 9. Temporal sampling validation (`core/sampling.py`)

With output frame rate fs, the Nyquist frequency is fs/2, and the alias of f is |f − fs·round(f/fs)|.
The validator reports:

* **Errors**: a fixed frequency ≥ Nyquist (with its alias, e.g. 40 Hz at 60 FPS → 20 Hz), or a sweep that
  crosses Nyquist (with the time span).
* **Warnings**:
  * f exactly at Nyquist (the sampled amplitude depends on phase);
  * fewer than 4 samples per cycle (the sampled waveform is a step pattern, and per-frame amplitude beats
    at |fs − 2f|);
  * un-band-limited harmonics that alias;
  * fewer than 3 harmonics kept by band-limiting;
  * fewer than 2 cycles in the duration;
  * oscillators on the same probe closer than 2/T;
  * **display refresh**: if f exceeds the display's Nyquist, if fs exceeds the refresh rate (dropped frames),
    or if refresh/fs is not an integer (judder);
  * **quantisation**: the predicted fundamental gain of round(M) at the output bit depth.
* **Info**: VFR input and source→output frame duplication or dropping.
* **Recommendations**: standard rates with ≥ 4 samples per cycle, preferring rates that divide the display
  refresh rate.

Raising the video frame rate does **not** raise the physical display's refresh rate. A 240 FPS file on a
60 Hz display presents at most 60 distinct images per second.

### Why 8-bit quantisation matters

A source decoded from an 8-bit file has every pixel *exactly* on the code-value grid. Adding 2.55·sin(…)
code values therefore rounds identically in every pixel, so spatial averaging cannot remove the error.
For example, 0.01 at 5 Hz/30 FPS with a 20° phase quantises to [1, 3, 2, −1, −3, −2], whose fundamental is
about 20% too large. The validator predicts this, and verification attributes it to quantisation.

Remedies:
* the **16-bit internal pipeline** (FFV1 `gbrp16le`, ProRes, 10-bit HEVC);
* reproducible **TPDF dither** (±1 LSB triangular noise, seeded by the profile's random seed and the frame
  index), which removes the systematic bias at the cost of noise.

## 10. Timeline, frame selection and audio (`core/timeline.py`)

* **Output** is always CFR at the chosen rate (`source` or any rational/decimal). Frame n is shown at
  t_n = n/fps and displays source time s_n = IN + t_n.
* **Frame selection**: `hold` uses the latest source frame with pts ≤ s_n (what a player shows); `nearest`
  uses the closest one; `blend` interpolates linearly, which changes the image and is recorded. The counts of
  duplicated and dropped source frames are reported.
* **VFR detection**: the frame rate is derived from the mean interval over the whole file, which is robust to
  container timestamp rounding (Matroska's 1 ms resolution). A file is VFR when the deviation of its intervals
  exceeds max(25% of the frame period, 1.5 ms).
* **Scaling**: an output width/height of 0 keeps the source size, rounded to even. Resizing uses swscale bicubic
  with accurate rounding.
* **Audio**: `auto` stream-copies when the range is untrimmed and the codec suits the container, and otherwise
  re-encodes to AAC. `copy`, `aac` and `none` force a mode. Audio is cut to the same IN/OUT range, and the export
  is checked for audio start offset and duration.

## 11. Encoding and the colour pipeline (`core/media.py`)

* **Decode**: PyAV gives exact PTS. YUV→RGB uses the stream's colour matrix (unspecified: BT.709 for ≥ 720 lines,
  else BT.601) and range, with `ACCURATE_RND` and `FULL_CHR_H_INT`.
* **Encode**: raw `rgb24`/`rgb48le` is piped to FFmpeg. YUV outputs use `scale=out_color_matrix=bt709:out_range=tv`
  with **left chroma siting** for 4:2:0/4:2:2 and are tagged as BT.709. Without explicit siting, the encoder and
  decoder disagree by half a chroma sample, which biases colour gradients (measured at 0.3 code values before the
  fix; now about 0).
* **Round-trip accuracy** (measured): FFV1 RGB and x264 RGB are bit-exact; x264 4:4:4 lossless is within ±2 code
  values (inherent YUV rounding); 4:2:0 adds chroma-subsampling error.

| Preset | Container / codec / format | Use |
|---|---|---|
| Analytical lossless | MKV / FFV1 / gbrp (8-bit) | exact verification |
| Analytical lossless 16-bit | MKV / FFV1 / gbrp16le | small amplitudes without quantisation error |
| Lossless H.264 RGB | MKV / libx264rgb qp 0 | exact, smaller files |
| Near-lossless H.264 4:4:4 | MP4 / libx264 CRF 4 | near-exact, widely playable |
| Delivery H.264 4:2:0 CRF 18 | MP4 | realistic distribution (quantifies codec effects) |
| Delivery HEVC 10-bit | MP4 / libx265 | realistic, 10-bit |
| ProRes 4444 | MOV / prores_ks | editing interchange |
| GPU NVENC H.264 | MP4 / h264_nvenc | optional hardware acceleration |

Hardware encoders are test-encoded during validation, and an unusable one (for example a GPU driver that is
too old) is reported before processing starts. Progress, ETA and cancellation are available throughout.
A cancelled run deletes its partial outputs.

## 12. Verification (`core/recovery.py`, `core/verification.py`, `core/spectral.py`)

### Probes and read-outs

A **probe** reads one component as a weighted spatial mean over a region (or a pixel neighbourhood).
Automatic probes are created for each additive oscillator (`<component>@<region>`) and for R, G, B and Y′ of
every region in use. User probes (region or pixel) can be added in the Export workspace.

Components that are linear in RGB (R, G, B, Y′, Cb, Cr and the opponents) are read **exactly at full
resolution**: one matrix product of normalised region weights with the frame. Deltas are read *directly*
(never as a difference of two large sums) to avoid float32 cancellation. Non-linear components (OKLab,
CIELAB, linear-light luminance) are evaluated per pixel at `analysis_max_width`.

### Reference

* `source`: the source re-sampled with the *identical* plan (same frame selection, scaling and bit depth)
  and decoded at the same output timestamps.
* `control`: a baseline export with identical encoding and zero modulation. Because both sides pass through
  the codec, this isolates the modulation from codec behaviour on the content.

The recovered signal is r_P(t) = readout(export(t)) − readout(reference(t)), so normal scene motion and
colour changes cancel. The reference read-out is kept as the *background* for signal-to-background analysis.
Export frames are matched to output indices by their timestamps. Unmatched frames are recorded as unavailable
(NaN, written as `NA` in CSV) and are never silently filled in a report.

### Coupling

The expected contribution of oscillator k to probe P is C[P,k]·M_k(t). The coupling C is *measured*: during
processing, each oscillator is applied on its own to 6 sample frames and the probe response is read. This
captures region overlap, colour transforms, non-linear targets and cross-channel effects. The report also gives
the linearisation error (how well Σ C·M reproduces the intended probe signal).

### Template regression (amplitude and phase)

The recovered signal is regressed on the expected contributions and their Hilbert quadratures, with DC and
linear-trend nuisance terms:

    r_P ≈ c₀ + c₁t + Σ_k (a_k·e_k + b_k·H(e_k))
    gain_k = |a_k + j·b_k|,   phase deviation_k = atan2(−b_k, a_k)

A gain of 1.0 and 0° phase means perfect recovery. This works for sweeps, steps and arbitrary waveforms.
Expected contributions that are (anti-)collinear (|r| ≥ 0.999), such as identical oscillators on R, G and B in
a luma probe, cannot be separated. They are merged, and the report marks the group as not separable.
Multiplicative oscillators are verified through the AM template of their carrier.

The same regression on the *limited* and *applied* layers produces gain_limited/intended (preservation),
gain_quantised/limited (quantisation) and gain_recovered/applied (codec). Amplitude-error causes are
attributed from these.

### Frequency analysis (fixed-frequency oscillators)

Analysis uses the oscillator's active window (envelope ≥ 50% of its maximum):

* **Expected sampled frequency**: f_s = alias(f·clock_rate, fs).
* **Recovered frequency**: a non-linear least-squares fit within ±1.5 resolution bins of f_s, with other
  expected frequencies as fixed regressors.
* **Uncertainty**: the Cramér–Rao bound σ_f = fs/(2π)·√(24σ²/(A²N(N²−1))), floored at 1% of 1/T.
  The value is rounded to the second significant digit of its uncertainty (e.g. `5.0000 ± 0.0020 Hz`),
  so reported precision never exceeds what the duration supports.
* **Spectrum**: windows are rectangular, Hann, Hamming, Blackman, Blackman-Harris, flat-top or Kaiser(β).
  It is single-sided, normalised by coherent gain, and zero-padded. Rayleigh resolution is 1/T; ENBW is reported.
* **Spectral peak**: parabolic interpolation on log-amplitude.
* **Scalloping offset**: the target's position relative to the bin centre.
* **Spectral leakage**: the fraction of power within ±20 bins that lies outside the main lobe.
* **Harmonics**: LS amplitudes of harmonics 2…H, each folded to its alias. Folded harmonics that coincide with
  DC, Nyquist or another component are flagged as not separable. THD is reported for both the recovered and
  the intended signal; the added THD is the difference.
* **SNR**: fitted signal RMS / residual RMS. **Signal to noise floor**: recovered amplitude / median spectral floor.
* **Signal-to-background ratio**: recovered amplitude / the reference content's amplitude at f_s, i.e. how
  separable the signal would be *without* a reference.
* **Phase stability**: windowed LS phase (window ≥ max(1 s, 4 cycles), 50% hop) of recovered minus intended.
  Reported as the circular standard deviation.

Sweeps and steps use an STFT ridge track compared with the aliased intended instantaneous frequency
(RMS deviation and STFT resolution).

### Unexpected components and crosstalk

Spectral peaks at least `unexpected_peak_db` (default 12 dB) above the median floor are flagged if they are not
near an expected frequency (fundamentals, harmonics, AM sidebands). Each one's **origin** is attributed to the
first layer where it appears:

* `intended signal`: kept separately as `intended_spectral_features` (for example fade sidebands), and not
  counted as an anomaly;
* `preservation limiting or quantisation (pre-encode)`;
* `encoding/decoding`.

**Crosstalk**: oscillators with no expected coupling to a probe are fitted against its recovered signal.
Significant leakage, such as chroma into luma after quantisation, is reported with its amplitude.

### Status per oscillator

| Status | Rule |
|---|---|
| `VERIFIED` | z ≥ detection_z, \|gain−1\| ≤ amplitude tolerance, \|Δφ\| ≤ phase tolerance, \|Δf\| ≤ max(3σ_f, 0.1/T) |
| `DEGRADED` | detected but outside a tolerance; causes are listed |
| `ALIASED` | detected, but the requested frequency is ≥ Nyquist |
| `NOT DETECTED` | z < detection_z although the minimum detectable amplitude (detection_z × gain s.e.) is < 0.33 of expected |
| `INCONCLUSIVE` | z < detection_z and sensitivity is insufficient, or < 50% of frames matched |
| `NOT EXPECTED` | the oscillator has no coupling to any probe |

The overall status is FAILED if any oscillator is NOT DETECTED; otherwise INCONCLUSIVE, then DEGRADED,
then VERIFIED. Baseline/control runs report `CONTROL - NO MODULATION DETECTED` or
`CONTROL - UNEXPECTED SIGNAL PRESENT`, based on an absence check of every probe.

### Timing and audio

The exported packet timestamps are compared with the ideal CFR timeline, giving frame-count match, max and
mean deviation, jitter, and dropped and duplicated frames. Audio is checked for presence, start offset
(< 50 ms) and duration match.

## 13. Signal integrity scores

Seven individual 0–100 scores are always reported. The aggregate is shown alongside them, never in their
place.

| Dimension | Weight | Formula |
|---|---|---|
| Frequency fidelity | 0.20 | 100·max(0, 1 − \|f_rec − f_exp\|/(1/T)); sweeps: RMS ridge deviation / STFT resolution |
| Amplitude fidelity | 0.20 | 100·max(0, 1 − \|g − 1\|) |
| Phase stability | 0.15 | 100·max(0, 1 − \|Δφ\|/180)·max(0, 1 − σ_φ/90) |
| Waveform similarity | 0.15 | 100·max(0, Pearson(intended, recovered)) |
| Temporal sampling validity | 0.10 | 100 if fs/f ≥ 4; 100·(fs/f − 2)/2 for 2–4; 0 if aliased; ×0.5 if un-band-limited harmonics alias |
| Compression fidelity | 0.10 | 100·max(0, 1 − rms(recovered − applied)/rms(applied)) |
| Frame timing consistency | 0.10 | 100·(1 − (dropped + duplicated + unmatched)/N), ×0.5 if max timestamp deviation > ½ frame |

**Aggregate** = Σ wᵢSᵢ / Σ wᵢ over measurable dimensions only. It is *not computed* (null) for INCONCLUSIVE
results; for NOT DETECTED, the signal-dependent scores are 0.

## 14. Visual-preservation metrics (`core/metrics.py`)

Computed per frame between reference and export (every `metrics_stride` frames):

* **PSNR** (RGB, peak 1.0) and **mean/max absolute deviation** (8-bit code values), at full resolution;
* **SSIM** (Wang et al. 2004; BT.709 luma, Gaussian σ = 1.5, K₁ = 0.01, K₂ = 0.03) and **ΔE_OK×100**, at
  ≤ 960 px width;
* **CIEDE2000** (Sharma et al. 2005, checked against their published test pairs), at ≤ 240 px width;
* **frame-to-frame difference** of the reference and of the export, and their difference
  (added temporal energy).

Summaries give the means and extremes. These metrics appear next to the integrity scores to show the
trade-off between modulation accuracy and visual preservation.

## 15. Output files (experiment directory `<id>_<name>/`)

| File | Content |
|---|---|
| `<name>_modulated.<ext>` / `SPECIMEN-XXXXXX.<ext>` | the export (blinded name if enabled) |
| `<name>_control.<ext>` | optional control export |
| `profile.json` | frozen configuration used |
| `intended_signal.csv` | per frame and oscillator: instantaneous frequency, amplitude × envelope, phase, waveform, channel, M(t) |
| `frames.csv` (+ `frames_columns.json`) | per frame: `frame_index, timestamp, source_time, target_frequency, target_amplitude, target_phase, intended_modulation, applied_modulation, recovered_modulation, residual_error`; per-oscillator fields; `<probe>.intended/applied/recovered/residual` for every probe and channel; preservation stats; visual metrics. Unmeasured or unavailable values are written as `NA`. |
| `preservation_log.csv` | per-frame constraint record (section 7) |
| `signals.npz` | all layers, background, coupling, retention, flash area (used by the Analysis workspace) |
| `report.json` | the complete report: input/output metadata, configuration, sampling, safety, preservation, visual metrics, timing, verification, events, software versions |
| `summary.csv` | one row per oscillator with the key results and every integrity score |
| `report.html` | self-contained HTML report with time-domain, spectrum, phase and retention plots |
| `run.log`, `ffmpeg_*.log` | processing logs |
| `blinding_key.json` | mapping from code names to conditions (keep separate during evaluation) |
| `reverify_<timestamp>.json` | results of later re-verifications |

## 16. Profiles, baseline, blinding and re-verification

* **Experiments** workspace: save the current profile to `profiles/`, load, duplicate (new id), delete, import,
  and compare two profiles (or one with the current) as a parameter-level diff. Notes are stored in the profile.
* **Baseline mode**: identical processing and encoding with zero modulation. The verifier must report absence.
* **Control export**: an unmodulated export produced alongside the modulated one. It can serve as the
  verification reference.
* **Blinded names**: random `SPECIMEN-XXXXXX` names, with no identifying container metadata, and a separate
  `blinding_key.json`.
* **Re-verify**: decodes the export again with new analysis settings (window, reference), reusing the stored
  intended/applied records and couplings.

## 17. External optical verification (`core/external.py`)

Import a CSV of `time_s, intensity` (header optional; `,`, `;`, tab or space separated; irregular sampling is
resampled). The digital layers are modelled as a sample-and-hold display at the video frame rate.
RhodopSIN estimates the time offset by cross-correlation (±2 s) and then reports:

* the correlation and linear gain between measured and recovered signals;
* measured, recovered and intended peak frequencies at each target, with deviations;
* extra components in the measurement.

The Analysis workspace plots the three layers normalised and lag-corrected. Display gamma, refresh, PWM
backlights, response time and sensor bandwidth all affect optical output, so frequency agreement does not
imply amplitude or waveform agreement.

## 18. GUI reference

**Video**
* Import (button, drag and drop, Ctrl+I); original and modified previews (zoom/pan linked).
* Comparison modes: side by side, amplified difference heatmap, split wipe, A/B toggle. The modified view can
  show either the *live preview* (modulation at the output timestamp with stateless preservation) or the
  *exported file*.
* Region overlay; transport (frame step, play, **STOP/Esc**, Space, ←/→); timeline slider.
* IN/OUT range; audio mode and AAC bitrate; source metadata table.

**Modulation**
* Oscillators: preset checkboxes and per-preset "+ oscillator"; the matrix (on, id, preset, waveform, mode,
  frequency, amplitude, phase, target, region, combine); add, duplicate, remove; RGB channel set
  (linked or independent); sync to the RGB set; the full detail editor (all section 4 parameters).
* Spatial regions: list, all shape parameters, custom mask browser, mask preview with coverage.
* Colour & preservation: domain, application, Visual Preservation Strength, and every stage's toggle and
  parameters.
* Safety: every section 8 control (an override needs confirmation) and the live assessment.
* Right panel: output FPS and display refresh; continuous versus sampled waveform; spectrum with Nyquist;
  live sampling validation and recommendations.

**Analysis**
* Open an experiment; re-verify (window, reference); import an optical measurement; open the HTML report.
* Tables: intended vs recovered, signal integrity, probes, visual preservation, anomalies/events, external.
* Plots: probe selector with layer toggles (intended, limited, applied, recovered, residual, background);
  time plot with a draggable cursor synchronised to the frame inspector, and a shaded range used for the
  spectrum; spectrum (window selector, target and Nyquist markers, resolution note).
* Sub-tabs:
  * Channels: R, G, B, Y′ recovered for the probe's region;
  * Spectrogram: sweep visualisation with the intended f(t) overlay;
  * Phase & retention: windowed phase deviation, preservation retention, flash area;
  * Frame inspector: export frame and |export − reference| heatmap (adjustable gain); click a pixel to
    compute its full trajectory;
  * Optical layers.

**Export**
* Name, destination, notes, control, baseline, blinding, seed.
* Encoding preset and every encoding field: container, codec, pixel format, CRF, bitrate, speed, internal
  depth, dither, size, frame rate, frame selection, display refresh, audio.
* Verification: window, Kaiser β, reference, detrend, detection z, tolerances, peak threshold, analysis
  width, metrics stride, harmonics, external CSV, user probes.
* Validate, run, cancel, progress, log, open report or folder.

**Experiments**: profile list and actions, notes, comparison table.

Menus: File (new/open/save profile, import video, open experiment), Run (validate F7, run F5, cancel
Shift+F5), Help (documentation F1, safety notice, about).

## 19. Command-line interface

| Command | Purpose |
|---|---|
| `python -m rhodopsin` / `gui` | GUI |
| `run PROFILE [--source V] [--out DIR] [--control] [--baseline] [--blind]` | full pipeline; exit 0 only if VERIFIED (or a clean control) |
| `validate PROFILE [--source V]` | sampling and safety only; exit 1 if hazardous |
| `probe VIDEO` | metadata JSON |
| `generate KIND OUT [--size WxH] [--fps F] [--duration S] [--audio] [--flicker-hz] [--flicker-amp]` | synthetic video (`flat`, `bars`, `motion`, `scene_cuts`, `known_flicker`, `noise`) |
| `reverify DIR [--window W] [--reference source\|control]` | re-run verification |

## 20. Testing

The Blind Recognition Laboratory is documented separately in **BLIND_RECOGNITION_LAB.md**; its 19 tests
are in `tests/test_brl.py`. `python -m pytest` runs 96 tests in total; 77 of them cover the core system in about a minute, on synthetic videos with known content:

| File | Covers |
|---|---|
| `test_signals.py` | sinusoid formula; frequency accuracy (to 1e-5 Hz); millihertz precision; phase and onset reference; linear and log sweep instantaneous frequency and continuity; steps with glide; clock rate; band-limiting; waveform shapes; envelopes and safety fades; rational timestamps; bitwise reproducibility |
| `test_colorspace_modulation.py` | OKLab/Lab round trips; CIEDE2000 against Sharma reference pairs; luma-constant chromatic vectors; channel independence; luma, linear domain and proportional modes; perceptual targets; zero modulation; AM; mask geometry; gamut protection and amplitude cap logging; ΔE constraint; scene ducking; flash and red-flash detection; hazard assessment |
| `test_sampling_spectral.py` | aliasing (40 Hz @ 60 FPS → 20 Hz); Nyquist edge; display refresh; sweeps and harmonics; recommendations; amplitude calibration across windows; LS phase and CRLB; template fit; THD; precision formatting |
| `test_verification.py` | the verifier on constructed signals: perfect, phase error, one-frame delay, amplitude distortion (preservation vs codec attribution), noise → INCONCLUSIVE, absence → NOT DETECTED, aliasing, unexpected components with origin, harmonic distortion, aggregate formula |
| `test_pipeline.py` | end to end on synthetic videos: bit-exact zero-modulation baseline; lossless recovery; motion separated via the reference; multi-channel independence (no crosstalk); aliasing detected; amplitude distortion from the safety cap (with THD); compression artefacts (lossy vs lossless); 8-bit quantisation attribution and dither; quantisation loss; timestamps, duration, audio sync and report contents; trim, frame-rate change and audio sync; VFR input; control, blinding and re-verify; safety block; profile reproducibility; external measurement lag and frequency |
| `test_gui.py` | offscreen GUI: all workspaces, source load, matrix editing, preset application, preview |

## 21. Performance (measured on this development machine: 8 logical CPUs, NumPy 2.5)

| Resolution | Processing + encoding | Total including verification |
|---|---|---|
| 320×180 | ≈ 31 frames/s | ≈ 13 frames/s |
| 1920×1080 | ≈ 0.43 s/frame | ≈ 0.95 s/frame |

Processing is offline and does not need to run in real time. Long runs show an ETA and can be cancelled.
Throughput scales roughly with pixel count. Non-linear (OKLab/Lab) targets, texture masking and many probes
add cost. A `metrics_stride` above 1 speeds up verification of long videos.

## 22. Known limitations and the alternatives implemented

| Limitation | Alternative implemented |
|---|---|
| GPU acceleration of *pixel processing* (CUDA/CuPy) is not implemented. | NVENC hardware *encoding* is supported (section 23). Pixel processing uses bit-identical CPU row-stripe multithreading; the CPU-bound operations are listed in Tools > Hardware & FFmpeg as future GPU-compute targets. |
| A video file cannot control a display's refresh rate or presentation timing. | Display-refresh warnings, recommended display-compatible rates, and the external optical measurement layer. |
| 8-bit outputs quantise small modulations systematically. | Prediction in the sampling validator, attribution in verification, a 16-bit pipeline, and TPDF dither. |
| 4:2:0 codecs subsample chroma and compress small temporal changes. | Quantified per experiment (codec gain, compression deviation, crosstalk); lossless presets for analysis. |
| Live preview has no temporal preservation state (scene detection, EMA). | The exported file is authoritative and can be shown in the Video workspace ("Modified: exported file"). |
| The ΔE constraint is evaluated on a 2×2-decimated grid above 1 MP; SSIM/ΔE metrics at ≤ 960 px and CIEDE2000 at ≤ 240 px. | Documented approximations. PSNR and pixel deviations are always full resolution. |
| Flash analysis approximates WCAG geometry (area fraction of the frame, 96 px analysis width) and does not model viewing distance or pattern (spatial grating) hazards. | Conservative defaults, blocking, and a prominent safety notice. Not a substitute for a certified photosensitivity analysis. |
| Frequency precision is bounded by duration and noise. | CRLB-based uncertainty, rounding to the uncertainty, and INCONCLUSIVE when the signal is not separable. |
| Linux was not exercised on the development machine (Windows 10). | Platform-neutral code paths (FFmpeg/PyAV/Qt), Linux install and launch scripts; `os.startfile` is used only on Windows. |

## 23. Hardware encoding (NVIDIA NVENC)

**Configuration.** *Tools > Hardware & FFmpeg* selects the FFmpeg executable. The choice is saved in
`~/.rhodopsin/settings.json`, and the resolution order is the `RHODOPSIN_FFMPEG` environment variable, then
the setting, then PATH. ffprobe is taken from the same folder. The same dialog sets the default export
backend for new profiles. The status bar shows the detected GPU and the usable NVENC encoders; click it to
open the dialog.

**Capability probing** (`core/hardware.py`). An encoder that appears in `ffmpeg -encoders` is never assumed
to work. Every combination of encoder, pixel format and lossless/lossy mode is checked with a real two-frame
test encode against the configured executable, and the result is cached per executable.

**Backends** (Export workspace, *Export backend*; field `EncodingSettings.backend`):

| Backend | Behaviour |
|---|---|
| CPU | the configured codec unchanged (default for saved profiles, so they stay reproducible) |
| NVIDIA NVENC H.264 / HEVC | explicit. The pixel format is kept if supported, otherwise mapped, and every mapping is recorded (e.g. RGB → YCbCr 4:4:4, which is not bit-exact). Lossless uses `-tune lossless`. If the initialisation test fails, the export stops with an explanation; there is no silent substitution. |
| Auto | NVENC only when it delivers the same quality class: lossy x264/x265 → NVENC CQ = CRF in the same pixel format; lossless YCbCr → NVENC lossless. **Lossless RGB (FFV1, x264 RGB) always stays on the CPU.** A failed probe, or an NVENC failure during the export, falls back to the CPU automatically, with the reason recorded. |

The decision is written to `report.json` (`output.encoding_backend`, `output.ffmpeg_executable`, the
effective and configured encoding) and to the run events. Mandatory verification then examines the actual
exported file, exactly as for CPU exports.

**Measured on the development machine** (GTX 1070, driver 582.66, FFmpeg 8.0 Gyan.dev):

* **Capabilities:** H.264 NVENC supports 8-bit 4:2:0 and 4:4:4, lossy and lossless. HEVC NVENC supports
  8-bit, 10-bit (`p010le`) and 16-bit-container 4:4:4, lossy and lossless. AV1 NVENC reports "no capable
  devices" (Pascal).
* **Fidelity:** NVENC 4:4:4 lossless decodes bit-identically to x264 qp 0 4:4:4. At CRF/CQ 18 (720p, 4:2:0)
  both CPU and NVENC verified every oscillator. NVENC: gain 1.060/1.057, PSNR 40.4 dB, compression deviation
  0.063 luma / 0.161 Cr, 6.9 MB. CPU: gain 1.058/1.068, PSNR 40.1 dB, 0.058 / 0.130, 2.8 MB.
* **Encoder-only speed** (1080p30, 600 frames): H.264 74 → 208 fps, HEVC 26 → 260 fps, lossless 4:4:4 50 →
  81 fps.
* **Whole-pipeline time** is unchanged (about 134 s for 300 frames at 720p either way), because NumPy pixel
  processing and verification, not encoding, dominate.

**Driver/API compatibility.** FFmpeg 8.1+ builds use NVENC API 13.1 and need driver ≥ 610, which does not
support Pascal GPUs; the 580 branch is the last for Pascal. Use an FFmpeg build with NVENC API ≤ 13.0, such
as FFmpeg 8.0.

## 24. Branding

The official logo pack is stored in `rhodopsin/assets/`:

* the emblem at 16–512 px, as PNGs with genuine alpha and as a multi-resolution `rhodopsin.ico`;
* the full logo (`logo_512.png`);
* a transparent wordmark cropped from the full logo.

Where it is used:

* **Application:** the window and taskbar icon (Windows gets its own taskbar identity), the startup splash, the
  header bar and the About dialog.
* **HTML reports:** the emblem and wordmark are embedded inline, so reports stay self-contained.
* **Shortcuts:** Windows Desktop and Start Menu shortcuts (`install_windows.bat`) and the Linux menu entry.
* **README:** the header image.

The pack's transparent artwork has dark-matted glow pixels, so it is only drawn on RhodopSIN's dark surfaces.

**Participant Mode is deliberately unbranded.** A brain emblem is a semantic cue that could bias participants'
reported impressions in Blind Recognition experiments, and a test enforces this.

## 25. Flicker Designer (visual flicker presets)

The Flicker Designer (`rhodopsin/core/flicker.py`, `rhodopsin/gui/flicker_workspace.py`,
`rhodopsin/gui/flicker_widgets.py`) is a creative front end for authoring flicker types without entering
numbers.  A design is a **flicker preset** (`.flk` JSON), independent of any video, made of one or more
**layers**.  Each layer has:

* a **wave shape** chosen from thumbnails (smooth, soft pulse, sharp pulse, ramp, double beat, breathe),
  which maps onto the existing core waveforms (sine / triangle / square / sawtooth / composite);
* a **feel**, set with plain-word sliders: Rate (Slow..Fast -> 0.5..40 Hz, geometric), Depth
  (Subtle..Strong -> fraction of the active safety amplitude cap), Softness (Crisp..Soft -> fade shape);
* a **colour mood**: Neutral (luma), Warm (Cr) / Cool (Cb) which are brightness-constant chroma axes, or
  Rainbow (phased R/G/B);
* a **placement**: whole frame, centre, edges or vignette, mapped to the existing `Region` shapes;
* a **shape over time**, drawn as a draggable curve (monotone-cubic, so it never overshoots) that becomes the
  oscillator amplitude keyframes.

**Conversion.** `FlickerPreset.to_oscillators(cap, duration)` instantiates the design onto a clip, producing
ordinary `Oscillator` and `Region` objects.  Nothing bypasses the rest of the system: applying a preset fills
the Modulation tab, and the result is sampled, preservation-limited, flash-analysed and verified exactly like
any hand-built configuration.  The designer shows a live safety read (via the real `assess_configuration`) and
states the display refresh rate needed to present the fastest layer.

**Auto-blend.** `suggest_depth(layer, cap, frames)` measures the layer's perceptual colour difference (OKLab
dE x100) on a few frames of the loaded video and sets the depth so the change stays near a target (default
2.0, barely visible), clamped to the amplitude cap.  This preserves the original appearance - a stated goal of
the instrument - without defeating any safety limit.

**Library.** Bundled starter presets live in `rhodopsin/assets/flickers/*.flk` (read-only); the user's saved
presets live in `~/.rhodopsin/flickers`.  `FlickerLibrary` lists, loads, saves and deletes them.

**Safety.** The amplitude cap, the perceptual and gamut limits, the frame-level brightness/contrast/saturation
caps, the WCAG-style flash analysis of the exported output and the hazard blocking all remain in force.  The
designer repeats that subtle or low-amplitude flicker is not automatically safe.
