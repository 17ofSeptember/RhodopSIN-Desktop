"""Experiment configuration model.

All experiment parameters live in plain dataclasses that serialise losslessly
to JSON.  The GUI, the CLI and the tests all build the same objects, so a saved
profile reproduces an experiment exactly.

Units
-----
* Times are seconds on the *output* presentation timeline (t = 0 is the first
  output frame) unless stated otherwise.
* Frequencies are Hz.
* Oscillator amplitudes are expressed in the native unit of the target
  component, normalised so that 1.0 is "full scale":
    - red/green/blue/rgb/luma/cb/cr/rg_opponent/by_opponent: fraction of the
      0..1 code-value range (0.01 == 2.55 8-bit code values)
    - oklab_L/a/b: OKLab units
    - lab_L/a/b: CIELAB units / 100 (0.01 == 1 dE76 unit)
* Spatial coordinates are normalised to the frame (0..1).
"""

from __future__ import annotations

import copy
import dataclasses
import datetime as _dt
import json
import secrets
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1

# --------------------------------------------------------------------------
# Enumerations (kept as plain strings for readable JSON)
# --------------------------------------------------------------------------

WAVEFORMS = ("sine", "triangle", "square", "sawtooth", "composite", "data")
FREQUENCY_MODES = ("fixed", "linear_sweep", "log_sweep", "steps")
TARGETS = (
    "red", "green", "blue", "rgb", "luma",
    "cb", "cr", "rg_opponent", "by_opponent",
    "oklab_L", "oklab_a", "oklab_b",
    "lab_L", "lab_a", "lab_b",
)
TARGET_GROUPS = {
    "A. RGB channel": ("red", "green", "blue", "rgb"),
    "B. Luminance": ("luma",),
    "C. Chromatic": ("cb", "cr", "rg_opponent", "by_opponent"),
    "D. Perceptual (OKLab / CIELAB)": ("oklab_L", "oklab_a", "oklab_b", "lab_L", "lab_a", "lab_b"),
}
# Read-out components available to probes (superset of targets).
COMPONENTS = (
    "red", "green", "blue", "luma", "luminance_linear",
    "cb", "cr", "rg_opponent", "by_opponent",
    "oklab_L", "oklab_a", "oklab_b", "lab_L", "lab_a", "lab_b",
)
COMBINE_MODES = ("add", "multiply")
PHASE_REFERENCES = ("video", "onset")
FADE_SHAPES = ("linear", "cosine")
REGION_SHAPES = ("full", "rect", "ellipse", "circle", "edges", "center", "gradient", "custom")
FRAME_SELECTION = ("hold", "nearest", "blend")
WINDOWS = ("rectangular", "hann", "hamming", "blackman", "blackmanharris", "flattop", "kaiser")
CONTAINERS = ("mp4", "mov", "mkv")
AUDIO_MODES = ("auto", "copy", "aac", "none")


def target_to_component(target: str) -> str:
    """Return the read-out component in which an oscillator's target is measured."""
    return "luma" if target == "rgb" else target


# --------------------------------------------------------------------------
# Frequency presets
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class FrequencyPreset:
    name: str
    low: float
    high: float
    default: float

    def contains(self, f: float) -> bool:
        return self.low <= f <= self.high


FREQUENCY_PRESETS: dict[str, FrequencyPreset] = {
    "delta": FrequencyPreset("Delta", 0.5, 4.0, 2.0),
    "theta": FrequencyPreset("Theta", 4.0, 8.0, 6.0),
    "alpha": FrequencyPreset("Alpha", 8.0, 13.0, 10.0),
    "beta": FrequencyPreset("Beta", 13.0, 30.0, 20.0),
    "gamma": FrequencyPreset("Gamma", 30.0, 80.0, 40.0),
    "custom": FrequencyPreset("Custom", 0.001, 1000.0, 1.0),
}
PRESET_DISCLAIMER = (
    "Preset names are organisational labels for frequency ranges only. "
    "They are not evidence of any physiological or perceptual effect."
)


# --------------------------------------------------------------------------
# Dataclasses
# --------------------------------------------------------------------------

@dataclass
class Region:
    """A spatial weighting mask (values 0..1) in normalised frame coordinates."""
    id: str = "full"
    shape: str = "full"
    # rect / ellipse bounds
    x: float = 0.0
    y: float = 0.0
    w: float = 1.0
    h: float = 1.0
    # circle (radius as a fraction of min(width, height))
    cx: float = 0.5
    cy: float = 0.5
    radius: float = 0.25
    # edges: border thickness as a fraction of min(width, height)
    border: float = 0.1
    # center: size of the central box as a fraction of each dimension
    center_fraction: float = 0.5
    # gradient
    gradient_type: str = "linear"          # linear | radial
    gradient_angle_deg: float = 0.0        # 0 = left->right
    gradient_start: float = 0.0            # position along axis where weight is 0
    gradient_end: float = 1.0              # position along axis where weight is 1
    # custom greyscale mask image (PNG/JPG/...) or .npy array
    mask_path: str = ""
    feather: float = 0.0                   # Gaussian sigma as a fraction of min(width, height)
    invert: bool = False
    weight: float = 1.0


@dataclass
class Oscillator:
    """One entry of the oscillator matrix."""
    id: str = "osc1"
    label: str = ""
    enabled: bool = True
    preset: str = "custom"
    waveform: str = "sine"
    frequency: float = 10.0
    frequency_mode: str = "fixed"
    sweep_start_freq: float = 1.0
    sweep_end_freq: float = 10.0
    sweep_start_time: float = 0.0
    sweep_end_time: float = 10.0
    steps: list = field(default_factory=list)  # [[time_s, freq_hz], ...]
    glide: float = 0.0                          # seconds of linear frequency transition per step
    amplitude: float = 0.01
    phase_deg: float = 0.0
    duty: float = 0.5
    bandlimited: bool = True
    harmonics: list = field(default_factory=lambda: [[1, 1.0, 0.0]])  # composite: [n, rel_amp, phase_deg]
    # waveform "data": unit signal given as samples (-1..1) at samples_rate Hz starting at t = 0
    # (used by the Blind Recognition Laboratory for audio-derived feature signals). For data
    # oscillators ``frequency`` holds the signal's band limit, used by sampling/safety validation.
    samples: list = field(default_factory=list)
    samples_rate: float = 0.0
    target: str = "luma"
    region: str = "full"
    combine: str = "add"
    clock_offset: float = 0.0
    clock_rate: float = 1.0
    phase_reference: str = "video"
    start_time: float = 0.0
    end_time: float | None = None
    fade_in: float = 0.0
    fade_out: float = 0.0
    fade_shape: str = "cosine"
    amplitude_keyframes: list = field(default_factory=list)  # [[time_s, gain], ...]
    segment: str = ""


@dataclass
class ModulationSettings:
    domain: str = "gamma"            # gamma (encoded code values) | linear (linear light) for RGB/luma targets
    application: str = "additive"    # additive | proportional (delta scaled by the pixel value)


@dataclass
class PreservationSettings:
    strength: float = 0.5            # master Visual Preservation Strength 0..1
    adaptive_limit: bool = True
    limit_at_zero_strength: float = 0.10   # max |delta| per channel when strength == 0
    limit_at_full_strength: float = 0.01   # max |delta| per channel when strength == 1
    highlight_shadow_protection: bool = True
    protection_knee: float = 0.08    # code-value distance from 0/1 over which gain ramps to zero
    gamut_protection: bool = True
    scene_change_detection: bool = True
    scene_change_threshold: float = 0.12   # mean |dY'| between source frames that counts as a cut
    scene_change_action: str = "duck"      # duck | none
    scene_change_duck_s: float = 0.25
    temporal_smoothing: bool = True
    smoothing_alpha: float = 0.25          # EMA coefficient applied to adaptive gain maps (not to the signal)
    texture_masking: bool = False
    texture_floor: float = 0.3             # gain in perfectly flat areas when texture masking is on
    texture_scale: float = 0.05            # local std-dev at which gain reaches 1
    perceptual_constraint: bool = True
    delta_e_limit_at_zero_strength: float = 6.0   # max dE_OK*100 per pixel at strength 0
    delta_e_limit_at_full_strength: float = 0.8   # max dE_OK*100 per pixel at strength 1


@dataclass
class SafetySettings:
    amplitude_cap: float = 0.04            # hard cap on |delta| per channel (fraction of full scale)
    override_amplitude_cap: bool = False   # must be explicitly acknowledged
    max_brightness_change: float = 0.03    # max change of frame-mean Y' caused by modulation
    max_contrast_change: float = 0.03      # max change of frame Y' standard deviation
    max_saturation_change: float = 0.03    # max change of frame-mean OKLab chroma
    max_spatial_coverage: float = 1.0      # max weighted fraction of the frame that may be modulated
    gradual_transitions: bool = True
    min_fade_s: float = 1.0                # enforced minimum fade-in / fade-out
    flash_analysis: bool = True
    flash_area_threshold: float = 0.10     # fraction of the frame (approx. 25% of a 10 deg field on a typical screen)
    flash_luminance_delta: float = 0.10    # relative-luminance change that counts as a transition
    max_flashes_per_second: int = 3
    block_hazardous_export: bool = True


@dataclass
class TimelineSettings:
    start: float = 0.0             # source seconds
    end: float | None = None       # source seconds (None = end of file)
    output_fps: str = "source"     # "source" or a rational/decimal string, e.g. "60", "30000/1001"
    frame_selection: str = "hold"
    display_refresh_hz: float = 60.0   # refresh rate of the intended display (used for warnings only)


@dataclass
class EncodingSettings:
    container: str = "mkv"
    codec: str = "ffv1"
    pix_fmt: str = "gbrp"
    crf: float = 0.0
    bitrate: str = ""              # e.g. "20M"; empty = quality-based
    preset: str = "medium"
    lossless: bool = True
    width: int = 0                 # 0 = source
    height: int = 0
    bit_depth: int = 8             # internal pipe depth: 8 or 16
    dither: str = "none"           # none | tpdf (reproducible triangular dither before quantisation)
    audio: str = "auto"
    audio_bitrate: str = "192k"
    # export backend: cpu | auto | nvenc_h264 | nvenc_hevc  (see core/hardware.py; decisions are recorded
    # in the experiment report).  "cpu" keeps saved profiles bit-for-bit reproducible.
    backend: str = "cpu"
    extra_args: list = field(default_factory=list)


@dataclass
class Probe:
    """A user-defined read-out location for recovery analysis."""
    id: str = "probe1"
    component: str = "luma"
    region: str = ""               # region id; empty -> use pixel coordinates
    px: int = -1                   # pixel x (output resolution)
    py: int = -1
    radius: int = 2                # pixel neighbourhood radius (square)


@dataclass
class VerificationSettings:
    window: str = "hann"
    kaiser_beta: float = 8.0
    reference: str = "source"      # source | control
    detrend: bool = True
    detection_z: float = 6.0               # template-fit z-score required for detection
    unexpected_peak_db: float = 12.0       # spectral peak above noise floor to be flagged
    amplitude_tolerance: float = 0.10      # relative amplitude error considered acceptable
    phase_tolerance_deg: float = 15.0
    analysis_max_width: int = 320
    metrics_stride: int = 1                # compute visual metrics every Nth frame
    harmonics: int = 5
    probes: list = field(default_factory=list)   # list[Probe]
    external_measurement: str = ""


@dataclass
class ExperimentProfile:
    id: str = ""
    name: str = "Untitled experiment"
    created: str = ""
    notes: str = ""
    schema_version: int = SCHEMA_VERSION
    source_path: str = ""
    source_info: dict = field(default_factory=dict)
    active_presets: list = field(default_factory=list)
    oscillators: list = field(default_factory=list)      # list[Oscillator]
    regions: list = field(default_factory=lambda: [Region()])
    modulation: ModulationSettings = field(default_factory=ModulationSettings)
    preservation: PreservationSettings = field(default_factory=PreservationSettings)
    safety: SafetySettings = field(default_factory=SafetySettings)
    timeline: TimelineSettings = field(default_factory=TimelineSettings)
    encoding: EncodingSettings = field(default_factory=EncodingSettings)
    verification: VerificationSettings = field(default_factory=VerificationSettings)
    output_dir: str = ""
    control_export: bool = False
    baseline_only: bool = False     # export with identical settings but zero modulation
    blinded_names: bool = False
    random_seed: int = 0

    def __post_init__(self) -> None:
        if not self.id:
            self.id = new_experiment_id()
        if not self.created:
            self.created = _dt.datetime.now().isoformat(timespec="seconds")

    # -- lookups ---------------------------------------------------------------
    def region_by_id(self, rid: str) -> Region:
        for r in self.regions:
            if r.id == rid:
                return r
        if rid in ("", "full"):
            return Region()
        raise KeyError(f"Unknown region id '{rid}'")

    def enabled_oscillators(self) -> list[Oscillator]:
        return [o for o in self.oscillators if o.enabled]

    # -- serialisation -----------------------------------------------------------
    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_dict(cls, d: dict) -> "ExperimentProfile":
        d = copy.deepcopy(d)
        sub = {
            "modulation": ModulationSettings,
            "preservation": PreservationSettings,
            "safety": SafetySettings,
            "timeline": TimelineSettings,
            "encoding": EncodingSettings,
        }
        kwargs: dict[str, Any] = {}
        for k, v in d.items():
            if k in sub and isinstance(v, dict):
                kwargs[k] = _build(sub[k], v)
            elif k == "verification" and isinstance(v, dict):
                probes = [_build(Probe, p) for p in v.get("probes", [])]
                vv = dict(v)
                vv["probes"] = probes
                kwargs[k] = _build(VerificationSettings, vv)
            elif k == "oscillators":
                kwargs[k] = [_build(Oscillator, o) for o in v]
            elif k == "regions":
                kwargs[k] = [_build(Region, r) for r in v]
            elif k in {f.name for f in dataclasses.fields(cls)}:
                kwargs[k] = v
        return cls(**kwargs)

    @classmethod
    def from_json(cls, text: str) -> "ExperimentProfile":
        return cls.from_dict(json.loads(text))

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.to_json(), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> "ExperimentProfile":
        return cls.from_json(Path(path).read_text(encoding="utf-8"))

    def duplicate(self, name: str | None = None) -> "ExperimentProfile":
        d = self.to_dict()
        d["id"] = new_experiment_id()
        d["created"] = _dt.datetime.now().isoformat(timespec="seconds")
        d["name"] = name or f"{self.name} (copy)"
        return ExperimentProfile.from_dict(d)


def _build(cls, d: dict):
    names = {f.name for f in dataclasses.fields(cls)}
    return cls(**{k: v for k, v in d.items() if k in names})


def new_experiment_id() -> str:
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"RSN-{stamp}-{secrets.token_hex(3)}"


def parse_fps(text: str | float | int | Fraction, fallback: Fraction | None = None) -> Fraction:
    """Parse '60', '29.97', '30000/1001' or 'source' into an exact Fraction."""
    if isinstance(text, Fraction):
        return text
    if isinstance(text, (int, float)):
        return Fraction(text).limit_denominator(100000)
    s = str(text).strip().lower()
    if s in ("", "source"):
        if fallback is None:
            raise ValueError("Output fps is 'source' but no source frame rate is known")
        return fallback
    if "/" in s:
        n, d = s.split("/", 1)
        return Fraction(int(n), int(d))
    val = float(s)
    # map common NTSC decimals to exact rationals
    for base in (24, 30, 60, 120, 240):
        if abs(val - base * 1000 / 1001) < 0.006:
            return Fraction(base * 1000, 1001)
    return Fraction(s).limit_denominator(100000)


def flatten(d: Any, prefix: str = "") -> dict[str, Any]:
    """Flatten nested dict/list structures into dotted keys (used for profile comparison)."""
    out: dict[str, Any] = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(flatten(v, f"{prefix}{k}."))
    elif isinstance(d, list) and d and all(isinstance(x, dict) for x in d):
        for i, v in enumerate(d):
            key = v.get("id", str(i)) if isinstance(v, dict) else str(i)
            out.update(flatten(v, f"{prefix}{key}."))
    else:
        out[prefix.rstrip(".")] = d
    return out


def compare_profiles(a: ExperimentProfile, b: ExperimentProfile) -> list[tuple[str, Any, Any]]:
    """Return (key, value_a, value_b) for every parameter that differs."""
    ignore = {"id", "created"}
    fa, fb = flatten(a.to_dict()), flatten(b.to_dict())
    rows = []
    for k in sorted(set(fa) | set(fb)):
        if k in ignore:
            continue
        va, vb = fa.get(k, "<absent>"), fb.get(k, "<absent>")
        if va != vb:
            rows.append((k, va, vb))
    return rows
