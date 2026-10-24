"""Flicker presets: reusable, video-independent flicker designs.

A *flicker preset* is a creative, named design (``.flk`` JSON) that can be applied to any video.  It is
expressed in human terms - a shape drawn over time, a feel (rate / depth / softness), a colour mood and a
placement - and converted, at apply time, into the exact same ``Oscillator`` / ``Region`` configuration the
rest of RhodopSIN already processes, verifies and flash-checks.  Nothing here bypasses the amplitude cap,
the visual-preservation engine, the flash-safety analysis or the mandatory verification; a preset is only a
convenient way to author an oscillator set.

The "feel" sliders are 0..1 and map to physical parameters through documented, monotonic functions so that
a design is reproducible and so the Flicker Designer can stay visual instead of numeric:

    rate   0..1 -> frequency, geometric over RATE_BAND (0.5..40 Hz)
    depth  0..1 -> amplitude, linear fraction of the active safety amplitude cap
    soft   0..1 -> fade shape / band-limiting (gentler onsets, rounder waveform)

Colour moods keep the original appearance as closely as possible: "neutral" modulates luma; "warm"/"cool"
use the luma-constant chroma axes (no brightness flicker); "rainbow" phases the R/G/B channels.
"""

from __future__ import annotations

import copy
import datetime as _dt
import json
import secrets
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .config import Oscillator, Region, SafetySettings

FLK_VERSION = 1
RATE_BAND = (0.5, 40.0)                 # Hz; designer "rate" slider spans this geometrically
INTERPOLATIONS = ("smooth", "linear", "hold")

# designer waveform id -> (core waveform, extra oscillator kwargs, pretty name)
WAVE_SHAPES = {
    "smooth":  ("sine",      {}, "Smooth"),
    "soft":    ("triangle",  {}, "Soft pulse"),
    "pulse":   ("square",    {"duty": 0.5, "bandlimited": True}, "Sharp pulse"),
    "ramp":    ("sawtooth",  {}, "Ramp"),
    "double":  ("composite", {"harmonics": [[1, 1.0, 0.0], [2, 0.5, 90.0]]}, "Double beat"),
    "breathe": ("sine",      {"_rate_bias": 0.0}, "Breathe"),   # breathe pulls the rate to the slow end
}
COLOUR_MOODS = {
    "neutral": "Neutral (brightness)",
    "warm":    "Warm (reddish, constant brightness)",
    "cool":    "Cool (bluish, constant brightness)",
    "rainbow": "Rainbow (RGB cycle)",
}
PLACEMENTS = {
    "full":     "Whole frame",
    "center":   "Centre",
    "edges":    "Edges",
    "vignette": "Vignette (centre, fading out)",
}
RATE_WORDS = [(1.0, "Slow pulse"), (3.0, "Gentle throb"), (8.0, "Flutter"), (15.0, "Shimmer"),
              (25.0, "Fast shimmer"), (40.0, "Rapid")]
DEPTH_WORDS = [(0.25, "Barely there"), (0.5, "Subtle"), (0.75, "Noticeable"), (1.01, "Strong")]


# --------------------------------------------------------------------------
# Envelope (the drawn shape)
# --------------------------------------------------------------------------

def _monotone_cubic(xs: np.ndarray, ys: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Fritsch-Carlson monotone cubic interpolation (no overshoot, so a drawn curve stays within its points)."""
    n = len(xs)
    if n == 1:
        return np.full_like(x, ys[0])
    h = np.diff(xs)
    delta = np.diff(ys) / h
    m = np.zeros(n)
    m[0], m[-1] = delta[0], delta[-1]
    m[1:-1] = np.where(delta[:-1] * delta[1:] <= 0, 0.0, (delta[:-1] + delta[1:]) / 2)
    for i in range(n - 1):
        if delta[i] == 0:
            m[i] = m[i + 1] = 0.0
        else:
            a, b = m[i] / delta[i], m[i + 1] / delta[i]
            s = a * a + b * b
            if s > 9:
                t = 3.0 / np.sqrt(s)
                m[i], m[i + 1] = t * a * delta[i], t * b * delta[i]
    out = np.empty_like(x)
    idx = np.clip(np.searchsorted(xs, x) - 1, 0, n - 2)
    for k in range(n - 1):
        sel = idx == k
        if not sel.any():
            continue
        t = (x[sel] - xs[k]) / h[k]
        t2, t3 = t * t, t * t * t
        h00, h10 = 2 * t3 - 3 * t2 + 1, t3 - 2 * t2 + t
        h01, h11 = -2 * t3 + 3 * t2, t3 - t2
        out[sel] = h00 * ys[k] + h10 * h[k] * m[k] + h01 * ys[k + 1] + h11 * h[k] * m[k + 1]
    return np.clip(out, 0.0, 1.0)


@dataclass
class EnvelopeCurve:
    """The flicker's loudness shape over time, as draggable control points in [0,1]x[0,1]."""
    points: list = field(default_factory=lambda: [[0.0, 0.0], [0.15, 1.0], [0.85, 1.0], [1.0, 0.0]])
    interpolation: str = "smooth"

    def normalised(self) -> list:
        pts = sorted(([float(np.clip(t, 0, 1)), float(np.clip(v, 0, 1))] for t, v in self.points), key=lambda p: p[0])
        if not pts:
            return [[0.0, 1.0], [1.0, 1.0]]
        if pts[0][0] > 0:
            pts.insert(0, [0.0, pts[0][1]])
        if pts[-1][0] < 1:
            pts.append([1.0, pts[-1][1]])
        # merge coincident x so the interpolator stays well-defined
        out = [pts[0]]
        for p in pts[1:]:
            if p[0] - out[-1][0] < 1e-4:
                out[-1] = [out[-1][0], max(out[-1][1], p[1])]
            else:
                out.append(p)
        return out

    def sample(self, n: int) -> np.ndarray:
        pts = self.normalised()
        xs = np.array([p[0] for p in pts])
        ys = np.array([p[1] for p in pts])
        x = np.linspace(0.0, 1.0, max(2, n))
        if self.interpolation == "hold" or len(pts) < 2:
            idx = np.clip(np.searchsorted(xs, x, side="right") - 1, 0, len(ys) - 1)
            return ys[idx]
        if self.interpolation == "linear":
            return np.interp(x, xs, ys)
        return _monotone_cubic(xs, ys, x)

    def keyframes(self, duration: float, n: int = 40) -> list:
        g = self.sample(n)
        t = np.linspace(0.0, duration, n)
        return [[float(a), float(b)] for a, b in zip(t, g)]


# --------------------------------------------------------------------------
# Feel -> physical mappings
# --------------------------------------------------------------------------

def rate_to_hz(rate: float, waveform: str = "smooth") -> float:
    r = float(np.clip(rate, 0.0, 1.0))
    if waveform == "breathe":
        r *= 0.35                       # breathe stays in the slow swell range
    lo, hi = RATE_BAND
    return float(round(lo * (hi / lo) ** r, 3))


def hz_to_rate(hz: float) -> float:
    lo, hi = RATE_BAND
    return float(np.clip(np.log(max(hz, lo) / lo) / np.log(hi / lo), 0.0, 1.0))


def depth_to_amplitude(depth: float, cap: float) -> float:
    return float(np.clip(depth, 0.0, 1.0) * cap)


def rate_word(hz: float) -> str:
    for thr, word in RATE_WORDS:
        if hz <= thr:
            return word
    return RATE_WORDS[-1][1]


def depth_word(depth: float) -> str:
    for thr, word in DEPTH_WORDS:
        if depth < thr:
            return word
    return DEPTH_WORDS[-1][1]


# --------------------------------------------------------------------------
# Layers and presets
# --------------------------------------------------------------------------

@dataclass
class FlickerLayer:
    id: str = "layer1"
    enabled: bool = True
    waveform: str = "smooth"
    rate: float = 0.35          # feel 0..1
    depth: float = 0.5          # feel 0..1
    softness: float = 0.6       # feel 0..1
    colour: str = "neutral"
    placement: str = "full"
    phase: float = 0.0          # 0..1 of a cycle
    envelope: EnvelopeCurve = field(default_factory=EnvelopeCurve)

    def hz(self) -> float:
        return rate_to_hz(self.rate, self.waveform)


def _placement_region(placement: str, suffix: str) -> Region | None:
    if placement == "full":
        return None
    rid = f"flk_{placement}_{suffix}"
    if placement == "center":
        return Region(id=rid, shape="center", center_fraction=0.6, feather=0.09)
    if placement == "edges":
        return Region(id=rid, shape="edges", border=0.2, feather=0.07)
    if placement == "vignette":
        return Region(id=rid, shape="gradient", gradient_type="radial", cx=0.5, cy=0.5,
                      gradient_start=0.15, gradient_end=1.0, invert=True, feather=0.06)
    return None


@dataclass
class FlickerPreset:
    id: str = ""
    name: str = "Untitled flicker"
    created: str = ""
    description: str = ""
    tags: list = field(default_factory=list)
    schema_version: int = FLK_VERSION
    layers: list = field(default_factory=lambda: [FlickerLayer()])
    output_fps_hint: str = "120"

    def __post_init__(self):
        if not self.id:
            self.id = "FLK-" + secrets.token_hex(4).upper()
        if not self.created:
            self.created = _dt.datetime.now().isoformat(timespec="seconds")

    # -- conversion ----------------------------------------------------------
    def to_oscillators(self, cap: float, duration: float) -> tuple[list, list]:
        """Instantiate this preset onto a clip of ``duration`` seconds under amplitude cap ``cap``."""
        oscs: list[Oscillator] = []
        regions: dict[str, Region] = {}
        for li, layer in enumerate(self.layers):
            if not layer.enabled:
                continue
            core_wave, extra, _ = WAVE_SHAPES.get(layer.waveform, WAVE_SHAPES["smooth"])
            extra = {k: v for k, v in extra.items() if not k.startswith("_")}
            reg = _placement_region(layer.placement, self.id[-4:] if self.id else "x")
            region_id = "full"
            if reg is not None:
                regions[reg.id] = reg
                region_id = reg.id
            amp = depth_to_amplitude(layer.depth, cap)
            kf = layer.envelope.keyframes(duration)
            soft = float(np.clip(layer.softness, 0, 1))
            # colour mood -> one or three oscillator layers
            specs = _colour_specs(layer.colour, amp, layer.phase)
            for ci, (target, a, phase_deg) in enumerate(specs):
                o = Oscillator(
                    id=f"flk{li}_{ci}", label=f"{self.name}:{layer.id}", preset="custom",
                    waveform=core_wave, frequency=layer.hz(), amplitude=a, phase_deg=phase_deg,
                    bandlimited=extra.get("bandlimited", True), duty=extra.get("duty", 0.5),
                    harmonics=copy.deepcopy(extra.get("harmonics", [[1, 1.0, 0.0]])),
                    target=target, region=region_id, fade_shape="cosine" if soft > 0.3 else "linear",
                    amplitude_keyframes=copy.deepcopy(kf), segment=f"flicker:{self.id}")
                oscs.append(o)
        return oscs, list(regions.values())

    def classify_safety(self, fps: float, duration: float, safety: SafetySettings | None = None) -> dict:
        """Friendly safety read using the real configuration-hazard assessor."""
        from .config import ExperimentProfile
        from .safety import assess_configuration
        safety = safety or SafetySettings()
        oscs, regions = self.to_oscillators(safety.amplitude_cap, duration)
        prof = ExperimentProfile(oscillators=oscs, regions=[Region()] + regions)
        prof.safety = safety
        sa = assess_configuration(prof, fps, duration)
        pp = sa.predicted_peak_to_peak_luminance
        if sa.hazardous:
            level = "Hazard"
        elif pp >= 0.06:
            level = "Strong"
        elif pp >= 0.025:
            level = "Moderate"
        else:
            level = "Gentle"
        return {"level": level, "hazardous": sa.hazardous, "predicted_pp_luminance": pp,
                "coverage": sa.coverage, "issues": [i.text for i in sa.issues if i.severity in ("warning", "hazard")]}

    def max_rate_hz(self) -> float:
        return max((l.hz() for l in self.layers if l.enabled), default=0.0)

    # -- serialisation -------------------------------------------------------
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "FlickerPreset":
        d = copy.deepcopy(d)
        layers = []
        for ld in d.get("layers", []):
            env = ld.get("envelope") or {}
            ld = {k: v for k, v in ld.items() if k in FlickerLayer.__dataclass_fields__}
            ld["envelope"] = EnvelopeCurve(points=env.get("points", EnvelopeCurve().points),
                                           interpolation=env.get("interpolation", "smooth"))
            layers.append(FlickerLayer(**ld))
        keep = {k: v for k, v in d.items() if k in cls.__dataclass_fields__ and k != "layers"}
        return cls(layers=layers or [FlickerLayer()], **keep)

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> "FlickerPreset":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def duplicate(self, name: str | None = None) -> "FlickerPreset":
        d = self.to_dict()
        d["id"] = ""
        d["created"] = ""
        d["name"] = name or f"{self.name} (copy)"
        return FlickerPreset.from_dict(d)


def _colour_specs(mood: str, amp: float, phase: float) -> list:
    ph = phase * 360.0
    if mood == "warm":
        return [("cr", amp, ph)]
    if mood == "cool":
        return [("cb", amp, ph)]
    if mood == "rainbow":
        a = amp / np.sqrt(3)
        return [("red", a, ph), ("green", a, ph + 120), ("blue", a, ph + 240)]
    return [("luma", amp, ph)]


# --------------------------------------------------------------------------
# Library
# --------------------------------------------------------------------------

def bundled_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "assets" / "flickers"


def user_dir() -> Path:
    d = Path.home() / ".rhodopsin" / "flickers"
    d.mkdir(parents=True, exist_ok=True)
    return d


class FlickerLibrary:
    """Bundled starter presets (read-only) plus the user's saved presets in ~/.rhodopsin/flickers."""

    def __init__(self, user_directory: Path | None = None):
        self.user = Path(user_directory) if user_directory else user_dir()
        self.user.mkdir(parents=True, exist_ok=True)

    def list(self) -> list[dict]:
        rows = []
        for src, where in ((bundled_dir(), "bundled"), (self.user, "user")):
            if not src.exists():
                continue
            for p in sorted(src.glob("*.flk")):
                try:
                    d = json.loads(p.read_text(encoding="utf-8"))
                    rows.append({"id": d.get("id"), "name": d.get("name"), "tags": d.get("tags", []),
                                 "description": d.get("description", ""), "layers": len(d.get("layers", [])),
                                 "source": where, "path": str(p), "editable": where == "user"})
                except (OSError, json.JSONDecodeError):
                    continue
        return rows

    def save(self, preset: FlickerPreset) -> Path:
        return preset.save(self.user / f"{preset.id}.flk")

    def delete(self, path: str | Path) -> None:
        p = Path(path)
        if p.exists() and p.parent == self.user:
            p.unlink()

    def load(self, path: str | Path) -> FlickerPreset:
        return FlickerPreset.load(path)


# --------------------------------------------------------------------------
# Auto-blend: suggest a depth that keeps a layer's visible difference under a target
# --------------------------------------------------------------------------

def estimate_visibility(layer: "FlickerLayer", cap: float, frames: list) -> float:
    """Max perceptual colour difference (OKLab x100) this layer produces on ``frames`` at its current depth,
    ignoring the envelope (worst case at the envelope peak).  frames: list of HxWx3 float32 (0..1)."""
    if not frames or layer.depth <= 0:
        return 0.0
    from . import colorspace as cs
    from .config import ExperimentProfile
    from .modulation import ModulationEngine
    one = copy.deepcopy(layer)
    one.envelope = EnvelopeCurve(points=[[0.0, 1.0], [1.0, 1.0]])   # peak hold
    preset = FlickerPreset(name="probe", layers=[one])
    h, w = frames[0].shape[:2]
    oscs, regions = preset.to_oscillators(cap, duration=1.0)
    prof = ExperimentProfile(oscillators=oscs, regions=[Region()] + regions)
    eng = ModulationEngine(prof, h, w, fps=120.0, duration=1.0)
    peak = {o.id: float(abs(o.amplitude)) * (1.1 if o.waveform in ("square", "sawtooth") else 1.0) for o in oscs}
    worst = 0.0
    for f in frames:
        delta = eng.frame_delta(f.astype(np.float32), peak)
        de = cs.delta_e_ok(f, np.clip(f + delta, 0, 1))
        worst = max(worst, float(np.percentile(de, 99.5)))
    return worst


def suggest_depth(layer: "FlickerLayer", cap: float, frames: list, target_de: float = 2.0) -> float:
    """Depth that brings this layer's visible difference to about ``target_de`` OKLab units, clamped to
    [0.03, 1.0].  Visible difference scales nearly linearly with amplitude for small deltas."""
    probe = copy.deepcopy(layer)
    probe.depth = 0.5
    de = estimate_visibility(probe, cap, frames)
    if de <= 1e-4:
        return 1.0
    return float(np.clip(0.5 * target_de / de, 0.03, 1.0))
