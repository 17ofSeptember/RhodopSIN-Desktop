"""Operational safety controls.

Two complementary checks are provided:

1. ``assess_configuration`` - a conservative, *predictive* assessment of the
   configured oscillators before any processing (amplitude caps, coverage,
   predicted peak-to-peak relative-luminance excursion in the 3-60 Hz range).

2. ``FlashAnalyzer`` - a streaming analysis of the *actual* output frames,
   modelled on the WCAG 2.x general-flash and red-flash definitions:
   a transition is an opposing change in relative luminance of at least
   ``flash_luminance_delta`` (default 0.10) where the darker state is below
   0.80; a flash is a pair of opposing transitions.  A frame is flagged when
   the area containing more than ``max_flashes_per_second`` flashes within
   any one-second window exceeds ``flash_area_threshold`` of the frame.
   Saturated-red transitions are tracked separately (red ratio >= 0.8 and a
   change of at least 20 in the WCAG red-value scale).

These checks are engineering safeguards, not medical clearance.  Low-amplitude
or "minimally perceptible" modulation must not be assumed to be harmless.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from . import colorspace as cs
from .config import ExperimentProfile
from .signals import _harmonic_series, phase_and_frequency
from .spatial import area_downscale, area_factor, build_masks

HAZARD_BAND = (3.0, 60.0)
SAFETY_NOTICE = (
    "Rapid luminance or saturated-red changes can trigger seizures in people with photosensitive "
    "epilepsy and cause discomfort in others. Subtle or minimally perceptible modulation is not "
    "automatically harmless. Prefer offline analysis over direct viewing, keep amplitudes low, "
    "and do not show modulated material to others without informed consent."
)


@dataclass
class SafetyIssue:
    severity: str      # info | warning | hazard
    oscillator: str
    text: str


@dataclass
class SafetyAssessment:
    issues: list = field(default_factory=list)
    predicted_peak_to_peak_luminance: float = 0.0   # maximum over pixels (overlapping regions add)
    coverage: float = 0.0
    hazardous: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def _unit_peak(osc) -> float:
    """Peak absolute value of the unit waveform (accounts for Gibbs overshoot)."""
    if osc.waveform == "sine":
        return 1.0
    if osc.waveform == "composite":
        return 1.0
    return 1.1 if osc.bandlimited else 1.0


def assess_configuration(profile: ExperimentProfile, fps: float, duration: float,
                         height: int = 90, width: int = 160) -> SafetyAssessment:
    sa = SafetyAssessment()
    s = profile.safety
    oscs = [] if profile.baseline_only else profile.enabled_oscillators()
    masks = build_masks(profile, height, width)
    cov = np.zeros((height, width), np.float32)
    lum_map = np.zeros((height, width), np.float32)   # predicted peak-to-peak luminance per pixel (3-60 Hz)
    t = np.linspace(0, max(duration, 1e-3), 2001)
    for o in oscs:
        peak = abs(o.amplitude) * _unit_peak(o)
        if o.combine == "add":
            cov = np.maximum(cov, masks.get(o.region, masks["full"]))
        if peak > s.amplitude_cap:
            if s.override_amplitude_cap:
                sa.issues.append(SafetyIssue("warning", o.id,
                    f"Amplitude {peak:.4f} exceeds the safety cap {s.amplitude_cap:.4f}; cap override is ACTIVE."))
            else:
                sa.issues.append(SafetyIssue("info", o.id,
                    f"Amplitude {peak:.4f} exceeds the safety cap {s.amplitude_cap:.4f}; it will be limited to the cap "
                    f"(the reduction is recorded)."))
        try:
            _, f = phase_and_frequency(o, t)
        except ValueError:
            continue
        in_band = np.any((np.abs(f) >= HAZARD_BAND[0]) & (np.abs(f) <= HAZARD_BAND[1]))
        # linearised relative-luminance excursion at mid grey for luminance-affecting targets
        eff_amp = min(peak, s.amplitude_cap) if not s.override_amplitude_cap else peak
        if o.target in ("luma", "rgb", "red", "green", "blue", "oklab_L", "lab_L"):
            w = {"luma": 1.0, "rgb": 1.0, "red": cs.KR, "green": cs.KG, "blue": cs.KB,
                 "oklab_L": 1.0, "lab_L": 1.0}[o.target]
            # d(Y_lin)/d(V) of sRGB around mid grey ~ 2.2 * 0.5^1.2 ~ 0.96 ; use 1.0 conservative
            pp = 2.0 * eff_amp * w
            if in_band:
                # excursions add only where regions overlap
                lum_map += np.float32(pp) * masks.get(o.region, masks["full"])
        if o.target in ("red", "cr", "rg_opponent") and in_band and eff_amp > 0.05:
            sa.issues.append(SafetyIssue("warning", o.id,
                "Red-channel / red-green modulation at a flicker frequency: saturated-red flashes are a specific "
                "photosensitivity risk. Flash analysis of the output is mandatory for this configuration."))
        if o.waveform in ("square", "sawtooth") and in_band:
            sa.issues.append(SafetyIssue("info", o.id,
                "Square and sawtooth waveforms contain abrupt transitions; sine modulation is gentler at equal amplitude."))
    sa.coverage = float(cov.mean())
    lum_pp = float(lum_map.max())
    sa.predicted_peak_to_peak_luminance = lum_pp
    hazard_area = float(np.mean(lum_map >= s.flash_luminance_delta))
    if sa.coverage > s.max_spatial_coverage + 1e-9:
        sa.issues.append(SafetyIssue("hazard", "*",
            f"Modulated area covers {sa.coverage:.0%} of the frame, above the configured limit "
            f"{s.max_spatial_coverage:.0%}."))
    if hazard_area >= s.flash_area_threshold:
        sa.issues.append(SafetyIssue("hazard", "*",
            f"Predicted peak-to-peak luminance excursion up to ~{lum_pp:.3f} in the {HAZARD_BAND[0]:g}-{HAZARD_BAND[1]:g} Hz "
            f"band reaches the general-flash transition threshold ({s.flash_luminance_delta:.2f}) over {hazard_area:.0%} "
            f"of the frame. This configuration may produce hazardous flashing."))
    elif lum_pp >= 0.5 * s.flash_luminance_delta:
        sa.issues.append(SafetyIssue("warning", "*",
            f"Predicted luminance excursion ~{lum_pp:.3f} is at least half the flash transition threshold."))
    if not s.gradual_transitions:
        sa.issues.append(SafetyIssue("warning", "*", "Gradual amplitude transitions are disabled (abrupt onset)."))
    sa.hazardous = any(i.severity == "hazard" for i in sa.issues)
    return sa


class FlashAnalyzer:
    """Streaming per-pixel general-flash and red-flash detector."""

    RING = 8

    def __init__(self, fps: float, safety, analysis_width: int = 96):
        self.fps = float(fps)
        self.s = safety
        self.width = analysis_width
        self.factor = None
        self.n = 0
        self.max_flash_area = 0.0
        self.max_red_area = 0.0
        self.max_flashes_per_s = 0.0
        self.hazard_frames: list[int] = []
        self.red_hazard_frames: list[int] = []
        self.per_frame_area: list[float] = []

    def _init(self, shape) -> None:
        P = shape[0] * shape[1]
        self.ref = None
        self.dir = np.zeros(P, np.int8)
        self.ring = np.full((P, self.RING), -1e9, np.float64)
        self.ptr = np.zeros(P, np.int64)
        self.rref = None
        self.rdir = np.zeros(P, np.int8)
        self.rring = np.full((P, self.RING), -1e9, np.float64)
        self.rptr = np.zeros(P, np.int64)

    @staticmethod
    def _step(val, ref, direction, ring, ptr, t, thr, cond):
        """Hysteresis transition detector. Returns updated ref."""
        up = (val - ref >= thr) & (direction != 1) & cond
        dn = (ref - val >= thr) & (direction != -1) & cond
        trans = up | dn
        if trans.any():
            idx = np.nonzero(trans)[0]
            ring[idx, ptr[idx] % ring.shape[1]] = t
            ptr[idx] += 1
            direction[up] = 1
            direction[dn] = -1
            ref = ref.copy()
            ref[trans] = val[trans]
        # track running extremes in the current direction
        ref = np.where(direction == 1, np.maximum(ref, val), np.where(direction == -1, np.minimum(ref, val), ref))
        # initial direction-less state: follow extremes loosely
        return ref

    def update(self, frame: np.ndarray) -> None:
        if self.factor is None:
            self.factor = area_factor(frame.shape[1], self.width)
        small = area_downscale(frame, self.factor)
        lin = cs.srgb_to_linear(small).reshape(-1, 3)
        L = lin @ np.array([cs.KR, cs.KG, cs.KB], np.float32)
        tot = lin.sum(axis=1) + 1e-6
        red_ratio = lin[:, 0] / tot
        R = np.maximum(0.0, (lin[:, 0] - lin[:, 1] - lin[:, 2]) * 320.0)
        if self.n == 0:
            self._init(small.shape[:2])
            self.ref = L.copy()
            self.rref = R.copy()
        t = self.n / self.fps
        thr = self.s.flash_luminance_delta
        cond = np.minimum(L, self.ref) < 0.8
        self.ref = self._step(L, self.ref, self.dir, self.ring, self.ptr, t, thr, cond)
        rcond = (red_ratio >= 0.8) | (self.rref > 0)
        self.rref = self._step(R, self.rref, self.rdir, self.rring, self.rptr, t, 20.0, rcond)
        win = t - 1.0
        trans = (self.ring > win).sum(axis=1)
        rtrans = (self.rring > win).sum(axis=1)
        flashes = trans / 2.0
        limit = self.s.max_flashes_per_second
        area = float(np.mean(flashes > limit))
        rarea = float(np.mean(rtrans / 2.0 > limit))
        self.per_frame_area.append(area)
        self.max_flash_area = max(self.max_flash_area, area)
        self.max_red_area = max(self.max_red_area, rarea)
        self.max_flashes_per_s = max(self.max_flashes_per_s, float(flashes.max()))
        if area >= self.s.flash_area_threshold:
            self.hazard_frames.append(self.n)
        if rarea >= self.s.flash_area_threshold:
            self.red_hazard_frames.append(self.n)
        self.n += 1

    def result(self) -> dict:
        return {
            "frames_analysed": self.n,
            "general_flash_hazard": bool(self.hazard_frames),
            "red_flash_hazard": bool(self.red_hazard_frames),
            "hazard_frame_count": len(self.hazard_frames),
            "red_hazard_frame_count": len(self.red_hazard_frames),
            "first_hazard_frame": self.hazard_frames[0] if self.hazard_frames else None,
            "max_flash_area_fraction": self.max_flash_area,
            "max_red_flash_area_fraction": self.max_red_area,
            "max_flashes_per_second_any_pixel": self.max_flashes_per_s,
            "criteria": {
                "luminance_delta": self.s.flash_luminance_delta,
                "darker_state_below": 0.8,
                "max_flashes_per_second": self.s.max_flashes_per_second,
                "area_threshold_fraction": self.s.flash_area_threshold,
                "red_ratio": 0.8,
                "red_delta": 20.0,
            },
        }
