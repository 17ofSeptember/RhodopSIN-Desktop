"""Audio-to-visual encoding engine.

Every method maps *features* of a recording (never the raw kHz-rate waveform, which a video frame
rate cannot represent) to per-frame unit signals that drive RhodopSIN ``data`` oscillators.

Common pipeline for every channel c (deterministic):

1. feature series f_c(tau) at 100 Hz on the word's own time axis (see ``audio.py``), optionally
   smoothed (moving average ``smooth_s``), delayed, inverted, raised to ``power`` and normalised:
     minmax  (x - min) / (max - min)            -> 0..1   (unipolar)
     peak    x / max|x|                          -> -1..1
     zscore  clip((x - mean) / (3 std), -1, 1)   -> -1..1
     none
   NaN (unvoiced F0, silent centroid) maps to 0.
2. placement on the video timeline:  for repetition k = 0..R-1 the word occupies
     s_k = lead_in + k * (D * stretch + gap),   v(t) = f_c((t - s_k) / stretch)   for s_k <= t < s_k + D*stretch
   and 0 elsewhere.  ``time_stretch`` > 1 slows the word down, moving its envelope modulation
   (syllable rate ~ 2-8 Hz) further below the video Nyquist frequency.
3. anti-aliasing: v is built at a high rate (max(400 Hz, 8*fps)), low-passed at the cutoff
   (4th-order Butterworth, zero phase; default 0.2*fps, never above 0.45*fps) and sampled at the
   output frame timestamps n/fps.
4. fidelity accounting per channel:
     preserved_energy_fraction = sum(v_lp^2) / sum(v^2)          (mean removed)
     reconstruction_correlation = corr(v, linear interpolation of the frame samples)
     bandwidth_95_hz            = frequency below which 95 % of v's power lies (video time)
     classification             preserved (>= 0.9) | compressed (0.5-0.9) | discarded (< 0.5)
5. the channel drives target component T in region R with amplitude strength * weight.

Methods
-------
A  amplitude envelope       one feature (default Hilbert envelope) -> one target/region
B  multi-band spectral      n band envelopes -> separate colour channels or spatial regions
                            (horizontal stripes, vertical stripes, concentric rings)
C  spectrotemporal          log-spaced spectrogram bins (dB, 50 dB range) -> spatial layout;
                            optional hue from spectral centroid; optional texture-contrast channel
                            from spectral flux (luma inside a fine pseudo-random texture mask)
D  composite                weighted sums of features (with delays = phase relationships) per group
E  custom mapping           arbitrary rows feature -> transform -> target/region

The engine does not assume that preserving measurable characteristics makes the information
recognisable to an observer; that is what the experiment tests.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from scipy import signal as sps

from ..core.config import TARGETS, Oscillator, Region
from .audio import HOP_S, SR, AudioFeatures, detect_activity, extract_features

METHODS = {
    "A": "Amplitude envelope encoding",
    "B": "Multi-band spectral encoding",
    "C": "Spectrotemporal encoding",
    "D": "Composite encoding",
    "E": "Experimental custom mapping",
}
BASE_FEATURES = ("envelope", "energy", "energy_db", "centroid", "f0", "flux", "onset")
LAYOUTS = ("channels", "stripes_h", "stripes_v", "rings")
NORMALIZE = ("minmax", "peak", "zscore", "none")
MAX_CHANNELS = 16


@dataclass
class Placement:
    lead_in_s: float = 1.5
    time_stretch: float = 2.0     # used when fixed_span_s == 0
    repetitions: int = 2
    gap_s: float = 1.0
    # > 0: every word is stretched to exactly this span (s), so all targets share identical timing and
    # word duration cannot act as a trivial identity cue (recommended for recognition experiments)
    fixed_span_s: float = 2.0

    def stretch_for(self, word_duration_s: float) -> float:
        if self.fixed_span_s > 0 and word_duration_s > 0:
            return self.fixed_span_s / word_duration_s
        return max(self.time_stretch, 1e-3)


@dataclass
class MappingRow:
    feature: str = "envelope"
    weight: float = 1.0
    delay_s: float = 0.0
    smooth_s: float = 0.0
    normalize: str = "minmax"
    invert: bool = False
    power: float = 1.0
    target: str = "luma"
    region: str = "full"
    group: str = "c1"


@dataclass
class EncodingProfile:
    id: str = "encA"
    method: str = "A"
    strength: float = 0.02
    cutoff_hz: float = 0.0             # 0 = automatic (0.2 x fps)
    # A
    feature: str = "envelope"
    smooth_s: float = 0.02
    normalize: str = "minmax"
    target: str = "luma"
    region: str = "full"
    # B / C
    n_bands: int = 4
    band_low: float = 100.0
    band_high: float = 7000.0
    band_normalization: str = "joint"  # joint | per_band
    layout: str = "stripes_h"
    band_targets: list = field(default_factory=lambda: ["red", "green", "blue", "luma"])
    layout_target: str = "luma"
    feather: float = 0.04
    spec_bins: int = 8
    chroma_from_centroid: bool = True
    chroma_target: str = "cr"
    chroma_weight: float = 0.5
    texture_from_flux: bool = False
    texture_weight: float = 0.5
    # D / E
    rows: list = field(default_factory=list)   # list[MappingRow]
    placement: Placement = field(default_factory=Placement)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "EncodingProfile":
        d = copy.deepcopy(d)
        d["placement"] = Placement(**d.get("placement", {}))
        d["rows"] = [r if isinstance(r, MappingRow) else MappingRow(**r) for r in d.get("rows", [])]
        names = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in names})

    def hash(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()

    def describe(self) -> str:
        p = self.placement
        base = f"{self.id}: {METHODS.get(self.method, self.method)}, strength {self.strength:g}"
        span = f"fixed span {p.fixed_span_s:g} s" if p.fixed_span_s > 0 else f"stretch x{p.time_stretch:g}"
        return base + f", {span}, {p.repetitions} repetition(s)"


@dataclass
class EncodedChannel:
    name: str
    target: str
    region: str
    weight: float
    values: np.ndarray        # per output frame, -1..1
    description: str
    fidelity: dict


@dataclass
class EncodedSignal:
    profile_id: str
    fps: float
    n_frames: int
    cutoff_hz: float
    channels: list
    regions: list             # list[Region]
    word_windows: list        # [(t0, t1)] seconds on the output timeline
    report: dict

    def matrix(self) -> np.ndarray:
        """(n_channels, n_frames) amplitude-weighted signals (component units)."""
        return np.array([c.values * c.weight for c in self.channels]) if self.channels else np.zeros((0, self.n_frames))

    def to_json(self) -> dict:
        return {"profile_id": self.profile_id, "fps": self.fps, "n_frames": self.n_frames, "cutoff_hz": self.cutoff_hz,
                "word_windows": self.word_windows, "report": self.report,
                "regions": [asdict(r) for r in self.regions],
                "channels": [{"name": c.name, "target": c.target, "region": c.region, "weight": c.weight,
                              "description": c.description, "fidelity": c.fidelity, "values": c.values.tolist()}
                             for c in self.channels]}

    @classmethod
    def from_json(cls, d: dict) -> "EncodedSignal":
        ch = [EncodedChannel(c["name"], c["target"], c["region"], c["weight"], np.array(c["values"], float),
                             c["description"], c["fidelity"]) for c in d["channels"]]
        return cls(d["profile_id"], d["fps"], d["n_frames"], d["cutoff_hz"], ch, [Region(**r) for r in d["regions"]],
                   [tuple(w) for w in d["word_windows"]], d["report"])


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def _smooth(x: np.ndarray, seconds: float) -> np.ndarray:
    n = int(round(seconds / HOP_S))
    if n <= 1:
        return x
    k = np.ones(n) / n
    return np.convolve(np.pad(x, (n // 2, n - 1 - n // 2), mode="edge"), k, mode="valid")


def _normalize(x: np.ndarray, mode: str) -> np.ndarray:
    x = np.asarray(x, float)
    fin = np.isfinite(x)
    out = np.zeros_like(x)
    if not fin.any():
        return out
    v = x[fin]
    if mode == "minmax":
        lo, hi = v.min(), v.max()
        out[fin] = (v - lo) / (hi - lo) if hi > lo else 0.0
    elif mode == "peak":
        m = np.max(np.abs(v))
        out[fin] = v / m if m > 0 else 0.0
    elif mode == "zscore":
        s = v.std()
        out[fin] = np.clip((v - v.mean()) / (3 * s), -1, 1) if s > 0 else 0.0
    else:
        out[fin] = v
    return out


def _transform(x: np.ndarray, row: MappingRow) -> np.ndarray:
    y = np.asarray(x, float).copy()
    nan = ~np.isfinite(y)
    if nan.any() and (~nan).any():
        idx = np.arange(len(y))
        y[nan] = np.interp(idx[nan], idx[~nan], y[~nan])
    y = _smooth(y, row.smooth_s)
    y[nan] = np.nan
    y = _normalize(y, row.normalize)
    if row.power != 1.0:
        y = np.sign(y) * np.abs(y) ** row.power
    if row.invert:
        y = (1.0 - y) if row.normalize == "minmax" else -y
    if row.delay_s:
        idx = np.arange(len(y)) - row.delay_s / HOP_S
        y = np.interp(idx, np.arange(len(y)), y, left=0.0, right=0.0)
    return y


def _place(series: np.ndarray, placement: Placement, t_hi: np.ndarray) -> tuple[np.ndarray, list]:
    D = len(series) * HOP_S
    st = placement.stretch_for(D)
    span = D * st
    out = np.zeros_like(t_hi)
    windows = []
    tau = np.arange(len(series)) * HOP_S
    for k in range(max(1, int(placement.repetitions))):
        s0 = placement.lead_in_s + k * (span + placement.gap_s)
        m = (t_hi >= s0) & (t_hi < s0 + span)
        out[m] = np.interp((t_hi[m] - s0) / st, tau, series)
        windows.append((float(s0), float(s0 + span)))
    return out, windows


def _bw95(x: np.ndarray, fs: float) -> float:
    x = x - x.mean()
    P = np.abs(np.fft.rfft(x)) ** 2
    if P.sum() <= 0:
        return 0.0
    f = np.fft.rfftfreq(len(x), 1 / fs)
    c = np.cumsum(P) / P.sum()
    return float(f[min(np.searchsorted(c, 0.95), len(f) - 1)])


def _layout_regions(prefix: str, n: int, layout: str, feather: float, width: int, height: int,
                    mask_dir: Path | None) -> list[Region]:
    regs = []
    for i in range(n):
        rid = f"{prefix}_r{i}"
        if layout == "stripes_h":       # band 0 (lowest frequency) at the bottom
            regs.append(Region(id=rid, shape="rect", x=0, y=1 - (i + 1) / n, w=1, h=1 / n, feather=feather))
        elif layout == "stripes_v":     # band 0 at the left
            regs.append(Region(id=rid, shape="rect", x=i / n, y=0, w=1 / n, h=1, feather=feather))
        elif layout == "rings":         # band 0 at the centre
            if mask_dir is None:
                raise ValueError("Ring layout needs a mask directory")
            yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
            r = np.hypot((xx + 0.5) / width - 0.5, ((yy + 0.5) / height - 0.5) * height / width)
            rmax = float(r.max())
            m = ((r >= rmax * i / n) & (r < rmax * (i + 1) / n)).astype(np.float32)
            mask_dir.mkdir(parents=True, exist_ok=True)
            p = mask_dir / f"{rid}.npy"
            np.save(p, m)
            regs.append(Region(id=rid, shape="custom", mask_path=str(p), feather=feather))
        else:
            raise ValueError(f"Unknown layout '{layout}'")
    return regs


def _texture_region(prefix: str, width: int, height: int, mask_dir: Path, seed: int) -> Region:
    rng = np.random.default_rng(seed)
    cell = 3
    g = (rng.random((height // cell + 1, width // cell + 1)) > 0.5).astype(np.float32)
    m = np.kron(g, np.ones((cell, cell), np.float32))[:height, :width]
    mask_dir.mkdir(parents=True, exist_ok=True)
    p = mask_dir / f"{prefix}_texture.npy"
    np.save(p, m)
    return Region(id=f"{prefix}_texture", shape="custom", mask_path=str(p))


def _bins_from_spectrogram(f: AudioFeatures, n_bins: int, lo: float, hi: float) -> list[np.ndarray]:
    edges = np.geomspace(lo, min(hi, f.sr / 2 * 0.98), n_bins + 1)
    S = f.spectrogram_db
    floor = S.max() - 50.0
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (f.spec_freqs >= a) & (f.spec_freqs < b)
        if not m.any():
            m = np.argmin(np.abs(f.spec_freqs - (a + b) / 2)) == np.arange(len(f.spec_freqs))
        v = 10 * np.log10(np.mean(10 ** (S[m] / 10), axis=0) + 1e-20)
        out.append(np.clip((v - floor) / 50.0, 0, 1))
    return out


# --------------------------------------------------------------------------
# main entry
# --------------------------------------------------------------------------

def channel_specs(x: np.ndarray, sr: int, prof: EncodingProfile, width: int, height: int,
                  mask_dir: Path | None) -> tuple[list, list, AudioFeatures]:
    """Return ([(name, series_100hz, target, region, weight, description)], regions, features)."""
    edges = list(np.geomspace(prof.band_low, min(prof.band_high, sr / 2 * 0.98), prof.n_bands + 1))
    f = extract_features(x, sr, band_edges=edges)
    specs = []
    regions: list[Region] = []
    m = prof.method
    if m == "A":
        row = MappingRow(feature=prof.feature, smooth_s=prof.smooth_s, normalize=prof.normalize)
        specs.append(("env", _transform(f.series(prof.feature), row), prof.target, prof.region, 1.0,
                      f"{prof.feature} ({prof.normalize}, smooth {prof.smooth_s:g}s)"))
    elif m in ("B", "C"):
        if m == "B":
            series = [f.band_env[i] for i in range(prof.n_bands)]
            if prof.band_normalization == "joint":
                peak = max(float(np.max(s)) for s in series) or 1.0
                series = [s / peak for s in series]
            else:
                series = [_normalize(s, "minmax") for s in series]
            labels = [f"band {edges[i]:.0f}-{edges[i + 1]:.0f} Hz envelope" for i in range(prof.n_bands)]
        else:
            series = _bins_from_spectrogram(f, prof.spec_bins, prof.band_low, prof.band_high)
            e2 = np.geomspace(prof.band_low, min(prof.band_high, sr / 2 * 0.98), prof.spec_bins + 1)
            labels = [f"spectrogram {e2[i]:.0f}-{e2[i + 1]:.0f} Hz (dB, 50 dB range)" for i in range(prof.spec_bins)]
        n = len(series)
        if prof.layout == "channels":
            for i, s in enumerate(series):
                specs.append((f"b{i}", s, prof.band_targets[i % len(prof.band_targets)], "full", 1.0, labels[i]))
        else:
            regs = _layout_regions(prof.id, n, prof.layout, prof.feather, width, height, mask_dir)
            regions += regs
            for i, s in enumerate(series):
                specs.append((f"b{i}", s, prof.layout_target, regs[i].id, 1.0, labels[i]))
        if m == "C" and prof.chroma_from_centroid:
            specs.append(("hue", _transform(f.centroid, MappingRow(normalize="zscore", smooth_s=0.03)),
                          prof.chroma_target, "full", prof.chroma_weight, "spectral centroid (z-score) -> chroma"))
        if m == "C" and prof.texture_from_flux:
            if mask_dir is None:
                raise ValueError("Texture channel needs a mask directory")
            tr = _texture_region(prof.id, width, height, mask_dir, int(prof.hash()[:8], 16))
            regions.append(tr)
            specs.append(("tex", _transform(f.flux, MappingRow(normalize="minmax", smooth_s=0.03)), "luma", tr.id,
                          prof.texture_weight, "spectral flux -> texture contrast"))
    elif m in ("D", "E"):
        rows = [r if isinstance(r, MappingRow) else MappingRow(**r) for r in prof.rows]
        if not rows:
            raise ValueError(f"Method {m} requires at least one mapping row")
        for r in rows:
            if r.feature not in f.feature_names():
                raise ValueError(f"Unknown feature '{r.feature}' (available: {f.feature_names()})")
            if r.target not in TARGETS:
                raise ValueError(f"Unknown target '{r.target}'")
        if m == "D":
            groups: dict[str, list] = {}
            for r in rows:
                groups.setdefault(r.group or "c1", []).append(r)
            for g, rs in groups.items():
                s = sum(r.weight * _transform(f.series(r.feature), r) for r in rs)
                pk = float(np.max(np.abs(s))) or 1.0
                desc = " + ".join(f"{r.weight:g}*{r.feature}(t-{r.delay_s:g}s)" for r in rs)
                specs.append((g, s / pk, rs[0].target, rs[0].region, 1.0, f"composite: {desc}"))
        else:
            for k, r in enumerate(rows):
                specs.append((f"m{k}", _transform(f.series(r.feature), r), r.target, r.region, r.weight,
                              f"{r.feature} -> {r.normalize}{', inverted' if r.invert else ''}, smooth {r.smooth_s:g}s, "
                              f"delay {r.delay_s:g}s, power {r.power:g}"))
    else:
        raise ValueError(f"Unknown encoding method '{m}'")
    if len(specs) > MAX_CHANNELS:
        raise ValueError(f"Encoding produces {len(specs)} channels; the maximum is {MAX_CHANNELS}")
    return specs, regions, f


def effective_cutoff(prof: EncodingProfile, fps: float) -> float:
    c = prof.cutoff_hz if prof.cutoff_hz > 0 else 0.2 * fps
    return float(min(c, 0.45 * fps))


def encode(x: np.ndarray, prof: EncodingProfile, fps: float, n_frames: int, width: int, height: int,
           sr: int = SR, mask_dir: Path | None = None, specs_override: list | None = None) -> EncodedSignal:
    specs, regions, feats = (specs_override, [], None) if specs_override is not None else \
        channel_specs(x, sr, prof, width, height, mask_dir)
    duration = n_frames / fps
    fs_hi = max(400.0, 8 * fps)
    t_hi = np.arange(int(np.ceil(duration * fs_hi))) / fs_hi
    t_fr = np.arange(n_frames) / fps
    fc = effective_cutoff(prof, fps)
    sos = sps.butter(4, fc / (fs_hi / 2), btype="low", output="sos")
    channels = []
    windows = []
    for name, series, target, region, weight, desc in specs:
        v, windows = _place(np.nan_to_num(np.asarray(series, float)), prof.placement, t_hi)
        v_lp = sps.sosfiltfilt(sos, v) if len(v) > 30 else v
        vals = np.interp(t_fr, t_hi, v_lp)
        clipped = float(np.mean(np.abs(vals) > 1.0))
        vals = np.clip(vals, -1.0, 1.0)
        vc = v - v.mean()
        e_all = float(np.sum(vc ** 2))
        lc = v_lp - v_lp.mean()
        pres = float(np.sum(lc ** 2) / e_all) if e_all > 0 else 1.0
        recon = np.interp(t_hi, t_fr, vals)
        rc = float(np.corrcoef(v, recon)[0, 1]) if np.std(v) > 0 and np.std(recon) > 0 else float("nan")
        bw = _bw95(v, fs_hi)
        cls = "preserved" if pres >= 0.9 else ("compressed" if pres >= 0.5 else "discarded")
        channels.append(EncodedChannel(name, target, region, float(weight), vals, desc, {
            "preserved_energy_fraction": pres, "reconstruction_correlation": rc,
            "bandwidth_95_hz_video_time": bw,
            "bandwidth_95_hz_source_time": bw * prof.placement.stretch_for(len(series) * HOP_S),
            "classification": cls, "clipped_fraction": clipped}))
    stretch = prof.placement.stretch_for(len(specs[0][1]) * HOP_S) if specs else 1.0
    report = _report(prof, fps, fc, channels, feats, stretch)
    return EncodedSignal(prof.id, float(fps), n_frames, fc, channels, regions, windows, report)


def _report(prof: EncodingProfile, fps: float, fc: float, channels: list, feats: AudioFeatures | None,
            stretch: float = 1.0) -> dict:
    p = prof.placement
    rows = [{"channel": c.name, "source": c.description, "target": c.target, "region": c.region,
             "status": c.fidelity["classification"],
             "preserved_energy_fraction": round(c.fidelity["preserved_energy_fraction"], 4),
             "reconstruction_correlation": None if not np.isfinite(c.fidelity["reconstruction_correlation"])
             else round(c.fidelity["reconstruction_correlation"], 4)} for c in channels]
    notes = [
        "Raw audio waveform oscillations (tens of Hz to kHz) are NOT represented directly: video frame rates "
        f"({fps:g} FPS, Nyquist {fps / 2:g} Hz) cannot carry them. They are transformed into slowly varying features.",
        f"Feature signals are time-stretched x{stretch:.3g}"
        + (f" (fixed span {p.fixed_span_s:g} s per word, equalising duration across targets)" if p.fixed_span_s > 0 else "")
        + f" and low-passed at {fc:.3g} Hz (anti-aliasing) before sampling at {fps:g} FPS; source-time content above "
        f"{fc / max(stretch, 1e-6):.3g} Hz is attenuated or discarded.",
        "F0 and formant/band centre frequencies are represented only as feature values (e.g. via centroid or "
        "band levels), not as oscillation frequencies.",
    ]
    if prof.method == "A":
        notes.append(f"Only the '{prof.feature}' feature is encoded; all other features are discarded.")
    s = {
        "method": prof.method, "method_name": METHODS.get(prof.method), "cutoff_hz": fc, "fps": fps,
        "nyquist_hz": fps / 2, "time_stretch": stretch, "fixed_span_s": p.fixed_span_s, "repetitions": p.repetitions,
        "channels": rows, "notes": notes,
        "mean_preserved_energy_fraction": float(np.mean([c.fidelity["preserved_energy_fraction"] for c in channels]))
        if channels else None,
    }
    if feats is not None:
        s["source_features"] = feats.summary()
        s["source_envelope_bandwidth_95_hz"] = _bw95(feats.envelope, 1 / HOP_S)
    return s


def to_oscillators(sig: EncodedSignal, prof: EncodingProfile, prefix: str = "ch") -> list[Oscillator]:
    """RhodopSIN data oscillators (generic ids, no labels: nothing identifying is written to profiles)."""
    out = []
    for k, c in enumerate(sig.channels):
        out.append(Oscillator(id=f"{prefix}{k}", label="", preset="custom", waveform="data",
                               samples=[float(v) for v in c.values], samples_rate=sig.fps,
                               frequency=sig.cutoff_hz, amplitude=float(prof.strength * c.weight),
                               target=c.target, region=c.region, start_time=0.0, end_time=None))
    return out


# --------------------------------------------------------------------------
# Control-condition derivations
# --------------------------------------------------------------------------

def active_mask(sig: EncodedSignal) -> np.ndarray:
    """Frames inside the word windows (where target-specific structure can exist)."""
    t = np.arange(sig.n_frames) / sig.fps
    m = np.zeros(sig.n_frames, bool)
    for a, b in sig.word_windows:
        m |= (t >= a) & (t < b)
    return m


def iaaft(x: np.ndarray, seed: int, iterations: int = 200) -> np.ndarray:
    """Iterative amplitude-adjusted Fourier-transform surrogate (Schreiber & Schmitz 1996).

    Preserves the value distribution exactly and the amplitude spectrum approximately while
    destroying temporal structure (phase relationships)."""
    x = np.asarray(x, float)
    if len(x) < 4 or np.std(x) == 0:
        return x.copy()
    rng = np.random.default_rng(seed)
    sorted_x = np.sort(x)
    amp = np.abs(np.fft.rfft(x))
    s = rng.permutation(x)
    for _ in range(iterations):
        S = np.fft.rfft(s)
        s = np.fft.irfft(amp * np.exp(1j * np.angle(S)), len(x))
        s = sorted_x[np.argsort(np.argsort(s))]
    return s


def scramble(sig: EncodedSignal, seed: int, candidates: int = 50) -> EncodedSignal:
    """Condition C: within each word window every channel is replaced by an IAAFT surrogate of that
    window (independent per channel, so cross-channel structure is also destroyed).  The same
    surrogate is used for every repetition, mirroring the repeated word.  Outside the windows the
    signal stays 0, so timing, level distribution and approximate spectrum are preserved."""
    out = copy.deepcopy(sig)
    t = np.arange(sig.n_frames) / sig.fps
    wins = [(t >= a) & (t < b) for a, b in sig.word_windows]
    achieved = []
    for k, c in enumerate(out.channels):
        v = c.values.copy()
        first = c.values[wins[0]]
        # Short, smooth signals have few dominant Fourier components, so a single surrogate can by chance
        # resemble the original.  Draw ``candidates`` seeded surrogates and keep the least correlated one.
        best, best_r = first, np.inf
        for j in range(candidates):
            s = iaaft(first, (seed * 1000 + k) * 100 + j)
            r = abs(np.corrcoef(first, s)[0, 1]) if np.std(first) > 0 and np.std(s) > 0 else 0.0
            if r < best_r:
                best, best_r = s, r
        achieved.append(float(best_r) if np.isfinite(best_r) else 0.0)
        for w in wins:
            n = int(w.sum())
            v[w] = best[:n] if n <= len(best) else np.pad(best, (0, n - len(best)))
        c.values = v
        c.description = c.description + " [IAAFT-scrambled]"
    out.report = dict(sig.report, control="scrambled (IAAFT per channel within each word window; least-correlated of "
                                          f"{candidates} seeded surrogates)", scramble_seed=seed,
                      scramble_abs_correlation_with_original=achieved)
    return out


def nonspeech_audio(x: np.ndarray, sr: int, seed: int, activity_db: float = -40.0) -> np.ndarray:
    """Condition D source: noise with the word's long-term average spectrum, the word's onset/offset
    and RMS level, and a smooth plateau envelope (50 ms raised-cosine ramps).  It has no syllabic
    envelope, no pitch and no formant transitions."""
    rng = np.random.default_rng(seed)
    n = len(x)
    noise = rng.standard_normal(n)
    X = np.fft.rfft(x.astype(np.float64))
    mag = np.abs(X)
    # smooth the magnitude spectrum (1/3-octave-like moving average) to keep only the coarse LTAS
    k = max(3, len(mag) // 200)
    mag_s = np.convolve(mag, np.ones(k) / k, mode="same")
    shaped = np.fft.irfft(np.fft.rfft(noise) * mag_s / (np.abs(np.fft.rfft(noise)) + 1e-12), n)
    on, off = detect_activity(x, sr, activity_db)
    t = np.arange(n) / sr
    env = np.clip(np.minimum((t - on) / 0.05, (off - t) / 0.05), 0, 1)
    env = 0.5 - 0.5 * np.cos(np.pi * env)
    y = shaped * env
    act = (t >= on) & (t <= off)
    rx = np.sqrt(np.mean(x[act] ** 2)) if act.any() else np.sqrt(np.mean(x ** 2))
    ry = np.sqrt(np.mean(y[act] ** 2)) if act.any() else 1.0
    return (y * (rx / max(ry, 1e-12))).astype(np.float32)


def match_statistics(sig: EncodedSignal, reference: EncodedSignal) -> EncodedSignal:
    """Match each channel's mean and standard deviation within the active span to ``reference``."""
    out = copy.deepcopy(sig)
    m = active_mask(reference)
    for c, r in zip(out.channels, reference.channels):
        v = c.values[m]
        sd = v.std()
        if sd > 0:
            c.values[m] = (v - v.mean()) / sd * r.values[m].std() + r.values[m].mean()
        c.values = np.clip(c.values, -1, 1)
        c.description = c.description + " [non-speech matched]"
    return out
