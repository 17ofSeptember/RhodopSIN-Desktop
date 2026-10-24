"""Spectral and time-domain signal analysis.

Conventions
-----------
* Signals are uniformly sampled at fs (the output frame rate).
* Single-sided amplitude spectra are normalised by the window's coherent gain
  so a sinusoid of amplitude A on a bin centre reads A.
* Sinusoid phase follows the engine convention A*sin(2*pi*f*t + phi).
* Frequency estimates are refined by non-linear least squares; their
  uncertainty is the Cramer-Rao lower bound for a single real sinusoid in
  white noise, sigma_f = fs/(2*pi) * sqrt(24 * sigma^2 / (A^2 * N * (N^2 - 1))),
  floored at 1% of the Rayleigh resolution 1/T.  Reported precision never
  exceeds this uncertainty.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import optimize, signal as sps


# --------------------------------------------------------------------------
# Windows and spectra
# --------------------------------------------------------------------------

MAINLOBE_HALF_WIDTH_BINS = {
    "rectangular": 1.0, "hann": 2.0, "hamming": 2.0, "blackman": 3.0,
    "blackmanharris": 4.0, "flattop": 5.0, "kaiser": 3.0,
}


def get_window(name: str, n: int, beta: float = 8.0) -> np.ndarray:
    if name in ("rectangular", "boxcar", "none"):
        return np.ones(n)
    if name == "kaiser":
        return sps.get_window(("kaiser", beta), n, fftbins=False)
    return sps.get_window(name, n, fftbins=False)


@dataclass
class Spectrum:
    freqs: np.ndarray
    amp: np.ndarray            # single-sided amplitude (signal units)
    fs: float
    n: int
    window: str
    bin_spacing: float         # fs / N (before zero padding)
    enbw_hz: float             # equivalent noise bandwidth
    mainlobe_half_width_hz: float

    @property
    def rayleigh_resolution(self) -> float:
        return self.fs / self.n


def amplitude_spectrum(x: np.ndarray, fs: float, window: str = "hann", pad_factor: int = 4,
                       beta: float = 8.0, detrend: bool = True) -> Spectrum:
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n < 4:
        raise ValueError("Signal too short for spectral analysis")
    if detrend:
        x = sps.detrend(x, type="linear")
    w = get_window(window, n, beta)
    cg = w.sum()
    nfft = int(2 ** math.ceil(math.log2(n * max(1, pad_factor))))
    X = np.fft.rfft(x * w, nfft)
    amp = 2.0 * np.abs(X) / cg
    amp[0] /= 2.0
    if nfft % 2 == 0:
        amp[-1] /= 2.0
    freqs = np.fft.rfftfreq(nfft, 1.0 / fs)
    enbw = n * float((w ** 2).sum()) / float(cg ** 2)
    return Spectrum(freqs, amp, fs, n, window, fs / n, enbw * fs / n,
                    MAINLOBE_HALF_WIDTH_BINS.get(window, 2.0) * fs / n)


def find_peak(spec: Spectrum, f_lo: float, f_hi: float) -> tuple[float, float]:
    """Highest spectral peak in [f_lo, f_hi] with parabolic (log-amplitude) interpolation."""
    m = (spec.freqs >= f_lo) & (spec.freqs <= f_hi)
    if not m.any():
        return float("nan"), 0.0
    idx = np.nonzero(m)[0]
    k = idx[np.argmax(spec.amp[idx])]
    if 0 < k < len(spec.amp) - 1:
        a, b, c = np.log(spec.amp[k - 1:k + 2] + 1e-30)
        den = a - 2 * b + c
        p = 0.5 * (a - c) / den if den != 0 else 0.0
        p = float(np.clip(p, -0.5, 0.5))
        df = spec.freqs[1] - spec.freqs[0]
        return float(spec.freqs[k] + p * df), float(np.exp(b - 0.25 * (a - c) * p))
    return float(spec.freqs[k]), float(spec.amp[k])


def noise_floor(spec: Spectrum, exclude: list[float], exclude_halfwidth: float | None = None,
                f_lo: float = 0.0, f_hi: float | None = None) -> float:
    """Robust (median) amplitude noise floor excluding bands around known components."""
    hw = exclude_halfwidth if exclude_halfwidth is not None else 2.0 * spec.mainlobe_half_width_hz
    m = spec.freqs > max(f_lo, 1.5 * spec.mainlobe_half_width_hz)
    if f_hi is not None:
        m &= spec.freqs <= f_hi
    for f in exclude:
        m &= np.abs(spec.freqs - f) > hw
    vals = spec.amp[m]
    return float(np.median(vals)) if vals.size else float("nan")


def spectral_leakage(spec: Spectrum, f_peak: float, band_bins: float = 20.0) -> float:
    """Fraction of power within +/-band_bins of the peak that lies outside the main lobe."""
    hw = spec.mainlobe_half_width_hz
    band = band_bins * spec.bin_spacing
    p = spec.amp ** 2
    inside = np.abs(spec.freqs - f_peak) <= hw
    near = np.abs(spec.freqs - f_peak) <= band
    tot = p[near].sum()
    return float(1.0 - p[inside].sum() / tot) if tot > 0 else float("nan")


def unexpected_peaks(spec: Spectrum, expected: list[float], floor: float, threshold_db: float,
                     max_peaks: int = 10, min_amp: float = 0.0) -> list[dict]:
    if not np.isfinite(floor) or floor <= 0:
        return []
    thr = floor * 10 ** (threshold_db / 20.0)
    hw = 2.0 * spec.mainlobe_half_width_hz
    lowcut = 1.5 * spec.mainlobe_half_width_hz
    peaks, _ = sps.find_peaks(spec.amp, height=max(thr, min_amp))
    out = []
    for k in peaks:
        f = float(spec.freqs[k])
        if f <= lowcut:
            continue
        if any(abs(f - e) <= hw for e in expected):
            continue
        out.append({"frequency_hz": f, "amplitude": float(spec.amp[k]),
                    "above_floor_db": float(20 * np.log10(spec.amp[k] / floor))})
    out.sort(key=lambda d: -d["amplitude"])
    return out[:max_peaks]


def spectrogram(x: np.ndarray, fs: float, seg_seconds: float = 1.0, window: str = "hann"):
    n = len(x)
    nper = int(min(n, max(16, round(seg_seconds * fs))))
    f, t, S = sps.spectrogram(np.asarray(x, float), fs=fs, window=window, nperseg=nper,
                              noverlap=int(nper * 0.75), scaling="spectrum", mode="magnitude",
                              detrend="linear")
    return f, t, S * 2.0  # single-sided amplitude


# --------------------------------------------------------------------------
# Least-squares fitting
# --------------------------------------------------------------------------

def _z(value: float, se: float) -> float:
    """Significance of a fitted magnitude; a zero estimate is never significant."""
    if value <= 1e-15:
        return 0.0
    return value / se if se > 0 else float("inf")


@dataclass
class SineFit:
    frequency: float
    amplitude: float
    phase_deg: float
    amplitude_se: float
    phase_se_deg: float
    z: float


def _design(t: np.ndarray, freqs: list[float], detrend: bool) -> np.ndarray:
    cols = [np.ones_like(t)]
    if detrend:
        tc = t - t.mean()
        cols.append(tc / (np.abs(tc).max() or 1.0))
    for f in freqs:
        cols.append(np.sin(2 * np.pi * f * t))
        cols.append(np.cos(2 * np.pi * f * t))
    return np.column_stack(cols)


def lsq_sines(x: np.ndarray, t: np.ndarray, freqs: list[float], detrend: bool = True):
    """Joint least-squares fit of sinusoids at known frequencies (+ DC [+ linear trend]).

    Returns (list[SineFit], residual, residual_std).
    """
    x = np.asarray(x, float)
    t = np.asarray(t, float)
    X = _design(t, freqs, detrend)
    beta, *_ = np.linalg.lstsq(X, x, rcond=None)
    resid = x - X @ beta
    dof = max(1, len(x) - X.shape[1])
    s2 = float(resid @ resid) / dof
    try:
        cov = s2 * np.linalg.pinv(X.T @ X)
    except np.linalg.LinAlgError:
        cov = np.full((X.shape[1], X.shape[1]), np.nan)
    off = 2 if detrend else 1
    fits = []
    for i, f in enumerate(freqs):
        a, b = beta[off + 2 * i], beta[off + 2 * i + 1]
        A = float(np.hypot(a, b))
        C = cov[off + 2 * i:off + 2 * i + 2, off + 2 * i:off + 2 * i + 2]
        if A > 0:
            ja = np.array([a / A, b / A])
            jp = np.array([-b / A ** 2, a / A ** 2])
            se_a = float(np.sqrt(max(ja @ C @ ja, 0)))
            se_p = float(np.degrees(np.sqrt(max(jp @ C @ jp, 0))))
        else:
            se_a, se_p = float(np.sqrt(max(np.trace(C) / 2, 0))), 180.0
        fits.append(SineFit(f, A, float(np.degrees(np.arctan2(b, a))), se_a, se_p, _z(A, se_a)))
    return fits, resid, float(np.sqrt(s2))


def refine_frequency(x: np.ndarray, t: np.ndarray, f0: float, half_width: float,
                     other: list[float] | None = None, detrend: bool = True) -> float:
    """Non-linear LS frequency estimate in [f0 - hw, f0 + hw]."""
    other = other or []
    lo, hi = max(1e-6, f0 - half_width), f0 + half_width

    def cost(f):
        X = _design(t, [f] + other, detrend)
        beta, *_ = np.linalg.lstsq(X, x, rcond=None)
        r = x - X @ beta
        return float(r @ r)

    # coarse grid then bounded refinement (avoids local minima of the sinc-shaped cost)
    grid = np.linspace(lo, hi, 41)
    costs = [cost(f) for f in grid]
    k = int(np.argmin(costs))
    a, b = grid[max(0, k - 1)], grid[min(len(grid) - 1, k + 1)]
    if b <= a:
        return float(grid[k])
    res = optimize.minimize_scalar(cost, bounds=(a, b), method="bounded", options={"xatol": 1e-9})
    return float(res.x)


def crlb_frequency_std(amplitude: float, noise_std: float, n: int, fs: float) -> float:
    if amplitude <= 0 or n < 3:
        return float("inf")
    var_w = 24.0 * noise_std ** 2 / (amplitude ** 2 * n * (n * n - 1))
    return float(fs / (2 * np.pi) * np.sqrt(var_w))


def format_with_uncertainty(value: float, unc: float, unit: str = "Hz") -> str:
    if not np.isfinite(value):
        return "n/a"
    if not np.isfinite(unc) or unc <= 0:
        return f"{value:.6g} {unit}"
    dec = max(0, int(-math.floor(math.log10(unc))) + 1)
    dec = min(dec, 9)
    return f"{value:.{dec}f} ± {unc:.{dec}f} {unit}"


def round_to_uncertainty(value: float, unc: float) -> float:
    if not (np.isfinite(value) and np.isfinite(unc)) or unc <= 0:
        return value
    dec = max(0, int(-math.floor(math.log10(unc))) + 1)
    return round(value, min(dec, 9))


@dataclass
class TemplateFit:
    name: str
    gain: float          # recovered / template amplitude ratio
    phase_deg: float     # phase lead of recovered relative to template
    gain_se: float
    z: float


def template_fit(x: np.ndarray, templates: dict[str, np.ndarray], detrend: bool = True,
                 quadrature: bool = True) -> tuple[list[TemplateFit], np.ndarray, float]:
    """Regress x on templates and their Hilbert quadratures.

    x ~ c0 + c1*t + sum_k (a_k * s_k + b_k * H(s_k));  gain_k = |a_k + j b_k|,
    phase_k = atan2(-b_k, a_k).  Works for arbitrary waveforms and sweeps.
    """
    x = np.asarray(x, float)
    n = len(x)
    t = np.linspace(-1, 1, n)
    cols = [np.ones(n)]
    if detrend:
        cols.append(t)
    names = list(templates)
    for k in names:
        s = np.asarray(templates[k], float)
        cols.append(s)
        if quadrature:
            cols.append(np.imag(sps.hilbert(s)))
    X = np.column_stack(cols)
    beta, *_ = np.linalg.lstsq(X, x, rcond=None)
    resid = x - X @ beta
    dof = max(1, n - X.shape[1])
    s2 = float(resid @ resid) / dof
    cov = s2 * np.linalg.pinv(X.T @ X)
    off = 2 if detrend else 1
    step = 2 if quadrature else 1
    out = []
    for i, k in enumerate(names):
        j = off + step * i
        a = beta[j]
        b = beta[j + 1] if quadrature else 0.0
        g = float(np.hypot(a, b))
        if quadrature:
            C = cov[j:j + 2, j:j + 2]
            jac = np.array([a / g, b / g]) if g > 0 else np.array([1.0, 0.0])
            se = float(np.sqrt(max(jac @ C @ jac, 0)))
        else:
            se = float(np.sqrt(max(cov[j, j], 0)))
        out.append(TemplateFit(k, g, float(np.degrees(np.arctan2(-b, a))), se, _z(g, se)))
    return out, resid, float(np.sqrt(s2))


def harmonic_amplitudes(x: np.ndarray, t: np.ndarray, f0: float, fs: float, n_harm: int,
                        detrend: bool = True) -> list[dict]:
    """LS amplitudes of harmonics 1..n_harm, each folded to its alias frequency.

    Harmonics whose alias coincides with DC, Nyquist, the fundamental or an
    earlier harmonic are reported as not separable.
    """
    from .sampling import alias_frequency
    nyq = fs / 2
    res = 1.0 / (t[-1] - t[0] + 1.0 / fs)
    rows, freqs, keys = [], [], []
    for h in range(1, n_harm + 1):
        fa = alias_frequency(h * f0, fs)
        clash = fa < 1.5 * res or abs(fa - nyq) < 1.5 * res or any(abs(fa - g) < 1.5 * res for g in freqs)
        rows.append({"harmonic": h, "frequency_hz": h * f0, "alias_hz": fa, "aliased": h * f0 >= nyq,
                     "separable": not clash, "amplitude": None})
        if not clash:
            freqs.append(fa)
            keys.append(h - 1)
    if freqs:
        fits, _, _ = lsq_sines(x, t, freqs, detrend)
        for k, f in zip(keys, fits):
            rows[k]["amplitude"] = f.amplitude
    return rows


def thd(rows: list[dict]) -> float | None:
    fund = rows[0]["amplitude"] if rows else None
    if not fund:
        return None
    hs = [r["amplitude"] for r in rows[1:] if r["amplitude"] is not None]
    if not hs:
        return 0.0
    return float(np.sqrt(np.sum(np.square(hs))) / fund)


def phase_track(x: np.ndarray, t: np.ndarray, f: float, window_s: float | None = None,
                detrend: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Phase (deg) and amplitude of a known-frequency sinusoid in sliding windows."""
    fs = 1.0 / np.median(np.diff(t))
    if window_s is None:
        window_s = max(1.0, 4.0 / f) if f > 0 else 1.0
    L = int(max(8, round(window_s * fs)))
    if L > len(x):
        return np.array([]), np.array([]), np.array([])
    hop = max(1, L // 2)
    centers, phases, amps = [], [], []
    for s in range(0, len(x) - L + 1, hop):
        fits, _, _ = lsq_sines(x[s:s + L], t[s:s + L], [f], detrend)
        centers.append(t[s + L // 2])
        phases.append(fits[0].phase_deg)
        amps.append(fits[0].amplitude)
    return np.array(centers), np.array(phases), np.array(amps)


def circular_std_deg(angles_deg: np.ndarray, weights: np.ndarray | None = None) -> float:
    if len(angles_deg) == 0:
        return float("nan")
    a = np.radians(angles_deg)
    w = np.ones_like(a) if weights is None else np.asarray(weights, float)
    if not np.sum(w) > 0:
        return float("nan")
    R = np.abs(np.sum(w * np.exp(1j * a))) / np.sum(w)
    R = min(max(R, 1e-12), 1.0)
    return float(np.degrees(np.sqrt(-2 * np.log(R))))


def wrap_deg(a: float) -> float:
    return float((a + 180.0) % 360.0 - 180.0)


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, float) - np.mean(a)
    b = np.asarray(b, float) - np.mean(b)
    den = np.sqrt((a @ a) * (b @ b))
    return float(a @ b / den) if den > 0 else float("nan")
