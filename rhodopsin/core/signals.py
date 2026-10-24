"""Temporal signal generation.

The engine evaluates every oscillator at exact output presentation timestamps.
Phase is obtained by *analytic* integration of the instantaneous-frequency
profile, so phase is continuous across sweeps, frequency steps and glides, and
the result is bit-for-bit reproducible for a given configuration.

    M(t) = A * g(t) * w(p(t))
    p(t) = Phi(tau(t)) + phi0 / 360          (in cycles)
    tau(t) = clock_rate * (t - t_ref) + clock_offset
    Phi(tau) = integral_0^tau f(u) du

where g(t) is the amplitude envelope and w(.) the (optionally band-limited)
unit waveform.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import Oscillator, SafetySettings

TWO_PI = 2.0 * np.pi


# --------------------------------------------------------------------------
# Instantaneous frequency and phase
# --------------------------------------------------------------------------

def _breakpoints(osc: Oscillator) -> list[tuple[float, float]]:
    """Piecewise-linear frequency profile (clock time, Hz) for non-log modes."""
    mode = osc.frequency_mode
    if mode == "fixed":
        return [(0.0, float(osc.frequency))]
    if mode == "linear_sweep":
        t0, t1 = float(osc.sweep_start_time), float(osc.sweep_end_time)
        if t1 <= t0:
            raise ValueError(f"{osc.id}: sweep_end_time must exceed sweep_start_time")
        return [(t0, float(osc.sweep_start_freq)), (t1, float(osc.sweep_end_freq))]
    if mode == "steps":
        pts = [(0.0, float(osc.frequency))]
        prev = float(osc.frequency)
        for t_step, f_step in sorted((float(a), float(b)) for a, b in osc.steps):
            g = max(0.0, float(osc.glide))
            pts.append((t_step, prev))
            pts.append((t_step + g, f_step))
            prev = f_step
        # make times non-decreasing even if glides overlap the next step
        fixed = [pts[0]]
        for t, f in pts[1:]:
            fixed.append((max(t, fixed[-1][0]), f))
        return fixed
    raise ValueError(f"{osc.id}: unknown frequency mode '{mode}'")


def _pwl_cycles(bp: list[tuple[float, float]], tau: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Integrate a piecewise-linear frequency profile analytically.

    Returns (cycles since tau = 0, instantaneous frequency in clock Hz).
    The profile is held constant before the first and after the last point.
    """
    tb = np.array([p[0] for p in bp], dtype=np.float64)
    fb = np.array([p[1] for p in bp], dtype=np.float64)

    def antiderivative(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        out = np.empty_like(x)
        # region before first breakpoint
        before = x <= tb[0]
        out[before] = fb[0] * (x[before] - tb[0])
        # cumulative integral at each breakpoint
        seg = 0.5 * (fb[1:] + fb[:-1]) * np.diff(tb)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        rest = ~before
        if rest.any():
            xr = x[rest]
            k = np.searchsorted(tb, xr, side="right") - 1
            k = np.clip(k, 0, len(tb) - 1)
            last = k >= len(tb) - 1
            res = np.empty_like(xr)
            # beyond last breakpoint: constant final frequency
            res[last] = cum[-1] + fb[-1] * (xr[last] - tb[-1])
            m = ~last
            if m.any():
                kk = k[m]
                dt = xr[m] - tb[kk]
                span = tb[kk + 1] - tb[kk]
                slope = np.where(span > 0, (fb[kk + 1] - fb[kk]) / np.where(span > 0, span, 1.0), 0.0)
                res[m] = cum[kk] + fb[kk] * dt + 0.5 * slope * dt * dt
            out[rest] = res
        return out

    cycles = antiderivative(tau) - antiderivative(np.array([0.0]))[0]
    finst = np.interp(tau, tb, fb) if len(tb) > 1 else np.full_like(tau, fb[0])
    return cycles, finst


def _log_cycles(osc: Oscillator, tau: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    f0, f1 = float(osc.sweep_start_freq), float(osc.sweep_end_freq)
    t0, t1 = float(osc.sweep_start_time), float(osc.sweep_end_time)
    if f0 <= 0 or f1 <= 0:
        raise ValueError(f"{osc.id}: logarithmic sweep frequencies must be > 0")
    if t1 <= t0:
        raise ValueError(f"{osc.id}: sweep_end_time must exceed sweep_start_time")
    T = t1 - t0
    k = f1 / f0
    lnk = np.log(k)

    def F(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        out = np.empty_like(x)
        a = x <= t0
        out[a] = f0 * (x[a] - t0)
        b = (x > t0) & (x < t1)
        if abs(lnk) < 1e-12:
            out[b] = f0 * (x[b] - t0)
            end_val = f0 * T
        else:
            out[b] = f0 * T / lnk * (np.power(k, (x[b] - t0) / T) - 1.0)
            end_val = f0 * T / lnk * (k - 1.0)
        c = x >= t1
        out[c] = end_val + f1 * (x[c] - t1)
        return out

    cycles = F(tau) - F(np.array([0.0]))[0]
    rel = np.clip((tau - t0) / T, 0.0, 1.0)
    finst = f0 * np.power(k, rel)
    return cycles, finst


def clock_time(osc: Oscillator, t: np.ndarray) -> np.ndarray:
    t_ref = float(osc.start_time) if osc.phase_reference == "onset" else 0.0
    return float(osc.clock_rate) * (np.asarray(t, dtype=np.float64) - t_ref) + float(osc.clock_offset)


def phase_and_frequency(osc: Oscillator, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (phase in cycles including phi0, instantaneous frequency in video-time Hz)."""
    tau = clock_time(osc, t)
    if osc.frequency_mode == "log_sweep":
        cyc, f = _log_cycles(osc, tau)
    else:
        cyc, f = _pwl_cycles(_breakpoints(osc), tau)
    return cyc + float(osc.phase_deg) / 360.0, f * float(osc.clock_rate)


def max_frequency(osc: Oscillator, duration: float) -> float:
    """Highest instantaneous fundamental frequency within [0, duration]."""
    t = np.linspace(0.0, max(duration, 1e-6), 4001)
    _, f = phase_and_frequency(osc, t)
    return float(np.max(np.abs(f)))


# --------------------------------------------------------------------------
# Waveforms
# --------------------------------------------------------------------------

def _frac(x: np.ndarray) -> np.ndarray:
    return x - np.floor(x)


def _harmonic_series(osc: Oscillator) -> list[tuple[float, float, float]]:
    """Fourier series (n, amplitude, phase offset in cycles) of the unit waveform, sine basis."""
    wf = osc.waveform
    terms: list[tuple[float, float, float]] = []
    if wf == "triangle":
        for n in range(1, 400, 2):
            terms.append((n, 8.0 / (np.pi ** 2) * ((-1) ** ((n - 1) // 2)) / n ** 2, 0.0))
    elif wf == "square":
        d = float(np.clip(osc.duty, 0.01, 0.99))
        for n in range(1, 400):
            a = 4.0 / (n * np.pi) * np.sin(n * np.pi * d)
            if abs(a) > 1e-12:
                # cos(2 pi n (p - d/2)) == sin(2 pi n (p - d/2) + pi/2)
                terms.append((n, a, -n * d / 2.0 + 0.25))
    elif wf == "sawtooth":
        for n in range(1, 400):
            terms.append((n, -2.0 / np.pi * ((-1) ** n) / n, 0.0))
    elif wf == "composite":
        norm = sum(abs(float(h[1])) for h in osc.harmonics) or 1.0
        for h in osc.harmonics:
            terms.append((float(h[0]), float(h[1]) / norm, float(h[2]) / 360.0))
    else:
        terms.append((1, 1.0, 0.0))
    return terms


def unit_waveform(osc: Oscillator, p: np.ndarray, finst: np.ndarray, nyquist: float | None) -> np.ndarray:
    """Evaluate the unit waveform at phase p (cycles).

    If ``osc.bandlimited`` and a Nyquist frequency is supplied, non-sinusoidal
    waveforms are synthesised additively using only harmonics whose
    instantaneous frequency is below 0.95 x Nyquist, which prevents harmonic
    aliasing.  Band-limited square and sawtooth waves exhibit the Gibbs
    overshoot (about 9%); hard amplitude caps are applied downstream.
    """
    wf = osc.waveform
    if wf == "sine":
        return np.sin(TWO_PI * p)
    if wf == "data":
        raise ValueError("data waveforms are evaluated from samples, not phase")
    if osc.bandlimited and nyquist is not None and wf in ("triangle", "square", "sawtooth", "composite"):
        out = np.zeros_like(p)
        lim = 0.95 * nyquist
        af = np.abs(finst)
        for n, a, ph in _harmonic_series(osc):
            allowed = (n * af) < lim
            if not allowed.any():
                if wf != "composite":
                    break
                continue
            out += np.where(allowed, a * np.sin(TWO_PI * (n * p + ph)), 0.0)
        return out
    if wf == "triangle":
        return 1.0 - 4.0 * np.abs(_frac(p + 0.25) - 0.5)
    if wf == "square":
        d = float(np.clip(osc.duty, 0.01, 0.99))
        return np.where(_frac(p) < d, 1.0, -1.0) - (2.0 * d - 1.0)
    if wf == "sawtooth":
        return 2.0 * _frac(p + 0.5) - 1.0
    if wf == "composite":
        out = np.zeros_like(p)
        for n, a, ph in _harmonic_series(osc):
            out += a * np.sin(TWO_PI * (n * p + ph))
        return out
    raise ValueError(f"{osc.id}: unknown waveform '{wf}'")


def data_waveform(osc: Oscillator, t: np.ndarray) -> np.ndarray:
    """Sampled unit signal: linear interpolation of ``osc.samples`` (rate ``samples_rate``), 0 outside.

    When evaluated at the output frame timestamps of a matching frame rate this returns the
    samples exactly.  Clock rate/offset apply to the sample timeline as to other waveforms.
    """
    s = np.asarray(osc.samples, dtype=np.float64)
    if s.size == 0 or osc.samples_rate <= 0:
        return np.zeros_like(np.asarray(t, dtype=np.float64))
    tau = clock_time(osc, t)
    ts = np.arange(s.size) / float(osc.samples_rate)
    return np.interp(tau, ts, s, left=0.0, right=0.0)


# --------------------------------------------------------------------------
# Envelope
# --------------------------------------------------------------------------

def _fade(x: np.ndarray, shape: str) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    if shape == "cosine":
        return 0.5 - 0.5 * np.cos(np.pi * x)
    return x


def envelope(osc: Oscillator, t: np.ndarray, duration: float | None = None,
             safety: SafetySettings | None = None) -> np.ndarray:
    """Amplitude envelope g(t) in [0, inf): window x fades x keyframe gain."""
    t = np.asarray(t, dtype=np.float64)
    start = float(osc.start_time)
    end = osc.end_time if osc.end_time is not None else (duration if duration is not None else np.inf)
    end = float(end)
    fade_in, fade_out = float(osc.fade_in), float(osc.fade_out)
    if safety is not None and safety.gradual_transitions:
        fade_in = max(fade_in, float(safety.min_fade_s))
        fade_out = max(fade_out, float(safety.min_fade_s)) if np.isfinite(end) else fade_out
    span = end - start
    if np.isfinite(span) and fade_in + fade_out > span > 0:
        scale = span / (fade_in + fade_out)
        fade_in, fade_out = fade_in * scale, fade_out * scale
    g = ((t >= start) & (t <= end)).astype(np.float64)
    if fade_in > 0:
        g *= _fade((t - start) / fade_in, osc.fade_shape)
    if fade_out > 0 and np.isfinite(end):
        g *= _fade((end - t) / fade_out, osc.fade_shape)
    if osc.amplitude_keyframes:
        kf = sorted((float(a), float(b)) for a, b in osc.amplitude_keyframes)
        g *= np.interp(t, [k[0] for k in kf], [k[1] for k in kf])
    return g


# --------------------------------------------------------------------------
# Public evaluation API
# --------------------------------------------------------------------------

@dataclass
class OscillatorSignal:
    osc_id: str
    t: np.ndarray
    value: np.ndarray        # M(t) including amplitude and envelope
    unit: np.ndarray         # w(p(t)) without amplitude/envelope
    gain: np.ndarray         # envelope g(t)
    phase_cycles: np.ndarray
    inst_freq: np.ndarray    # Hz (video time)
    amplitude: float


def evaluate(osc: Oscillator, t: np.ndarray, fps: float | None = None,
             duration: float | None = None, safety: SafetySettings | None = None) -> OscillatorSignal:
    t = np.asarray(t, dtype=np.float64)
    p, f = phase_and_frequency(osc, t)
    nyq = fps / 2.0 if fps else None
    w = data_waveform(osc, t) if osc.waveform == "data" else unit_waveform(osc, p, f, nyq)
    g = envelope(osc, t, duration, safety)
    A = float(osc.amplitude)
    return OscillatorSignal(osc.id, t, A * g * w, w, g, p, f, A)


def sine(A: float, f: float, phi_deg: float, t: np.ndarray) -> np.ndarray:
    """Reference implementation of M(t) = A sin(2 pi f t + phi)."""
    return A * np.sin(TWO_PI * f * np.asarray(t, dtype=np.float64) + np.deg2rad(phi_deg))


def output_timestamps(n_frames: int, fps) -> np.ndarray:
    """Exact CFR presentation timestamps t_n = n / fps (fps may be a Fraction)."""
    from fractions import Fraction
    fr = Fraction(fps)
    n = np.arange(n_frames, dtype=np.float64)
    return n * (fr.denominator / fr.numerator)
