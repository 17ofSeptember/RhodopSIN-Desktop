"""External optical-measurement verification (measurement layer 3).

Import a light-intensity time series recorded from a physical display (e.g. a
photodiode or a luminance meter sampled at a known rate) and compare it with

  layer 1 - the mathematically intended signal, and
  layer 2 - the signal recovered from the encoded video frames.

The digital signals are converted to a continuous-time model of what a display
presents (each frame held for one frame period, i.e. sample-and-hold), then
resampled onto the measurement clock.  The time offset between the recording
and the video timeline is estimated by cross-correlation; frequency content is
compared spectrally.  The three layers are never assumed identical: display
gamma, refresh rate, backlight PWM, response time, sensor bandwidth and
ambient light all alter the optical signal.

CSV format: a header row is optional; the first column is time in seconds and
the second column is intensity (any linear unit).  ',', ';' or tab delimiters
are accepted.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import signal as sps

from . import spectral as sp


@dataclass
class ExternalSeries:
    t: np.ndarray
    y: np.ndarray
    fs: float
    path: str


def load_measurement(path: str | Path) -> ExternalSeries:
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    try:
        dialect = csv.Sniffer().sniff(text[:4096], delimiters=",;\t ")
    except csv.Error:
        dialect = csv.excel
    rows = []
    for r in csv.reader(text.splitlines(), dialect):
        r = [c for c in r if c.strip() != ""]
        if len(r) < 2:
            continue
        try:
            rows.append((float(r[0]), float(r[1])))
        except ValueError:
            continue  # header or comment
    if len(rows) < 16:
        raise ValueError(f"{path}: need at least 16 numeric (time, intensity) rows, found {len(rows)}")
    a = np.array(rows, dtype=np.float64)
    a = a[np.argsort(a[:, 0])]
    t, y = a[:, 0] - a[0, 0], a[:, 1]
    dt = np.diff(t)
    fs = 1.0 / float(np.median(dt))
    if np.max(np.abs(dt - 1 / fs)) > 0.05 / fs:
        # resample irregular recordings onto a uniform grid
        tu = np.arange(0, t[-1], 1 / fs)
        y = np.interp(tu, t, y)
        t = tu
    return ExternalSeries(t, y, fs, str(path))


def hold_resample(times: np.ndarray, values: np.ndarray, fps: float, t_new: np.ndarray) -> np.ndarray:
    """Sample-and-hold model of a display presenting one value per frame."""
    idx = np.clip(np.floor(t_new * fps + 1e-9).astype(int), 0, len(values) - 1)
    v = np.asarray(values, float)
    v = np.where(np.isfinite(v), v, np.nanmean(v) if np.isfinite(v).any() else 0.0)
    return v[idx]


def compare(ext: ExternalSeries, video_times: np.ndarray, intended: np.ndarray, recovered: np.ndarray,
            fps: float, target_freqs: list[float], window: str = "hann", max_lag_s: float = 2.0) -> dict:
    t_end = min(ext.t[-1], video_times[-1] + 1 / fps)
    m = ext.t <= t_end + max_lag_s
    t_e, y_e = ext.t[m], ext.y[m]
    y_rec = hold_resample(video_times, recovered, fps, t_e)
    y_int = hold_resample(video_times, intended, fps, t_e)
    ye = sps.detrend(y_e)
    yr = sps.detrend(y_rec)
    # lag by cross-correlation (positive lag: measurement lags the video)
    xc = sps.correlate(ye, yr, mode="full")
    lags = sps.correlation_lags(len(ye), len(yr), mode="full") / ext.fs
    sel = np.abs(lags) <= max_lag_s
    k = np.argmax(np.abs(xc[sel]))
    lag = float(lags[sel][k])
    shift = int(round(lag * ext.fs))
    if shift >= 0:
        a, b = ye[shift:], yr[: len(ye) - shift]
    else:
        a, b = ye[: len(ye) + shift], yr[-shift:]
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    corr = sp.pearson(a, b)
    gain = float(np.dot(a, b) / np.dot(b, b)) if np.dot(b, b) > 0 else float("nan")
    spec_e = sp.amplitude_spectrum(y_e, ext.fs, window)
    spec_r = sp.amplitude_spectrum(y_rec, ext.fs, window)
    spec_i = sp.amplitude_spectrum(y_int, ext.fs, window)
    res = 1.0 / (ext.t[-1] - ext.t[0])
    comps = []
    for f in target_freqs:
        row = {"target_hz": f}
        for name, s in (("measured", spec_e), ("recovered", spec_r), ("intended", spec_i)):
            fp, ap = sp.find_peak(s, max(0, f - 3 * res), f + 3 * res)
            row[f"{name}_peak_hz"] = fp
            row[f"{name}_amplitude"] = ap
        row["measured_deviation_hz"] = row["measured_peak_hz"] - f if np.isfinite(row["measured_peak_hz"]) else None
        comps.append(row)
    floor = sp.noise_floor(spec_e, target_freqs)
    peaks = sp.unexpected_peaks(spec_e, target_freqs, floor, 12.0, max_peaks=8)
    return {
        "measurement_file": ext.path,
        "measurement_rate_hz": ext.fs,
        "measurement_duration_s": float(ext.t[-1]),
        "estimated_lag_s": lag,
        "correlation_measured_vs_recovered": corr,
        "linear_gain_measured_per_recovered_unit": gain,
        "frequency_comparison": comps,
        "measured_extra_components": peaks,
        "display_model": "sample-and-hold at the video frame rate",
        "layers": ["1: intended (mathematical)", "2: recovered from encoded frames", "3: measured optical output"],
        "caveat": "Optical output depends on display gamma, refresh, PWM, response time, sensor bandwidth and "
                  "ambient light; agreement in frequency does not imply agreement in amplitude or waveform.",
        "series": {"t": t_e, "measured": y_e, "recovered_held": y_rec, "intended_held": y_int},
    }


def simulate_measurement(video_times: np.ndarray, values: np.ndarray, fps: float, rate: float = 1000.0,
                         lag_s: float = 0.05, gain: float = 50.0, noise: float = 0.01,
                         refresh_hz: float | None = None, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic photodiode recording of a display (for tests and demonstrations)."""
    rng = np.random.default_rng(seed)
    T = video_times[-1] + 1 / fps
    t = np.arange(0, T + lag_s, 1 / rate)
    tv = np.clip(t - lag_s, 0, None)
    if refresh_hz:
        tv = np.floor(tv * refresh_hz) / refresh_hz
    y = gain * hold_resample(video_times, values, fps, tv)
    y = y + noise * gain * rng.standard_normal(len(t)) * np.std(values)
    return t, y
