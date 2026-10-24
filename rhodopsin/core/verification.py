"""Signal verification and integrity analysis.

Three measurement layers are compared for every probe P:

    i_P(t)  intended  - read-out of (source + requested delta), before any
                         preservation limit, clipping or quantisation
    a_P(t)  applied   - read-out of the quantised frame sent to the encoder,
                         minus the source read-out
    r_P(t)  recovered - read-out of the decoded export minus the reference
                         decoded at the same timestamp

Each oscillator k has a mathematical signal M_k(t) (recorded independently of
the video).  Its expected contribution to probe P is C[P,k] * M_k(t), where
the coupling C[P,k] is measured empirically during processing by applying
oscillator k alone to sample frames (this captures region overlap, colour
transforms and non-linear targets).  The recovered signal is then regressed
on the expected contributions and their Hilbert quadratures, giving a gain
(1.0 = perfect amplitude) and phase deviation for each oscillator.

Collinear contributions (e.g. identical oscillators on R, G and B read in a
luma probe) cannot be separated; they are merged into one group and the
report says so.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import spectral as sp
from .config import ExperimentProfile, VerificationSettings, target_to_component
from .sampling import alias_frequency
from .signals import OscillatorSignal

INTEGRITY_WEIGHTS = {
    "frequency_fidelity": 0.20,
    "amplitude_fidelity": 0.20,
    "phase_stability": 0.15,
    "waveform_similarity": 0.15,
    "temporal_sampling_validity": 0.10,
    "compression_fidelity": 0.10,
    "frame_timing_consistency": 0.10,
}
INTEGRITY_FORMULAS = {
    "frequency_fidelity": "100 * max(0, 1 - |f_recovered - f_expected| / (1/T))  [sweeps: RMS ridge deviation / STFT resolution; sampled data signals: 100 * max(0, correlation of log amplitude spectra)]",
    "amplitude_fidelity": "100 * max(0, 1 - |g - 1|), g = recovered/intended amplitude ratio",
    "phase_stability": "100 * max(0, 1 - |dphi|/180) * max(0, 1 - sigma_phi/90), sigma_phi = circular std of windowed phase deviation",
    "waveform_similarity": "100 * max(0, pearson(intended_probe, recovered_probe))",
    "temporal_sampling_validity": "100 if fs/f >= 4; 100*(fs/f - 2)/2 if 2 <= fs/f < 4; 0 if aliased; x0.5 if unfiltered harmonics alias",
    "compression_fidelity": "100 * max(0, 1 - rms(recovered - applied) / rms(applied))",
    "frame_timing_consistency": "100 * (1 - (dropped + duplicated + unmatched)/N), x0.5 if max timestamp deviation > half a frame period",
    "aggregate": "sum(w_i * S_i) / sum(w_i) over the measurable dimensions only; not computed when the result is inconclusive",
}

STATUS_TEXT = {
    "VERIFIED": "Modulation recovered from the export within tolerance.",
    "DEGRADED": "Modulation recovered but outside tolerance (see causes).",
    "ALIASED": "Modulation exceeds Nyquist; recovered at its alias frequency.",
    "NOT DETECTED": "Expected modulation is absent although the measurement had sufficient sensitivity.",
    "INCONCLUSIVE": "Modulation cannot be reliably separated from noise/content; no conclusion drawn.",
    "NOT EXPECTED": "Oscillator has no measurable coupling to any probe (e.g. empty region).",
}


def _fill_nans(x: np.ndarray) -> tuple[np.ndarray, int]:
    x = np.asarray(x, float).copy()
    bad = ~np.isfinite(x)
    nb = int(bad.sum())
    if nb and nb < len(x):
        idx = np.arange(len(x))
        x[bad] = np.interp(idx[bad], idx[~bad], x[~bad])
    elif nb == len(x):
        x[:] = 0.0
    return x, nb


def _rms(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.sqrt(np.mean(x ** 2))) if x.size else float("nan")


def _clean(v):
    """JSON-safe conversion (NaN/inf -> None, numpy -> python)."""
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if isinstance(v, (np.floating, float)):
        f = float(v)
        return f if math.isfinite(f) else None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, np.ndarray):
        return _clean(v.tolist())
    return v


@dataclass
class VerificationInputs:
    profile: ExperimentProfile
    fps: float
    times: np.ndarray
    signals: dict                    # osc_id -> OscillatorSignal
    probe_ids: list
    probe_desc: dict                 # probe_id -> description
    probe_component: dict            # probe_id -> component
    intended: np.ndarray             # (n, k)
    applied: np.ndarray              # (n, k)
    recovered: np.ndarray            # (n, k)
    background: np.ndarray           # (n, k)
    coupling: dict                   # (probe_id, osc_id) -> float (signed)
    present: np.ndarray
    timing: dict = field(default_factory=dict)
    sampling: dict = field(default_factory=dict)
    limited: np.ndarray | None = None  # (n, k) after preservation limits, before quantisation


def applied_oscillators(profile: ExperimentProfile) -> list:
    """Oscillators actually applied to the video (none in baseline/control mode)."""
    return [] if profile.baseline_only else profile.enabled_oscillators()


def _templates(inp: VerificationInputs) -> dict[str, np.ndarray]:
    """Expected per-oscillator waveform (additive oscillators, AM by multiply oscillators of the same target)."""
    prof = inp.profile
    oscs = {o.id: o for o in applied_oscillators(prof)}
    out = {}
    for oid, o in oscs.items():
        if o.combine != "add" or oid not in inp.signals:
            continue
        s = inp.signals[oid].value.astype(float).copy()
        for j in oscs.values():
            if j.combine == "multiply" and j.target == o.target and j.id in inp.signals:
                s = s * (1.0 + inp.signals[j.id].value)
        out[oid] = s
    return out


def _groups(expected: dict[str, np.ndarray], thr: float = 0.999) -> list[list[str]]:
    """Group oscillators whose expected contributions are (anti-)collinear."""
    ids = list(expected)
    groups: list[list[str]] = []
    for k in ids:
        placed = False
        for g in groups:
            r = sp.pearson(expected[g[0]], expected[k])
            if np.isfinite(r) and abs(r) >= thr:
                g.append(k)
                placed = True
                break
        if not placed:
            groups.append([k])
    return groups


def _active_window(sig: OscillatorSignal) -> tuple[int, int]:
    g = sig.gain
    if g.max() <= 0:
        return 0, len(g)
    idx = np.nonzero(g >= 0.5 * g.max())[0]
    return int(idx[0]), int(idx[-1]) + 1


def _sampling_score(f: float, fs: float, osc) -> float:
    if f <= 0:
        return 100.0
    spc = fs / f
    if spc < 2.0:
        s = 0.0
    elif spc < 4.0:
        s = 100.0 * (spc - 2.0) / 2.0
    else:
        s = 100.0
    if osc.waveform != "sine" and not osc.bandlimited and 3 * f >= fs / 2:
        s *= 0.5
    return s


def _timing_score(timing: dict, present: np.ndarray) -> float:
    n = len(present)
    bad = timing.get("dropped_frames", 0) + timing.get("duplicated_frames", 0) + int(n - present.sum())
    s = 100.0 * max(0.0, 1.0 - bad / max(n, 1))
    dev = timing.get("max_timestamp_deviation_s") or 0.0
    if dev > 0.5 * timing.get("nominal_period_s", 1.0):
        s *= 0.5
    return s


def _data_signal_analysis(rec: np.ndarray, exp: np.ndarray, fs: float, band: float, vs) -> dict:
    """Timing and spectral-shape fidelity for sampled (data) signals.

    * timing: lag of the cross-correlation peak (parabolic sub-frame interpolation), frames
    * spectral correlation: Pearson correlation of log amplitude spectra over 0 < f <= band
    * coherence: mean magnitude-squared coherence over 0 < f <= band
    The frequency-fidelity score for data signals is 100 * max(0, spectral correlation).
    """
    from scipy import signal as sps_
    r = np.asarray(rec, float) - np.mean(rec)
    e = np.asarray(exp, float) - np.mean(exp)
    out: dict = {"requested_frequency_hz": f"sampled signal (band <= {band:.3g} Hz)", "aliased": False,
                 "phase_track_std_deg": None}
    if not np.any(e) or not np.any(r):
        out.update(timing_lag_frames=None, spectral_correlation=None, coherence_mean=None, frequency_fidelity=None)
        return out
    xc = sps_.correlate(r, e, mode="full")
    lags = np.arange(-len(e) + 1, len(r))
    k = int(np.argmax(xc))
    lag = float(lags[k])
    if 0 < k < len(xc) - 1:
        a, b, c = xc[k - 1], xc[k], xc[k + 1]
        den = a - 2 * b + c
        if den != 0:
            lag += float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))
    sr_ = sp.amplitude_spectrum(r, fs, vs.window, beta=vs.kaiser_beta, detrend=False)
    se_ = sp.amplitude_spectrum(e, fs, vs.window, beta=vs.kaiser_beta, detrend=False)
    m = (sr_.freqs > 0) & (sr_.freqs <= band)
    floor = 1e-12
    spec_corr = sp.pearson(np.log10(sr_.amp[m] + floor), np.log10(se_.amp[m] + floor)) if m.sum() > 3 else None
    nper = int(min(len(r), max(16, round(2 * fs))))
    f_c, coh = sps_.coherence(r, e, fs=fs, nperseg=nper)
    mc = (f_c > 0) & (f_c <= band)
    out.update(
        timing_lag_frames=lag,
        timing_lag_s=lag / fs,
        spectral_correlation=spec_corr,
        coherence_mean=float(np.mean(coh[mc])) if mc.any() else None,
        frequency_fidelity=100 * max(0.0, spec_corr) if spec_corr is not None and np.isfinite(spec_corr) else None,
    )
    return out


def aggregate_score(scores: dict) -> float | None:
    num = den = 0.0
    for k, w in INTEGRITY_WEIGHTS.items():
        v = scores.get(k)
        if v is not None and np.isfinite(v):
            num += w * v
            den += w
    return num / den if den > 0 else None


def verify(inp: VerificationInputs) -> dict:
    vs: VerificationSettings = inp.profile.verification
    fs = float(inp.fps)
    n = len(inp.times)
    t = inp.times
    T = n / fs
    templates = _templates(inp)
    oscs = {o.id: o for o in applied_oscillators(inp.profile)}
    timing_score = _timing_score(inp.timing, inp.present)
    present_frac = float(inp.present.mean()) if n else 0.0
    anomalies: list[str] = []
    if present_frac < 1.0:
        anomalies.append(f"{(1 - present_frac) * 100:.1f}% of frames could not be matched between export and reference.")
    if inp.timing and not inp.timing.get("frame_count_match", True):
        anomalies.append(f"Exported frame count {inp.timing.get('frames_found')} != expected {inp.timing.get('frames_expected')}.")

    probe_results = []
    osc_results: dict[str, dict] = {}

    for pi, pid in enumerate(inp.probe_ids):
        i_P, _ = _fill_nans(inp.intended[:, pi])
        a_P, _ = _fill_nans(inp.applied[:, pi])
        l_P = _fill_nans(inp.limited[:, pi])[0] if inp.limited is not None else None
        r_P, n_missing = _fill_nans(inp.recovered[:, pi])
        b_P, _ = _fill_nans(inp.background[:, pi])
        pres = {
            "id": pid,
            "description": inp.probe_desc.get(pid, pid),
            "component": inp.probe_component.get(pid, ""),
            "intended_rms": _rms(i_P - i_P.mean()),
            "applied_rms": _rms(a_P - a_P.mean()),
            "recovered_rms": _rms(r_P - r_P.mean()),
            "frames_unavailable": n_missing,
            "mean_offset_recovered_minus_intended": float(np.mean(r_P - i_P)),
        }
        resid = (r_P - i_P) - np.mean(r_P - i_P)
        pres["residual_rms"] = _rms(resid)
        pres["residual_rms_normalised"] = pres["residual_rms"] / pres["intended_rms"] if pres["intended_rms"] > 0 else None
        pres["correlation_intended_recovered"] = sp.pearson(i_P, r_P) if pres["intended_rms"] > 0 else None
        pres["correlation_applied_recovered"] = sp.pearson(a_P, r_P) if pres["applied_rms"] > 0 else None
        ra = (r_P - a_P) - np.mean(r_P - a_P)
        pres["compression_deviation_rms"] = _rms(ra)
        pres["compression_deviation_normalised"] = _rms(ra) / pres["applied_rms"] if pres["applied_rms"] > 0 else None
        ai = (a_P - i_P) - np.mean(a_P - i_P)
        pres["preservation_deviation_normalised"] = _rms(ai) / pres["intended_rms"] if pres["intended_rms"] > 0 else None

        # expected contributions in this probe
        expected = {}
        for oid, tpl in templates.items():
            c = inp.coupling.get((pid, oid), 0.0)
            amp = abs(c) * oscs[oid].amplitude
            if amp > 1e-9:
                expected[oid] = c * tpl
        if expected:
            max_amp = max(abs(inp.coupling[(pid, k)]) * oscs[k].amplitude for k in expected)
            expected = {k: v for k, v in expected.items()
                        if abs(inp.coupling[(pid, k)]) * oscs[k].amplitude >= 0.02 * max_amp}
        lin_sum = sum(expected.values()) if expected else np.zeros(n)
        pres["coupling_linearisation_error"] = (_rms(i_P - i_P.mean() - (lin_sum - np.mean(lin_sum))) / pres["intended_rms"]
                                                if pres["intended_rms"] > 0 else None)
        pres["expected_oscillators"] = sorted(expected)

        # spectrum of recovered
        spec = sp.amplitude_spectrum(r_P, fs, vs.window, beta=vs.kaiser_beta, detrend=vs.detrend)
        exp_freqs: list[float] = []
        for oid in expected:
            o = oscs[oid]
            if o.waveform == "data":
                # a sampled feature signal occupies the whole band below its limit
                exp_freqs += list(np.linspace(0.0, min(o.frequency, fs / 2), 200))
            elif o.frequency_mode == "fixed":
                f0 = o.frequency * o.clock_rate
                for h in range(1, vs.harmonics + 1):
                    exp_freqs.append(alias_frequency(h * f0, fs))
                for j in oscs.values():
                    if j.combine == "multiply" and j.target == o.target and j.frequency_mode == "fixed":
                        fm = j.frequency * j.clock_rate
                        exp_freqs += [alias_frequency(f0 + fm, fs), alias_frequency(abs(f0 - fm), fs)]
            else:
                sig = inp.signals[oid]
                exp_freqs += [alias_frequency(f, fs) for f in np.linspace(sig.inst_freq.min(), sig.inst_freq.max(), 50)]
        floor = sp.noise_floor(spec, exp_freqs)
        pres["noise_floor_amplitude"] = floor
        pres["frequency_resolution_hz"] = spec.rayleigh_resolution
        pres["window"] = vs.window
        pres["enbw_hz"] = spec.enbw_hz
        unexpected = sp.unexpected_peaks(spec, exp_freqs, floor, vs.unexpected_peak_db,
                                         min_amp=0.25 / 255.0 / np.sqrt(max(n, 1)))
        if unexpected:
            # attribute each component to the first layer in which it appears
            ispec = sp.amplitude_spectrum(i_P, fs, vs.window, beta=vs.kaiser_beta, detrend=vs.detrend)
            aspec = sp.amplitude_spectrum(a_P, fs, vs.window, beta=vs.kaiser_beta, detrend=vs.detrend)
            for u in unexpected:
                k = int(np.argmin(np.abs(spec.freqs - u["frequency_hz"])))
                ai, aa = float(ispec.amp[k]), float(aspec.amp[k])
                u["amplitude_in_intended"] = ai
                u["amplitude_in_applied"] = aa
                if ai >= 0.5 * u["amplitude"]:
                    u["origin"] = "intended signal"
                elif aa >= 0.5 * u["amplitude"]:
                    u["origin"] = "preservation limiting or quantisation (pre-encode)"
                else:
                    u["origin"] = "encoding/decoding"
            # components already present in the intended signal (e.g. envelope sidebands of fades)
            # are part of the design, not anomalies; keep them separately for transparency
            pres["intended_spectral_features"] = [u for u in unexpected if u["origin"] == "intended signal"]
            unexpected = [u for u in unexpected if u["origin"] != "intended signal"]
        pres["unexpected_components"] = unexpected
        bspec = sp.amplitude_spectrum(b_P, fs, vs.window, beta=vs.kaiser_beta, detrend=True)

        # regression of recovered / applied on expected contributions
        groups = _groups(expected) if expected else []
        tpl_g = {"+".join(g): sum(expected[k] for k in g) for g in groups}
        fits_r = fits_a = None
        if tpl_g:
            fits_r, _, res_std = sp.template_fit(r_P, tpl_g, detrend=vs.detrend)
            fits_a, _, _ = sp.template_fit(a_P, tpl_g, detrend=vs.detrend)
            fits_l = sp.template_fit(l_P, tpl_g, detrend=vs.detrend)[0] if l_P is not None else None
            sig_fit = sum(f.gain * _rms(tpl_g[f.name]) for f in fits_r)
            pres["snr_db"] = 20 * np.log10(sig_fit / res_std) if res_std > 0 and sig_fit > 0 else None
        else:
            pres["snr_db"] = None

        # leakage of non-expected oscillators into this probe (crosstalk)
        crosstalk = []
        others = {k: v for k, v in templates.items() if k not in expected and np.any(v)}
        if others:
            og = _groups(others)
            otpl = {"+".join(g): sum(others[k] for k in g) for g in og}
            all_t = dict(tpl_g)
            all_t.update({f"x:{k}": v for k, v in otpl.items()})
            fits_x, _, _ = sp.template_fit(r_P, all_t, detrend=vs.detrend)
            for f in fits_x:
                if not f.name.startswith("x:"):
                    continue
                if f.z >= vs.detection_z:
                    ids = f.name[2:].split("+")
                    crosstalk.append({"oscillators": ids, "amplitude": f.gain * oscs[ids[0]].amplitude,
                                      "relative_to_oscillator_amplitude": f.gain, "z": f.z})
        pres["crosstalk"] = crosstalk
        if crosstalk:
            for c in crosstalk:
                anomalies.append(f"Probe {pid}: unexpected leakage of {'+'.join(c['oscillators'])} "
                                 f"(amplitude {c['amplitude']:.3g}, {c['relative_to_oscillator_amplitude']:.1%} of oscillator amplitude).")
        if unexpected:
            pres_str = ", ".join(f"{u['frequency_hz']:.3f} Hz (+{u['above_floor_db']:.0f} dB, {u['origin']})"
                                 for u in unexpected[:4])
            if expected or pres["recovered_rms"] > 0:
                anomalies.append(f"Probe {pid}: unexpected spectral components at {pres_str}.")

        # per-group oscillator analysis
        group_rows = []
        for gi, g in enumerate(groups):
            name = "+".join(g)
            fr = fits_r[gi]
            fa = fits_a[gi]
            row = {
                "oscillators": g,
                "separable": len(g) == 1,
                "expected_amplitude": float(np.max(np.abs(tpl_g[name]))),
                "gain_recovered_vs_intended": fr.gain,
                "gain_se": fr.gain_se,
                "z": fr.z,
                "phase_deviation_deg": sp.wrap_deg(fr.phase_deg),
                "phase_se_deg": float(np.degrees(fr.gain_se / fr.gain)) if fr.gain > 0 else None,
                "gain_applied_vs_intended": fa.gain,
                "phase_applied_deg": sp.wrap_deg(fa.phase_deg),
                "gain_recovered_vs_applied": fr.gain / fa.gain if fa.gain > 0 else None,
                "gain_limited_vs_intended": fits_l[gi].gain if fits_l is not None else None,
                "gain_quantised_vs_limited": (fa.gain / fits_l[gi].gain if fits_l is not None and fits_l[gi].gain > 0
                                              else None),
            }
            o = oscs[g[0]]
            sig = inp.signals[g[0]]
            s0, s1 = _active_window(sig)
            row["analysis_window_s"] = [float(t[s0]), float(t[min(s1, n) - 1])]
            seg_r, seg_i, seg_b, seg_t = r_P[s0:s1], i_P[s0:s1], b_P[s0:s1], t[s0:s1]
            Tw = len(seg_r) / fs
            row["frequency_resolution_hz"] = 1.0 / Tw if Tw > 0 else None
            f_nom = o.frequency * o.clock_rate if o.frequency_mode == "fixed" else None
            if o.waveform == "data" and len(seg_r) >= 16:
                row.update(_data_signal_analysis(seg_r, tpl_g[name][s0:s1], fs, min(o.frequency, fs / 2), vs))
            elif o.frequency_mode == "fixed" and len(seg_r) >= 8:
                f_exp = alias_frequency(f_nom, fs)
                row["requested_frequency_hz"] = f_nom
                row["expected_sampled_frequency_hz"] = f_exp
                row["aliased"] = f_nom >= fs / 2
                res = 1.0 / Tw
                if 0 < f_exp < fs / 2:
                    others_f = [alias_frequency(oscs[k].frequency * oscs[k].clock_rate, fs)
                                for k in expected if k not in g and oscs[k].frequency_mode == "fixed"]
                    others_f = [x for x in others_f if abs(x - f_exp) > 2 * res and 0 < x < fs / 2]
                    f_hat = sp.refine_frequency(seg_r, seg_t, f_exp, 1.5 * res, others_f, vs.detrend)
                    fits, _, rstd = sp.lsq_sines(seg_r, seg_t, [f_hat] + others_f, vs.detrend)
                    A_hat = fits[0].amplitude
                    unc = max(sp.crlb_frequency_std(A_hat, rstd, len(seg_r), fs), 0.01 * res)
                    row["recovered_frequency_hz"] = sp.round_to_uncertainty(f_hat, unc)
                    row["frequency_uncertainty_hz"] = unc
                    row["recovered_frequency_text"] = sp.format_with_uncertainty(f_hat, unc)
                    row["frequency_deviation_hz"] = sp.round_to_uncertainty(f_hat - f_exp, unc)
                    row["recovered_amplitude_sine_fit"] = A_hat
                    wspec = sp.amplitude_spectrum(seg_r, fs, vs.window, beta=vs.kaiser_beta, detrend=vs.detrend)
                    fpk, apk = sp.find_peak(wspec, max(0, f_exp - 3 * res), f_exp + 3 * res)
                    row["spectral_peak_hz"] = fpk
                    row["spectral_peak_amplitude"] = apk
                    row["spectral_leakage"] = sp.spectral_leakage(wspec, fpk) if np.isfinite(fpk) else None
                    row["scalloping_offset_bins"] = float(((f_exp / wspec.bin_spacing) + 0.5) % 1.0 - 0.5)
                    bspec_w = sp.amplitude_spectrum(seg_b, fs, vs.window, beta=vs.kaiser_beta, detrend=True)
                    bk = np.argmin(np.abs(bspec_w.freqs - f_exp))
                    lo, hi = max(0, bk - 2), bk + 3
                    b_amp = float(np.max(bspec_w.amp[lo:hi]))
                    row["background_amplitude_at_target"] = b_amp
                    row["signal_to_background_db"] = 20 * np.log10(A_hat / b_amp) if b_amp > 0 and A_hat > 0 else None
                    wfloor = sp.noise_floor(wspec, [f_exp] + others_f)
                    row["signal_to_noise_floor_db"] = 20 * np.log10(A_hat / wfloor) if wfloor and wfloor > 0 and A_hat > 0 else None
                    hr = sp.harmonic_amplitudes(seg_r, seg_t, f_exp if not row["aliased"] else f_nom, fs, vs.harmonics, vs.detrend)
                    hi_ = sp.harmonic_amplitudes(seg_i, seg_t, f_exp if not row["aliased"] else f_nom, fs, vs.harmonics, vs.detrend)
                    row["harmonics_recovered"] = hr
                    row["thd_recovered"] = sp.thd(hr)
                    row["thd_intended"] = sp.thd(hi_)
                    if row["thd_recovered"] is not None and row["thd_intended"] is not None:
                        row["harmonic_distortion_added"] = row["thd_recovered"] - row["thd_intended"]
                    # phase stability (windowed phase of recovered minus intended)
                    c_r, ph_r, amp_r = sp.phase_track(seg_r, seg_t, f_exp, detrend=vs.detrend)
                    c_i, ph_i, _ = sp.phase_track(seg_i, seg_t, f_exp, detrend=vs.detrend)
                    if len(ph_r) >= 2 and len(ph_r) == len(ph_i):
                        dph = np.array([sp.wrap_deg(a - b) for a, b in zip(ph_r, ph_i)])
                        row["phase_track_std_deg"] = sp.circular_std_deg(dph, amp_r)
                        row["phase_track"] = {"t": c_r, "deviation_deg": dph}
                    else:
                        row["phase_track_std_deg"] = None
                    row["frequency_fidelity"] = 100 * max(0.0, 1 - abs(f_hat - f_exp) / res)
                else:
                    row["recovered_frequency_hz"] = None
                    row["frequency_fidelity"] = None
                    row["note"] = "Expected sampled frequency is 0 Hz or exactly Nyquist; frequency not measurable."
            elif o.frequency_mode != "fixed" and len(seg_r) >= 16:
                ff, tt, S = sp.spectrogram(seg_r, fs, seg_seconds=max(0.5, min(2.0, Tw / 8)))
                f_exp_t = np.interp(tt + seg_t[0], t, np.array([alias_frequency(x, fs) for x in sig.inst_freq]))
                df = ff[1] - ff[0] if len(ff) > 1 else 1.0
                ridge = []
                for j in range(S.shape[1]):
                    m = np.abs(ff - f_exp_t[j]) <= 3 * df
                    ridge.append(ff[m][np.argmax(S[m, j])] if m.any() else np.nan)
                ridge = np.array(ridge)
                dev = ridge - f_exp_t
                rmsdev = float(np.sqrt(np.nanmean(dev ** 2))) if np.isfinite(dev).any() else None
                row["requested_frequency_hz"] = f"{sig.inst_freq.min():.4g}-{sig.inst_freq.max():.4g} ({o.frequency_mode})"
                row["aliased"] = bool(sig.inst_freq.max() >= fs / 2)
                row["ridge_rms_deviation_hz"] = rmsdev
                row["stft_resolution_hz"] = df
                row["frequency_fidelity"] = 100 * max(0.0, 1 - rmsdev / df) if rmsdev is not None else None
                row["phase_track_std_deg"] = None
            else:
                row["aliased"] = False
                row["frequency_fidelity"] = None
                row["phase_track_std_deg"] = None

            # status
            exp_amp_ok = row["expected_amplitude"] > 0
            detected = fr.z >= vs.detection_z
            min_detectable_gain = vs.detection_z * fr.gain_se
            causes = []
            if not exp_amp_ok:
                status = "NOT EXPECTED"
            elif present_frac < 0.5:
                status = "INCONCLUSIVE"
                causes.append("fewer than half of the frames could be matched")
            elif not detected:
                status = "NOT DETECTED" if min_detectable_gain < 0.33 else "INCONCLUSIVE"
                causes.append(f"template-fit z = {fr.z:.2f} < {vs.detection_z:g}; minimum detectable amplitude "
                              f"~{min_detectable_gain:.2f} x expected")
            else:
                amp_err = fr.gain - 1.0
                ph = abs(row["phase_deviation_deg"])
                fdev_ok = True
                if row.get("timing_lag_frames") is not None:
                    fdev_ok = abs(row["timing_lag_frames"]) <= 0.5
                if row.get("frequency_deviation_hz") is not None:
                    fdev_ok = abs(row["frequency_deviation_hz"]) <= max(3 * row["frequency_uncertainty_hz"],
                                                                        0.1 * row["frequency_resolution_hz"])
                if row.get("aliased"):
                    status = "ALIASED"
                    causes.append(f"requested frequency exceeds Nyquist ({fs / 2:g} Hz)")
                elif abs(amp_err) <= vs.amplitude_tolerance and ph <= vs.phase_tolerance_deg and fdev_ok:
                    status = "VERIFIED"
                else:
                    status = "DEGRADED"
                if abs(amp_err) > vs.amplitude_tolerance:
                    causes.append(f"amplitude error {amp_err:+.1%}")
                    gl, gq = row["gain_limited_vs_intended"], row["gain_quantised_vs_limited"]
                    if gl is not None and gq is not None:
                        if abs(gl - 1.0) > vs.amplitude_tolerance:
                            causes.append(f"preservation/safety limits applied gain {gl:.3f}")
                        if abs(gq - 1.0) > vs.amplitude_tolerance:
                            causes.append(f"quantisation to the output bit depth changed amplitude by {gq - 1:+.1%} "
                                          f"(consider 16-bit processing or TPDF dither)")
                    elif abs(fa.gain - 1.0) > vs.amplitude_tolerance:
                        causes.append(f"preservation/safety limits applied gain {fa.gain:.3f} before encoding")
                    if row["gain_recovered_vs_applied"] is not None and abs(row["gain_recovered_vs_applied"] - 1) > vs.amplitude_tolerance:
                        causes.append(f"encoding changed amplitude by {row['gain_recovered_vs_applied'] - 1:+.1%}")
                if ph > vs.phase_tolerance_deg:
                    causes.append(f"phase deviation {row['phase_deviation_deg']:+.1f} deg")
                if not fdev_ok:
                    if row.get("timing_lag_frames") is not None:
                        causes.append(f"timing offset {row['timing_lag_frames']:+.2f} frames")
                    else:
                        causes.append(f"frequency deviation {row.get('frequency_deviation_hz')} Hz")
            row["status"] = status
            row["status_text"] = STATUS_TEXT[status]
            row["causes"] = causes
            row["amplitude_error"] = fr.gain - 1.0
            row["recovered_amplitude"] = fr.gain * row["expected_amplitude"]

            # integrity scores
            scores = {
                "frequency_fidelity": row.get("frequency_fidelity"),
                "amplitude_fidelity": 100 * max(0.0, 1 - abs(fr.gain - 1.0)),
                "phase_stability": None,
                "waveform_similarity": 100 * max(0.0, pres["correlation_intended_recovered"] or 0.0),
                "temporal_sampling_validity": _sampling_score(sig.inst_freq.max(), fs, o),
                "compression_fidelity": (100 * max(0.0, 1 - pres["compression_deviation_normalised"])
                                         if pres["compression_deviation_normalised"] is not None else None),
                "frame_timing_consistency": timing_score,
            }
            ps = row.get("phase_track_std_deg")
            scores["phase_stability"] = 100 * max(0.0, 1 - abs(row["phase_deviation_deg"]) / 180) * \
                (max(0.0, 1 - ps / 90) if ps is not None else 1.0)
            if status in ("INCONCLUSIVE", "NOT EXPECTED"):
                row["integrity"] = {k: None for k in scores}
                row["integrity_aggregate"] = None
            elif status == "NOT DETECTED":
                row["integrity"] = {**{k: 0.0 for k in scores}, "temporal_sampling_validity": scores["temporal_sampling_validity"],
                                    "frame_timing_consistency": timing_score}
                row["integrity_aggregate"] = aggregate_score(row["integrity"])
            else:
                row["integrity"] = scores
                row["integrity_aggregate"] = aggregate_score(scores)
            group_rows.append(row)
            for oid in g:
                prim = f"{target_to_component(oscs[oid].target)}@{oscs[oid].region}"
                if pid == prim or oid not in osc_results:
                    osc_results[oid] = {"oscillator": oid, "probe": pid, **row}
        pres["groups"] = group_rows
        if not expected:
            # control / unexpected-only probe: verify absence of modulation
            thr = vs.unexpected_peak_db
            pres["absence_check"] = {
                "recovered_rms": pres["recovered_rms"],
                "max_abs_recovered": float(np.nanmax(np.abs(r_P - np.mean(r_P)))) if n else None,
                "peaks_above_floor": len(unexpected),
                "threshold_db": thr,
                "result": "NO MODULATION DETECTED" if not unexpected and not crosstalk else "UNEXPECTED SIGNAL PRESENT",
            }
        probe_results.append(pres)

    for oid, o in oscs.items():
        if oid not in osc_results and o.combine == "add":
            osc_results[oid] = {"oscillator": oid, "probe": None, "status": "NOT EXPECTED",
                                "status_text": STATUS_TEXT["NOT EXPECTED"], "causes": ["no coupling to any probe"],
                                "integrity": {}, "integrity_aggregate": None}
        elif o.combine == "multiply" and oid not in osc_results:
            osc_results[oid] = {"oscillator": oid, "probe": None, "status": "INCLUDED IN CARRIER",
                                "status_text": "Multiplicative oscillator; verified through the AM template of its carrier(s).",
                                "causes": [], "integrity": {}, "integrity_aggregate": None}
        osc_results[oid]["requested"] = {
            "target": o.target, "region": o.region, "waveform": o.waveform, "frequency_mode": o.frequency_mode,
            "frequency_hz": o.frequency, "amplitude": o.amplitude, "phase_deg": o.phase_deg, "combine": o.combine,
        }

    statuses = [r["status"] for r in osc_results.values()]
    if not oscs:
        overall = "CONTROL - " + ("NO MODULATION DETECTED" if all(
            p.get("absence_check", {}).get("result") == "NO MODULATION DETECTED" for p in probe_results)
            else "UNEXPECTED SIGNAL PRESENT")
    elif all(st in ("NOT EXPECTED", "INCLUDED IN CARRIER") for st in statuses):
        overall = "INCONCLUSIVE"
    elif "NOT DETECTED" in statuses:
        overall = "FAILED"
    elif "INCONCLUSIVE" in statuses:
        overall = "INCONCLUSIVE"
    elif "DEGRADED" in statuses or "ALIASED" in statuses:
        overall = "DEGRADED"
    else:
        overall = "VERIFIED"
    aggs = [r["integrity_aggregate"] for r in osc_results.values() if r.get("integrity_aggregate") is not None]
    return _clean({
        "overall_status": overall,
        "oscillators": list(osc_results.values()),
        "probes": probe_results,
        "anomalies": anomalies,
        "frame_timing_score": timing_score,
        "integrity_weights": INTEGRITY_WEIGHTS,
        "integrity_formulas": INTEGRITY_FORMULAS,
        "integrity_aggregate_mean": float(np.mean(aggs)) if aggs else None,
        "status_definitions": STATUS_TEXT,
        "settings": {
            "window": vs.window, "detrend": vs.detrend, "detection_z": vs.detection_z,
            "amplitude_tolerance": vs.amplitude_tolerance, "phase_tolerance_deg": vs.phase_tolerance_deg,
            "unexpected_peak_db": vs.unexpected_peak_db, "reference": vs.reference,
        },
        "duration_s": T,
        "fps": fs,
    })
