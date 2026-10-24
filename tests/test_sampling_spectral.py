"""Sampling validation and spectral-analysis primitives."""

import numpy as np

from rhodopsin.core import spectral as sp
from rhodopsin.core.config import ExperimentProfile, Oscillator
from rhodopsin.core.sampling import alias_frequency, analyze, recommend_rates


def test_alias_frequency():
    assert alias_frequency(40, 60) == 20
    assert alias_frequency(25, 30) == 5
    assert alias_frequency(10, 60) == 10


def test_40hz_at_60fps_is_flagged_with_alias_and_recommendations():
    p = ExperimentProfile(oscillators=[Oscillator(frequency=40.0)])
    rep = analyze(p, 60, 10.0)
    assert rep.has_errors
    assert any("alias to 20 Hz" in m.text for m in rep.messages)
    fps = [r["fps"] for r in rep.recommendations if r["quality"] == "good"]
    assert 240 in fps and 60 not in fps


def test_nyquist_exact_and_near_nyquist_warnings():
    p = ExperimentProfile(oscillators=[Oscillator(frequency=30.0)])
    assert any("equals the Nyquist" in m.text for m in analyze(p, 60, 10).messages)
    p = ExperimentProfile(oscillators=[Oscillator(frequency=25.0)])
    msgs = analyze(p, 60, 10).messages
    assert not any(m.severity == "error" for m in msgs)
    assert any("samples per cycle" in m.text for m in msgs)


def test_display_refresh_is_not_video_fps():
    p = ExperimentProfile(oscillators=[Oscillator(frequency=40.0)])
    p.timeline.display_refresh_hz = 60
    msgs = analyze(p, 120, 10).messages
    assert any("does not raise the display refresh" in m.text for m in msgs)
    assert any("drop frames" in m.text for m in msgs)


def test_sweep_crossing_nyquist_and_unbandlimited_harmonics():
    p = ExperimentProfile(oscillators=[Oscillator(frequency_mode="linear_sweep", sweep_start_freq=5,
                                                  sweep_end_freq=50, sweep_start_time=0, sweep_end_time=10)])
    assert analyze(p, 60, 10).has_errors
    p = ExperimentProfile(oscillators=[Oscillator(waveform="square", frequency=12, bandlimited=False)])
    assert any("harmonics above Nyquist" in m.text for m in analyze(p, 60, 10).messages)


def test_recommend_rates_prefers_display_compatible():
    r = recommend_rates(10.0, 60.0)
    assert r[0]["display_compatible"] and r[0]["samples_per_cycle"] >= 4


def test_spectrum_amplitude_calibration_and_peak_interpolation():
    fs, n = 60.0, 600
    t = np.arange(n) / fs
    x = 0.01 * np.sin(2 * np.pi * 7.33 * t)
    for w in ("hann", "blackmanharris", "flattop", "rectangular"):
        s = sp.amplitude_spectrum(x, fs, w, pad_factor=16)
        f, a = sp.find_peak(s, 6, 9)
        if w != "flattop":  # flat-top trades frequency localisation for amplitude accuracy
            assert abs(f - 7.33) < 0.02
        tol = 0.02 if w == "flattop" else 0.2
        assert abs(a - 0.01) / 0.01 < tol


def test_lsq_phase_and_crlb():
    fs, n = 60.0, 1200
    t = np.arange(n) / fs
    rng = np.random.default_rng(1)
    x = 0.5 * np.sin(2 * np.pi * 3.0 * t + np.deg2rad(40)) + 0.05 * rng.standard_normal(n)
    fits, _, s = sp.lsq_sines(x, t, [3.0])
    assert abs(fits[0].phase_deg - 40) < 2 and abs(fits[0].amplitude - 0.5) < 0.01
    f_hat = sp.refine_frequency(x, t, 3.0, 0.05)
    crlb = sp.crlb_frequency_std(0.5, s, n, fs)
    assert abs(f_hat - 3.0) < 5 * crlb


def test_template_fit_gain_and_phase():
    t = np.linspace(0, 10, 600)
    tpl = np.sin(2 * np.pi * 2 * t)
    x = 0.8 * np.sin(2 * np.pi * 2 * t + np.deg2rad(25))
    fits, _, _ = sp.template_fit(x, {"a": tpl})
    assert abs(fits[0].gain - 0.8) < 0.01 and abs(fits[0].phase_deg - 25) < 1.5


def test_harmonics_and_thd_of_square():
    fs, n = 120.0, 1200
    t = np.arange(n) / fs
    x = sum(4 / (np.pi * k) * np.sin(2 * np.pi * 3 * k * t) for k in (1, 3, 5))
    rows = sp.harmonic_amplitudes(x, t, 3.0, fs, 5)
    assert abs(rows[2]["amplitude"] - 4 / (3 * np.pi)) < 1e-6
    assert rows[1]["amplitude"] < 1e-9
    assert abs(sp.thd(rows) - np.sqrt(1 / 9 + 1 / 25)) < 1e-6


def test_format_with_uncertainty_never_overstates_precision():
    # value is rounded to the second significant digit of its uncertainty
    assert sp.format_with_uncertainty(10.123456, 0.004) == "10.1235 ± 0.0040 Hz"
    assert sp.round_to_uncertainty(10.123456, 0.04) == 10.123
    assert sp.round_to_uncertainty(10.123456, 0.4) == 10.12
