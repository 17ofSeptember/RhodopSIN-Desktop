"""Signal-generation engine: frequency, sweep, phase and envelope accuracy."""

import numpy as np
import pytest

from rhodopsin.core import spectral as sp
from rhodopsin.core.config import Oscillator, SafetySettings
from rhodopsin.core.signals import evaluate, max_frequency, output_timestamps, phase_and_frequency, sine


def test_sine_matches_reference_formula():
    t = np.linspace(0, 3, 3001)
    o = Oscillator(frequency=7.25, amplitude=0.03, phase_deg=33.0)
    s = evaluate(o, t)
    np.testing.assert_allclose(s.value, sine(0.03, 7.25, 33.0, t), atol=1e-12)


@pytest.mark.parametrize("f", [0.5, 2.0, 10.0, 13.371, 29.0])
def test_sinusoidal_frequency_accuracy(f):
    fs = 120.0
    t = output_timestamps(int(fs * 20), fs)
    s = evaluate(Oscillator(frequency=f, amplitude=1.0), t, fs)
    f_hat = sp.refine_frequency(s.value, t, f, 0.05)
    assert abs(f_hat - f) < 1e-5
    fits, _, _ = sp.lsq_sines(s.value, t, [f])
    assert abs(fits[0].amplitude - 1.0) < 1e-9


def test_millihertz_precision_is_preserved():
    o1 = Oscillator(frequency=10.000)
    o2 = Oscillator(frequency=10.001)
    t = np.array([0.0, 500.0])
    p1, _ = phase_and_frequency(o1, t)
    p2, _ = phase_and_frequency(o2, t)
    assert abs((p2[1] - p1[1]) - 0.5) < 1e-9  # 0.001 Hz x 500 s = 0.5 cycle


def test_oscillator_phase_accuracy():
    t = np.array([0.0, 0.25])
    s = evaluate(Oscillator(frequency=1.0, amplitude=2.0, phase_deg=90.0), t)
    np.testing.assert_allclose(s.value, [2.0, 0.0], atol=1e-12)
    # onset-referenced phase restarts at the oscillator start time
    o = Oscillator(frequency=1.0, amplitude=1.0, phase_deg=0.0, start_time=0.3, phase_reference="onset")
    s = evaluate(o, np.array([0.3, 0.55]))
    np.testing.assert_allclose(s.value, [0.0, 1.0], atol=1e-12)


def test_linear_sweep_instantaneous_frequency_and_continuity():
    o = Oscillator(frequency_mode="linear_sweep", sweep_start_freq=2.0, sweep_end_freq=12.0,
                   sweep_start_time=1.0, sweep_end_time=6.0, amplitude=1.0)
    t = np.linspace(0, 8, 80001)
    p, f = phase_and_frequency(o, t)
    f_num = np.gradient(p, t)
    np.testing.assert_allclose(f_num[1:-1], f[1:-1], atol=2e-3)
    assert abs(f[np.searchsorted(t, 3.5)] - 7.0) < 1e-3
    assert np.all(np.abs(np.diff(p)) < 12.0 * (t[1] - t[0]) + 1e-9)  # no phase jumps


def test_log_sweep_accuracy():
    o = Oscillator(frequency_mode="log_sweep", sweep_start_freq=1.0, sweep_end_freq=16.0,
                   sweep_start_time=0.0, sweep_end_time=4.0)
    t = np.linspace(0, 4, 40001)
    p, f = phase_and_frequency(o, t)
    np.testing.assert_allclose(np.gradient(p, t)[1:-1], f[1:-1], rtol=1e-3)
    assert abs(f[np.searchsorted(t, 2.0)] - 4.0) < 1e-3   # geometric midpoint


def test_steps_with_glide_are_phase_continuous():
    o = Oscillator(frequency=5.0, frequency_mode="steps", steps=[[2.0, 8.0], [4.0, 3.0]], glide=0.5)
    t = np.linspace(0, 6, 60001)
    p, f = phase_and_frequency(o, t)
    assert np.all(np.abs(np.diff(p)) < 8.0 * (t[1] - t[0]) + 1e-9)
    assert abs(f[np.searchsorted(t, 1.0)] - 5.0) < 1e-9
    assert abs(f[np.searchsorted(t, 2.25)] - 6.5) < 1e-2
    assert abs(f[np.searchsorted(t, 5.0)] - 3.0) < 1e-9


def test_independent_clock_rate_and_offset():
    o = Oscillator(frequency=10.0, clock_rate=1.001, clock_offset=0.0)
    assert abs(max_frequency(o, 5.0) - 10.01) < 1e-9


def test_bandlimited_square_has_no_energy_above_nyquist():
    fs = 60.0
    o = Oscillator(waveform="square", frequency=7.0, amplitude=1.0, bandlimited=True)
    t = np.arange(0, 2, 1 / 2000.0)  # evaluate densely to see the true continuous content
    s = evaluate(o, t, fps=fs)
    spec = np.abs(np.fft.rfft(s.value)) / len(t)
    freqs = np.fft.rfftfreq(len(t), 1 / 2000.0)
    assert spec[freqs > 0.95 * fs / 2].max() < 1e-6
    # naive square keeps harmonics above Nyquist
    o.bandlimited = False
    s2 = evaluate(o, t, fps=fs)
    spec2 = np.abs(np.fft.rfft(s2.value)) / len(t)
    assert spec2[freqs > fs / 2].max() > 1e-3


@pytest.mark.parametrize("wf", ["triangle", "sawtooth", "square"])
def test_naive_waveform_shapes(wf):
    o = Oscillator(waveform=wf, frequency=1.0, amplitude=1.0, bandlimited=False)
    t = np.linspace(0, 1, 1001)[:-1]
    v = evaluate(o, t).value
    assert abs(v.max() - 1.0) < 1e-2 and abs(v.min() + 1.0) < 1e-2
    assert abs(v.mean()) < 1e-2


def test_envelope_fades_keyframes_and_safety_minimum():
    o = Oscillator(frequency=1.0, amplitude=1.0, start_time=1.0, end_time=5.0, fade_in=1.0, fade_out=1.0,
                   fade_shape="linear", amplitude_keyframes=[[0, 1.0], [5, 0.5]])
    t = np.array([0.5, 1.5, 3.0, 4.5, 5.5])
    g = evaluate(o, t).gain
    assert g[0] == 0 and g[-1] == 0
    np.testing.assert_allclose(g[1], 0.5 * np.interp(1.5, [0, 5], [1, 0.5]))
    np.testing.assert_allclose(g[2], np.interp(3.0, [0, 5], [1, 0.5]))
    safety = SafetySettings(gradual_transitions=True, min_fade_s=2.0)
    g2 = evaluate(Oscillator(frequency=1.0, fade_in=0.0), np.array([1.0]), duration=10, safety=safety).gain
    assert abs(g2[0] - 0.5) < 1e-9  # cosine fade at its midpoint


def test_output_timestamps_exact_rational():
    from fractions import Fraction
    t = output_timestamps(30001, Fraction(30000, 1001))
    assert abs(t[30000] - 1001.0) < 1e-9


def test_reproducibility_bitwise():
    o = Oscillator(waveform="composite", harmonics=[[1, 1, 0], [3, 0.3, 45]], frequency=4.2,
                   frequency_mode="steps", steps=[[1, 6]], glide=0.2)
    t = output_timestamps(600, 60)
    a = evaluate(o, t, 60).value
    b = evaluate(Oscillator(**o.__dict__), t, 60).value
    assert np.array_equal(a, b)
