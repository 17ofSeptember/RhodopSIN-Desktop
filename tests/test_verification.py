"""Verification engine on constructed signals: it must identify both accurate and inaccurate modulation."""

import numpy as np
import pytest

from rhodopsin.core.config import ExperimentProfile, Oscillator
from rhodopsin.core.signals import evaluate, output_timestamps
from rhodopsin.core.verification import INTEGRITY_WEIGHTS, VerificationInputs, aggregate_score, verify

FPS, N, F, A = 60.0, 600, 4.0, 0.01


def _run(recovered_fn, applied_fn=None, f=F, extra=None):
    prof = ExperimentProfile(oscillators=[Oscillator(id="o", frequency=f, amplitude=A, target="luma")])
    t = output_timestamps(N, FPS)
    sig = evaluate(prof.oscillators[0], t, FPS, N / FPS)
    intended = sig.value[:, None]
    applied = (applied_fn(t, sig.value) if applied_fn else sig.value)[:, None]
    rec = recovered_fn(t, sig.value)[:, None]
    vin = VerificationInputs(prof, FPS, t, {"o": sig}, ["luma@full"], {"luma@full": "luma"}, {"luma@full": "luma"},
                             intended, applied, rec, np.full((N, 1), 0.5), {("luma@full", "o"): 1.0},
                             np.ones(N, bool), {"dropped_frames": 0, "duplicated_frames": 0, "nominal_period_s": 1 / FPS,
                                                "max_timestamp_deviation_s": 0.0})
    return verify(vin)


def _o(v):
    return v["oscillators"][0]


def test_perfect_recovery_is_verified():
    v = _run(lambda t, s: s + 0.3)  # DC offset from codec must not matter
    o = _o(v)
    assert o["status"] == "VERIFIED"
    assert abs(o["amplitude_error"]) < 1e-6 and abs(o["phase_deviation_deg"]) < 1e-3
    assert abs(o["frequency_deviation_hz"]) < 1e-3
    assert o["integrity_aggregate"] > 99


def test_phase_error_detected():
    v = _run(lambda t, s: A * np.sin(2 * np.pi * F * t + np.deg2rad(30)))
    o = _o(v)
    assert o["status"] == "DEGRADED"
    assert abs(o["phase_deviation_deg"] - 30) < 0.5
    assert any("phase" in c for c in o["causes"])


def test_one_frame_delay_shows_as_expected_phase_lag():
    v = _run(lambda t, s: np.concatenate([[0.0], s[:-1]]))
    assert abs(_o(v)["phase_deviation_deg"] + 360 * F / FPS) < 1.0


def test_amplitude_distortion_detected_and_attributed():
    v = _run(lambda t, s: 0.8 * s, applied_fn=lambda t, s: 0.8 * s)
    o = _o(v)
    assert o["status"] == "DEGRADED"
    assert abs(o["amplitude_error"] + 0.2) < 1e-3
    assert any("preservation" in c for c in o["causes"])
    v = _run(lambda t, s: 0.8 * s)
    assert any("encoding changed amplitude" in c for c in _o(v)["causes"])


def test_noise_dominated_is_inconclusive():
    rng = np.random.default_rng(0)
    v = _run(lambda t, s: s + 20 * A * rng.standard_normal(len(t)))
    o = _o(v)
    assert o["status"] == "INCONCLUSIVE"
    assert o["integrity_aggregate"] is None
    assert v["overall_status"] == "INCONCLUSIVE"


def test_absent_signal_with_good_sensitivity_is_not_detected():
    rng = np.random.default_rng(0)
    v = _run(lambda t, s: 0.01 * A * rng.standard_normal(len(t)))
    assert _o(v)["status"] == "NOT DETECTED"
    assert v["overall_status"] == "FAILED"


def test_exactly_zero_recovery_is_not_detected():
    v = _run(lambda t, s: np.zeros_like(s))
    assert _o(v)["status"] == "NOT DETECTED"


def test_aliased_oscillator_reported():
    v = _run(lambda t, s: s, f=40.0)
    o = _o(v)
    assert o["status"] == "ALIASED"
    assert abs(o["expected_sampled_frequency_hz"] - 20.0) < 1e-9
    assert abs(o["recovered_frequency_hz"] - 20.0) < 0.01


def test_unexpected_component_detected_with_origin():
    v = _run(lambda t, s: s + 0.3 * A * np.sin(2 * np.pi * 13.0 * t))
    comps = v["probes"][0]["unexpected_components"]
    assert comps and abs(comps[0]["frequency_hz"] - 13.0) < 0.1
    assert comps[0]["origin"] == "encoding/decoding"


def test_harmonic_distortion_measured():
    v = _run(lambda t, s: s + 0.1 * A * np.sin(2 * np.pi * 2 * F * t))
    o = _o(v)
    assert abs(o["thd_recovered"] - 0.1) < 0.01 and o["thd_intended"] < 1e-6


def test_aggregate_formula():
    scores = {k: 50.0 for k in INTEGRITY_WEIGHTS}
    scores["amplitude_fidelity"] = 100.0
    exp = sum(w * scores[k] for k, w in INTEGRITY_WEIGHTS.items()) / sum(INTEGRITY_WEIGHTS.values())
    assert aggregate_score(scores) == pytest.approx(exp)
    scores["frequency_fidelity"] = None
    w = {k: v for k, v in INTEGRITY_WEIGHTS.items() if k != "frequency_fidelity"}
    assert aggregate_score(scores) == pytest.approx(sum(w[k] * scores[k] for k in w) / sum(w.values()))
    o = _o(_run(lambda t, s: s))
    assert all(0 <= x <= 100 for x in o["integrity"].values() if x is not None)
