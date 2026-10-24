"""Colour transforms, modulation engine, masks, preservation and safety units."""

import numpy as np
import pytest

from rhodopsin.core import colorspace as cs
from rhodopsin.core.config import (ExperimentProfile, Oscillator, PreservationSettings, Region,
                                   SafetySettings)
from rhodopsin.core.modulation import ModulationEngine
from rhodopsin.core.preservation import PreservationEngine
from rhodopsin.core.safety import FlashAnalyzer, assess_configuration
from rhodopsin.core.spatial import region_mask

RNG = np.random.default_rng(0)


def rand_img(h=32, w=48, lo=0.1, hi=0.9):
    return (lo + (hi - lo) * RNG.random((h, w, 3))).astype(np.float32)


def test_oklab_and_lab_round_trip_and_reference_values():
    x = rand_img()
    np.testing.assert_allclose(cs.oklab_to_rgb(cs.rgb_to_oklab(x)), x, atol=1e-4)
    np.testing.assert_allclose(cs.lab_to_rgb(cs.rgb_to_lab(x)), x, atol=1e-4)
    white = np.ones((1, 1, 3), np.float32)
    np.testing.assert_allclose(cs.rgb_to_oklab(white)[0, 0], [1.0, 0.0, 0.0], atol=1e-3)
    np.testing.assert_allclose(cs.rgb_to_lab(white)[0, 0], [100.0, 0.0, 0.0], atol=0.05)


def test_ciede2000_sharma_reference_pairs():
    # Sharma, Wu & Dalal (2005) test data, pairs 1, 7 and 17
    a = np.array([[50.0, 2.6772, -79.7751], [50.0, 0.0, 0.0], [50.0, 2.5, 0.0]])
    b = np.array([[50.0, 0.0, -82.7485], [50.0, -1.0, 2.0], [73.0, 25.0, -18.0]])
    np.testing.assert_allclose(cs.delta_e2000_lab(a, b), [2.0425, 2.3669, 27.1492], atol=1e-4)


@pytest.mark.parametrize("target", ["cb", "cr", "rg_opponent", "by_opponent"])
def test_chromatic_vectors_change_own_component_and_preserve_luma(target):
    x = rand_img()
    v = cs.LINEAR_TARGET_VECTORS[target]
    y = x + 0.01 * v
    np.testing.assert_allclose(cs.component(y, target) - cs.component(x, target), 0.01, atol=1e-6)
    np.testing.assert_allclose(cs.luma(y), cs.luma(x), atol=1e-6)


def _engine(oscs, regions=None, h=32, w=48, **mod):
    p = ExperimentProfile(oscillators=oscs, regions=regions or [Region()])
    for k, v in mod.items():
        setattr(p.modulation, k, v)
    return ModulationEngine(p, h, w, 60.0, 10.0)


def test_rgb_channel_independence():
    x = rand_img()
    e = _engine([Oscillator(id="r", target="red"), Oscillator(id="g", target="green"), Oscillator(id="b", target="blue")])
    d = e.frame_delta(x, {"r": 0.02, "g": 0.0, "b": -0.01})
    np.testing.assert_allclose(d[..., 0], 0.02, atol=1e-7)
    np.testing.assert_allclose(d[..., 1], 0.0, atol=1e-7)
    np.testing.assert_allclose(d[..., 2], -0.01, atol=1e-7)


def test_luma_and_linear_domain_and_proportional():
    x = rand_img()
    e = _engine([Oscillator(id="l", target="luma")])
    d = e.frame_delta(x, {"l": 0.01})
    np.testing.assert_allclose(cs.luma(x + d) - cs.luma(x), 0.01, atol=1e-6)
    e = _engine([Oscillator(id="l", target="luma")], domain="linear")
    d = e.frame_delta(x, {"l": 0.01})
    np.testing.assert_allclose(cs.srgb_to_linear(x + d) - cs.srgb_to_linear(x), 0.01, atol=1e-5)
    e = _engine([Oscillator(id="r", target="red")], application="proportional")
    d = e.frame_delta(x, {"r": 0.1})
    np.testing.assert_allclose(d[..., 0], 0.1 * x[..., 0], atol=1e-6)


@pytest.mark.parametrize("target,idx", [("oklab_a", 1), ("oklab_L", 0)])
def test_perceptual_targets(target, idx):
    x = rand_img(lo=0.3, hi=0.7)
    e = _engine([Oscillator(id="k", target=target)])
    d = e.frame_delta(x, {"k": 0.01})
    diff = cs.rgb_to_oklab(x + d) - cs.rgb_to_oklab(x)
    np.testing.assert_allclose(diff[..., idx], 0.01, atol=2e-4)
    others = [i for i in range(3) if i != idx]
    assert np.abs(diff[..., others]).max() < 2e-4


def test_zero_modulation_is_exactly_zero():
    x = rand_img()
    e = _engine([Oscillator(id="l", target="oklab_b")])
    assert not e.frame_delta(x, {"l": 0.0}).any()


def test_multiplicative_combination_is_am():
    x = rand_img()
    e = _engine([Oscillator(id="c", target="luma"), Oscillator(id="m", target="luma", combine="multiply")])
    d = e.frame_delta(x, {"c": 0.02, "m": 0.5})
    np.testing.assert_allclose(d[..., 0], 0.03, atol=1e-7)


def test_region_masks_geometry():
    h, w = 200, 300
    m = region_mask(Region(shape="circle", cx=0.5, cy=0.5, radius=0.25), h, w)
    assert abs(m.sum() - np.pi * (0.25 * 200) ** 2) / m.sum() < 0.02
    m = region_mask(Region(shape="rect", x=0.1, y=0.2, w=0.5, h=0.5), h, w)
    assert abs(m.mean() - 0.25) < 0.01
    m = region_mask(Region(shape="edges", border=0.1), h, w)
    assert m[0, 150] == 1 and m[100, 150] == 0
    m = region_mask(Region(shape="gradient", gradient_type="linear", gradient_angle_deg=0), h, w)
    assert m[:, 0].mean() < 0.01 and m[:, -1].mean() > 0.99
    m = region_mask(Region(shape="center", center_fraction=0.5, invert=True), h, w)
    assert abs(m.mean() - 0.75) < 0.01


def test_gamut_protection_and_amplitude_cap_are_recorded():
    x = np.full((16, 16, 3), 0.995, np.float32)
    ps = PreservationSettings(strength=0.0, highlight_shadow_protection=False, perceptual_constraint=False,
                              scene_change_detection=False)
    sf = SafetySettings(amplitude_cap=0.02, max_brightness_change=1, max_contrast_change=1, max_saturation_change=1)
    pe = PreservationEngine(ps, sf, 30)
    d, st = pe.apply(x, np.full_like(x, 0.05), 0)
    assert (x + d).max() <= 1.0 + 1e-7
    assert st.gamut_limited_fraction == 1.0 and st.amp_limited_fraction == 1.0
    assert st.retention < 0.2 and st.reduced()


def test_perceptual_constraint_limits_delta_e():
    x = rand_img(lo=0.3, hi=0.7)
    ps = PreservationSettings(strength=1.0, adaptive_limit=False, highlight_shadow_protection=False,
                              delta_e_limit_at_full_strength=0.5, scene_change_detection=False)
    sf = SafetySettings(amplitude_cap=1, max_brightness_change=1, max_contrast_change=1, max_saturation_change=1)
    d, st = PreservationEngine(ps, sf, 30).apply(x, np.full_like(x, 0.03) * [1, -1, 0], 0)
    assert cs.delta_e_ok(x, x + d).max() < 0.55
    assert st.perceptual_limited_fraction > 0.9


def test_scene_change_detection_ducks():
    ps = PreservationSettings(highlight_shadow_protection=False, perceptual_constraint=False, adaptive_limit=False)
    sf = SafetySettings(amplitude_cap=1, max_brightness_change=1, max_contrast_change=1, max_saturation_change=1)
    pe = PreservationEngine(ps, sf, 30)
    a = np.full((16, 16, 3), 0.2, np.float32)
    b = np.full((16, 16, 3), 0.8, np.float32)
    d = np.full_like(a, 0.01)
    pe.apply(a, d, 0)
    _, st = pe.apply(b, d, 1)
    assert st.scene_cut and st.scene_gain == 0.0


def test_flash_analyzer_detects_hazard_and_ignores_subtle():
    sf = SafetySettings()
    fa = FlashAnalyzer(60, sf)
    for i in range(120):
        v = 0.5 + 0.25 * np.sign(np.sin(2 * np.pi * 8 * i / 60 + 0.1))
        fa.update(np.full((36, 64, 3), v, np.float32))
    assert fa.result()["general_flash_hazard"]
    fa = FlashAnalyzer(60, sf)
    for i in range(120):
        fa.update(np.full((36, 64, 3), 0.5 + 0.01 * np.sin(2 * np.pi * 8 * i / 60), np.float32))
    assert not fa.result()["general_flash_hazard"]


def test_red_flash_detection():
    fa = FlashAnalyzer(60, SafetySettings())
    for i in range(120):
        on = np.sin(2 * np.pi * 6 * i / 60 + 0.1) > 0
        img = np.zeros((36, 64, 3), np.float32)
        img[..., 0] = 0.9 if on else 0.3
        fa.update(img)
    assert fa.result()["red_flash_hazard"]


def test_configuration_hazard_assessment():
    p = ExperimentProfile(oscillators=[Oscillator(frequency=10, amplitude=0.2, target="luma")])
    p.safety.override_amplitude_cap = True
    assert assess_configuration(p, 60, 10).hazardous
    p.oscillators[0].amplitude = 0.01
    assert not assess_configuration(p, 60, 10).hazardous
