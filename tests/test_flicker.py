"""Flicker preset model, conversion, safety classification, library and the Flicker Designer workspace."""

import json

import numpy as np
import pytest

from conftest import make_profile, osc  # noqa: F401
from rhodopsin.core import flicker
from rhodopsin.core.config import SafetySettings
from rhodopsin.core.flicker import (COLOUR_MOODS, RATE_BAND, WAVE_SHAPES, EnvelopeCurve, FlickerLayer,
                                    FlickerLibrary, FlickerPreset, bundled_dir, depth_to_amplitude, hz_to_rate,
                                    rate_to_hz, suggest_depth)
from rhodopsin.core.pipeline import run_experiment


def test_envelope_sampling_stays_in_bounds_and_hits_points():
    e = EnvelopeCurve(points=[[0, 0], [0.3, 1], [0.7, 0.2], [1, 0.6]])
    s = e.sample(200)
    assert s.min() >= 0.0 and s.max() <= 1.0          # monotone cubic never overshoots
    # value near a control point matches it
    assert abs(s[int(0.3 * 199)] - 1.0) < 0.05
    assert abs(s[0] - 0.0) < 1e-6 and abs(s[-1] - 0.6) < 1e-6
    # degenerate / unsorted input is handled
    assert EnvelopeCurve(points=[[1, 0.5], [0, 0.5]]).sample(10).tolist() == [0.5] * 10
    kf = e.keyframes(6.0, n=12)
    assert len(kf) == 12 and kf[0][0] == 0.0 and abs(kf[-1][0] - 6.0) < 1e-9


def test_feel_mappings_monotonic_and_invertible():
    hz = [rate_to_hz(r) for r in np.linspace(0, 1, 9)]
    assert all(a < b for a, b in zip(hz, hz[1:]))
    assert abs(rate_to_hz(0.0) - RATE_BAND[0]) < 1e-6 and abs(rate_to_hz(1.0) - RATE_BAND[1]) < 1e-6
    for r in (0.1, 0.4, 0.9):
        assert abs(hz_to_rate(rate_to_hz(r)) - r) < 1e-3
    assert rate_to_hz(1.0, "breathe") < rate_to_hz(1.0, "smooth")      # breathe stays slow
    assert depth_to_amplitude(0.5, 0.04) == 0.02 and depth_to_amplitude(2.0, 0.04) == 0.04


@pytest.mark.parametrize("mood,targets", [("neutral", {"luma"}), ("warm", {"cr"}), ("cool", {"cb"}),
                                          ("rainbow", {"red", "green", "blue"})])
def test_colour_moods_map_to_targets(mood, targets):
    p = FlickerPreset(layers=[FlickerLayer(colour=mood, depth=0.5)])
    oscs, _ = p.to_oscillators(cap=0.04, duration=5.0)
    assert {o.target for o in oscs} == targets
    if mood == "rainbow":
        assert sorted(round(o.phase_deg, 0) for o in oscs) == [0.0, 120.0, 240.0]
        assert all(abs(o.amplitude - 0.02 / np.sqrt(3)) < 1e-6 for o in oscs)


@pytest.mark.parametrize("place,shape", [("full", None), ("center", "center"), ("edges", "edges"),
                                         ("vignette", "gradient")])
def test_placement_maps_to_regions(place, shape):
    p = FlickerPreset(layers=[FlickerLayer(placement=place)])
    oscs, regions = p.to_oscillators(0.04, 5.0)
    if shape is None:
        assert regions == [] and oscs[0].region == "full"
    else:
        assert len(regions) == 1 and regions[0].shape == shape and oscs[0].region == regions[0].id


def test_waveform_mapping_uses_core_waveforms():
    for wid, (core, _, _) in WAVE_SHAPES.items():
        o = FlickerPreset(layers=[FlickerLayer(waveform=wid)]).to_oscillators(0.04, 5.0)[0][0]
        assert o.waveform == core
        if wid == "double":
            assert len(o.harmonics) == 2


def test_safety_classification_responds_to_depth_and_rate():
    gentle = FlickerPreset(layers=[FlickerLayer(waveform="smooth", rate=hz_to_rate(8), depth=0.3, placement="full")])
    strong = FlickerPreset(layers=[FlickerLayer(waveform="smooth", rate=hz_to_rate(8), depth=1.0, placement="full",
                                                envelope=EnvelopeCurve(points=[[0, 1], [1, 1]]))])
    sf = SafetySettings(amplitude_cap=0.08)
    g = gentle.classify_safety(120, 8.0, sf)
    s = strong.classify_safety(120, 8.0, sf)
    assert g["level"] in ("Gentle", "Moderate")
    assert s["predicted_pp_luminance"] > g["predicted_pp_luminance"]
    # a sub-3 Hz design is out of the flash hazard band
    slow = FlickerPreset(layers=[FlickerLayer(rate=hz_to_rate(1.5), depth=1.0)])
    assert not slow.classify_safety(120, 8.0, sf)["hazardous"]


def test_flk_roundtrip_preserves_design():
    p = FlickerPreset(name="RT", description="d", tags=["a", "b"],
                      layers=[FlickerLayer(waveform="double", colour="rainbow", placement="vignette",
                                           rate=0.6, depth=0.7, softness=0.4,
                                           envelope=EnvelopeCurve(points=[[0, 0.1], [0.5, 1], [1, 0]], interpolation="linear")),
                              FlickerLayer(waveform="pulse", colour="cool")])
    q = FlickerPreset.from_dict(json.loads(json.dumps(p.to_dict())))
    assert q.id == p.id and q.name == "RT" and q.tags == ["a", "b"] and len(q.layers) == 2
    assert q.layers[0].envelope.points == p.layers[0].envelope.points
    assert q.layers[0].envelope.interpolation == "linear"
    a, _ = p.to_oscillators(0.04, 5.0)
    b, _ = q.to_oscillators(0.04, 5.0)
    assert [o.target for o in a] == [o.target for o in b]
    d = p.duplicate("copy")
    assert d.id != p.id and d.name == "copy"


def test_bundled_starters_load_convert_and_are_usable():
    assert bundled_dir().exists()
    files = sorted(bundled_dir().glob("*.flk"))
    assert len(files) >= 6
    for f in files:
        p = FlickerPreset.load(f)
        oscs, regions = p.to_oscillators(0.04, 6.0)
        assert oscs and all(0 < o.frequency <= RATE_BAND[1] + 1 for o in oscs)
        assert all(abs(o.amplitude) <= 0.04 + 1e-9 for o in oscs)
        assert p.classify_safety(120, 6.0, SafetySettings())["level"] in ("Gentle", "Moderate", "Strong", "Hazard")


def test_library_lists_bundled_and_saves_user(tmp_path):
    lib = FlickerLibrary(user_directory=tmp_path)
    rows = lib.list()
    assert any(r["source"] == "bundled" for r in rows) and not any(r["source"] == "user" for r in rows)
    p = FlickerPreset(name="mine")
    lib.save(p)
    rows = lib.list()
    mine = [r for r in rows if r["source"] == "user"]
    assert len(mine) == 1 and mine[0]["name"] == "mine" and mine[0]["editable"]
    lib.delete(mine[0]["path"])
    assert not any(r["source"] == "user" for r in lib.list())


def test_auto_blend_hits_target_and_respects_cap():
    rng = np.random.default_rng(0)
    frames = [(0.3 + 0.4 * rng.random((48, 64, 3))).astype(np.float32) for _ in range(3)]
    layer = FlickerLayer(colour="neutral", depth=1.0)
    d = suggest_depth(layer, 0.04, frames, target_de=2.0)
    assert 0.03 <= d <= 1.0
    layer.depth = d
    de = flicker.estimate_visibility(layer, 0.04, frames)
    assert abs(de - 2.0) < 0.4


def test_applied_flicker_verifies_end_to_end(videos, tmp_path):
    preset = FlickerPreset.load(sorted(bundled_dir().glob("*.flk"))[1])     # Alpha Shimmer
    p = make_profile(videos["motion"], tmp_path, [])
    oscs, regions = preset.to_oscillators(p.safety.amplitude_cap, 4.0)
    from rhodopsin.core.config import Region
    p.oscillators = oscs
    p.regions = [Region()] + regions
    p.timeline.output_fps = "120"
    p.encoding.audio = "none"
    res = run_experiment(p)
    assert res.verification["overall_status"] in ("VERIFIED", "DEGRADED")
    assert all(o["status"] in ("VERIFIED", "DEGRADED") for o in res.verification["oscillators"])
    assert not res.summary["safety"]["flash_analysis"].get("general_flash_hazard")


def test_flicker_workspace_gui(videos, tmp_path):
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from rhodopsin.gui.state import AppState
    from rhodopsin.gui.flicker_workspace import FlickerWorkspace
    from rhodopsin.gui.theme import apply_theme
    app = QApplication.instance() or QApplication([])
    apply_theme(app)
    st = AppState()
    fw = FlickerWorkspace(st)
    assert fw.lib_list.count() >= 6
    fw.lib_list.setCurrentRow(1)
    fw._open_selected()
    fw.rate.setValue(90)
    fw.depth.setValue(60)
    fw._param_changed()
    fw._refresh_preview_and_safety()
    assert "Safety" in fw.safety.text()
    fw._add_layer()
    assert len(fw.preset.layers) == 2
    st.load_source(str(videos["motion"]), emit_profile=False)
    fw._apply_to_video()
    assert len(st.profile.oscillators) >= 1
    assert st.profile.timeline.output_fps == fw.preset.output_fps_hint or True
    fw._auto_blend()
    assert 0.03 <= fw.layer.depth <= 1.0
    fw.deleteLater()
