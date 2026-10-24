"""End-to-end tests on synthetic reference videos.

A test is not considered successful merely because a playable video was
exported: every test checks what the verification system recovered.
"""

import csv
import json

import numpy as np
import pytest

from conftest import make_profile, osc
from rhodopsin.core import external, synthetic
from rhodopsin.core.config import EncodingSettings, ExperimentProfile, Region, compare_profiles
from rhodopsin.core.media import VideoDecoder, probe
from rhodopsin.core.pipeline import SafetyBlock, load_experiment, reverify, run_experiment
from rhodopsin.core.modulation import ModulationEngine


ENC16 = dict(container="mkv", codec="ffv1", pix_fmt="gbrp16le", lossless=True, bit_depth=16, audio="none")


def _osc(res, oid):
    return next(o for o in res.verification["oscillators"] if o["oscillator"] == oid)


def test_zero_modulation_baseline_is_bit_exact(videos, tmp_path):
    p = make_profile(videos["motion"], tmp_path, [osc(frequency=5, amplitude=0.02)], baseline_only=True)
    res = run_experiment(p)
    assert res.verification["overall_status"] == "CONTROL - NO MODULATION DETECTED"
    src = [f for _, f in VideoDecoder(str(videos["motion"]))]
    out = [f for _, f in VideoDecoder(str(res.output_video))]
    assert len(src) == len(out)
    assert max(np.abs(a - b).max() for a, b in zip(src, out)) == 0.0
    assert res.summary["visual_metrics"]["identical_frames"] == len(out)


def test_post_export_recovery_lossless(videos, tmp_path):
    p = make_profile(videos["flat"], tmp_path, [osc(frequency=5.0, amplitude=0.01, phase_deg=20)])
    p.encoding = EncodingSettings(**ENC16)
    res = run_experiment(p)
    o = _osc(res, "o1")
    assert o["status"] == "VERIFIED", o
    assert abs(o["amplitude_error"]) < 0.01
    assert abs(o["phase_deviation_deg"]) < 1.0
    assert abs(o["recovered_frequency_hz"] - 5.0) < 3 * o["frequency_uncertainty_hz"] + 1e-3


def test_scene_motion_is_separated_using_the_reference(videos, tmp_path):
    p = make_profile(videos["motion"], tmp_path, [osc(frequency=4.0, amplitude=0.008)])
    res = run_experiment(p)
    o = _osc(res, "o1")
    assert o["status"] == "VERIFIED", o
    # the moving content itself has strong temporal variation in the probe
    pr = next(x for x in res.verification["probes"] if x["id"] == "luma@full")
    bg = np.load(res.directory / "signals.npz", allow_pickle=True)["background"][:, 0]
    assert np.std(bg) > 0.5 * 0.008
    assert pr["correlation_intended_recovered"] > 0.97


def test_multichannel_independence(videos, tmp_path):
    oscs = [osc("r", frequency=3.0, amplitude=0.01, target="red"),
            osc("g", frequency=5.0, amplitude=0.01, target="green"),
            osc("b", frequency=7.0, amplitude=0.01, target="blue")]
    p = make_profile(videos["bars"], tmp_path, oscs)
    p.encoding = EncodingSettings(**ENC16)
    res = run_experiment(p)
    for oid, comp in (("r", "red@full"), ("g", "green@full"), ("b", "blue@full")):
        o = _osc(res, oid)
        assert o["status"] == "VERIFIED" and o["probe"] == comp, o
    for p in res.verification["probes"]:
        if p["id"] in ("red@full", "green@full", "blue@full"):
            assert p["crosstalk"] == [], p


def test_aliased_frequency_detected(videos, tmp_path):
    p = make_profile(videos["flat60"], tmp_path, [osc(frequency=40.0, amplitude=0.01)])
    res = run_experiment(p)
    o = _osc(res, "o1")
    assert o["status"] == "ALIASED"
    assert abs(o["recovered_frequency_hz"] - 20.0) < 0.05
    assert any(m["severity"] == "error" for m in res.summary["sampling"]["messages"])


def test_amplitude_distortion_from_safety_cap_detected(videos, tmp_path):
    p = make_profile(videos["flat"], tmp_path, [osc(frequency=3.0, amplitude=0.03)])
    p.safety.amplitude_cap = 0.01
    res = run_experiment(p)
    o = _osc(res, "o1")
    assert o["status"] == "DEGRADED"
    assert o["gain_applied_vs_intended"] < 0.6
    assert any("preservation/safety" in c for c in o["causes"])
    assert res.summary["preservation"]["frames_with_reduction"] > 0
    assert o["thd_recovered"] > 0.05   # clipping creates harmonics


def test_compression_artifacts_detected(videos, tmp_path):
    oscs = [osc(frequency=6.0, amplitude=0.004, target="cr")]
    lossless = run_experiment(make_profile(videos["motion"], tmp_path / "a", oscs, name="lossless"))
    lossy = make_profile(videos["motion"], tmp_path / "b", oscs, name="lossy")
    lossy.encoding = EncodingSettings(container="mp4", codec="libx264", pix_fmt="yuv420p", lossless=False, crf=45,
                                      preset="veryfast", audio="none")
    lossy = run_experiment(lossy)
    cl = next(p for p in lossless.verification["probes"] if p["id"] == "cr@full")
    cy = next(p for p in lossy.verification["probes"] if p["id"] == "cr@full")
    assert cy["compression_deviation_normalised"] > 5 * (cl["compression_deviation_normalised"] or 1e-9)
    assert cy["compression_deviation_normalised"] > 0.1
    s_lossy = _osc(lossy, "o1")["integrity"]["compression_fidelity"]
    assert s_lossy is None or s_lossy < 90
    assert lossy.summary["visual_metrics"]["psnr_db_mean"] < lossless.summary["visual_metrics"]["psnr_db_mean"]


def test_8bit_quantisation_distortion_attributed_and_dither_removes_bias(videos, tmp_path):
    # 0.01 x 255 = 2.55 code values at 6 samples/cycle on perfectly flat content quantises
    # to the pattern [1, 3, 2, -1, -3, -2]: its fundamental is ~20% larger than intended.
    p = make_profile(videos["flat"], tmp_path / "a", [osc(frequency=5.0, amplitude=0.01, phase_deg=20)])
    res = run_experiment(p)
    assert any("code-value grid" in m["text"] for m in res.summary["sampling"]["messages"])
    o = _osc(res, "o1")
    assert o["status"] == "DEGRADED"
    assert abs(o["gain_limited_vs_intended"] - 1) < 1e-3
    assert o["gain_quantised_vs_limited"] > 1.1
    assert any("quantisation" in c for c in o["causes"])
    p = make_profile(videos["flat"], tmp_path / "b", [osc(frequency=5.0, amplitude=0.01, phase_deg=20)])
    p.encoding.dither = "tpdf"
    o = _osc(run_experiment(p), "o1")
    assert abs(o["gain_quantised_vs_limited"] - 1) < 0.03
    assert o["status"] == "VERIFIED"


def test_quantisation_loss_reported_not_detected(videos, tmp_path):
    p = make_profile(videos["flat"], tmp_path, [osc(frequency=5.0, amplitude=0.0008)])
    res = run_experiment(p)
    o = _osc(res, "o1")
    assert o["gain_applied_vs_intended"] < 0.05
    assert o["status"] in ("NOT DETECTED", "INCONCLUSIVE")
    assert res.verification["overall_status"] in ("FAILED", "INCONCLUSIVE")


def test_timestamps_duration_audio_and_reports(videos, tmp_path):
    p = make_profile(videos["motion"], tmp_path, [osc(frequency=2.0, amplitude=0.01)])
    res = run_experiment(p)
    tm = res.summary["timing"]
    n = res.summary["output"]["plan"]["n_frames"]
    assert tm["frame_count_match"] and tm["frames_found"] == n == 120
    assert tm["max_timestamp_deviation_s"] < 1e-3
    info = probe(res.output_video)
    assert abs(info.duration - 4.0) < 1e-3  # container timestamp rounding
    assert res.verification["audio"]["in_sync"]
    rows = list(csv.DictReader(open(res.frames_csv, encoding="utf-8")))
    assert len(rows) == n
    for k in ("frame_index", "timestamp", "target_frequency", "target_amplitude", "target_phase",
              "intended_modulation", "applied_modulation", "recovered_modulation", "residual_error"):
        assert k in rows[0]
    assert float(rows[30]["timestamp"]) == pytest.approx(1.0)
    html = res.report_html.read_text(encoding="utf-8")
    assert "<svg" in html and "VERIFIED" in html
    j = json.loads(res.report_json.read_text())
    assert j["experiment_id"] == p.id
    assert (res.directory / "summary.csv").exists() and (res.directory / "intended_signal.csv").exists()


def test_trim_fps_change_and_audio_sync(videos, tmp_path):
    p = make_profile(videos["motion"], tmp_path, [osc(frequency=5.0, amplitude=0.01)])
    p.timeline.start, p.timeline.end, p.timeline.output_fps = 1.0, 3.0, "60"
    p.encoding.audio = "auto"
    res = run_experiment(p)
    plan = res.summary["output"]["plan"]
    assert plan["n_frames"] == 120 and plan["duplicated_source_frames"] >= 59
    assert res.verification["audio"]["in_sync"], res.verification["audio"]
    assert _osc(res, "o1")["status"] == "VERIFIED"


def test_variable_frame_rate_input(videos, tmp_path):
    vfr = synthetic.make_vfr(videos["motion"], tmp_path / "vfr.mkv")
    info = probe(vfr)
    assert info.is_vfr
    p = make_profile(vfr, tmp_path, [osc(frequency=3.0, amplitude=0.01)])
    p.timeline.output_fps = "30"
    p.encoding = EncodingSettings(**ENC16)
    res = run_experiment(p)
    assert res.summary["output"]["plan"]["duplicated_source_frames"] > 0
    assert _osc(res, "o1")["status"] == "VERIFIED"


def test_control_export_blinding_and_reverify(videos, tmp_path):
    p = make_profile(videos["motion"], tmp_path, [osc(frequency=4.0, amplitude=0.01)],
                     control_export=True, blinded_names=True)
    p.verification.reference = "control"
    res = run_experiment(p)
    assert res.output_video.name.startswith("SPECIMEN-") and res.control_video.name.startswith("SPECIMEN-")
    key = json.loads((res.directory / "blinding_key.json").read_text())
    assert set(key["files"].values()) == {"experimental", "control"}
    assert _osc(res, "o1")["status"] == "VERIFIED"
    v2 = reverify(res.directory, {"window": "blackmanharris", "reference": "source"})
    assert v2["oscillators"][0]["status"] == "VERIFIED"
    ex = load_experiment(res.directory)
    assert ex["profile"].id == p.id


def test_safety_block_for_hazardous_configuration(videos, tmp_path):
    p = make_profile(videos["flat"], tmp_path, [osc(frequency=8.0, amplitude=0.2)])
    p.safety.override_amplitude_cap = True
    with pytest.raises(SafetyBlock):
        run_experiment(p)


def test_profile_reproducibility(tmp_path, videos):
    p = make_profile(videos["flat"], tmp_path, [osc(frequency=7.1, amplitude=0.01, waveform="triangle"),
                                                 osc("b", frequency=2.0, frequency_mode="steps", steps=[[1, 3]])],
                     regions=[Region(), Region(id="c", shape="circle", radius=0.2)])
    path = p.save(tmp_path / "p.json")
    q = ExperimentProfile.load(path)
    assert compare_profiles(p, q) == []
    t = np.arange(120) / 30
    e1 = ModulationEngine(p, 90, 160, 30, 4).signals(t)
    e2 = ModulationEngine(q, 90, 160, 30, 4).signals(t)
    for k in e1:
        assert np.array_equal(e1[k].value, e2[k].value)
    d = p.duplicate()
    assert d.id != p.id and [r[0] for r in compare_profiles(p, d)] == ["name"]


def test_external_measurement_layer(videos, tmp_path):
    p = make_profile(videos["flat"], tmp_path, [osc(frequency=5.0, amplitude=0.01)])
    res = run_experiment(p)
    sig = np.load(res.directory / "signals.npz", allow_pickle=True)
    t_v, rec = sig["times"], sig["recovered"][:, 0]
    t, y = external.simulate_measurement(t_v, rec, 30.0, rate=1000, lag_s=0.04, gain=40, noise=0.05)
    csv_path = tmp_path / "photodiode.csv"
    np.savetxt(csv_path, np.column_stack([t, y]), delimiter=",", header="time_s,intensity", comments="")
    ext = external.load_measurement(csv_path)
    cmp_ = external.compare(ext, t_v, sig["intended"][:, 0], rec, 30.0, [5.0])
    assert abs(cmp_["estimated_lag_s"] - 0.04) < 0.003
    assert cmp_["correlation_measured_vs_recovered"] > 0.95
    assert abs(cmp_["frequency_comparison"][0]["measured_peak_hz"] - 5.0) < 0.05


def test_edit_list_preroll_frames_are_not_counted(videos, tmp_path):
    """QuickTime/iPhone edit lists hide pre-roll and trailing packets (AV_PKT_FLAG_DISCARD).  They must not be
    treated as frames, or the timeline gains frozen frames and audio drifts out of sync."""
    import subprocess
    import av
    from rhodopsin.core.media import ffmpeg_bin
    src = tmp_path / "gop.mp4"
    cut = tmp_path / "edit.mov"
    subprocess.run([ffmpeg_bin(), "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=160x90:rate=30",
                    "-f", "lavfi", "-i", "sine=f=440:sample_rate=48000", "-t", "4", "-c:v", "libx264", "-g", "30",
                    "-c:a", "aac", str(src)], check=True)
    subprocess.run([ffmpeg_bin(), "-y", "-loglevel", "error", "-ss", "1.5", "-i", str(src), "-c", "copy", "-t", "2",
                    str(cut)], check=True)
    with av.open(str(cut)) as c:
        discarded = sum(1 for p in c.demux(c.streams.video[0]) if p.size and getattr(p, "is_discard", False))
    with av.open(str(cut)) as c:
        decoded = sum(1 for _ in c.decode(video=0))
    assert discarded > 0, "test file should contain edit-list discarded packets"
    info = probe(cut)
    assert info.frame_count == decoded and info.start_time == 0.0 and not info.is_vfr
    p = make_profile(cut, tmp_path, [osc(frequency=3.0, amplitude=0.01)])
    p.encoding.audio = "aac"
    res = run_experiment(p)
    assert res.summary["output"]["plan"]["duplicated_source_frames"] == 0
    assert res.verification["audio"]["in_sync"], res.verification["audio"]
