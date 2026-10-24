"""Hardware-encoder integration: settings, capability probing, backend policy, CPU fallback, NVENC fidelity."""

import numpy as np
import pytest

from conftest import make_profile, osc
from rhodopsin import settings
from rhodopsin.core import hardware, media
from rhodopsin.core.config import EncodingSettings
from rhodopsin.core.media import MediaError, VideoDecoder
from rhodopsin.core.pipeline import run_experiment


def _nvenc_works() -> bool:
    try:
        return hardware.probe_encoder("h264_nvenc", "yuv444p", True)[0]
    except Exception:
        return False


@pytest.fixture
def fake_probe(monkeypatch):
    state = {"ok": True}
    monkeypatch.setattr(hardware, "probe_encoder", lambda c, pf, ll: (state["ok"], "" if state["ok"] else "simulated failure"))
    return state


def test_settings_persist_and_select_executable(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "settings_path", lambda: tmp_path / "settings.json")
    monkeypatch.delenv("RHODOPSIN_FFMPEG", raising=False)
    exe = media.ffmpeg_bin()
    settings.save({"ffmpeg_path": exe, "default_backend": "nvenc_hevc"})
    assert settings.load()["ffmpeg_path"] == exe and settings.get("default_backend") == "nvenc_hevc"
    assert media.ffmpeg_bin() == exe
    settings.save({"ffmpeg_path": str(tmp_path / "missing.exe")})
    assert media.ffmpeg_bin() != str(tmp_path / "missing.exe")      # falls back to PATH


def test_listed_encoder_is_not_assumed_usable(tmp_path):
    ok, err = hardware.probe_encoder("av1_nvenc", "yuv420p", False)
    if "av1_nvenc" in media.available_encoders():
        # compiled in, but Pascal-class or older GPUs (or no GPU) cannot open it: the probe must say so
        assert ok in (True, False) and (ok or err)
    else:
        assert not ok and "not compiled" in err


def test_auto_policy(fake_probe):
    eff, d = hardware.resolve_backend(EncodingSettings(backend="auto", codec="ffv1", pix_fmt="gbrp", lossless=True))
    assert d["used_backend"] == "cpu" and eff.codec == "ffv1" and "RGB" in d["auto_reason"]
    eff, d = hardware.resolve_backend(EncodingSettings(backend="auto", codec="libx264", pix_fmt="yuv420p",
                                                       lossless=False, crf=18, container="mp4"))
    assert d["used_backend"] == "nvenc" and eff.codec == "h264_nvenc" and eff.pix_fmt == "yuv420p"
    eff, d = hardware.resolve_backend(EncodingSettings(backend="auto", codec="libx265", pix_fmt="yuv420p10le",
                                                       lossless=False, bit_depth=16, container="mp4"))
    assert eff.codec == "hevc_nvenc" and eff.pix_fmt == "p010le"
    fake_probe["ok"] = False
    eff, d = hardware.resolve_backend(EncodingSettings(backend="auto", codec="libx264", pix_fmt="yuv420p", lossless=False))
    assert d["used_backend"] == "cpu" and eff.codec == "libx264" and "simulated failure" in d["auto_reason"]


def test_explicit_nvenc_never_silently_substituted(fake_probe):
    eff, d = hardware.resolve_backend(EncodingSettings(backend="nvenc_h264", codec="ffv1", pix_fmt="gbrp16le",
                                                       lossless=True, bit_depth=16))
    assert eff.codec == "h264_nvenc" and eff.pix_fmt == "yuv444p"
    assert any("RGB" in a for a in d["adjustments"]) and any("lossless" in a for a in d["adjustments"])
    fake_probe["ok"] = False
    with pytest.raises(MediaError, match="initialisation test"):
        hardware.resolve_backend(EncodingSettings(backend="nvenc_hevc", codec="libx264", pix_fmt="yuv420p"))
    eff, d = hardware.resolve_backend(EncodingSettings(backend="cpu", codec="libx264", pix_fmt="yuv420p"))
    assert eff.codec == "libx264" and d["used_backend"] == "cpu"


def test_auto_runtime_failure_falls_back_to_cpu(videos, tmp_path, fake_probe, monkeypatch):
    """NVENC passes its probe but FFmpeg fails during the export: Auto redoes the export on the CPU."""
    real = media.build_ffmpeg_command

    def broken(enc, *a, **k):
        cmd = real(enc, *a, **k)
        if enc.codec.endswith("_nvenc"):
            cmd[-1:-1] = ["-this_option_does_not_exist", "1"]
        return cmd
    monkeypatch.setattr("rhodopsin.core.pipeline.build_ffmpeg_command", broken)
    p = make_profile(videos["flat"], tmp_path, [osc(frequency=3.0, amplitude=0.01)])
    p.encoding = EncodingSettings(container="mp4", codec="libx264", pix_fmt="yuv444p", lossless=True, audio="none",
                                  backend="auto")
    res = run_experiment(p)
    d = res.summary["output"]["encoding_backend"]
    assert d["used_backend"] == "cpu" and "runtime_fallback" in d
    assert res.summary["output"]["encoding"]["codec"] == "libx264"
    assert any("falling back to CPU" in e for e in res.summary["events"])
    assert res.verification["oscillators"][0]["status"] in ("VERIFIED", "DEGRADED")


@pytest.mark.skipif(not _nvenc_works(), reason="no usable NVENC encoder with the configured FFmpeg")
def test_nvenc_lossless_444_matches_cpu_lossless_444(videos, tmp_path):
    """NVENC lossless and x264 qp0 in YCbCr 4:4:4 decode to identical frames, so modulation fidelity is equal."""
    oscs = [osc(frequency=4.0, amplitude=0.01)]
    p_cpu = make_profile(videos["motion"], tmp_path / "cpu", oscs, name="cpu")
    p_cpu.encoding = EncodingSettings(container="mkv", codec="libx264", pix_fmt="yuv444p", lossless=True, audio="none")
    p_gpu = make_profile(videos["motion"], tmp_path / "gpu", oscs, name="gpu")
    p_gpu.encoding = EncodingSettings(container="mkv", codec="libx264", pix_fmt="yuv444p", lossless=True, audio="none",
                                      backend="nvenc_h264")
    a, b = run_experiment(p_cpu), run_experiment(p_gpu)
    assert b.summary["output"]["encoding_backend"]["effective_codec"] == "h264_nvenc"
    fa = [f for _, f in VideoDecoder(str(a.output_video))]
    fb = [f for _, f in VideoDecoder(str(b.output_video))]
    assert len(fa) == len(fb) == 120
    assert max(float(np.abs(x - y).max()) for x, y in zip(fa, fb)) == 0.0
    ga = a.verification["oscillators"][0]["gain_recovered_vs_intended"]
    gb = b.verification["oscillators"][0]["gain_recovered_vs_intended"]
    assert abs(ga - gb) < 1e-9 and b.verification["oscillators"][0]["status"] == a.verification["oscillators"][0]["status"]


@pytest.mark.skipif(not _nvenc_works(), reason="no usable NVENC encoder with the configured FFmpeg")
def test_nvenc_lossy_export_is_verified(videos, tmp_path):
    p = make_profile(videos["motion"], tmp_path, [osc(frequency=4.0, amplitude=0.012)])
    p.encoding = EncodingSettings(container="mp4", codec="libx264", pix_fmt="yuv420p", lossless=False, crf=18,
                                  audio="none", backend="auto", dither="tpdf")
    res = run_experiment(p)
    assert res.summary["output"]["encoding_backend"]["used_backend"] == "nvenc"
    assert res.summary["timing"]["frames_found"] == 120
    o = res.verification["oscillators"][0]
    assert o["status"] == "VERIFIED" and abs(o["gain_recovered_vs_intended"] - 1) < 0.1
