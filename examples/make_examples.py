"""Regenerate the example synthetic videos, experiment configurations and analytical reports.

Run from the project root:

    python examples/make_examples.py              # videos + configs + reports
    python examples/make_examples.py --no-reports # videos + configs only

Configurations reference the videos by paths relative to the project root.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rhodopsin.core import synthetic  # noqa: E402
from rhodopsin.core.config import (EncodingSettings, ExperimentProfile, Oscillator, Probe, Region)  # noqa: E402
from rhodopsin.core.media import ENCODING_PRESETS  # noqa: E402
from rhodopsin.core.pipeline import run_experiment  # noqa: E402

VID = Path("examples/videos")
CFG = Path("examples/configs")
REP = Path("examples/reports")
W, H = 320, 180

VIDEOS = {
    "flat": ("flat", "30", 6.0, False, {}),
    "motion": ("motion", "30", 6.0, True, {}),
    "bars": ("bars", "60", 4.0, False, {}),
    "scene_cuts": ("scene_cuts", "30", 6.0, False, {"cut_every": 2.0}),
    "known_flicker": ("known_flicker", "60", 4.0, False, {"flicker_hz": 10.0, "flicker_amp": 0.02}),
    "noise": ("noise", "30", 4.0, False, {}),
}


def vpath(key: str) -> str:
    kind, fps, dur, audio, _ = VIDEOS[key]
    return str(VID / f"{key}_{W}x{H}_{fps}fps_{dur:g}s{'_audio' if audio else ''}.mkv").replace("\\", "/")


def enc(preset: str, **kw) -> EncodingSettings:
    e = EncodingSettings(**ENCODING_PRESETS[preset])
    for k, v in kw.items():
        setattr(e, k, v)
    return e


def profiles() -> dict[str, ExperimentProfile]:
    P = {}

    p = ExperimentProfile(name="01 Alpha luminance basic", source_path=vpath("motion"),
                          notes="Single 10 Hz sinusoid on BT.709 luma over the whole frame. 16-bit lossless export, "
                                "60 FPS output (6 samples/cycle). Audio is preserved.")
    p.active_presets = ["alpha"]
    p.oscillators = [Oscillator(id="alpha10", label="alpha luma", preset="alpha", frequency=10.0, amplitude=0.01,
                                target="luma")]
    p.timeline.output_fps = "60"
    p.encoding = enc("Analytical lossless 16-bit - FFV1 RGB (MKV)", audio="auto")
    P["01_alpha_luma_basic"] = p

    p = ExperimentProfile(name="02 RGB independent channels", source_path=vpath("bars"),
                          notes="Independent red/green/blue oscillators at 7, 9 and 11 Hz. Demonstrates multi-channel "
                                "independence (crosstalk is reported per probe).")
    p.active_presets = ["alpha"]
    p.oscillators = [Oscillator(id="r7", preset="custom", frequency=7.0, amplitude=0.012, target="red"),
                     Oscillator(id="g9", preset="alpha", frequency=9.0, amplitude=0.012, target="green", phase_deg=90),
                     Oscillator(id="b11", preset="alpha", frequency=11.0, amplitude=0.012, target="blue", phase_deg=180)]
    p.encoding = enc("Analytical lossless 16-bit - FFV1 RGB (MKV)")
    P["02_rgb_independent"] = p

    p = ExperimentProfile(name="03 Chromatic luma-constant", source_path=vpath("motion"),
                          notes="Cr axis at 6 Hz and blue-yellow opponent axis at 4 Hz; BT.709 luma is held constant "
                                "by construction. Preservation strength 0.7.")
    p.active_presets = ["theta"]
    p.oscillators = [Oscillator(id="cr6", preset="theta", frequency=6.0, amplitude=0.01, target="cr"),
                     Oscillator(id="by4", preset="theta", frequency=4.0, amplitude=0.01, target="by_opponent")]
    p.preservation.strength = 0.7
    p.timeline.output_fps = "60"
    p.encoding = enc("Analytical lossless 16-bit - FFV1 RGB (MKV)", audio="auto")
    p.verification.probes = [Probe(id="centre_px_luma", component="luma", region="", px=160, py=90, radius=3)]
    P["03_chromatic_luma_constant"] = p

    p = ExperimentProfile(name="04 Perceptual OKLab regions", source_path=vpath("scene_cuts"),
                          notes="OKLab a* modulation in a feathered circle and OKLab L in the frame edges. Scene-change "
                                "ducking is enabled; the cuts every 2 s appear in the preservation log.")
    p.regions = [Region(), Region(id="disc", shape="circle", cx=0.35, cy=0.5, radius=0.3, feather=0.03),
                 Region(id="border", shape="edges", border=0.12, feather=0.01)]
    p.oscillators = [Oscillator(id="okA5", frequency=5.0, amplitude=0.008, target="oklab_a", region="disc"),
                     Oscillator(id="okL3", frequency=3.0, amplitude=0.008, target="oklab_L", region="border")]
    p.preservation.scene_change_detection = True
    p.encoding = enc("Analytical lossless 16-bit - FFV1 RGB (MKV)")
    P["04_perceptual_oklab_regions"] = p

    p = ExperimentProfile(name="05 Sweep, steps and composite", source_path=vpath("flat"),
                          notes="Linear 1->12 Hz sweep on luma, a theta->alpha->beta step sequence with glides on the "
                                "blue channel, and a band-limited composite (1st + 3rd harmonic) on red.")
    p.oscillators = [
        Oscillator(id="sweep", frequency_mode="linear_sweep", sweep_start_freq=1.0, sweep_end_freq=12.0,
                   sweep_start_time=0.0, sweep_end_time=6.0, amplitude=0.01, target="luma"),
        Oscillator(id="steps", preset="theta", frequency=6.0, frequency_mode="steps", steps=[[2.0, 10.0], [4.0, 16.0]],
                   glide=0.3, amplitude=0.01, target="blue"),
        Oscillator(id="comp", waveform="composite", harmonics=[[1, 1.0, 0.0], [3, 0.33, 0.0]], frequency=3.0,
                   amplitude=0.01, target="red"),
    ]
    p.timeline.output_fps = "60"
    p.encoding = enc("Analytical lossless 16-bit - FFV1 RGB (MKV)")
    P["05_sweep_steps_composite"] = p

    p = ExperimentProfile(name="06 Multi-frequency AM", source_path=vpath("flat"),
                          notes="12 Hz additive carrier amplitude-modulated (depth 0.5) by a 1 Hz multiplicative "
                                "oscillator. Sidebands at 11 and 13 Hz exist in the pixel values; this does not imply "
                                "an independent optical difference frequency.")
    p.oscillators = [Oscillator(id="carrier12", frequency=12.0, amplitude=0.01, target="luma"),
                     Oscillator(id="am1", frequency=1.0, amplitude=0.5, target="luma", combine="multiply")]
    p.timeline.output_fps = "60"
    p.encoding = enc("Analytical lossless 16-bit - FFV1 RGB (MKV)")
    P["06_multi_frequency_am"] = p

    p = ExperimentProfile(name="07 40 Hz at 60 FPS (aliasing demonstration)", source_path=vpath("bars"),
                          notes="40 Hz cannot be represented at 60 FPS (Nyquist 30 Hz). Sampling validation flags it "
                                "and verification reports ALIASED with the recovered alias at 20 Hz.")
    p.active_presets = ["gamma"]
    p.oscillators = [Oscillator(id="gamma40", preset="gamma", frequency=40.0, amplitude=0.01, target="luma")]
    p.encoding = enc("Analytical lossless 16-bit - FFV1 RGB (MKV)")
    P["07_gamma40_at_60fps_aliasing"] = p

    p = ExperimentProfile(name="08 40 Hz at 240 FPS", source_path=vpath("bars"),
                          notes="The same 40 Hz oscillator rendered at 240 FPS (6 samples/cycle). A 240 Hz display is "
                                "required to present it; a 60 Hz display would not.")
    p.active_presets = ["gamma"]
    p.oscillators = [Oscillator(id="gamma40", preset="gamma", frequency=40.0, amplitude=0.01, target="luma")]
    p.timeline.output_fps = "240"
    p.timeline.display_refresh_hz = 240.0
    p.encoding = enc("Analytical lossless 16-bit - FFV1 RGB (MKV)")
    P["08_gamma40_at_240fps"] = p

    p = ExperimentProfile(name="09 Baseline control, blinded", source_path=vpath("motion"),
                          notes="Baseline mode: identical encoding with zero modulation, a control export and blinded "
                                "file names. Verification must report the absence of modulation.")
    p.oscillators = [Oscillator(id="alpha10", preset="alpha", frequency=10.0, amplitude=0.01, target="luma")]
    p.baseline_only = True
    p.control_export = True
    p.blinded_names = True
    p.encoding = enc("Analytical lossless - FFV1 RGB (MKV)", audio="auto")
    P["09_baseline_control_blinded"] = p

    p = ExperimentProfile(name="10 Delivery H.264 compression effects", source_path=vpath("motion"),
                          notes="Small chromatic modulation through a lossy 4:2:0 H.264 delivery encode. The report "
                                "quantifies codec gain, compression deviation and visual metrics.")
    p.oscillators = [Oscillator(id="cr5", frequency=5.0, amplitude=0.006, target="cr"),
                     Oscillator(id="luma8", frequency=8.0, amplitude=0.006, target="luma")]
    p.encoding = enc("Delivery H.264 4:2:0 CRF 18 (MP4)", audio="auto")
    p.encoding.dither = "tpdf"
    P["10_delivery_h264_compression"] = p
    return P


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-reports", action="store_true")
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    import os
    os.chdir(ROOT)
    VID.mkdir(parents=True, exist_ok=True)
    CFG.mkdir(parents=True, exist_ok=True)
    for key, (kind, fps, dur, audio, kw) in VIDEOS.items():
        out = Path(vpath(key))
        if not out.exists():
            synthetic.generate(kind, out, W, H, fps, dur, audio=audio, **kw)
            print("video", out)
    profs = profiles()
    for name, p in profs.items():
        p.id = f"EXAMPLE-{name[:2]}"
        p.created = "2026-10-20T00:00:00"
        p.output_dir = str(REP).replace("\\", "/")
        p.save(CFG / f"{name}.json")
        print("config", CFG / f"{name}.json")
    if args.no_reports:
        return
    REP.mkdir(parents=True, exist_ok=True)
    for name, p in profs.items():
        if args.only and name not in args.only:
            continue
        for old in REP.glob(f"{p.id}_*"):
            shutil.rmtree(old)
        res = run_experiment(p, lambda f, m: None)
        print(f"report {name}: {res.verification['overall_status']}  ->  {res.report_html}")


if __name__ == "__main__":
    main()
