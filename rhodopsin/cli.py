"""Command-line interface.

    python -m rhodopsin                       launch the GUI
    python -m rhodopsin gui
    python -m rhodopsin run PROFILE.json [--source V] [--out DIR] [--control] [--baseline]
    python -m rhodopsin validate PROFILE.json [--source V]
    python -m rhodopsin probe VIDEO
    python -m rhodopsin generate KIND OUT [--size 320x180] [--fps 30] [--duration 4] [--audio]
    python -m rhodopsin reverify EXPERIMENT_DIR [--window hann] [--reference source|control]
    python -m rhodopsin participant BRL_EXPERIMENT_DIR [--windowed]   Blind Recognition Participant Mode
    python -m rhodopsin judge [PACKET.json]                            independent blind evaluation tool
    python -m rhodopsin brl-check BRL_EXPERIMENT_DIR                   integrity check
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

from .logging_setup import setup_logging


def _progress(frac: float, msg: str) -> None:
    sys.stderr.write(f"\r[{frac * 100:5.1f}%] {msg[:90]:<90}")
    sys.stderr.flush()
    if frac >= 1.0:
        sys.stderr.write("\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="rhodopsin", description="RhodopSIN spectral video modulation research system")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("gui", help="launch the desktop application")

    r = sub.add_parser("run", help="run an experiment from a profile")
    r.add_argument("profile")
    r.add_argument("--source")
    r.add_argument("--out")
    r.add_argument("--control", action="store_true", help="also export an unmodulated control")
    r.add_argument("--baseline", action="store_true", help="export with zero modulation (baseline mode)")
    r.add_argument("--blind", action="store_true", help="use randomised blinded file names")

    v = sub.add_parser("validate", help="sampling + safety validation without processing")
    v.add_argument("profile")
    v.add_argument("--source")

    p = sub.add_parser("probe", help="print source metadata")
    p.add_argument("video")

    g = sub.add_parser("generate", help="generate a synthetic reference video")
    g.add_argument("kind")
    g.add_argument("out")
    g.add_argument("--size", default="320x180")
    g.add_argument("--fps", default="30")
    g.add_argument("--duration", type=float, default=4.0)
    g.add_argument("--audio", action="store_true")
    g.add_argument("--flicker-hz", type=float, default=10.0)
    g.add_argument("--flicker-amp", type=float, default=0.02)

    pp = sub.add_parser("participant", help="Blind Recognition Lab: full-screen Participant Mode")
    pp.add_argument("directory")
    pp.add_argument("--windowed", action="store_true")
    jj = sub.add_parser("judge", help="Blind Recognition Lab: independent blind evaluation tool")
    jj.add_argument("packet", nargs="?")
    bc = sub.add_parser("brl-check", help="Blind Recognition Lab: integrity check of an experiment directory")
    bc.add_argument("directory")

    rv = sub.add_parser("reverify", help="re-run verification on an existing experiment directory")
    rv.add_argument("directory")
    rv.add_argument("--window")
    rv.add_argument("--reference", choices=["source", "control"])

    args = ap.parse_args(argv)
    setup_logging(logging.DEBUG if args.verbose else logging.INFO)

    if args.cmd in (None, "gui"):
        from .gui.app import run_gui
        return run_gui()

    if args.cmd == "participant":
        from .gui.participant_window import run_participant
        return run_participant(args.directory, fullscreen=not args.windowed)
    if args.cmd == "judge":
        from .gui.judge_window import run_judge
        return run_judge(args.packet)
    if args.cmd == "brl-check":
        from .brl.experiment import BRLExperiment
        exp = BRLExperiment(args.directory)
        checks = exp.integrity_check()
        for c in checks:
            print(f"[{'OK' if c['ok'] else 'FAILED'}] {c['check']} {c['detail']}")
        print(f"state: {exp.state}")
        return 0 if all(c["ok"] for c in checks) else 1

    from .core.config import ExperimentProfile

    if args.cmd == "run":
        from .core.pipeline import run_experiment
        prof = ExperimentProfile.load(args.profile)
        if args.source:
            prof.source_path = args.source
        if args.out:
            prof.output_dir = args.out
        prof.control_export = prof.control_export or args.control
        prof.baseline_only = prof.baseline_only or args.baseline
        prof.blinded_names = prof.blinded_names or args.blind
        res = run_experiment(prof, _progress)
        print(json.dumps({"status": res.verification["overall_status"], "directory": str(res.directory),
                          "video": str(res.output_video), "report": str(res.report_html)}, indent=2))
        return 0 if res.verification["overall_status"] in ("VERIFIED",) or res.verification["overall_status"].startswith("CONTROL") else 2

    if args.cmd == "validate":
        from .core.pipeline import ExperimentRunner
        prof = ExperimentProfile.load(args.profile)
        if args.source:
            prof.source_path = args.source
        info, plan, sampling, safety, *_ = ExperimentRunner(prof).prepare()
        print(f"Output: {plan.width}x{plan.height} @ {float(plan.fps):g} FPS, {plan.n_frames} frames, Nyquist {sampling.nyquist:g} Hz")
        for m in sampling.messages:
            print(f"  [sampling/{m.severity}] {m.oscillator}: {m.text}")
        for i in safety.issues:
            print(f"  [safety/{i.severity}] {i.oscillator}: {i.text}")
        if sampling.recommendations:
            print("  Recommended frame rates:", ", ".join(f"{r['fps']} ({r['samples_per_cycle']} spc)" for r in sampling.recommendations))
        return 1 if safety.hazardous else 0

    if args.cmd == "probe":
        from .core.media import probe
        print(json.dumps(probe(args.video).to_dict(), indent=2))
        return 0

    if args.cmd == "generate":
        from .core.synthetic import generate
        w, h = (int(x) for x in args.size.lower().split("x"))
        kw = {}
        if args.kind == "known_flicker":
            kw = {"flicker_hz": args.flicker_hz, "flicker_amp": args.flicker_amp}
        out = generate(args.kind, args.out, w, h, args.fps, args.duration, args.audio, **kw)
        print(out)
        return 0

    if args.cmd == "reverify":
        from .core.pipeline import reverify
        ov = {}
        if args.window:
            ov["window"] = args.window
        if args.reference:
            ov["reference"] = args.reference
        ver = reverify(args.directory, ov, _progress)
        print(json.dumps({"overall_status": ver["overall_status"],
                          "oscillators": [{k: o.get(k) for k in ("oscillator", "status", "recovered_frequency_text",
                                                                 "amplitude_error", "phase_deviation_deg")}
                                          for o in ver["oscillators"]]}, indent=2))
        return 0
    ap.print_help()
    return 1
