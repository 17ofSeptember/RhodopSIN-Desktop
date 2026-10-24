"""End-to-end experiment pipeline.

    1  import source                 9  preserve / remux audio (inside FFmpeg)
    2  read metadata + timestamps   10  reopen and decode the export
    3  configuration (profile)      11  recover modulation from exported pixels
    4  validate sampling + safety   12  compare recovered vs intended
    5  calculate intended signal    13  integrity + visual-preservation metrics
    6  process frames               14  generate reports
    7  apply preservation limits    15  write everything to the experiment directory
    8  encode

Verification (steps 10-13) is part of the pipeline and always runs.
"""

from __future__ import annotations

import csv
import datetime as _dt
import json
import logging
import platform
import re
import secrets
import shutil
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from .. import __version__
from . import colorspace as cs
from .config import ExperimentProfile, target_to_component
from .media import (MediaError, VideoEncoder, build_ffmpeg_command, ffmpeg_bin, ffmpeg_version, probe,
                    validate_encoding)
from .modulation import ModulationEngine
from .preservation import PreservationEngine
from .recovery import ProbeReader, build_probes, recover
from .safety import SAFETY_NOTICE, FlashAnalyzer, assess_configuration
from .sampling import analyze as analyze_sampling
from .spatial import area_downscale, area_factor, build_masks
from .timeline import OutputPlan, SourceSampler, plan_output
from .verification import VerificationInputs, verify

log = logging.getLogger(__name__)

ProgressFn = Callable[[float, str], None]


class SafetyBlock(RuntimeError):
    """Raised when the configuration or output is classified as hazardous and blocking is enabled."""


class Cancelled(RuntimeError):
    pass


@dataclass
class ExperimentResult:
    experiment_id: str
    directory: Path
    output_video: Path
    control_video: Path | None
    report_html: Path
    report_json: Path
    frames_csv: Path
    verification: dict
    summary: dict
    files: dict = field(default_factory=dict)


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", s).strip("_")[:40] or "experiment"


def _blind_name() -> str:
    return f"SPECIMEN-{secrets.token_hex(3).upper()}"


class ExperimentRunner:
    def __init__(self, profile: ExperimentProfile, progress: ProgressFn | None = None,
                 stop: threading.Event | None = None, coupling_samples: int = 6):
        self.profile = profile
        self.progress = progress or (lambda f, m: None)
        self.stop = stop or threading.Event()
        self.coupling_samples = coupling_samples
        self.events: list[str] = []

    # ------------------------------------------------------------------
    def _p(self, frac: float, msg: str) -> None:
        self.progress(float(np.clip(frac, 0, 1)), msg)

    def _check(self) -> None:
        if self.stop.is_set():
            raise Cancelled("Cancelled by user")

    def _dither(self, img: np.ndarray, frame: int, stream: int, qscale: float) -> np.ndarray:
        """Reproducible TPDF dither (+/-1 LSB triangular) before quantisation, if enabled."""
        if self.profile.encoding.dither != "tpdf":
            return img
        rng = np.random.default_rng([int(self.profile.random_seed), frame, stream])
        noise = (rng.random(img.shape, dtype=np.float32) - rng.random(img.shape, dtype=np.float32)) / np.float32(qscale)
        return img + noise

    def _note(self, text: str) -> None:
        log.info(text)
        self.events.append(text)

    # ------------------------------------------------------------------
    def prepare(self):
        """Steps 1-5: metadata, plan, validation and intended signal (no files written)."""
        prof = self.profile
        if not prof.source_path:
            raise ValueError("No source video selected")
        info = probe(prof.source_path)
        prof.source_info = info.to_dict()
        from .hardware import resolve_backend
        enc, self.backend_decision = resolve_backend(prof.encoding)
        self.effective_encoding = enc
        problems = validate_encoding(enc)
        if problems:
            raise MediaError("; ".join(problems))
        plan = plan_output(info, prof.timeline, enc)
        fps = float(plan.fps)
        sampling = analyze_sampling(prof, plan.fps, plan.duration, info.is_vfr, float(info.fps))
        safety = assess_configuration(prof, fps, plan.duration)
        masks_full = build_masks(prof, plan.height, plan.width)
        engine = ModulationEngine(prof, plan.height, plan.width, fps, plan.duration, masks_full)
        cov = engine.coverage()
        if cov > prof.safety.max_spatial_coverage + 1e-9:
            safety.hazardous = True
        signals = engine.signals(plan.times)
        return info, plan, sampling, safety, masks_full, engine, signals

    # ------------------------------------------------------------------
    def run(self) -> ExperimentResult:
        prof = self.profile
        t_start = time.time()
        self._p(0.0, "Reading source metadata")
        info, plan, sampling, safety, masks_full, engine, signals = self.prepare()
        fps = float(plan.fps)
        n = plan.n_frames
        for m in sampling.messages:
            self._note(f"[sampling/{m.severity}] {m.oscillator}: {m.text}")
        for i in safety.issues:
            self._note(f"[safety/{i.severity}] {i.oscillator}: {i.text}")
        if safety.hazardous and prof.safety.block_hazardous_export:
            raise SafetyBlock("Configuration classified as potentially hazardous:\n" +
                              "\n".join(i.text for i in safety.issues if i.severity == "hazard") +
                              "\nAdjust amplitude/coverage, or disable 'block hazardous export' in Safety settings "
                              "if you accept responsibility.")

        # --- experiment directory and file names --------------------------------
        base = Path(prof.output_dir or (Path(prof.source_path).parent / "rhodopsin_experiments"))
        exp_dir = base / f"{prof.id}_{_slug(prof.name)}"
        exp_dir.mkdir(parents=True, exist_ok=True)
        ext = self.effective_encoding.container
        d = self.backend_decision
        self._note(f"Export backend: requested '{d['requested_backend']}', using {d['used_backend']} "
                   f"({d['effective_codec']}, {d['effective_pix_fmt']})"
                   + (f"; {d['auto_reason']}" if d.get("auto_reason") else "")
                   + ("; adjustments: " + "; ".join(d["adjustments"]) if d.get("adjustments") else ""))
        blinding = {}
        if prof.blinded_names:
            exp_name, ctl_name = _blind_name(), _blind_name()
            # randomise which code is the control so file order reveals nothing
            blinding = {exp_name: "experimental" if not prof.baseline_only else "baseline", ctl_name: "control"}
        else:
            exp_name = f"{_slug(prof.name)}_{'baseline' if prof.baseline_only else 'modulated'}"
            ctl_name = f"{_slug(prof.name)}_control"
        out_path = exp_dir / f"{exp_name}.{ext}"
        ctl_path = exp_dir / f"{ctl_name}.{ext}" if prof.control_export else None
        prof.save(exp_dir / "profile.json")
        log_path = exp_dir / "run.log"
        fh = logging.FileHandler(log_path, encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        logging.getLogger("rhodopsin").addHandler(fh)
        try:
            try:
                return self._run_inner(info, plan, sampling, safety, masks_full, engine, signals, exp_dir,
                                       out_path, ctl_path, blinding, t_start)
            except MediaError as exc:
                d = self.backend_decision
                if d.get("requested_backend") != "auto" or d.get("used_backend") != "nvenc" or self.stop.is_set():
                    raise
                # Auto mode: hardware encoding failed during the export -> redo it on the CPU (recorded)
                self._note(f"NVENC export failed ({str(exc)[:300]}). Auto mode: falling back to CPU encoding "
                           f"({prof.encoding.codec}, {prof.encoding.pix_fmt}).")
                d.update(used_backend="cpu", effective_codec=prof.encoding.codec,
                         effective_pix_fmt=prof.encoding.pix_fmt, adjustments=[],
                         runtime_fallback=str(exc)[:500])
                self.effective_encoding = prof.encoding
                return self._run_inner(info, plan, sampling, safety, masks_full, engine, signals, exp_dir,
                                       out_path, ctl_path, blinding, t_start)
        except BaseException:
            log.exception("Experiment failed")
            raise
        finally:
            logging.getLogger("rhodopsin").removeHandler(fh)
            fh.close()

    # ------------------------------------------------------------------
    def _run_inner(self, info, plan: OutputPlan, sampling, safety, masks_full, engine: ModulationEngine,
                   signals, exp_dir: Path, out_path: Path, ctl_path: Path | None, blinding: dict,
                   t_start: float) -> ExperimentResult:
        prof = self.profile
        enc = self.effective_encoding
        fps = float(plan.fps)
        n = plan.n_frames
        osc_ids = list(signals)
        values = np.column_stack([signals[k].value for k in osc_ids]) if osc_ids else np.zeros((n, 0))

        # --- step 5: intended signal record (independent of the video) ---------
        intended_path = exp_dir / "intended_signal.csv"
        with open(intended_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            hdr = ["frame_index", "timestamp"]
            for k in osc_ids:
                o = next(o for o in engine.oscillators if o.id == k)
                hdr += [f"{k}.target_frequency", f"{k}.target_amplitude", f"{k}.target_phase_deg",
                        f"{k}.waveform", f"{k}.channel", f"{k}.intended_modulation"]
            w.writerow(hdr)
            for i in range(n):
                row = [i, f"{plan.times[i]:.9f}"]
                for k in osc_ids:
                    s = signals[k]
                    o = next(o for o in engine.oscillators if o.id == k)
                    row += [f"{s.inst_freq[i]:.9g}", f"{s.amplitude * s.gain[i]:.9g}",
                            f"{(s.phase_cycles[i] % 1.0) * 360.0:.6f}", o.waveform, o.target, f"{s.value[i]:.9g}"]
                w.writerow(row)
        self._note(f"Intended signal for {len(osc_ids)} oscillator(s) x {n} frames written to {intended_path.name}")

        # --- probes ------------------------------------------------------------
        factor = area_factor(plan.width, prof.verification.analysis_max_width)
        masks_small = {k: area_downscale(m, factor) for k, m in masks_full.items()}
        probes = build_probes(prof, masks_small)
        reader = ProbeReader(probes, factor, masks_full)
        k_p = len(probes)
        intended_p = np.full((n, k_p), np.nan)
        limited_p = np.full((n, k_p), np.nan)
        applied_p = np.full((n, k_p), np.nan)
        coupling_acc = np.zeros((k_p, len(osc_ids)))
        coupling_cnt = 0
        sample_frames = set(np.linspace(0, n - 1, min(self.coupling_samples, n)).astype(int).tolist())

        # --- encoders ------------------------------------------------------------
        trimmed = plan.start > 0 or plan.end < info.duration - 1e-3
        audio_src = prof.source_path if info.has_audio and enc.audio != "none" else None
        meta = {"comment": f"RhodopSIN {__version__} experiment {prof.id}"} if not prof.blinded_names else {}
        cmd = build_ffmpeg_command(enc, plan.width, plan.height, plan.fps, str(out_path), audio_src,
                                   plan.start, plan.duration, info.audio_codec, trimmed, meta)
        encoder = VideoEncoder(cmd, plan.width, plan.height, enc.bit_depth, str(exp_dir / "ffmpeg_output.log"))
        ctl_encoder = None
        if ctl_path is not None:
            ccmd = build_ffmpeg_command(enc, plan.width, plan.height, plan.fps, str(ctl_path), audio_src,
                                        plan.start, plan.duration, info.audio_codec, trimmed, meta)
            ctl_encoder = VideoEncoder(ccmd, plan.width, plan.height, enc.bit_depth, str(exp_dir / "ffmpeg_control.log"))
        self._note("FFmpeg command: " + " ".join(cmd))

        pres_engine = PreservationEngine(prof.preservation, prof.safety, fps)
        flash = FlashAnalyzer(fps, prof.safety) if prof.safety.flash_analysis else None
        stats_rows = []
        qscale = 65535.0 if enc.bit_depth > 8 else 255.0
        t_proc = time.time()
        try:
            for i, src in SourceSampler(info, plan, enc.bit_depth):
                self._check()
                vals = {k: float(values[i, j]) for j, k in enumerate(osc_ids)}
                delta_raw = engine.frame_delta(src, vals)
                delta, st = pres_engine.apply(src, delta_raw, i)
                out = np.clip(src + delta, 0.0, 1.0)
                q = encoder.quantize(self._dither(out, i, 0, qscale))
                encoder.write_quantized(q)
                if ctl_encoder is not None:
                    ctl_encoder.write_quantized(ctl_encoder.quantize(self._dither(src, i, 1, qscale)))
                outq = q.astype(np.float32) / np.float32(qscale)
                # probe read-outs: intended (pre-preservation, unclipped) and applied (quantised)
                intended_p[i] = reader.read_delta(src, delta_raw)
                limited_p[i] = reader.read_delta(src, out - src)
                applied_p[i] = reader.read_delta(src, outq - src)
                if i in sample_frames and osc_ids:
                    for j, k in enumerate(osc_ids):
                        o = engine.oscillators[j]
                        amp = o.amplitude if o.amplitude != 0 else 0.01
                        if o.combine == "multiply":
                            continue
                        d1 = engine.frame_delta(src, {k: amp})
                        coupling_acc[:, j] += reader.read_delta(src, d1) / amp
                    coupling_cnt += 1
                if flash is not None:
                    flash.update(outq)
                stats_rows.append(st)
                if i % 5 == 0 or i == n - 1:
                    el = time.time() - t_proc
                    eta = el / (i + 1) * (n - i - 1)
                    self._p(0.05 + 0.6 * (i + 1) / n, f"Processing frame {i + 1}/{n}  (ETA {eta:.0f} s)")
            encoder.close()
            if ctl_encoder is not None:
                ctl_encoder.close()
        except BaseException:
            encoder.abort()
            if ctl_encoder is not None:
                ctl_encoder.abort()
            for p in (out_path, ctl_path):
                if p is not None and Path(p).exists():
                    try:
                        Path(p).unlink()
                    except OSError:
                        pass
            raise
        if len(stats_rows) != n:
            self._note(f"WARNING: processed {len(stats_rows)} frames but plan expected {n}")
        coupling = {}
        if coupling_cnt:
            C = coupling_acc / coupling_cnt
            for pi, p in enumerate(probes):
                for j, k in enumerate(osc_ids):
                    coupling[(p.id, k)] = float(C[pi, j])
        flash_res = flash.result() if flash else {"skipped": True}
        if flash_res.get("general_flash_hazard") or flash_res.get("red_flash_hazard"):
            self._note("SAFETY: flash analysis flagged hazardous flashing in the output "
                       f"({flash_res.get('hazard_frame_count')} general, {flash_res.get('red_hazard_frame_count')} red frames).")
            if prof.safety.block_hazardous_export:
                (exp_dir / "BLOCKED_HAZARDOUS_OUTPUT.txt").write_text(json.dumps(flash_res, indent=2))
                for p in (out_path,):
                    if p.exists():
                        p.unlink()
                raise SafetyBlock("Flash analysis of the processed output detected potentially hazardous flashing; "
                                  "the export was deleted. See BLOCKED_HAZARDOUS_OUTPUT.txt.")

        # constraint log (nothing is changed silently)
        cons_path = exp_dir / "preservation_log.csv"
        reduced_frames = 0
        with open(cons_path, "w", newline="", encoding="utf-8") as f:
            cols = list(stats_rows[0].to_dict()) if stats_rows else []
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for st in stats_rows:
                w.writerow(st.to_dict())
                reduced_frames += int(st.reduced())
        retention = np.array([s.retention for s in stats_rows if s.requested_rms > 0]) if stats_rows else np.array([])
        pres_summary = {
            "visual_preservation_strength": prof.preservation.strength,
            "effective_amplitude_limit": pres_engine.effective_amplitude_limit,
            "effective_delta_e_limit": pres_engine.de_limit if prof.preservation.perceptual_constraint else None,
            "frames_with_reduction": reduced_frames,
            "fraction_frames_reduced": reduced_frames / max(1, len(stats_rows)),
            "mean_retention": float(retention.mean()) if retention.size else None,
            "min_retention": float(retention.min()) if retention.size else None,
            "scene_cuts": int(sum(s.scene_cut for s in stats_rows)),
            "max_amp_limited_fraction": float(max((s.amp_limited_fraction for s in stats_rows), default=0)),
            "max_perceptual_limited_fraction": float(max((s.perceptual_limited_fraction for s in stats_rows), default=0)),
            "max_gamut_limited_fraction": float(max((s.gamut_limited_fraction for s in stats_rows), default=0)),
            "min_brightness_scale": float(min((s.brightness_scale for s in stats_rows), default=1)),
            "min_contrast_scale": float(min((s.contrast_scale for s in stats_rows), default=1)),
            "min_saturation_scale": float(min((s.saturation_scale for s in stats_rows), default=1)),
        }
        if reduced_frames:
            self._note(f"Preservation/safety limits reduced the requested modulation on {reduced_frames} of "
                       f"{len(stats_rows)} frames (mean retention {pres_summary['mean_retention']:.3f}); "
                       f"see preservation_log.csv.")

        # --- steps 10-13: verification -----------------------------------------
        self._p(0.66, "Reopening export for verification")
        ref_mode = prof.verification.reference
        if ref_mode == "control" and ctl_path is None:
            self._note("Verification reference 'control' requested without a control export; using source.")
            ref_mode = "source"
        data = recover(str(out_path), plan, info, probes, factor, enc.bit_depth, ref_mode,
                       str(ctl_path) if ctl_path else None, prof.verification.metrics_stride,
                       progress=lambda f, m: self._p(0.66 + 0.26 * f, m), stop=self.stop, full_masks=masks_full)
        self._check()
        self._p(0.93, "Analysing recovered signals")
        vin = VerificationInputs(
            profile=prof, fps=fps, times=plan.times, signals=signals,
            probe_ids=[p.id for p in probes], probe_desc={p.id: p.describe() for p in probes},
            probe_component={p.id: p.component for p in probes},
            intended=intended_p, applied=applied_p, recovered=data.recovered, background=data.background,
            coupling=coupling, present=data.frame_present, timing=data.timing, sampling=sampling.to_dict(),
            limited=limited_p)
        ver = verify(vin)
        ver["notes"] = [n_ for n_ in data.notes if n_.startswith("Reference:")]
        ver["anomalies"] = [n_ for n_ in data.notes if not n_.startswith("Reference:")] + ver["anomalies"]
        if info.has_audio and enc.audio != "none":
            ver["audio"] = _audio_check(out_path, plan)
            if not ver["audio"].get("in_sync", True):
                ver["anomalies"].append(f"Audio/video duration mismatch: {ver['audio']}")
        external = _external(prof, plan, signals, [p.id for p in probes], intended_p, data.recovered, ver)

        # --- steps 14-15: reports ------------------------------------------------
        self._p(0.96, "Writing reports")
        from .report import write_frames_csv, write_html_report, write_summary_csv
        frames_csv = exp_dir / "frames.csv"
        write_frames_csv(frames_csv, plan, signals, engine.oscillators, probes, intended_p, applied_p,
                         data.recovered, data.frame_present, stats_rows, data.visual_rows)
        np.savez_compressed(
            exp_dir / "signals.npz",
            times=plan.times, source_times=plan.source_times, index_a=plan.index_a,
            osc_ids=np.array(osc_ids, dtype=object), osc_values=values,
            osc_unit=np.column_stack([signals[k].unit for k in osc_ids]) if osc_ids else np.zeros((n, 0)),
            osc_gain=np.column_stack([signals[k].gain for k in osc_ids]) if osc_ids else np.zeros((n, 0)),
            osc_freq=np.column_stack([signals[k].inst_freq for k in osc_ids]) if osc_ids else np.zeros((n, 0)),
            probe_ids=np.array([p.id for p in probes], dtype=object),
            intended=intended_p, limited=limited_p, applied=applied_p, recovered=data.recovered,
            background=data.background, export_readout=data.export_readout, present=data.frame_present,
            retention=np.array([s.retention for s in stats_rows]),
            flash_area=np.array(flash.per_frame_area if flash else []),
            coupling_keys=np.array([f"{a}|{b}" for a, b in coupling], dtype=object),
            coupling_vals=np.array(list(coupling.values()), dtype=float),
            probe_desc=np.array([p.describe() for p in probes], dtype=object),
            probe_component=np.array([p.component for p in probes], dtype=object),
            allow_pickle=True,
        )
        if blinding:
            key = {"experiment_id": prof.id, "files": {f"{k}.{prof.encoding.container}": v for k, v in blinding.items()},
                   "note": "Keep this key separate from the files during blinded evaluation."}
            (exp_dir / "blinding_key.json").write_text(json.dumps(key, indent=2))
        summary = {
            "experiment_id": prof.id,
            "name": prof.name,
            "created": prof.created,
            "completed": _dt.datetime.now().isoformat(timespec="seconds"),
            "processing_seconds": round(time.time() - t_start, 2),
            "software": {"rhodopsin": __version__, "ffmpeg": ffmpeg_version(), "python": platform.python_version(),
                         "numpy": np.__version__, "platform": platform.platform()},
            "input": info.to_dict(),
            "output": {"path": out_path.name, "metadata": data.export_info, "plan": plan.to_dict(),
                       "control": ctl_path.name if ctl_path else None,
                       "encoding": enc.__dict__, "configured_encoding": prof.encoding.__dict__,
                       "encoding_backend": self.backend_decision, "ffmpeg_executable": ffmpeg_bin(),
                       "ffmpeg_command": cmd},
            "configuration": prof.to_dict(),
            "sampling": sampling.to_dict(),
            "safety": {"configuration": safety.to_dict(), "flash_analysis": flash_res, "notice": SAFETY_NOTICE},
            "preservation": pres_summary,
            "visual_metrics": data.visual_summary,
            "timing": data.timing,
            "verification": ver,
            "external_measurement": external,
            "events": self.events,
            "baseline_only": prof.baseline_only,
            "blinded": prof.blinded_names,
        }
        from .verification import _clean
        summary = _clean(summary)
        report_json = exp_dir / "report.json"
        report_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        write_summary_csv(exp_dir / "summary.csv", summary)
        report_html = exp_dir / "report.html"
        write_html_report(report_html, summary, exp_dir / "signals.npz")
        self._p(1.0, f"Done: {ver['overall_status']}")
        files = {p.name: str(p) for p in exp_dir.iterdir()}
        return ExperimentResult(prof.id, exp_dir, out_path, ctl_path, report_html, report_json, frames_csv,
                                ver, summary, files)


def _external(prof: ExperimentProfile, plan: OutputPlan, signals, probe_ids, intended, recovered, ver) -> dict | None:
    path = prof.verification.external_measurement
    if not path:
        return None
    from .external import compare, load_measurement
    try:
        ext = load_measurement(path)
        prim = next((o for o in ver.get("oscillators", []) if o.get("probe") in probe_ids), None)
        pid = prim["probe"] if prim else probe_ids[0]
        j = probe_ids.index(pid)
        freqs = [o.frequency * o.clock_rate for o in prof.enabled_oscillators() if o.frequency_mode == "fixed"]
        res = compare(ext, plan.times, intended[:, j], recovered[:, j], float(plan.fps), freqs,
                      prof.verification.window)
        res["probe"] = pid
        res.pop("series", None)
        return res
    except Exception as exc:
        log.warning("External measurement comparison failed: %s", exc)
        return {"error": str(exc), "measurement_file": path}


def load_experiment(exp_dir: str | Path) -> dict:
    """Load the stored artefacts of a completed experiment (for analysis / re-verification)."""
    exp_dir = Path(exp_dir)
    prof = ExperimentProfile.load(exp_dir / "profile.json")
    summary = json.loads((exp_dir / "report.json").read_text(encoding="utf-8"))
    npz = np.load(exp_dir / "signals.npz", allow_pickle=True)
    data = {k: npz[k] for k in npz.files}
    out_name = summary["output"]["path"]
    ctl = summary["output"].get("control")
    return {"profile": prof, "summary": summary, "signals": data, "directory": exp_dir,
            "output_video": exp_dir / out_name, "control_video": (exp_dir / ctl) if ctl else None}


def reverify(exp_dir: str | Path, verification_overrides: dict | None = None,
             progress: ProgressFn | None = None, stop: threading.Event | None = None) -> dict:
    """Re-run recovery and analysis on an existing export (optionally with new verification settings).

    The intended/applied records and coupling matrix stored at processing time are reused;
    the export is decoded again.  Results are written to ``reverify_<timestamp>.json``.
    """
    progress = progress or (lambda f, m: None)
    ex = load_experiment(exp_dir)
    prof: ExperimentProfile = ex["profile"]
    for k, v in (verification_overrides or {}).items():
        setattr(prof.verification, k, v)
    info = probe(prof.source_path)
    plan = plan_output(info, prof.timeline, prof.encoding)
    engine = ModulationEngine(prof, plan.height, plan.width, float(plan.fps), plan.duration,
                              build_masks(prof, plan.height, plan.width))
    signals = engine.signals(plan.times)
    factor = area_factor(plan.width, prof.verification.analysis_max_width)
    masks_small = {k: area_downscale(m, factor) for k, m in engine.masks.items()}
    probes = build_probes(prof, masks_small)
    sig = ex["signals"]
    stored = list(sig["probe_ids"])
    idx = [stored.index(p.id) if p.id in stored else None for p in probes]
    n = plan.n_frames
    intended = np.column_stack([sig["intended"][:, i] if i is not None else np.full(n, np.nan) for i in idx])
    applied = np.column_stack([sig["applied"][:, i] if i is not None else np.full(n, np.nan) for i in idx])
    limited = (np.column_stack([sig["limited"][:, i] if i is not None else np.full(n, np.nan) for i in idx])
               if "limited" in sig else None)
    coupling = {tuple(k.split("|", 1)): float(v) for k, v in zip(sig["coupling_keys"], sig["coupling_vals"])}
    ref = prof.verification.reference
    ctl = ex["control_video"]
    if ref == "control" and (ctl is None or not Path(ctl).exists()):
        ref = "source"
    data = recover(str(ex["output_video"]), plan, info, probes, factor, prof.encoding.bit_depth, ref,
                   str(ctl) if ctl else None, prof.verification.metrics_stride, progress=progress, stop=stop,
                   full_masks=engine.masks)
    vin = VerificationInputs(profile=prof, fps=float(plan.fps), times=plan.times, signals=signals,
                             probe_ids=[p.id for p in probes], probe_desc={p.id: p.describe() for p in probes},
                             probe_component={p.id: p.component for p in probes}, intended=intended,
                             applied=applied, recovered=data.recovered, background=data.background,
                             coupling=coupling, present=data.frame_present, timing=data.timing, limited=limited)
    ver = verify(vin)
    ver["notes"] = [x for x in data.notes if x.startswith("Reference:")]
    ver["anomalies"] = [x for x in data.notes if not x.startswith("Reference:")] + ver["anomalies"]
    ver["visual_metrics"] = data.visual_summary
    ver["external_measurement"] = _external(prof, plan, signals, [p.id for p in probes], intended, data.recovered, ver)
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    from .verification import _clean
    ver = _clean(ver)
    (Path(exp_dir) / f"reverify_{stamp}.json").write_text(json.dumps(ver, indent=2), encoding="utf-8")
    return ver


def _audio_check(path: Path, plan: OutputPlan) -> dict:
    try:
        info = probe(path)
    except Exception as exc:
        return {"error": str(exc), "in_sync": False}
    if not info.has_audio:
        return {"audio_present": False, "in_sync": False, "note": "audio expected but not found in export"}
    v_dur = plan.duration
    a_dur = info.audio_duration
    offset = info.audio_start_time - info.start_time
    in_sync = abs(offset) < 0.05 and abs(a_dur - v_dur) < max(0.1, 2.0 / float(plan.fps))
    return {"audio_present": True, "audio_codec": info.audio_codec, "audio_duration_s": a_dur,
            "video_duration_s": v_dur, "start_offset_s": offset, "in_sync": bool(in_sync)}


def run_experiment(profile: ExperimentProfile, progress: ProgressFn | None = None,
                   stop: threading.Event | None = None) -> ExperimentResult:
    return ExperimentRunner(profile, progress, stop).run()
