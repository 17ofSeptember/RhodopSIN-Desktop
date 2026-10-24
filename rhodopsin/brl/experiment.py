"""Blind Recognition Laboratory experiment manager.

Directory layout (``<root>/<EXPERIMENT-ID>/``; nothing descriptive in any path)::

    experiment.json          public manifest: state history, hashes, commitments (no secrets)
    protected/               encrypted vault (recordings, words, features, design, key, seeds, ...)
    base/BASE-xxxx.mkv       neutral base video (shared by every condition)
    stimuli/Sxxxxxxxx.mkv    stimuli (random ids, silent, no descriptive metadata)
    participant/schedule.json  trial order for Participant Mode (trial ids + stimulus files only)
    responses/<session>.jsonl  hash-chained responses; LOCKED.json after completion
    operator/                operator working files (verification reports, masks); bundled into the
                             vault and removed at lock, restored at unblinding
    results/                 written only after unblinding (never overwritten: timestamped names)
    archive/                 exported archives

State machine: draft -> stimuli_ready -> locked -> testing -> completed -> unblinded
"""

from __future__ import annotations

import csv
import datetime as _dt
import hashlib
import io
import json
import logging
import secrets
import shutil
import threading
import zipfile
from pathlib import Path
from typing import Callable

import numpy as np

from .. import __version__
from ..core.config import ExperimentProfile, Region, target_to_component
from ..core.media import ENCODING_PRESETS, EncodingSettings, probe
from ..core.pipeline import run_experiment
from ..core.recovery import ProbeSpec, recover
from ..core.spatial import area_downscale, area_factor, build_masks
from ..core.timeline import plan_output
from . import BRL_VERSION
from .audio import AUDIO_EXT, SR, AudioFeatures, extract_features, load_audio, preprocess
from .background import BackgroundRenderer, file_sha256, generate_base
from .design import CONDITIONS, Design, generate_trials, new_id, stimulus_key
from .encoding import (EncodedSignal, active_mask, encode, match_statistics, nonspeech_audio, scramble,
                       to_oscillators)
from .responses import GENESIS, ResponseLog, ResponseLogError, all_sessions, now_iso
from .vault import Vault, VaultError

log = logging.getLogger(__name__)
ProgressFn = Callable[[float, str], None]

STATES = ("draft", "stimuli_ready", "locked", "testing", "completed", "unblinded")


class ExperimentError(RuntimeError):
    pass


def _ts() -> str:
    return _dt.datetime.now().strftime("%Y%m%d-%H%M%S")


def _sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


class BRLExperiment:
    # ------------------------------------------------------------------ lifecycle
    def __init__(self, path: str | Path):
        self.dir = Path(path)
        self.manifest_path = self.dir / "experiment.json"
        if not self.manifest_path.exists():
            raise ExperimentError(f"Not a Blind Recognition experiment directory: {path}")
        self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.id = self.manifest["experiment_id"]
        self.vault = Vault(self.dir, self.id)

    @classmethod
    def create(cls, root: str | Path, passphrase: str, title: str = "") -> "BRLExperiment":
        eid = "BRL-" + secrets.token_hex(5).upper()
        d = Path(root) / eid
        d.mkdir(parents=True, exist_ok=False)
        for sub in ("base", "stimuli", "participant", "responses", "operator", "results", "archive"):
            (d / sub).mkdir()
        manifest = {"experiment_id": eid, "format": "rhodopsin-brl-1", "created": now_iso(),
                    "software": {"rhodopsin": __version__, "brl": BRL_VERSION},
                    "state": "draft", "history": [{"state": "draft", "at": now_iso()}]}
        (d / "experiment.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        exp = cls(d)
        exp.vault.create(passphrase)
        exp.vault.put_json("meta", {"title": title, "created": manifest["created"]})
        exp.vault.put_json("recordings", {})
        exp.vault.put_json("design", Design().to_dict())
        exp.vault.put_json("events", [])
        exp._event("created", {})
        return exp

    # ------------------------------------------------------------------ helpers
    @property
    def state(self) -> str:
        return self.manifest["state"]

    def _save_manifest(self) -> None:
        tmp = self.manifest_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.manifest, indent=2), encoding="utf-8")
        tmp.replace(self.manifest_path)

    def _set_state(self, s: str) -> None:
        self.manifest["state"] = s
        self.manifest.setdefault("history", []).append({"state": s, "at": now_iso()})
        self._save_manifest()

    def _require(self, *states: str) -> None:
        if self.state not in states:
            raise ExperimentError(f"Operation not allowed in state '{self.state}' (requires {', '.join(states)})")

    def _require_unlocked(self) -> None:
        if not self.vault.unlocked:
            raise ExperimentError("Operator passphrase required (vault is locked)")

    def _event(self, action: str, details: dict) -> None:
        """Operator audit log, stored only inside the vault."""
        if not self.vault.unlocked:
            return
        ev = self.vault.get_json("events", [])
        ev.append({"at": now_iso(), "action": action, **details})
        self.vault.put_json("events", ev)

    def unlock(self, passphrase: str) -> None:
        try:
            self.vault.unlock(passphrase)
        except VaultError as exc:
            raise ExperimentError(str(exc)) from None

    def lock_session(self) -> None:
        self.vault.lock()

    # ------------------------------------------------------------------ recordings
    def recordings(self) -> dict:
        self._require_unlocked()
        return self.vault.get_json("recordings", {})

    def import_recording(self, path: str | Path, word: str, related_terms: list[str] | None = None) -> str:
        self._require_unlocked()
        self._require("draft", "stimuli_ready")
        p = Path(path)
        if p.suffix.lower() not in AUDIO_EXT:
            raise ExperimentError(f"Unsupported audio format '{p.suffix}' (supported: {', '.join(AUDIO_EXT)})")
        if not word.strip():
            raise ExperimentError("A target word or concept is required for every recording")
        data = p.read_bytes()
        x = load_audio(data)       # validates decodability; nothing is played
        rid = "R" + secrets.token_hex(3).upper()
        self.vault.put_bytes(f"audio_{rid}", data)
        recs = self.recordings()
        recs[rid] = {"original_name": p.name, "format": p.suffix.lower().lstrip("."), "word": word.strip(),
                     "related_terms": [t.strip() for t in (related_terms or []) if t.strip()],
                     "imported_at": now_iso(), "decoded_duration_s": len(x) / SR, "sha256": _sha_bytes(data)}
        self.vault.put_json("recordings", recs)
        self._invalidate_stimuli()
        self._event("import_recording", {"rec_id": rid})
        return rid

    def update_recording(self, rid: str, word: str | None = None, related_terms: list[str] | None = None) -> None:
        self._require_unlocked()
        self._require("draft", "stimuli_ready")
        recs = self.recordings()
        if word is not None:
            if not word.strip():
                raise ExperimentError("Target word cannot be empty")
            recs[rid]["word"] = word.strip()
        if related_terms is not None:
            recs[rid]["related_terms"] = [t.strip() for t in related_terms if t.strip()]
        self.vault.put_json("recordings", recs)
        self._event("update_recording", {"rec_id": rid})

    def remove_recording(self, rid: str) -> None:
        self._require_unlocked()
        self._require("draft", "stimuli_ready")
        recs = self.recordings()
        recs.pop(rid, None)
        self.vault.put_json("recordings", recs)
        for n in (f"audio_{rid}", f"prepared_{rid}", f"features_{rid}"):
            p = self.vault._path(n)
            if p.exists():
                p.unlink()
        self._invalidate_stimuli()
        self._event("remove_recording", {"rec_id": rid})

    def prepared_audio(self, rid: str) -> np.ndarray:
        self._require_unlocked()
        if not self.vault.has(f"prepared_{rid}"):
            self.prepare_recordings([rid])
        return np.load(io.BytesIO(self.vault.get_bytes(f"prepared_{rid}")))

    def features(self, rid: str) -> AudioFeatures:
        self._require_unlocked()
        if not self.vault.has(f"features_{rid}"):
            self.prepare_recordings([rid])
        return AudioFeatures.from_npz_bytes(self.vault.get_bytes(f"features_{rid}"))

    def prepare_recordings(self, rec_ids: list[str] | None = None) -> dict:
        """Trim / denoise / normalise per the design and extract features (stored encrypted)."""
        self._require_unlocked()
        design = self.design()
        recs = self.recordings()
        out = {}
        for rid in rec_ids or list(recs):
            x = load_audio(self.vault.get_bytes(f"audio_{rid}"))
            y, info = preprocess(x, SR, design.preprocess)
            buf = io.BytesIO()
            np.save(buf, y)
            self.vault.put_bytes(f"prepared_{rid}", buf.getvalue())
            f = extract_features(y, SR)
            self.vault.put_bytes(f"features_{rid}", f.to_npz_bytes())
            recs[rid]["preprocess"] = info
            recs[rid]["features"] = f.summary()
            out[rid] = recs[rid]
        self.vault.put_json("recordings", recs)
        return out

    # ------------------------------------------------------------------ design
    def design(self) -> Design:
        self._require_unlocked()
        return Design.from_dict(self.vault.get_json("design"))

    def set_design(self, design: Design) -> None:
        self._require_unlocked()
        self._require("draft", "stimuli_ready")
        old = self.vault.get_json("design")
        self.vault.put_json("design", design.to_dict())
        if old != design.to_dict():
            self._invalidate_stimuli()
            self._event("set_design", {"design_hash": design.hash()})

    def _invalidate_stimuli(self) -> None:
        if self.state == "stimuli_ready":
            self._set_state("draft")

    # ------------------------------------------------------------------ stimuli
    def _clear_generated(self) -> None:
        for sub in ("stimuli", "base"):
            for p in (self.dir / sub).glob("*"):
                p.unlink()
        shutil.rmtree(self.dir / "operator", ignore_errors=True)
        (self.dir / "operator").mkdir()

    def generate_stimuli(self, progress: ProgressFn | None = None, stop: threading.Event | None = None) -> dict:
        """Generate base video, every stimulus (via the RhodopSIN pipeline with mandatory verification),
        physical specificity checks and the randomised trial list."""
        self._require_unlocked()
        self._require("draft", "stimuli_ready")
        progress = progress or (lambda f, m: None)
        stop = stop or threading.Event()
        design = self.design()
        problems = design.validate()
        recs = self.recordings()
        if len(recs) < 2:
            problems.append("Import at least two recordings")
        if problems:
            raise ExperimentError("Design problems:\n" + "\n".join(problems))
        if self.state == "stimuli_ready" or any((self.dir / "stimuli").glob("*")):
            self._event("regenerate_stimuli", {"previous_stimuli_removed": len(list((self.dir / "stimuli").glob("*")))})
        self._clear_generated()
        rec_ids = sorted(recs)
        self.prepare_recordings(rec_ids)
        bs = design.background
        fps = float(eval_fps(bs.fps))
        n = bs.n_frames()

        # 1. base video (independent of every target)
        progress(0.01, "Generating neutral base video")
        base_path = self.dir / "base" / f"BASE-{secrets.token_hex(3).upper()}.mkv"
        base_info = generate_base(bs, base_path, bit_depth=16)

        # 2. intended signals
        seeds = {"randomization_seed": design.randomization_seed or int(secrets.randbits(31)),
                 "scramble": {}, "nonspeech": {}}
        signals: dict = {}
        for rid in rec_ids:
            x = self.prepared_audio(rid)
            for e in design.encodings:
                signals[(rid, e.id)] = encode(x, e, fps, n, bs.width, bs.height, SR,
                                              mask_dir=self.dir / "operator" / "masks" / e.id)
        specs: list[tuple] = []
        if "unmodified" in design.conditions:
            specs.append(("unmodified",))
        for rid in rec_ids:
            for e in design.encodings:
                specs.append(("encoded", rid, e.id))
            e0 = design.encodings[0].id
            if "scrambled" in design.conditions:
                specs.append(("scrambled", rid, e0))
            if "nonspeech" in design.conditions:
                specs.append(("nonspeech", rid, e0))
        enc_by_id = {e.id: e for e in design.encodings}
        stimuli: dict = {}
        intended: dict = {}
        preset = dict(ENCODING_PRESETS[design.encoding_preset])
        for k, spec in enumerate(specs):
            if stop.is_set():
                raise InterruptedError("Cancelled")
            sid = "S" + secrets.token_hex(4).upper()
            cond = spec[0]
            e = enc_by_id[spec[2]] if cond != "unmodified" else design.encodings[0]
            if cond == "encoded":
                sig = signals[(spec[1], spec[2])]
            elif cond == "scrambled":
                s_seed = int(secrets.randbits(31))
                seeds["scramble"][spec[1]] = s_seed
                sig = scramble(signals[(spec[1], spec[2])], s_seed)
            elif cond == "nonspeech":
                ns_seed = int(secrets.randbits(31))
                seeds["nonspeech"][spec[1]] = ns_seed
                xn = nonspeech_audio(self.prepared_audio(spec[1]), SR, ns_seed)
                sig = match_statistics(encode(xn, e, fps, n, bs.width, bs.height, SR,
                                              mask_dir=self.dir / "operator" / "masks" / e.id),
                                       signals[(spec[1], spec[2])])
            else:
                sig = signals[(rec_ids[0], e.id)]     # layout only; baseline mode applies no modulation
            prof = ExperimentProfile(id=sid, name="stimulus", source_path=str(base_path),
                                     output_dir=str(self.dir / "operator" / "verification"))
            prof.regions = [Region()] + list(sig.regions)
            prof.oscillators = to_oscillators(sig, e)
            prof.baseline_only = cond == "unmodified"
            prof.blinded_names = True
            prof.preservation.strength = design.preservation_strength
            prof.safety = design.safety
            prof.encoding = EncodingSettings(**preset)
            prof.encoding.audio = "none"
            prof.verification.analysis_max_width = 320
            frac0, span = k / len(specs), 1.0 / len(specs)
            res = run_experiment(prof, lambda f, m, a=frac0, s=span, i=k: progress(
                0.03 + 0.8 * (a + s * f), f"Stimulus {i + 1}/{len(specs)}: {m}"), stop)
            dst = self.dir / "stimuli" / f"{sid}.mkv"
            shutil.move(str(res.output_video), dst)
            ver = res.verification
            stimuli[sid] = {
                "key": list(spec), "condition": cond, "rec_id": spec[1] if cond != "unmodified" else None,
                "encoding_id": e.id, "file": f"stimuli/{sid}.mkv", "sha256": file_sha256(dst),
                "verification_dir": str(Path(res.directory).relative_to(self.dir)),
                "verification": _ver_summary(res.summary),
                "signal_report": sig.report if cond != "unmodified" else {"control": "unmodified (no modulation)"},
            }
            intended[sid] = sig.to_json() if cond != "unmodified" else None
        # 3. physical checks: target specificity, sham controls, background consistency
        progress(0.86, "Physical verification: target specificity and background consistency")
        phys = self._physical_checks(stimuli, signals, design, base_path, rec_ids, stop,
                                     lambda f, m: progress(0.86 + 0.1 * f, m))
        # 4. trials
        trials = generate_trials(design, rec_ids, seeds["randomization_seed"])
        key_map = {tuple(v["key"]): sid for sid, v in stimuli.items()}
        for t in trials:
            t["stimulus_id"] = key_map[stimulus_key(t)]
        self.vault.put_json("stimuli", stimuli)
        self.vault.put_json("intended_signals", {sid: v for sid, v in intended.items()})
        self.vault.put_json("encoded_targets", {f"{r}|{e}": s.to_json() for (r, e), s in signals.items()})
        self.vault.put_json("physical_checks", phys)
        self.vault.put_json("trials", trials)
        self.vault.put_json("seeds", seeds)
        self.manifest["base"] = {"file": f"base/{base_path.name}", "sha256": base_info["file_sha256"],
                                 "settings_hash": base_info["settings_hash"], "frames": base_info["frames"],
                                 "fps": base_info["fps"]}
        self.manifest["stimuli"] = {sid: v["sha256"] for sid, v in stimuli.items()}
        self._set_state("stimuli_ready")
        self._event("generated_stimuli", {"n_stimuli": len(stimuli), "n_trials": len(trials)})
        progress(1.0, f"Generated {len(stimuli)} stimuli and {len(trials)} trials")
        return {"stimuli": len(stimuli), "trials": len(trials), "physical": phys}

    def _physical_checks(self, stimuli: dict, signals: dict, design: Design, base_path: Path, rec_ids: list,
                         stop, progress) -> dict:
        """Decode every stimulus against the base and correlate the recovered layout signals with every
        target's intended signal (within the word windows)."""
        info = probe(base_path)
        prof0 = ExperimentProfile(source_path=str(base_path))
        prof0.encoding = EncodingSettings(**ENCODING_PRESETS[design.encoding_preset])
        plan = plan_output(info, prof0.timeline, prof0.encoding)
        out = {"specificity": {}, "decoded_identity": {}, "sham": {}, "background": {}, "base_sha256": file_sha256(base_path)}
        items = list(stimuli.items())
        for k, (sid, st) in enumerate(items):
            if stop.is_set():
                raise InterruptedError("Cancelled")
            enc_id = st["encoding_id"]
            ref_sig = signals[(rec_ids[0], enc_id)]
            regions = [Region()] + list(ref_sig.regions)
            p = ExperimentProfile(regions=regions)
            masks_full = build_masks(p, plan.height, plan.width)
            fac = area_factor(plan.width, 320)
            masks_small = {m: area_downscale(v, fac) for m, v in masks_full.items()}
            probes = [ProbeSpec(f"c{i}", target_to_component(c.target), c.region, weights=masks_small[c.region])
                      for i, c in enumerate(ref_sig.channels)]
            probes.append(ProbeSpec("luma_full", "luma", "full", weights=masks_small["full"]))
            data = recover(str(self.dir / st["file"]), plan, info, probes, fac, 16, "source",
                           metrics_stride=10 ** 9, full_masks=masks_full)
            rec = data.recovered[:, :-1]
            mask = active_mask(ref_sig)
            row = {}
            for rid in rec_ids:
                tgt = signals[(rid, enc_id)]
                strength = next(e.strength for e in design.encodings if e.id == enc_id)
                exp_m = (tgt.matrix() * strength).T          # (frames, channels)
                row[rid] = _layout_corr(rec[mask], exp_m[mask])
            out["specificity"][sid] = row
            vals = {r: (v if v is not None else 0.0) for r, v in row.items()}
            out["decoded_identity"][sid] = max(vals, key=lambda r: vals[r]) if any(vals.values()) else None
            out["sham"][sid] = {"recovered_rms": float(np.sqrt(np.nanmean(rec ** 2))),
                                "max_abs_correlation_any_target": float(max(abs(v) for v in vals.values()))}
            lum = data.export_readout[:, -1]
            blum = data.background[:, -1]
            out["background"][sid] = {"source_sha256_matches_base": True,
                                      "mean_luma_export": float(np.nanmean(lum)), "mean_luma_base": float(np.nanmean(blum)),
                                      "mean_luma_shift": float(np.nanmean(lum - blum)),
                                      "max_abs_luma_shift": float(np.nanmax(np.abs(lum - blum)))}
            progress((k + 1) / len(items), f"Decoded stimulus {k + 1}/{len(items)}")
        enc_ids = [s for s, v in stimuli.items() if v["condition"] == "encoded"]
        correct = [stimuli[s]["rec_id"] == out["decoded_identity"][s] for s in enc_ids]
        out["ideal_observer_identification"] = {
            "encoded_stimuli": len(enc_ids), "correct": int(sum(correct)),
            "accuracy": float(np.mean(correct)) if correct else None, "chance": 1.0 / len(rec_ids),
            "method": "argmax correlation of recovered layout signals with each target's intended signal "
                      "(within word windows); measures physically present target information, not perception"}
        return out

    # ------------------------------------------------------------------ lock
    def lock(self) -> dict:
        self._require_unlocked()
        self._require("stimuli_ready")
        design = self.design()
        trials = self.vault.get_json("trials")
        stimuli = self.vault.get_json("stimuli")
        seeds = self.vault.get_json("seeds")
        if not design.analysis.permutation_seed:
            design.analysis.permutation_seed = int(design.hash()[:8], 16)
            self.vault.put_json("design", design.to_dict())
        nonce = secrets.token_hex(16)
        seeds["key_nonce"] = nonce
        self.vault.put_json("seeds", seeds)
        key_bytes = json.dumps(trials, sort_keys=True).encode()
        n_files = self.vault.put_dir("operator_bundle", self.dir / "operator")
        shutil.rmtree(self.dir / "operator")
        (self.dir / "operator").mkdir()
        schedule = {"experiment_id": self.id, "rest_interval_s": design.rest_interval_s,
                    "max_session_minutes": design.max_session_minutes, "break_every": design.break_every,
                    "instructions": design.participant_instructions,
                    "trials": [{"index": t["index"], "trial_id": t["trial_id"],
                                "stimulus": stimuli[t["stimulus_id"]]["file"]} for t in trials]}
        sp = self.dir / "participant" / "schedule.json"
        sp.write_text(json.dumps(schedule, indent=2), encoding="utf-8")
        self.manifest.update({
            "locked_at": now_iso(),
            "design_hash": design.hash(),
            "analysis_plan": {"primary_test": design.analysis.primary_test,
                              "primary_metric": design.analysis.primary_metric, "alpha": design.analysis.alpha,
                              "confirmatory": design.analysis.confirmatory},
            "scoring_rules_version": design.scoring.version,
            "key_commitment": _sha_bytes(key_bytes + nonce.encode()),
            "schedule_sha256": file_sha256(sp),
            "n_trials": len(trials), "n_targets": len({t["rec_id"] for t in trials}),
            "vault_commitments": self.vault.ciphertext_hashes(),
        })
        self._set_state("locked")
        self._event("locked", {"design_hash": design.hash(), "operator_files_bundled": n_files})
        return {"design_hash": design.hash(), "trials": len(trials)}

    # ------------------------------------------------------------------ participant (no passphrase)
    def schedule(self) -> dict:
        self._require("locked", "testing")
        return json.loads((self.dir / "participant" / "schedule.json").read_text(encoding="utf-8"))

    def start_session(self, participant_label: str = "") -> "ParticipantSession":
        self._require("locked", "testing")
        if self.state == "locked":
            self._set_state("testing")
        return ParticipantSession(self, participant_label)

    def resume_session(self, session_id: str) -> "ParticipantSession":
        self._require("testing")
        return ParticipantSession(self, "", session_id=session_id)

    # ------------------------------------------------------------------ completion / unblinding
    def complete(self) -> dict:
        """Lock all responses (operator).  Nothing can be appended afterwards."""
        self._require_unlocked()
        self._require("testing", "locked")
        heads = {}
        rd = self.dir / "responses"
        for sid in all_sessions(rd):
            ok, msg, head = ResponseLog.verify_file(rd / f"{sid}.jsonl")
            if not ok:
                raise ExperimentError(f"Session {sid}: {msg}")
            heads[sid] = head
        lock = {"locked_at": now_iso(), "sessions": heads}
        (rd / "LOCKED.json").write_text(json.dumps(lock, indent=2), encoding="utf-8")
        self.manifest["responses_lock"] = {**lock, "sha256": file_sha256(rd / "LOCKED.json")}
        self._set_state("completed")
        self._event("completed", {"sessions": len(heads)})
        return lock

    def unblind(self) -> dict:
        self._require_unlocked()
        self._require("completed", "unblinded")
        trials = self.vault.get_json("trials")
        seeds = self.vault.get_json("seeds")
        if _sha_bytes(json.dumps(trials, sort_keys=True).encode() + seeds["key_nonce"].encode()) != \
                self.manifest.get("key_commitment"):
            raise ExperimentError("Answer key does not match the commitment recorded at lock time")
        if not any((self.dir / "operator").iterdir()):
            self.vault.get_dir("operator_bundle", self.dir / "operator")
        recs = self.recordings()
        path = self._unique(self.dir / "results" / "answer_key.csv")
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["index", "trial_id", "condition", "condition_label", "target_word", "rec_id", "encoding_id",
                        "repetition", "stimulus_id"])
            for t in trials:
                w.writerow([t["index"], t["trial_id"], t["condition"], CONDITIONS[t["condition"]],
                            recs[t["rec_id"]]["word"], t["rec_id"], t["encoding_id"], t["repetition"], t["stimulus_id"]])
        if self.state == "completed":
            self.manifest["revealed"] = {"at": now_iso(), "seeds": seeds, "key_commitment_verified": True}
            self._set_state("unblinded")
        self._event("unblinded", {})
        return {"answer_key": str(path)}

    # ------------------------------------------------------------------ data access after unblinding
    def responses_table(self) -> list[dict]:
        """One row per submitted response joined with the answer key (unblinded only)."""
        self._require_unlocked()
        self._require("unblinded")
        trials = {t["trial_id"]: t for t in self.vault.get_json("trials")}
        recs = self.recordings()
        rows = []
        rd = self.dir / "responses"
        for sid in all_sessions(rd):
            for r in ResponseLog(rd, sid).responses():
                t = trials.get(r["trial_id"])
                if t is None:
                    continue
                rows.append({**r, "condition": t["condition"], "rec_id": t["rec_id"], "word": recs[t["rec_id"]]["word"],
                             "related_terms": recs[t["rec_id"]]["related_terms"], "encoding_id": t["encoding_id"],
                             "repetition": t["repetition"], "index": t["index"], "stimulus_id": t["stimulus_id"]})
        return rows

    def targets(self) -> list[dict]:
        recs = self.recordings()
        return [{"rec_id": r, "word": v["word"], "related_terms": v["related_terms"]} for r, v in sorted(recs.items())]

    # ------------------------------------------------------------------ independent judging
    def export_judging_packet(self, k: int | None = None, seed: int | None = None) -> dict:
        """Anonymised packet for an independent reviewer: responses + shuffled candidate lists.
        No condition, trial order or target identity is included; the mapping is stored in the vault."""
        self._require_unlocked()
        self._require("unblinded")
        design = self.design()
        k = k or design.analysis.candidates_k
        rng = np.random.default_rng(seed if seed is not None else design.analysis.permutation_seed + 17)
        rows = self.responses_table()
        words = [t["word"] for t in self.targets()]
        k = min(k, len(words))
        items, key = [], {}
        order = rng.permutation(len(rows))
        for i in order:
            r = rows[i]
            decoys = [w for w in words if w != r["word"]]
            cand = [r["word"]] + list(rng.choice(decoys, size=k - 1, replace=False))
            cand = list(rng.permutation(cand))
            iid = "J" + secrets.token_hex(4).upper()
            items.append({"item_id": iid, "nothing_specific": bool(r.get("nothing_specific")),
                          "response": {f: r.get(f, "") for f in ("free_text", "primary", "secondary", "emotional",
                                                                  "notes")},
                          "candidates": cand})
            key[iid] = {"session_id": r["session_id"], "trial_id": r["trial_id"], "true": r["word"], "candidates": cand}
        stamp = _ts()
        packet = {"packet_id": f"{self.id}-J{stamp}", "k": k, "instructions": (
            "For each item, rate how well each candidate word matches the participant's description "
            "(0 = no correspondence, 100 = unmistakable). You are not told which candidate, if any, was the "
            "target. Rate every candidate independently."), "items": items}
        p = self._unique(self.dir / "results" / f"judging_packet_{stamp}.json")
        p.write_text(json.dumps(packet, indent=2, ensure_ascii=False), encoding="utf-8")
        self.vault.put_json(f"judging_key_{stamp}", {"packet_id": packet["packet_id"], "k": k, "items": key})
        self._event("export_judging_packet", {"packet": p.name, "items": len(items)})
        return {"packet": str(p), "items": len(items), "k": k}

    def import_judge_ratings(self, ratings_path: str | Path) -> dict:
        """Ratings JSON: {"packet_id": ..., "judge": ..., "ratings": {item_id: {candidate: 0-100}}}."""
        self._require_unlocked()
        self._require("unblinded")
        r = json.loads(Path(ratings_path).read_text(encoding="utf-8"))
        stamp = r["packet_id"].split("-J")[-1]
        key = self.vault.get_json(f"judging_key_{stamp}")
        res = []
        rng = np.random.default_rng(int(stamp.replace("-", "")) % (2 ** 31))
        for iid, info in key["items"].items():
            rt = r["ratings"].get(iid)
            if rt is None:
                continue
            vals = np.array([float(rt.get(c, 0.0)) for c in info["candidates"]])
            # rank of the true candidate (1 = best); ties broken at random (seeded)
            jitter = rng.random(len(vals)) * 1e-6
            order = np.argsort(-(vals + jitter))
            rank = int(np.nonzero(order == info["candidates"].index(info["true"]))[0][0]) + 1
            res.append({"item_id": iid, "session_id": info["session_id"], "trial_id": info["trial_id"],
                        "rank": rank, "k": key["k"], "true_rating": float(vals[info["candidates"].index(info["true"])]),
                        "mean_rating": float(vals.mean())})
        out = {"packet_id": r["packet_id"], "judge": r.get("judge", ""), "imported_at": now_iso(), "results": res}
        allj = self.vault.get_json("judge_results", [])
        allj.append(out)
        self.vault.put_json("judge_results", allj)
        self._event("import_judge_ratings", {"packet": r["packet_id"], "items": len(res)})
        return out

    # ------------------------------------------------------------------ analysis
    def analyze(self, write: bool = True) -> dict:
        from .analysis import analyze_experiment
        self._require_unlocked()
        self._require("unblinded")
        res = analyze_experiment(self)
        if write:
            from .report import write_results
            res["files"] = write_results(self, res)
        self._event("analyze", {})
        return res

    # ------------------------------------------------------------------ integrity
    def integrity_check(self) -> list[dict]:
        checks = []

        def add(name, ok, detail=""):
            checks.append({"check": name, "ok": bool(ok), "detail": detail})

        b = self.manifest.get("base")
        if b:
            p = self.dir / b["file"]
            add("base video hash", p.exists() and file_sha256(p) == b["sha256"], b["file"])
        for sid, h in self.manifest.get("stimuli", {}).items():
            p = self.dir / "stimuli" / f"{sid}.mkv"
            add(f"stimulus {sid} hash", p.exists() and file_sha256(p) == h)
        if "schedule_sha256" in self.manifest:
            p = self.dir / "participant" / "schedule.json"
            add("participant schedule hash", p.exists() and file_sha256(p) == self.manifest["schedule_sha256"])
        if "vault_commitments" in self.manifest:
            cur = self.vault.ciphertext_hashes()
            for name in ("trials.enc", "recordings.enc", "seeds.enc", "stimuli.enc"):
                if name in self.manifest["vault_commitments"]:
                    add(f"vault {name} unchanged since lock", cur.get(name) == self.manifest["vault_commitments"][name])
        rd = self.dir / "responses"
        for sid in all_sessions(rd):
            ok, msg, head = ResponseLog.verify_file(rd / f"{sid}.jsonl")
            add(f"response chain {sid}", ok, msg)
            lock = self.manifest.get("responses_lock")
            if lock:
                add(f"response chain {sid} matches lock", lock["sessions"].get(sid) == head)
        if self.manifest.get("responses_lock"):
            p = rd / "LOCKED.json"
            add("response lock file", p.exists() and file_sha256(p) == self.manifest["responses_lock"]["sha256"])
        if self.vault.unlocked:
            auth = self.vault.verify_all()
            for n, ok in auth.items():
                if not ok:
                    add(f"vault item {n} authenticates", False, "tampered or corrupted")
            add("all vault items authenticate", all(auth.values()))
            try:
                if "design_hash" in self.manifest:
                    add("design unchanged since lock", self.design().hash() == self.manifest["design_hash"])
            except VaultError as exc:
                add("design unchanged since lock", False, str(exc))
            try:
                if "key_commitment" in self.manifest:
                    trials = self.vault.get_json("trials")
                    seeds = self.vault.get_json("seeds")
                    add("answer key matches commitment", _sha_bytes(json.dumps(trials, sort_keys=True).encode()
                                                                    + seeds.get("key_nonce", "").encode())
                        == self.manifest["key_commitment"])
            except VaultError as exc:
                add("answer key matches commitment", False, str(exc))
        return checks

    def leak_scan(self, extra_terms: list[str] | None = None) -> list[dict]:
        """Search every non-vault file for target words, related terms and original file names."""
        self._require_unlocked()
        recs = self.recordings()
        terms = set(extra_terms or [])
        for v in recs.values():
            terms.add(v["word"])
            terms.update(v["related_terms"])
            terms.add(Path(v["original_name"]).stem)
        terms = {t for t in terms if len(t) >= 3}
        hits = []
        skip = {"protected", "archive"} | ({"results"} if self.state == "unblinded" else set())
        media = {".mkv", ".mp4", ".mov", ".wav", ".flac", ".mp3", ".m4a", ".ogg", ".npy"}
        for p in self.dir.rglob("*"):
            rel = p.relative_to(self.dir)
            if not p.is_file() or rel.parts[0] in skip:
                continue
            name = p.name.lower()
            for t in terms:
                if t.lower() in name:
                    hits.append({"file": str(rel), "term_length": len(t), "where": "file name"})
            if p.suffix.lower() in media:
                # compressed media can contain any short byte sequence by chance: scan the container's
                # textual metadata (format/stream tags, chapters) instead of raw bytes
                if p.suffix.lower() == ".npy":
                    continue
                text = _media_metadata_text(p).lower()
                where = "container metadata"
            else:
                text = p.read_bytes().decode("utf-8", "ignore").lower()
                where = "file content"
            for t in terms:
                if t.lower() in text:
                    hits.append({"file": str(rel), "term_length": len(t), "where": where})
        if self.manifest.get("stimuli"):
            for sid in self.manifest["stimuli"]:
                info = probe(self.dir / "stimuli" / f"{sid}.mkv")
                if info.has_audio:
                    hits.append({"file": f"stimuli/{sid}.mkv", "issue": "contains an audio stream"})
        return hits

    # ------------------------------------------------------------------ archive
    def export_archive(self, include_secrets: bool = True) -> Path:
        self._require("completed", "unblinded")
        if include_secrets:
            self._require_unlocked()
        path = self._unique(self.dir / "archive" / f"{self.id}_archive_{_ts()}.zip")
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            for p in sorted(self.dir.rglob("*")):
                rel = p.relative_to(self.dir)
                if p.is_file() and rel.parts[0] != "archive":
                    z.write(p, f"{self.id}/{rel.as_posix()}")
            if include_secrets:
                for name in ("recordings", "design", "trials", "seeds", "stimuli", "physical_checks", "events",
                             "judge_results"):
                    if self.vault.has(name):
                        z.writestr(f"{self.id}/revealed/{name}.json", json.dumps(self.vault.get_json(name), indent=1,
                                                                                ensure_ascii=False))
                for rid in self.recordings():
                    if self.vault.has(f"audio_{rid}"):
                        fmt = self.recordings()[rid]["format"]
                        z.writestr(f"{self.id}/revealed/audio/{rid}.{fmt}", self.vault.get_bytes(f"audio_{rid}"))
            z.writestr(f"{self.id}/integrity_check.json", json.dumps(self.integrity_check(), indent=1))
        self._event("export_archive", {"file": path.name, "secrets": include_secrets})
        return path

    # ------------------------------------------------------------------ misc
    @staticmethod
    def _unique(path: Path) -> Path:
        """Never overwrite: append -2, -3, ... if the file exists."""
        if not path.exists():
            return path
        i = 2
        while True:
            p = path.with_name(f"{path.stem}-{i}{path.suffix}")
            if not p.exists():
                return p
            i += 1

    def preview_background_frame(self, t: float = 0.0) -> np.ndarray:
        return BackgroundRenderer(self.design().background).frame(t)


def _media_metadata_text(path: Path) -> str:
    """All textual metadata FFprobe reports for a media file (format, stream and chapter tags)."""
    import subprocess
    from ..core.media import ffmpeg_bin
    res = subprocess.run([ffmpeg_bin("ffprobe"), "-v", "error", "-print_format", "json", "-show_format",
                          "-show_streams", "-show_chapters", str(path)], capture_output=True, text=True)
    try:
        d = json.loads(res.stdout or "{}")
    except json.JSONDecodeError:
        return res.stdout
    parts = [json.dumps(d.get("format", {}).get("tags", {}))]
    parts += [json.dumps(s.get("tags", {})) for s in d.get("streams", [])]
    parts += [json.dumps(c) for c in d.get("chapters", [])]
    return " ".join(parts)


def eval_fps(s: str) -> float:
    from ..core.config import parse_fps
    return float(parse_fps(s))


def _layout_corr(rec: np.ndarray, exp: np.ndarray) -> float | None:
    """Correlation of mean-removed recovered and intended layout signals (all channels pooled)."""
    if rec.size == 0:
        return None
    r = np.nan_to_num(rec - np.nanmean(rec, axis=0))
    e = exp - exp.mean(axis=0)
    den = np.sqrt((r ** 2).sum() * (e ** 2).sum())
    return float((r * e).sum() / den) if den > 0 else 0.0


def _ver_summary(s: dict) -> dict:
    v = s["verification"]
    oscs = v.get("oscillators", [])
    def mean(key):
        xs = [o[key] for o in oscs if isinstance(o.get(key), (int, float))]
        return float(np.mean(xs)) if xs else None
    return {
        "overall_status": v.get("overall_status"),
        "channel_statuses": [o.get("status") for o in oscs],
        "mean_gain_recovered_vs_intended": mean("gain_recovered_vs_intended"),
        "mean_abs_timing_lag_frames": float(np.mean([abs(o["timing_lag_frames"]) for o in oscs
                                                    if isinstance(o.get("timing_lag_frames"), (int, float))]))
        if any(isinstance(o.get("timing_lag_frames"), (int, float)) for o in oscs) else None,
        "mean_spectral_correlation": mean("spectral_correlation"),
        "mean_integrity": v.get("integrity_aggregate_mean"),
        "psnr_db_mean": s.get("visual_metrics", {}).get("psnr_db_mean"),
        "ssim_mean": s.get("visual_metrics", {}).get("ssim_mean"),
        "flash_hazard": bool(s.get("safety", {}).get("flash_analysis", {}).get("general_flash_hazard")),
        "preservation_mean_retention": s.get("preservation", {}).get("mean_retention"),
        "anomalies": len(v.get("anomalies", [])),
    }


class ParticipantSession:
    """Participant-facing API: exposes trial ids and stimulus files only."""

    def __init__(self, exp: BRLExperiment, participant_label: str, session_id: str | None = None):
        self.exp = exp
        self.schedule = exp.schedule()
        self.session_id = session_id or ("P" + secrets.token_hex(4).upper())
        self.log = ResponseLog(exp.dir / "responses", self.session_id)
        if session_id is None:
            self.log.append("event", {"event": "session_start", "participant_label": participant_label,
                                      "n_trials": len(self.schedule["trials"])})
        else:
            self.log.append("event", {"event": "session_resume"})

    def pending(self) -> list[dict]:
        done = self.log.answered_trials()
        return [t for t in self.schedule["trials"] if t["trial_id"] not in done]

    def stimulus_path(self, trial: dict) -> Path:
        return self.exp.dir / trial["stimulus"]

    def event(self, name: str, **kw) -> None:
        self.log.append("event", {"event": name, **kw})

    def submit(self, trial_id: str, fields: dict, timing: dict) -> dict:
        if trial_id in self.log.answered_trials():
            raise ResponseLogError("This trial has already been answered; responses cannot be changed")
        if trial_id not in {t["trial_id"] for t in self.schedule["trials"]}:
            raise ResponseLogError("Unknown trial")
        allowed = ("free_text", "nothing_specific", "primary", "secondary", "emotional", "confidence",
                   "impression_timing", "notes")
        payload = {k: fields.get(k) for k in allowed}
        if not payload.get("nothing_specific") and not any(str(payload.get(k) or "").strip()
                                                           for k in ("free_text", "primary", "secondary")):
            raise ResponseLogError("Describe your impressions or select 'Nothing specific came to mind'")
        c = payload.get("confidence")
        if c is not None and not (0 <= float(c) <= 100):
            raise ResponseLogError("Confidence must be between 0 and 100")
        return self.log.append("response", {"trial_id": trial_id, **payload, **timing})
