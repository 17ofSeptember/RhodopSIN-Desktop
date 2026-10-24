"""Blind Recognition Laboratory validation tests (synthetic recordings and artificial targets only)."""

import json
import os
import shutil
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import pytest

from rhodopsin.brl import scoring, stats
from rhodopsin.brl.audio import SR, extract_features, load_audio, synth_word, write_wav
from rhodopsin.brl.background import BG_METHODS, BackgroundRenderer, BackgroundSettings, generate_base
from rhodopsin.brl.design import Design, ScoringRules, generate_trials
from rhodopsin.brl.encoding import EncodingProfile, MappingRow, Placement, encode, scramble
from rhodopsin.brl.experiment import BRLExperiment, ExperimentError
from rhodopsin.brl.responses import ResponseLog, ResponseLogError
from rhodopsin.brl.vault import VaultError
from rhodopsin.core.media import ffmpeg_bin, probe

PASS = "test passphrase 123"
WORDS = ["lantern", "orchard", "velvet"]


def _audio_files(d: Path) -> list[tuple[Path, str]]:
    out = []
    for i, (w, ext) in enumerate(zip(WORDS, ("wav", "flac", "mp3"))):
        p = write_wav(d / f"{w}.wav", synth_word(40 + i, syllables=i + 1))
        if ext != "wav":
            q = d / f"{w}.{ext}"
            subprocess.run([ffmpeg_bin(), "-y", "-loglevel", "error", "-i", str(p), str(q)], check=True)
            p.unlink()
            p = q
        out.append((p, w))
    return out


@pytest.fixture(scope="module")
def locked_exp(tmp_path_factory):
    d = tmp_path_factory.mktemp("brl")
    files = _audio_files(d)
    exp = BRLExperiment.create(d / "exps", PASS, "unit test")
    for p, w in files:
        exp.import_recording(p, w, related_terms=["lamp", "light"] if w == "lantern" else [])
    des = exp.design()
    bs = des.background
    bs.width, bs.height, bs.fps, bs.duration = 160, 90, "30", 6.0
    des.encodings[0].placement = Placement(lead_in_s=1.5, repetitions=2, gap_s=0.5, fixed_span_s=1.5)
    des.repetitions = 2
    des.rest_interval_s = 0
    des.analysis.n_permutations = 2000
    exp.set_design(des)
    res = exp.generate_stimuli()
    snapshot = d / "snapshot_stimuli_ready"
    shutil.copytree(exp.dir, snapshot)
    exp.lock()
    exp.lock_session()
    return {"dir": exp.dir, "root": d, "gen": res, "files": files, "pre_lock_copy": snapshot}


def _copy(locked_exp, name) -> BRLExperiment:
    dst = locked_exp["root"] / name
    shutil.copytree(locked_exp["dir"], dst)
    return BRLExperiment(dst)


# --------------------------------------------------------------------------- audio
def test_audio_import_formats_and_feature_accuracy(tmp_path):
    t = np.arange(int(0.8 * SR)) / SR
    x = np.zeros_like(t)
    m = (t >= 0.2) & (t < 0.6)
    x[m] = sum(np.sin(2 * np.pi * 180 * h * t[m]) / h for h in range(1, 6)) * 0.4
    wav = write_wav(tmp_path / "tone.wav", x)
    for ext in ("flac", "mp3", "m4a", "ogg"):
        q = tmp_path / f"tone.{ext}"
        subprocess.run([ffmpeg_bin(), "-y", "-loglevel", "error", "-i", str(wav), str(q)], check=True)
        y = load_audio(q)
        assert abs(len(y) / SR - 0.8) < 0.1, ext
    f = extract_features(load_audio(wav), SR)
    assert abs(f.f0_median - 180) < 1.0
    assert abs(f.onset_s - 0.2) < 0.03 and abs(f.offset_s - 0.6) < 0.03
    assert 0.3 < f.voiced_fraction < 0.7
    t2 = np.arange(SR) / SR
    g = extract_features((0.5 * np.sin(2 * np.pi * 2000 * t2)).astype(np.float32), SR)
    assert abs(g.centroid_mean - 2000) < 20
    assert int(np.argmax(g.band_env.mean(axis=1))) == 2   # 837-2420 Hz band


def test_operator_imports_several_recordings(locked_exp):
    exp = BRLExperiment(locked_exp["dir"])
    exp.unlock(PASS)
    recs = exp.recordings()
    assert len(recs) == 3 and sorted(r["word"] for r in recs.values()) == sorted(WORDS)
    assert {r["format"] for r in recs.values()} == {"wav", "flac", "mp3"}
    exp.lock_session()


# --------------------------------------------------------------------------- blinding / leakage
def test_participant_mode_cannot_access_secrets(locked_exp):
    exp = BRLExperiment(locked_exp["dir"])
    with pytest.raises(ExperimentError):
        exp.recordings()
    with pytest.raises(ExperimentError):
        exp.unlock("wrong passphrase")
    sched = exp.schedule()
    assert set(sched["trials"][0]) == {"index", "trial_id", "stimulus"}
    for p in exp.dir.rglob("*"):
        if p.is_file() and p.suffix in (".enc", ".json", ".jsonl", ".csv", ".html", ".txt", ".log"):
            data = p.read_bytes().lower()
            for w in WORDS + ["lamp"]:
                assert w.encode() not in data, f"{w} found in {p}"
    names = " ".join(p.name for p in exp.dir.rglob("*")).lower()
    assert not any(w in names for w in WORDS)


def test_exported_videos_silent_and_metadata_clean(locked_exp):
    exp = BRLExperiment(locked_exp["dir"])
    exp.unlock(PASS)
    assert exp.leak_scan() == []
    for p in (exp.dir / "stimuli").glob("*.mkv"):
        info = probe(p)
        assert not info.has_audio
        assert p.stem.startswith("S") and len(p.stem) == 9
    exp.lock_session()


def test_vault_items_are_authenticated(locked_exp, tmp_path):
    exp = _copy(locked_exp, "tamper_vault")
    exp.unlock(PASS)
    p = exp.vault._path("trials")
    b = bytearray(p.read_bytes())
    b[-1] ^= 0x01
    p.write_bytes(bytes(b))
    with pytest.raises(VaultError):
        exp.vault.get_json("trials")
    checks = {c["check"]: c["ok"] for c in exp.integrity_check()}
    assert checks["vault trials.enc unchanged since lock"] is False


# --------------------------------------------------------------------------- determinism
def test_feature_to_visual_mapping_is_deterministic():
    x = synth_word(7)
    for m in "ABCDE":
        prof = EncodingProfile(method=m, layout="stripes_v", rows=[MappingRow("envelope"), MappingRow("band_2", target="cb")]
                               if m in "DE" else [])
        a = encode(x, prof, 30.0, 180, 160, 90)
        b = encode(x.copy(), prof, 30.0, 180, 160, 90)
        assert all(np.array_equal(c1.values, c2.values) for c1, c2 in zip(a.channels, b.channels))


def test_neutral_backgrounds_reproducible(tmp_path):
    for m in BG_METHODS:
        bs = BackgroundSettings(method=m, width=96, height=54, seed=3)
        assert np.array_equal(BackgroundRenderer(bs).frame(1.3), BackgroundRenderer(bs).frame(1.3))
    bs = BackgroundSettings(method="filtered_noise", width=96, height=54, fps="30", duration=1.0, seed=9)
    a = generate_base(bs, tmp_path / "a.mkv")
    b = generate_base(bs, tmp_path / "b.mkv")
    assert a["file_sha256"] == b["file_sha256"]
    bs.seed = 10
    assert generate_base(bs, tmp_path / "c.mkv")["file_sha256"] != a["file_sha256"]


def test_randomization_reproducible_and_balanced():
    d = Design(repetitions=3)
    recs = ["R1", "R2", "R3", "R4"]
    a, b = generate_trials(d, recs, 42), generate_trials(d, recs, 42)
    key = lambda ts: [(t["condition"], t["rec_id"], t["repetition"]) for t in ts]
    assert key(a) == key(b)
    assert key(generate_trials(d, recs, 43)) != key(a)
    assert len(a) == 4 * 4 * 3
    for c in d.conditions:
        for r in recs:
            assert sum(1 for t in a if t["condition"] == c and t["rec_id"] == r) == 3
    seq = [t["rec_id"] for t in a]
    assert all(x != y for x, y in zip(seq, seq[1:]))


def test_all_conditions_share_the_same_base(locked_exp):
    exp = BRLExperiment(locked_exp["dir"])
    exp.unlock(PASS)
    exp_dir = locked_exp["pre_lock_copy"]
    base_sha = exp.manifest["base"]["sha256"]
    for rep in (exp_dir / "operator" / "verification").glob("*/profile.json"):
        prof = json.loads(rep.read_text())
        assert Path(prof["source_path"]).name == Path(exp.manifest["base"]["file"]).name
    phys = exp.vault.get_json("physical_checks")
    assert phys["base_sha256"] == base_sha
    st = exp.vault.get_json("stimuli")
    # unmodified control is pixel-identical to the base
    unmod = [s for s, v in st.items() if v["condition"] == "unmodified"][0]
    assert phys["background"][unmod]["max_abs_luma_shift"] == 0.0
    exp.lock_session()


# --------------------------------------------------------------------------- physical verification
def test_encoded_signals_survive_export(locked_exp):
    exp = BRLExperiment(locked_exp["dir"])
    exp.unlock(PASS)
    st = exp.vault.get_json("stimuli")
    phys = exp.vault.get_json("physical_checks")
    for sid, v in st.items():
        if v["condition"] == "unmodified":
            assert v["verification"]["overall_status"] == "CONTROL - NO MODULATION DETECTED"
            continue
        assert v["verification"]["overall_status"] == "VERIFIED", (sid, v["verification"])
        assert abs(v["verification"]["mean_gain_recovered_vs_intended"] - 1) < 0.02
        assert v["verification"]["mean_abs_timing_lag_frames"] < 0.25
    io_ = phys["ideal_observer_identification"]
    assert io_["accuracy"] == 1.0
    for sid, v in st.items():
        if v["condition"] == "encoded":
            assert phys["specificity"][sid][v["rec_id"]] > 0.95
    exp.lock_session()


def test_sham_controls_free_of_target_modulation(locked_exp):
    exp = BRLExperiment(locked_exp["dir"])
    exp.unlock(PASS)
    st = exp.vault.get_json("stimuli")
    phys = exp.vault.get_json("physical_checks")
    for sid, v in st.items():
        if v["condition"] == "unmodified":
            assert phys["sham"][sid]["recovered_rms"] == 0.0
            assert phys["sham"][sid]["max_abs_correlation_any_target"] == 0.0
        if v["condition"] == "scrambled":
            enc = [s for s, w in st.items() if w["condition"] == "encoded" and w["rec_id"] == v["rec_id"]][0]
            assert abs(phys["specificity"][sid][v["rec_id"]]) < 0.2
            assert phys["specificity"][enc][v["rec_id"]] > 0.95
    exp.lock_session()


# --------------------------------------------------------------------------- responses
def test_responses_locked_tamper_evident_and_key_hidden(locked_exp):
    exp = _copy(locked_exp, "responses")
    s = exp.start_session("P1")
    trials = s.pending()
    s.submit(trials[0]["trial_id"], {"free_text": "a soft glow"}, {"playback_completed": True})
    with pytest.raises(ResponseLogError):
        s.submit(trials[0]["trial_id"], {"free_text": "changed my mind"}, {"playback_completed": True})
    with pytest.raises(ResponseLogError):
        s.submit(trials[1]["trial_id"], {}, {"playback_completed": True})   # empty and not "nothing specific"
    s.submit(trials[1]["trial_id"], {"nothing_specific": True}, {"playback_completed": True})
    exp.unlock(PASS)
    with pytest.raises(ExperimentError):
        exp.responses_table()           # key is not joined before completion
    with pytest.raises(ExperimentError):
        exp.unblind()
    ok, _, _ = ResponseLog.verify_file(s.log.path)
    assert ok
    exp.complete()
    with pytest.raises(ResponseLogError):
        s.submit(trials[2]["trial_id"], {"free_text": "late"}, {"playback_completed": True})
    lines = s.log.path.read_text(encoding="utf-8").splitlines()
    rec = json.loads(lines[1])
    rec["free_text"] = "edited"
    lines[1] = json.dumps(rec)
    s.log.path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    ok, msg, _ = ResponseLog.verify_file(s.log.path)
    assert not ok and "altered" in msg
    assert not all(c["ok"] for c in exp.integrity_check())


# --------------------------------------------------------------------------- analysis
def _run_participant(exp: BRLExperiment, oracle: bool, seed: int = 0):
    """Simulated participants: 'oracle' reports the concealed word on encoded trials only
    (a perfect perceiver, used to show the analysis detects a real effect); otherwise responses
    are random target words regardless of condition (no information)."""
    exp.unlock(PASS)
    key = {t["trial_id"]: t for t in exp.vault.get_json("trials")}
    words = {r: v["word"] for r, v in exp.recordings().items()}
    exp.lock_session()
    rng = np.random.default_rng(seed)
    s = exp.start_session("SIM")
    for t in s.pending():
        k = key[t["trial_id"]]
        if oracle:
            text = f"I think of {words[k['rec_id']]}" if k["condition"] == "encoded" else "grey drifting fog"
        else:
            text = str(rng.choice(sorted(words.values())))
        s.submit(t["trial_id"], {"free_text": text, "confidence": int(rng.integers(0, 101))},
                 {"playback_completed": True})
    exp.unlock(PASS)
    exp.complete()
    exp.unblind()
    return exp


def test_analysis_detects_real_effect_and_not_null(locked_exp):
    oracle = _run_participant(_copy(locked_exp, "oracle"), oracle=True)
    r = oracle.analyze()
    c = r["confirmatory"]
    assert c["status"] == "confirmatory" and c["p_value"] < 0.01
    assert r["by_condition"]["encoded"]["exact"]["rate"] == 1.0
    assert r["by_condition"]["unmodified"]["exact"]["rate"] == 0.0
    assert Path(r["files"]["html"]).exists() and Path(r["files"]["csv"]).exists()
    null = _run_participant(_copy(locked_exp, "null"), oracle=False, seed=5)
    rn = null.analyze(write=False)
    assert rn["confirmatory"]["p_value"] > 0.05
    # false-match rate is estimated from mismatched pairs (random words match other targets ~1/3 of the time)
    assert 0.2 < rn["false_match_rate"]["rate"] < 0.5


def test_results_reproducible_and_judging_roundtrip(locked_exp, tmp_path):
    exp = _run_participant(_copy(locked_exp, "repro"), oracle=True)
    a = exp.analyze(write=False)
    b = exp.analyze(write=False)
    assert a["confirmatory"] == b["confirmatory"] and a["by_condition"] == b["by_condition"]
    pk = exp.export_judging_packet(k=3, seed=1)
    packet = json.loads(Path(pk["packet"]).read_text(encoding="utf-8"))
    txt = json.dumps(packet).lower()
    assert "condition" not in txt and "trial_id" not in txt and "encoded" not in txt
    # a judge who rates the candidate mentioned in the response highest
    ratings = {}
    for it in packet["items"]:
        resp = it["response"]["free_text"].lower()
        ratings[it["item_id"]] = {c: (100 if c in resp else 0) for c in it["candidates"]}
    rp = tmp_path / "ratings.json"
    rp.write_text(json.dumps({"packet_id": packet["packet_id"], "judge": "J1", "ratings": ratings}))
    exp.import_judge_ratings(rp)
    r = exp.analyze(write=False)
    js = r["exploratory"]["independent_judging"]["by_condition"]
    assert js["encoded"]["top_rank_hits"] == js["encoded"]["n"]
    assert js["encoded"]["binomial_p_greater"] < 0.01


def test_archive_sufficient_for_independent_review(locked_exp):
    exp = _run_participant(_copy(locked_exp, "archive"), oracle=False, seed=2)
    exp.analyze()
    p = exp.export_archive(include_secrets=True)
    names = zipfile.ZipFile(p).namelist()
    for need in ("experiment.json", "participant/schedule.json", "responses/LOCKED.json", "revealed/trials.json",
                 "revealed/design.json", "revealed/seeds.json", "revealed/recordings.json", "integrity_check.json"):
        assert any(n.endswith(need) for n in names), need
    assert any("/stimuli/" in n for n in names) and any("/base/" in n for n in names)
    assert any("/results/results_" in n for n in names)
    assert sum(1 for n in names if "/revealed/audio/" in n) == 3
    assert all(c["ok"] for c in exp.integrity_check())
    with pytest.raises(ExperimentError):
        BRLExperiment(locked_exp["dir"]).export_archive(include_secrets=False)   # not completed


# --------------------------------------------------------------------------- scoring / stats units
def test_scoring_rules_separate_exact_from_loose():
    rules = ScoringRules()
    s = scoring.score({"free_text": "Lanterns glowing by the sea"}, "lantern", ["lamp"], rules)
    assert s["exact"] == 0 and s["stem"] == 1 and s["level"] == 3
    s = scoring.score({"free_text": "an old lamp"}, "lantern", ["lamp"], rules)
    assert s["exact"] == 0 and s["stem"] == 0 and s["related"] == 1 and s["level"] == 2
    s = scoring.score({"free_text": "lantirn"}, "lantern", [], rules)     # misspelling: same Soundex
    assert s["exact"] == s["stem"] == s["related"] == 0 and s["phonetic"] == 1 and s["level"] == 1
    s = scoring.score({"free_text": "lanterm"}, "lantern", [], rules)     # trigram Jaccard 0.6
    assert s["orthographic_match"] == 1 and s["exact"] == 0 and s["level"] == 1
    s = scoring.score({"free_text": "lantern", "nothing_specific": True}, "lantern", [], rules)
    assert s["level"] == 0
    s = scoring.score({"primary": "ice cream"}, "ice cream", [], rules)
    assert s["exact"] == 1
    assert scoring.soundex("Robert") == scoring.soundex("Rupert") == "R163"


def test_statistics_primitives():
    lo, hi = stats.wilson(5, 10)
    assert abs(lo - 0.2366) < 1e-3 and abs(hi - 0.7634) < 1e-3
    assert stats.binomial_greater(10, 10, 0.25) < 1e-5
    r = stats.permutation_condition(np.ones(20), np.array([True] * 10 + [False] * 10), 500, 1)
    assert r["statistic"] == 0 and r["p_value"] == 1.0
    S = np.eye(4)
    r = stats.permutation_targets(S, np.arange(4), 2000, 3)
    assert r["statistic"] == 1.0 and r["p_value"] < 0.06


def test_design_validation_catches_problems():
    d = Design(conditions=["encoded"])
    assert any("control" in p for p in d.validate())
    d = Design()
    d.background.duration = 3.0
    assert any("placement needs" in p for p in d.validate())


# --------------------------------------------------------------------------- GUI
def test_operator_and_participant_gui(locked_exp, tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from rhodopsin.gui.brl_workspace import BRLWorkspace
    from rhodopsin.gui.participant_window import ParticipantWindow
    exp = _copy(locked_exp, "gui")
    ws = BRLWorkspace()
    ws.exp = exp
    exp.unlock(PASS)
    ws._loaded()
    assert ws.reveal.isChecked() is False
    assert "●" in ws.rec_table.item(0, 3).text()      # targets masked by default
    exp.lock_session()
    pw = ParticipantWindow(exp.dir, fullscreen=False)
    pw.consent.setChecked(True)
    pw._begin()
    assert pw.stack.currentWidget() is pw.p_prep
    assert "Trial 1 of" in pw.lbl_trial.text()
    texts = " ".join(w.text() for w in pw.findChildren(type(pw.lbl_trial)))
    assert not any(w in texts.lower() for w in WORDS)
    pw.close()
    app.processEvents()
