"""Experimental results and statistical analysis.

Principal outcome: do responses contain target-specific information *beyond what appears in the
control conditions*?  Exactly one test is confirmatory - the one named in the analysis plan that was
fixed (and hashed) at lock time.  Everything else is labelled exploratory.  A result is never called
successful because an impression can be associated with a target in hindsight.

Validity of a response: submitted (text or explicit "nothing specific") and playback watched to the
end (``playback_completed``).  Incomplete trials are reported, not imputed.
"""

from __future__ import annotations

import numpy as np

from .design import CONDITIONS, PRIMARY_METRICS, PRIMARY_TESTS
from .scoring import method_description, metric_value, score
from .stats import (binomial_greater, bootstrap_diff, min_detectable_difference, permutation_condition,
                    permutation_targets, spearman, wilson)

MEASURES = ("exact", "stem", "related", "phonetic", "orthographic_match")


def _rate(vals) -> dict:
    v = np.asarray(vals, float)
    n = len(v)
    if n == 0:
        return {"n": 0, "rate": None, "ci95": [None, None]}
    k = float(v.sum())
    lo, hi = wilson(k, n)
    return {"n": n, "k": k, "rate": k / n, "ci95": [lo, hi]}


def analyze_experiment(exp) -> dict:
    design = exp.design()
    plan, rules = design.analysis, design.scoring
    targets = exp.targets()
    words = [t["word"] for t in targets]
    related = {t["word"]: t["related_terms"] for t in targets}
    rows = exp.responses_table()
    n_sched = exp.manifest.get("n_trials")
    for r in rows:
        r["valid"] = bool(r.get("playback_completed", True))
        r["scores_true"] = score(r, r["word"], related[r["word"]], rules)
        r["scores_all"] = {w: score(r, w, related[w], rules) for w in words}
    valid = [r for r in rows if r["valid"]]
    metric = plan.primary_metric if plan.primary_metric != "judge_rank" else "exact_or_stem"
    is_enc = np.array([r["condition"] == "encoded" for r in valid])

    # ---------------------------------------------------------------- descriptive
    by_cond = {}
    for c in CONDITIONS:
        rs = [r for r in valid if r["condition"] == c]
        if not rs:
            continue
        d = {"label": CONDITIONS[c], "n": len(rs)}
        for m in MEASURES:
            d[m] = _rate([r["scores_true"][m] for r in rs])
        d["exact_or_stem"] = _rate([metric_value(r["scores_true"], "exact_or_stem") for r in rs])
        d["related_any"] = _rate([metric_value(r["scores_true"], "related") for r in rs])
        d["mean_level"] = float(np.mean([r["scores_true"]["level"] for r in rs]))
        d["nothing_specific"] = _rate([bool(r.get("nothing_specific")) for r in rs])
        conf = [float(r["confidence"]) for r in rs if r.get("confidence") is not None]
        d["confidence"] = {"n": len(conf), "mean": float(np.mean(conf)) if conf else None,
                           "median": float(np.median(conf)) if conf else None,
                           "histogram": np.histogram(conf, bins=10, range=(0, 100))[0].tolist() if conf else []}
        sem = [r["scores_true"]["semantic"] for r in rs if r["scores_true"]["semantic"] is not None]
        d["semantic_mean"] = float(np.mean(sem)) if sem else None
        by_cond[c] = d

    # false matches: responses scored against non-target candidates (mismatched pairs)
    mism = [metric_value(r["scores_all"][w], metric) for r in valid for w in words if w != r["word"]]
    false_match = {"metric": metric, **_rate(mism), "description":
                   "primary metric of every valid response against every non-target word (mismatched pairs)"}
    ctrl = [metric_value(r["scores_true"], metric) for r in valid if r["condition"] != "encoded"]
    control_nominal = {"metric": metric, **_rate(ctrl), "description":
                       "control-condition responses scored against their nominal (non-embedded or scrambled) targets"}

    # ---------------------------------------------------------------- confirmatory
    conf = {"test": plan.primary_test, "test_description": PRIMARY_TESTS.get(plan.primary_test),
            "metric": plan.primary_metric, "metric_description": PRIMARY_METRICS.get(plan.primary_metric),
            "alpha": plan.alpha, "permutations": plan.n_permutations, "seed": plan.permutation_seed}
    locked_hash = exp.manifest.get("design_hash")
    conf["plan_fixed_before_testing"] = bool(locked_hash and locked_hash == design.hash())
    conf["status"] = "confirmatory" if (plan.confirmatory and conf["plan_fixed_before_testing"]) else "exploratory"
    judge = _judge_summary(exp, valid)
    if plan.primary_test == "encoded_vs_controls_permutation":
        s = np.array([metric_value(r["scores_true"], metric) for r in valid])
        conf.update(permutation_condition(s, is_enc, plan.n_permutations, plan.permutation_seed))
        conf["encoded_mean"] = float(s[is_enc].mean()) if is_enc.any() else None
        conf["control_mean"] = float(s[~is_enc].mean()) if (~is_enc).any() else None
        conf["difference_ci95_bootstrap"] = list(bootstrap_diff(s[is_enc], s[~is_enc], seed=plan.permutation_seed))
    elif plan.primary_test == "target_permutation":
        enc = [r for r in valid if r["condition"] == "encoded"]
        S = np.array([[metric_value(r["scores_all"][w], metric) for w in words] for r in enc]) if enc else np.zeros((0, 0))
        ti = np.array([words.index(r["word"]) for r in enc], int)
        conf.update(permutation_targets(S, ti, plan.n_permutations, plan.permutation_seed))
    elif plan.primary_test == "judge_rank_binomial":
        js = judge.get("by_condition", {}).get("encoded")
        if js:
            conf.update({"hits": js["top_rank_hits"], "n": js["n"], "chance": js["chance"],
                         "p_value": binomial_greater(js["top_rank_hits"], js["n"], js["chance"])})
        else:
            conf.update({"p_value": None, "note": "no independent judge ratings imported yet"})
    p = conf.get("p_value")
    if p is None:
        conf["decision"] = "not evaluable"
    elif p < plan.alpha:
        conf["decision"] = (f"p = {p:.4g} < alpha = {plan.alpha:g}: the data are inconsistent with the null hypothesis "
                            f"of no target-specific information beyond the controls ({conf['status']}).")
    else:
        conf["decision"] = (f"p = {p:.4g} >= alpha = {plan.alpha:g}: no evidence of target-specific information beyond "
                            f"the controls ({conf['status']}). This is not proof of absence.")

    # ---------------------------------------------------------------- exploratory
    expl = {}
    enc_rows = [r for r in valid if r["condition"] == "encoded"]
    by_enc = {}
    for e in design.encodings:
        rs = [r for r in enc_rows if r["encoding_id"] == e.id]
        by_enc[e.id] = {"description": e.describe(), "method": e.method, "strength": e.strength,
                        "primary": _rate([metric_value(r["scores_true"], metric) for r in rs]),
                        "related_any": _rate([metric_value(r["scores_true"], "related") for r in rs])}
    expl["by_encoding_profile"] = by_enc
    expl["order_effect_encoded"] = spearman([r["index"] for r in enc_rows],
                                            [metric_value(r["scores_true"], metric) for r in enc_rows])
    ctrl_rows = [r for r in valid if r["condition"] != "encoded"]
    expl["order_effect_controls"] = spearman([r["index"] for r in ctrl_rows],
                                             [metric_value(r["scores_true"], metric) for r in ctrl_rows])
    reps = sorted({r["repetition"] for r in valid})
    expl["by_repetition"] = {str(k): _rate([metric_value(r["scores_true"], metric) for r in valid
                                            if r["repetition"] == k and r["condition"] == "encoded"]) for k in reps}
    n_bl = max(1, len(valid) // 4)
    sorted_rows = sorted(valid, key=lambda r: r["index"])
    expl["by_block"] = [_rate([metric_value(r["scores_true"], metric) for r in sorted_rows[i:i + n_bl]])
                        for i in range(0, len(sorted_rows), n_bl)]
    conf_vals = [(float(r["confidence"]), metric_value(r["scores_true"], metric)) for r in valid
                 if r.get("confidence") is not None]
    expl["confidence_vs_match"] = spearman([c for c, _ in conf_vals], [m for _, m in conf_vals])
    if plan.primary_test != "target_permutation" and enc_rows:
        S = np.array([[metric_value(r["scores_all"][w], metric) for w in words] for r in enc_rows])
        ti = np.array([words.index(r["word"]) for r in enc_rows], int)
        expl["target_permutation"] = permutation_targets(S, ti, plan.n_permutations, plan.permutation_seed + 1)
    if plan.primary_test != "encoded_vs_controls_permutation" and ctrl_rows and enc_rows:
        s = np.array([metric_value(r["scores_true"], metric) for r in valid])
        expl["encoded_vs_controls_permutation"] = permutation_condition(s, is_enc, plan.n_permutations,
                                                                        plan.permutation_seed + 2)
    for c in ("unmodified", "scrambled", "nonspeech"):
        rs = [metric_value(r["scores_true"], metric) for r in valid if r["condition"] == c]
        if rs and enc_rows:
            expl[f"encoded_minus_{c}"] = {
                "difference": float(np.mean([metric_value(r["scores_true"], metric) for r in enc_rows]) - np.mean(rs)),
                "ci95_bootstrap": list(bootstrap_diff([metric_value(r["scores_true"], metric) for r in enc_rows], rs,
                                                      seed=plan.permutation_seed + 3))}
    if judge:
        expl["independent_judging"] = judge

    # ---------------------------------------------------------------- sample size
    base_rate = control_nominal["rate"] if control_nominal["rate"] is not None else (false_match["rate"] or 0.0)
    n_e, n_c = int(is_enc.sum()), int((~is_enc).sum())
    mdd = min_detectable_difference(n_e, n_c, base_rate or 0.01, plan.alpha) if metric != "level" else None
    sample = {"valid_encoded": n_e, "valid_controls": n_c, "targets": len(words),
              "min_detectable_difference_80pct_power": mdd,
              "note": "Small samples can only detect large effects; a non-significant result with a large minimum "
                      "detectable difference is uninformative rather than negative."}

    phys = exp.vault.get_json("physical_checks", {})
    return {
        "experiment_id": exp.id,
        "counts": {"scheduled_trials": n_sched, "responses": len(rows), "valid_responses": len(valid),
                   "incomplete_playback": len(rows) - len(valid), "targets": len(words),
                   "sessions": len({r["session_id"] for r in rows})},
        "scoring_method": method_description(rules),
        "by_condition": by_cond,
        "false_match_rate": false_match,
        "control_nominal_rate": control_nominal,
        "confirmatory": conf,
        "exploratory": expl,
        "sample_size": sample,
        "physical_signal": phys.get("ideal_observer_identification"),
        "cautions": [
            "Exactly one test (the prespecified confirmatory test) supports inferential claims; all other analyses "
            "are exploratory and uncorrected for multiple comparisons.",
            "Physical presence of target information in the video (ideal-observer identification) does not imply "
            "that an observer perceived or recognised it.",
            "Automated matching measures lexical correspondence only; related-term and phonetic/orthographic "
            "matches are reported separately and are not equivalent to recognition.",
            "Control conditions preserve timing and low-level statistics; differences between encoded and control "
            "conditions are the relevant comparison, not raw match counts.",
        ],
        "trial_rows": [{k: r.get(k) for k in ("session_id", "trial_id", "index", "condition", "encoding_id", "repetition",
                                             "word", "free_text", "primary", "secondary", "emotional", "confidence",
                                             "impression_timing", "nothing_specific", "valid")}
                       | {f"score_{m}": r["scores_true"][m] for m in ("exact", "stem", "related", "phonetic",
                                                                     "orthographic", "level")}
                       for r in rows],
    }


def _judge_summary(exp, valid: list[dict]) -> dict:
    judges = exp.vault.get_json("judge_results", [])
    if not judges:
        return {}
    cond = {(r["session_id"], r["trial_id"]): r["condition"] for r in valid}
    out = {"packets": [j["packet_id"] for j in judges], "by_condition": {}}
    agg: dict = {}
    for j in judges:
        for it in j["results"]:
            c = cond.get((it["session_id"], it["trial_id"]))
            if c is None:
                continue
            agg.setdefault(c, []).append(it)
    for c, items in agg.items():
        k = items[0]["k"]
        hits = sum(1 for i in items if i["rank"] == 1)
        n = len(items)
        ranks = [i["rank"] for i in items]
        out["by_condition"][c] = {"n": n, "k": k, "chance": 1.0 / k, "top_rank_hits": hits,
                                  "hit_rate": hits / n, "ci95": list(wilson(hits, n)),
                                  "mean_rank": float(np.mean(ranks)), "expected_mean_rank": (k + 1) / 2,
                                  "binomial_p_greater": binomial_greater(hits, n, 1.0 / k)}
    return out
