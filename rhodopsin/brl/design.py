"""Experiment design, analysis plan and seeded trial randomisation."""

from __future__ import annotations

import copy
import hashlib
import json
import secrets
from dataclasses import asdict, dataclass, field

import numpy as np

from ..core.config import SafetySettings
from .audio import PreprocessSettings
from .background import BackgroundSettings
from .encoding import EncodingProfile

CONDITIONS = {
    "encoded": "A - Encoded stimulus",
    "unmodified": "B - Unmodified control",
    "scrambled": "C - Scrambled signal control",
    "nonspeech": "D - Matched non-speech control",
}
PRIMARY_METRICS = {
    "exact": "exact match (normalised token or phrase)",
    "exact_or_stem": "exact or same word stem",
    "related": "exact, stem or prespecified related term",
    "level": "graded level 0-3 (3 exact/stem, 2 related, 1 phonetic/orthographic, 0 none)",
    "judge_rank": "independent judge: rank of the true target among k candidates",
}
PRIMARY_TESTS = {
    "encoded_vs_controls_permutation": "Encoded vs pooled controls, condition-label permutation test (one-sided)",
    "target_permutation": "Encoded trials, target-label permutation test (one-sided)",
    "judge_rank_binomial": "Judge top-rank hits on encoded trials vs 1/k, exact binomial test (one-sided)",
}


@dataclass
class ScoringRules:
    version: str = "rhodopsin-text-scoring-1"
    fields: list = field(default_factory=lambda: ["free_text", "primary", "secondary"])
    stemmer: str = "suffix-v1"
    orthographic_threshold: float = 0.6      # character-trigram Jaccard
    phonetic: str = "soundex"
    use_related_terms: bool = True
    semantic_backend: str = "none"           # none | sentence-transformers:<model>
    semantic_threshold: float = 0.5


@dataclass
class AnalysisPlan:
    primary_test: str = "encoded_vs_controls_permutation"
    primary_metric: str = "exact_or_stem"
    alpha: float = 0.05
    n_permutations: int = 10000
    permutation_seed: int = 0               # 0 = derived from the design hash at lock time
    candidates_k: int = 4                   # forced-choice candidates per trial for judges (target + k-1 decoys)
    confirmatory: bool = True
    notes: str = ""


@dataclass
class Design:
    conditions: list = field(default_factory=lambda: ["encoded", "unmodified", "scrambled", "nonspeech"])
    repetitions: int = 2                    # presentations of each target per condition
    max_trials: int = 0                     # 0 = all; otherwise a condition-stratified random subset
    randomization_seed: int = 0             # 0 = drawn at random when trials are generated
    avoid_consecutive_target: bool = True
    rest_interval_s: float = 10.0
    max_session_minutes: float = 30.0
    break_every: int = 8
    preprocess: PreprocessSettings = field(default_factory=PreprocessSettings)
    background: BackgroundSettings = field(default_factory=BackgroundSettings)
    encodings: list = field(default_factory=lambda: [EncodingProfile()])
    preservation_strength: float = 0.3
    safety: SafetySettings = field(default_factory=SafetySettings)
    encoding_preset: str = "Analytical lossless 16-bit - FFV1 RGB (MKV)"
    analysis: AnalysisPlan = field(default_factory=AnalysisPlan)
    scoring: ScoringRules = field(default_factory=ScoringRules)
    participant_instructions: str = (
        "You will watch a series of short, silent videos. After each video, describe any words, images, "
        "concepts, memories or impressions that came to mind. There are no right or wrong answers, and "
        "'Nothing specific came to mind' is always a valid response.")

    # ------------------------------------------------------------------ serialisation
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Design":
        d = copy.deepcopy(d)
        kw = {}
        for k, v in d.items():
            if k == "preprocess":
                kw[k] = PreprocessSettings(**v)
            elif k == "background":
                kw[k] = BackgroundSettings(**v)
            elif k == "encodings":
                kw[k] = [EncodingProfile.from_dict(e) for e in v]
            elif k == "safety":
                kw[k] = SafetySettings(**{a: b for a, b in v.items() if a in SafetySettings.__dataclass_fields__})
            elif k == "analysis":
                kw[k] = AnalysisPlan(**v)
            elif k == "scoring":
                kw[k] = ScoringRules(**v)
            elif k in cls.__dataclass_fields__:
                kw[k] = v
        return cls(**kw)

    def hash(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()

    def validate(self) -> list[str]:
        p = []
        if not self.conditions:
            p.append("Select at least one condition")
        if "encoded" not in self.conditions:
            p.append("The encoded condition is required (it is the condition under test)")
        if len(self.conditions) < 2:
            p.append("At least one control condition is required to estimate false-match rates")
        for c in self.conditions:
            if c not in CONDITIONS:
                p.append(f"Unknown condition '{c}'")
        if self.repetitions < 1:
            p.append("Repetitions must be >= 1")
        ids = [e.id for e in self.encodings]
        if not ids or len(set(ids)) != len(ids):
            p.append("Encoding profiles need unique ids (at least one)")
        if self.analysis.primary_test == "judge_rank_binomial" and self.analysis.primary_metric != "judge_rank":
            p.append("judge_rank_binomial requires primary_metric 'judge_rank'")
        if self.analysis.candidates_k < 2:
            p.append("Judging needs at least 2 candidates per trial")
        bs = self.background
        for e in self.encodings:
            pl = e.placement
            span = pl.fixed_span_s if pl.fixed_span_s > 0 else 2.0 * pl.time_stretch
            need = pl.lead_in_s + pl.repetitions * span + (pl.repetitions - 1) * pl.gap_s
            if need > bs.duration:
                p.append(f"Encoding {e.id}: placement needs about {need:.1f} s but the video is {bs.duration:g} s")
            if self.safety.gradual_transitions and pl.lead_in_s < self.safety.min_fade_s:
                p.append(f"Encoding {e.id}: lead-in {pl.lead_in_s:g} s is shorter than the safety fade "
                         f"{self.safety.min_fade_s:g} s (the fade would distort the first word)")
        return p


def new_id(n: int = 8) -> str:
    return secrets.token_hex(n // 2).upper()


# --------------------------------------------------------------------------
# Trials
# --------------------------------------------------------------------------

def generate_trials(design: Design, rec_ids: list[str], seed: int) -> list[dict]:
    """Balanced, seeded trial list.

    Every target is presented ``repetitions`` times in every selected condition (the encoded condition
    once per encoding profile).  Control trials carry a *nominal* target, which is never embedded in an
    unmodified control; scoring control responses against nominal targets estimates false-match rates.
    The order is a seeded permutation; with ``avoid_consecutive_target`` a seeded swap-repair removes
    immediate repetitions of the same target where the counts allow it.  Trial ids are random.
    """
    rng = np.random.default_rng(seed)
    cells = []
    for rid in rec_ids:
        for cond in design.conditions:
            encs = [e.id for e in design.encodings] if cond == "encoded" else [design.encodings[0].id]
            for enc in encs:
                for rep in range(design.repetitions):
                    cells.append({"condition": cond, "rec_id": rid, "encoding_id": enc, "repetition": rep})
    if design.max_trials and design.max_trials < len(cells):
        # condition-stratified subsample
        by_c: dict[str, list] = {}
        for c in cells:
            by_c.setdefault(c["condition"], []).append(c)
        quota = {k: int(round(design.max_trials * len(v) / len(cells))) for k, v in by_c.items()}
        cells = []
        for k, v in by_c.items():
            idx = rng.permutation(len(v))[: max(1, quota[k])]
            cells += [v[i] for i in sorted(idx)]
    order = list(rng.permutation(len(cells)))
    if design.avoid_consecutive_target and len(set(rec_ids)) > 1:
        order = _repair_consecutive(order, [c["rec_id"] for c in cells], rng)
    trials = []
    used = set()
    for pos, i in enumerate(order):
        tid = "T" + secrets.token_hex(4).upper()
        while tid in used:
            tid = "T" + secrets.token_hex(4).upper()
        used.add(tid)
        trials.append({"index": pos, "trial_id": tid, **cells[i]})
    return trials


def _repair_consecutive(order: list, labels: list, rng: np.random.Generator, max_passes: int = 200) -> list:
    """Seeded swap-repair: wherever position i repeats the target at i-1, swap it with a randomly chosen
    later position whose target differs from its new neighbours.  Leaves the multiset unchanged."""
    order = list(order)
    n = len(order)
    for _ in range(max_passes):
        changed = False
        for i in range(1, n):
            if labels[order[i]] != labels[order[i - 1]]:
                continue
            cand = []
            for j in range(n):
                if j in (i, i - 1):
                    continue
                a, b = labels[order[j]], labels[order[i]]
                ok_i = a != labels[order[i - 1]] and (i + 1 >= n or a != labels[order[i + 1]] or i + 1 == j)
                ok_j = (j == 0 or labels[order[j - 1]] != b or j - 1 == i) and (j + 1 >= n or labels[order[j + 1]] != b or j + 1 == i)
                if ok_i and ok_j:
                    cand.append(j)
            if cand:
                j = int(rng.choice(cand))
                order[i], order[j] = order[j], order[i]
                changed = True
        if not changed:
            break
    return order


def stimulus_key(trial: dict) -> tuple:
    """Trials sharing a key use the same stimulus file."""
    c = trial["condition"]
    if c == "unmodified":
        return ("unmodified",)
    return (c, trial["rec_id"], trial["encoding_id"])
