"""Statistics for blinded recognition experiments.

* Wilson score intervals for proportions
* exact one-sided binomial tests (forced-choice judging, chance = 1/k)
* permutation tests (seeded, Monte-Carlo, p = (1 + #{T* >= T}) / (1 + B)):
    - condition-label permutation: does the encoded condition score higher than the controls?
    - target-label permutation: do encoded responses match *their own* targets better than other
      encoded trials' targets?
* bootstrap percentile intervals for differences of means
* Spearman rank correlation for order / learning effects
* approximate minimum detectable difference (two proportions, alpha, 80 % power)
"""

from __future__ import annotations

import math

import numpy as np
from scipy import stats


def wilson(k: float, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def binomial_greater(k: int, n: int, p0: float) -> float:
    if n <= 0:
        return float("nan")
    return float(stats.binomtest(int(k), int(n), p0, alternative="greater").pvalue)


def permutation_condition(scores: np.ndarray, is_encoded: np.ndarray, B: int, seed: int) -> dict:
    """T = mean(encoded) - mean(controls); labels permuted across trials."""
    s = np.asarray(scores, float)
    e = np.asarray(is_encoded, bool)
    if e.sum() == 0 or (~e).sum() == 0:
        return {"statistic": None, "p_value": None, "note": "needs both encoded and control trials"}
    T = s[e].mean() - s[~e].mean()
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(B):
        p = rng.permutation(e)
        if s[p].mean() - s[~p].mean() >= T - 1e-12:
            ge += 1
    return {"statistic": float(T), "p_value": (1 + ge) / (1 + B), "permutations": B, "seed": seed,
            "null": "condition labels exchangeable"}


def permutation_targets(score_matrix: np.ndarray, true_idx: np.ndarray, B: int, seed: int) -> dict:
    """score_matrix[i, j] = score of response i against candidate target j.
    T = mean_i S[i, true_i]; null: true target labels permuted across trials."""
    S = np.asarray(score_matrix, float)
    t = np.asarray(true_idx, int)
    if len(t) == 0:
        return {"statistic": None, "p_value": None, "note": "no trials"}
    T = S[np.arange(len(t)), t].mean()
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(B):
        p = rng.permutation(t)
        if S[np.arange(len(t)), p].mean() >= T - 1e-12:
            ge += 1
    return {"statistic": float(T), "p_value": (1 + ge) / (1 + B), "permutations": B, "seed": seed,
            "null": "target labels exchangeable across trials (preserves the target frequency distribution)"}


def bootstrap_diff(a: np.ndarray, b: np.ndarray, B: int = 5000, seed: int = 0) -> tuple[float, float]:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) == 0 or len(b) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    d = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(B)]
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def spearman(x, y) -> dict:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return {"rho": None, "p_value": None}
    r = stats.spearmanr(x, y)
    return {"rho": float(r.statistic), "p_value": float(r.pvalue)}


def min_detectable_difference(n1: int, n2: int, p0: float, alpha: float = 0.05, power: float = 0.8) -> float | None:
    """Smallest true difference p1 - p0 detectable (one-sided, normal approximation)."""
    if n1 <= 0 or n2 <= 0:
        return None
    za = stats.norm.ppf(1 - alpha)
    zb = stats.norm.ppf(power)
    p0 = min(max(p0, 1e-3), 0.999)
    for d in np.linspace(0.001, 1 - p0, 2000):
        p1 = p0 + d
        pb = (n1 * p1 + n2 * p0) / (n1 + n2)
        se0 = math.sqrt(pb * (1 - pb) * (1 / n1 + 1 / n2))
        se1 = math.sqrt(p1 * (1 - p1) / n1 + p0 * (1 - p0) / n2)
        if (d - za * se0) / se1 >= zb:
            return float(d)
    return None
