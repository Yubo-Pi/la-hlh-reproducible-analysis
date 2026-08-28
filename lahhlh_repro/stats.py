from __future__ import annotations

import math

import numpy as np
from scipy.stats import norm


def bh_adjust(values) -> np.ndarray:
    p = np.asarray(values, dtype=float)
    order = np.argsort(p)
    ranked = p[order]
    adjusted = np.minimum.accumulate((ranked * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    result = np.empty_like(adjusted)
    result[order] = np.clip(adjusted, 0, 1)
    return result


def wilson_interval(successes: int, total: int, alpha: float = 0.05) -> tuple[float, float]:
    if total == 0:
        return np.nan, np.nan
    z = norm.ppf(1 - alpha / 2)
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return center - half, center + half


def _compute_midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    sorted_x = x[order]
    ranks = np.empty(len(x), dtype=float)
    i = 0
    while i < len(x):
        j = i
        while j < len(x) and sorted_x[j] == sorted_x[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    result = np.empty(len(x), dtype=float)
    result[order] = ranks
    return result


def delong_auc_variance(y_true, scores) -> tuple[float, float]:
    y = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    pos = scores[y == 1]
    neg = scores[y == 0]
    m, n = len(pos), len(neg)
    all_scores = np.r_[pos, neg]
    tx = _compute_midrank(pos)
    ty = _compute_midrank(neg)
    tz = _compute_midrank(all_scores)
    auc = float(tz[:m].sum() / (m * n) - (m + 1) / (2 * n))
    v01 = (tz[:m] - tx) / n
    v10 = 1 - (tz[m:] - ty) / m
    variance = float(np.var(v01, ddof=1) / m + np.var(v10, ddof=1) / n)
    return auc, variance


def delong_ci(y_true, scores, alpha: float = 0.05) -> tuple[float, float, float]:
    auc, variance = delong_auc_variance(y_true, scores)
    z = norm.ppf(1 - alpha / 2)
    half = z * math.sqrt(max(variance, 0))
    return auc, max(0.0, auc - half), min(1.0, auc + half)


def stratified_bootstrap_indices(y, repeats: int, seed: int):
    y = np.asarray(y, dtype=int)
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(y == value) for value in (0, 1)]
    for _ in range(repeats):
        yield np.r_[rng.choice(groups[0], len(groups[0]), replace=True), rng.choice(groups[1], len(groups[1]), replace=True)]

