from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from .constants import BASE_SEED, C_GRID, CORE6


def restricted_cubic_basis(x, knots):
    k1, k2, k3 = knots
    d1, d2, d3 = [np.maximum(x-k, 0.0)**3 for k in knots]
    return (d1-d3)/(k3-k1) - (d2-d3)/(k3-k2)


@dataclass
class Design:
    medians: np.ndarray
    centers: np.ndarray
    scales: np.ndarray
    knots: dict
    spline_centers: dict
    spline_scales: dict
    features: list[str]
    nonlinear: list[str]


def fit_design(frame: pd.DataFrame, features, gam: bool) -> Design:
    values = frame[list(features)].to_numpy(float)
    medians = np.nanmedian(values, axis=0)
    filled = np.where(np.isnan(values), medians, values)
    logged = np.log1p(np.maximum(filled, 0))
    centers = np.median(logged, axis=0)
    scales = np.percentile(logged, 90, axis=0) - np.percentile(logged, 10, axis=0)
    scales[scales == 0] = 1
    knots, spline_centers, spline_scales = {}, {}, {}
    nonlinear = ["TB", "LDH"] if gam else []
    for feature in nonlinear:
        index = list(features).index(feature)
        k = np.percentile(logged[:, index], [10, 50, 90])
        if np.unique(k).size < 3:
            k = np.linspace(logged[:, index].min(), logged[:, index].max()+1e-9, 3)
        basis = restricted_cubic_basis(logged[:, index], k)
        knots[feature] = k
        spline_centers[feature] = np.median(basis)
        spline_scales[feature] = max(np.percentile(basis, 90)-np.percentile(basis, 10), 1e-12)
    return Design(medians, centers, scales, knots, spline_centers, spline_scales, list(features), nonlinear)


def transform(frame: pd.DataFrame, design: Design):
    values = frame[design.features].to_numpy(float)
    filled = np.where(np.isnan(values), design.medians, values)
    logged = np.log1p(np.maximum(filled, 0))
    columns = [(logged-design.centers)/design.scales]
    for feature in design.nonlinear:
        index = design.features.index(feature)
        basis = restricted_cubic_basis(logged[:, index], design.knots[feature])
        columns.append(((basis-design.spline_centers[feature])/design.spline_scales[feature])[:, None])
    return np.column_stack(columns)


def _model(c, seed):
    return LogisticRegression(C=c, penalty="l2", solver="liblinear", max_iter=10_000, random_state=seed)


def tune(frame, y, gam, splitter, seed):
    candidates = []
    for c in C_GRID:
        losses = []
        for fold, (train, test) in enumerate(splitter.split(frame, y)):
            design = fit_design(frame.iloc[train], CORE6, gam)
            fitted = _model(c, seed+fold).fit(transform(frame.iloc[train], design), y[train])
            losses.append(brier_score_loss(y[test], fitted.predict_proba(transform(frame.iloc[test], design))[:, 1]))
        candidates.append((c, np.mean(losses), np.std(losses, ddof=1)/np.sqrt(len(losses))))
    best = min(candidates, key=lambda row: row[1])
    return min((row for row in candidates if row[1] <= best[1]+best[2]), key=lambda row: row[0])[0]


def evaluate_gam(frame: pd.DataFrame, y, gam: bool, cohort: str):
    y = np.asarray(y, dtype=int)
    rows, predictions = [], []
    for repeat in range(10):
        outer = StratifiedKFold(5, shuffle=True, random_state=BASE_SEED+repeat)
        probability = np.full(len(y), np.nan)
        for fold, (train, test) in enumerate(outer.split(frame, y)):
            inner = StratifiedKFold(3, shuffle=True, random_state=BASE_SEED+1000+repeat*10+fold)
            c = tune(frame.iloc[train], y[train], gam, inner, BASE_SEED+2000+repeat*10+fold)
            design = fit_design(frame.iloc[train], CORE6, gam)
            fitted = _model(c, BASE_SEED+3000+repeat*10+fold).fit(transform(frame.iloc[train], design), y[train])
            probability[test] = fitted.predict_proba(transform(frame.iloc[test], design))[:, 1]
        rows.append({
            "cohort": cohort, "model": "Restricted GAM" if gam else "Matched linear L2", "repeat": repeat+1,
            "auc": roc_auc_score(y, probability), "brier": brier_score_loss(y, probability),
        })
        predictions.append(probability)
    return pd.DataFrame(rows), np.mean(predictions, axis=0)


def gam_sensitivity(X, y, lpd_mask):
    rows, prediction_rows = [], []
    for cohort, keep in [("Full cohort", np.ones(len(y), dtype=bool)), ("LPD excluded", ~np.asarray(lpd_mask, dtype=bool))]:
        local_x = X.loc[keep, list(CORE6)].reset_index(drop=True)
        local_y = np.asarray(y)[keep]
        for gam in (False, True):
            detail, probability = evaluate_gam(local_x, local_y, gam, cohort)
            rows.append(detail)
            prediction_rows.append(pd.DataFrame({"cohort": cohort, "model": detail.model.iloc[0], "outcome": local_y, "probability": probability}))
    repeats = pd.concat(rows, ignore_index=True)
    summary = repeats.groupby(["cohort", "model"], as_index=False).agg(
        auc_mean=("auc", "mean"), auc_sd=("auc", "std"), brier_mean=("brier", "mean"), brier_sd=("brier", "std")
    )
    return summary, repeats, pd.concat(prediction_rows, ignore_index=True)


def partial_effects(X: pd.DataFrame, y, bootstrap_repeats: int = 200):
    frame = X[list(CORE6)].reset_index(drop=True)
    y = np.asarray(y, dtype=int)
    gd = fit_design(frame, CORE6, True); gm = _model(3.0, 90001).fit(transform(frame, gd), y)
    ld = fit_design(frame, CORE6, False); lm = _model(3.0, 90002).fit(transform(frame, ld), y)
    rows = []
    for feature in ("TB", "LDH"):
        observed = frame[feature].dropna().to_numpy(float)
        grid = np.exp(np.linspace(np.log(max(np.percentile(observed, 2), 1e-6)), np.log(np.percentile(observed, 98)), 120))
        def curve(design, fitted, local_frame=frame):
            base = pd.DataFrame({name: np.repeat(np.nanmedian(local_frame[name]), len(grid)) for name in CORE6})
            base[feature] = grid
            reference = base.iloc[[0]].copy(); reference[feature] = np.nanmedian(local_frame[feature])
            return fitted.decision_function(transform(base, design))-fitted.decision_function(transform(reference, design))[0]
        nonlinear, linear = curve(gd, gm), curve(ld, lm)
        rng = np.random.default_rng(BASE_SEED+99000+(feature == "LDH")); boot = []
        idx0, idx1 = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
        for iteration in range(bootstrap_repeats):
            indices = np.r_[rng.choice(idx0, len(idx0), replace=True), rng.choice(idx1, len(idx1), replace=True)]
            sample, sample_y = frame.iloc[indices].reset_index(drop=True), y[indices]
            design = fit_design(sample, CORE6, True)
            fitted = _model(3.0, BASE_SEED+iteration).fit(transform(sample, design), sample_y)
            base = pd.DataFrame({name: np.repeat(np.nanmedian(sample[name]), len(grid)) for name in CORE6})
            base[feature] = grid
            reference = base.iloc[[0]].copy(); reference[feature] = np.nanmedian(sample[feature])
            boot.append(fitted.decision_function(transform(base, design))-fitted.decision_function(transform(reference, design))[0])
        low, high = np.percentile(np.vstack(boot), [2.5, 97.5], axis=0)
        rows.append(pd.DataFrame({"feature": feature, "grid": grid, "gam_effect": nonlinear, "linear_effect": linear, "lower_95": low, "upper_95": high}))
    return pd.concat(rows, ignore_index=True)
