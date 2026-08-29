from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from .constants import BASE_SEED, C_GRID, L1_RATIO_GRID, OUTER_FOLDS, OUTER_REPEATS, PANEL_SIZES


def model_pipeline(c: float, family: str = "l2", l1_ratio: float | None = None, seed: int = BASE_SEED) -> Pipeline:
    if family == "l2":
        # The manuscript's outer-validation runs used liblinear.  The separately published
        # all-data research specification used lbfgs and is fitted explicitly below.
        classifier = LogisticRegression(penalty="l2", C=c, solver="liblinear", max_iter=20_000, random_state=20260722)
    elif family == "elastic":
        classifier = LogisticRegression(
            penalty="elasticnet", C=c, l1_ratio=l1_ratio, solver="saga", max_iter=100_000,
            tol=1e-6, random_state=seed,
        )
    else:
        raise ValueError(f"Unknown family: {family}")
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler(quantile_range=(10, 90))),
        ("classifier", classifier),
    ])


def fit_recalibrator(y, probability) -> LogisticRegression:
    probability = np.clip(np.asarray(probability, dtype=float), 1e-6, 1 - 1e-6)
    logits = np.log(probability / (1 - probability)).reshape(-1, 1)
    model = LogisticRegression(penalty=None, solver="lbfgs", max_iter=100_000, tol=1e-12)
    return model.fit(logits, y)


def apply_recalibrator(model: LogisticRegression, probability) -> np.ndarray:
    probability = np.clip(np.asarray(probability, dtype=float), 1e-6, 1 - 1e-6)
    logits = np.log(probability / (1 - probability)).reshape(-1, 1)
    return model.predict_proba(logits)[:, 1]


def tune_model(X: pd.DataFrame, y: np.ndarray, splitter, family: str, seed: int):
    splits = list(splitter.split(X, y))
    grid = [(c, None) for c in C_GRID] if family == "l2" else [(c, ratio) for c in C_GRID for ratio in L1_RATIO_GRID]
    rows = []
    for c, ratio in grid:
        oof = np.full(len(y), np.nan)
        losses = []
        for train, validation in splits:
            fitted = model_pipeline(c, family, ratio, seed).fit(X.iloc[train], y[train])
            probability = fitted.predict_proba(X.iloc[validation])[:, 1]
            oof[validation] = probability
            losses.append(brier_score_loss(y[validation], probability))
        rows.append({
            "C": c, "l1_ratio": ratio, "mean_brier": float(np.mean(losses)),
            "se_brier": float(np.std(losses, ddof=1) / math.sqrt(len(losses))), "oof": oof,
        })
    best = min(rows, key=lambda item: item["mean_brier"])
    eligible = [item for item in rows if item["mean_brier"] <= best["mean_brier"] + best["se_brier"]]
    if family == "l2":
        chosen = min(eligible, key=lambda item: item["C"])
    else:
        chosen = min(eligible, key=lambda item: (item["C"], -item["l1_ratio"]))
    return chosen, rows


def operating_threshold(y, probability, target: float = 0.90) -> float:
    positive = np.sort(np.asarray(probability, dtype=float)[np.asarray(y, dtype=int) == 1])
    # Legacy implementation: use the first positive observation after the lowest
    # (1-target) fraction. This is retained so the published operating rule is reproducible.
    index = max(0, int(np.ceil((1 - target) * len(positive))) - 1)
    return float(positive[index])


def calibration_stats(y, probability) -> dict[str, float]:
    p = np.clip(np.asarray(probability, dtype=float), 1e-6, 1 - 1e-6)
    logits = np.log(p / (1 - p))
    fitted = LogisticRegression(penalty=None, solver="lbfgs", max_iter=100_000, tol=1e-12).fit(logits.reshape(-1, 1), y)

    def score(alpha):
        return float(np.sum(y - 1 / (1 + np.exp(-(alpha + logits)))))

    return {
        "calibration_in_the_large": float(brentq(score, -20, 20)),
        "calibration_slope": float(fitted.coef_[0, 0]),
        "joint_intercept": float(fitted.intercept_[0]),
    }


def binary_metrics(y, probability, threshold) -> dict[str, float | int]:
    prediction = np.asarray(probability) >= threshold
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    divide = lambda numerator, denominator: float(numerator / denominator) if denominator else np.nan
    return {
        "sensitivity": divide(tp, tp + fn), "specificity": divide(tn, tn + fp),
        "ppv": divide(tp, tp + fp), "npv": divide(tn, tn + fn),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }


@dataclass
class ModelEvaluation:
    summary: dict
    predictions: pd.DataFrame
    repeats: pd.DataFrame
    operating: pd.DataFrame
    tuning: pd.DataFrame
    coefficients: pd.DataFrame
    aggregated: pd.DataFrame


def evaluate_model(X: pd.DataFrame, y, family: str, label: str, study_ids, seed_base: int = BASE_SEED) -> ModelEvaluation:
    y = np.asarray(y, dtype=int)
    predictions, thresholds, tuning_rows, coefficient_rows = [], [], [], []
    for repeat in range(OUTER_REPEATS):
        outer = StratifiedKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=seed_base + repeat)
        for fold, (train, test) in enumerate(outer.split(X, y), 1):
            seed = seed_base + repeat * 100 + fold
            inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
            chosen, _ = tune_model(X.iloc[train], y[train], inner, family, seed)
            fitted = model_pipeline(chosen["C"], family, chosen["l1_ratio"], seed).fit(X.iloc[train], y[train])
            raw_test = fitted.predict_proba(X.iloc[test])[:, 1]
            recalibrator = fit_recalibrator(y[train], chosen["oof"])
            calibrated_test = apply_recalibrator(recalibrator, raw_test)
            calibrated_train_oof = apply_recalibrator(recalibrator, chosen["oof"])
            threshold = operating_threshold(y[train], calibrated_train_oof)
            thresholds.append({"repeat": repeat + 1, "fold": fold, "threshold": threshold})
            tuning_rows.append({
                "model": label, "repeat": repeat + 1, "fold": fold, "C": chosen["C"],
                "l1_ratio": chosen["l1_ratio"], "inner_brier": chosen["mean_brier"],
                "calibration_intercept": float(recalibrator.intercept_[0]),
                "calibration_slope": float(recalibrator.coef_[0, 0]),
            })
            coefficients = fitted.named_steps["classifier"].coef_[0]
            coefficient_rows.extend({
                "model": label, "repeat": repeat + 1, "fold": fold, "feature": feature,
                "coefficient": float(coefficient), "selected": int(abs(coefficient) > 1e-8),
            } for feature, coefficient in zip(X.columns, coefficients))
            for index, actual, raw_p, calibrated_p in zip(test, y[test], raw_test, calibrated_test):
                predictions.append({
                    "model": label, "patient_index": int(index), "study_id": str(study_ids[index]),
                    "outcome": int(actual), "repeat": repeat + 1, "fold": fold,
                    "raw_probability": float(raw_p), "calibrated_probability": float(calibrated_p),
                    "threshold": threshold, "classification": int(calibrated_p >= threshold),
                })
    prediction_frame = pd.DataFrame(predictions)
    repeat_rows, operating_rows = [], []
    for repeat, group in prediction_frame.groupby("repeat"):
        repeat_rows.append({
            "model": label, "repeat": int(repeat),
            "auc": roc_auc_score(group.outcome, group.calibrated_probability),
            "raw_auc": roc_auc_score(group.outcome, group.raw_probability),
            "brier": brier_score_loss(group.outcome, group.calibrated_probability),
            **calibration_stats(group.outcome.to_numpy(), group.calibrated_probability.to_numpy()),
        })
        operating_rows.append({"model": label, "repeat": int(repeat), **binary_metrics(group.outcome, group.classification, 0.5)})
    repeats = pd.DataFrame(repeat_rows)
    operating = pd.DataFrame(operating_rows)
    aggregated = prediction_frame.groupby(["patient_index", "study_id", "outcome"], as_index=False).agg(
        raw_probability=("raw_probability", "mean"), calibrated_probability=("calibrated_probability", "mean")
    ).sort_values("patient_index")
    # Manuscript calibration was pooled over all repeated outer-test predictions;
    # discrimination was calculated from fold-specific calibrated probabilities.
    cal = calibration_stats(prediction_frame.outcome.to_numpy(), prediction_frame.calibrated_probability.to_numpy())
    threshold_frame = pd.DataFrame(thresholds)
    coefficients = pd.DataFrame(coefficient_rows)
    summary = {
        "model": label, "n": int(len(y)),
        "mean_predictors": float(coefficients.groupby(["repeat", "fold"]).selected.sum().mean()),
        "aggregated_auc": float(roc_auc_score(aggregated.outcome, aggregated.calibrated_probability)),
        "aggregated_raw_auc": float(roc_auc_score(aggregated.outcome, aggregated.raw_probability)),
        "repeat_auc_mean": float(repeats.auc.mean()), "repeat_auc_sd": float(repeats.auc.std(ddof=1)),
        "repeat_brier_mean": float(repeats.brier.mean()), "repeat_brier_sd": float(repeats.brier.std(ddof=1)),
        **cal,
        "threshold_median": float(threshold_frame.threshold.median()),
        "threshold_q1": float(threshold_frame.threshold.quantile(0.25)),
        "threshold_q3": float(threshold_frame.threshold.quantile(0.75)),
        "sensitivity_mean": float(operating.sensitivity.mean()), "sensitivity_sd": float(operating.sensitivity.std(ddof=1)),
        "specificity_mean": float(operating.specificity.mean()), "specificity_sd": float(operating.specificity.std(ddof=1)),
        "ppv_mean": float(operating.ppv.mean()), "npv_mean": float(operating.npv.mean()),
    }
    return ModelEvaluation(summary, prediction_frame, repeats, operating, pd.DataFrame(tuning_rows), coefficients, aggregated)


def representative_order(X: pd.DataFrame, y, impute: bool = True) -> tuple[list[str], pd.DataFrame]:
    y = np.asarray(y, dtype=int)
    if impute:
        analysis = pd.DataFrame(SimpleImputer(strategy="median").fit_transform(X), columns=X.columns, index=X.index)
    else:
        analysis = X.copy()
    relevance = {}
    for feature in analysis.columns:
        observed = analysis[feature].notna().to_numpy()
        relevance[feature] = abs(2 * roc_auc_score(y[observed], analysis.loc[observed, feature]) - 1)
    correlation = analysis.corr(method="spearman").abs()
    selected, rows = [], []
    while len(selected) < len(analysis.columns):
        scored = []
        for feature in analysis.columns:
            if feature in selected:
                continue
            redundancy = 0.0 if not selected else float(correlation.loc[feature, selected].mean())
            scored.append((relevance[feature] - redundancy, relevance[feature], -redundancy, feature))
        score, rel, negative_redundancy, feature = max(scored)
        selected.append(feature)
        rows.append({
            "rank": len(selected), "feature": feature, "relevance": rel,
            "redundancy": -negative_redundancy, "selection_score": score,
        })
    return selected, pd.DataFrame(rows)


def discovery_stability(X, y, size: int = 6, seed_base: int = BASE_SEED, subsample_seed: int = 72026, resamples: int = 500):
    y = np.asarray(y, dtype=int)
    outer_count = Counter()
    for repeat in range(OUTER_REPEATS):
        outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed_base + repeat)
        for train, _ in outer.split(X, y):
            outer_count.update(representative_order(X.iloc[train], y[train], impute=True)[0][:size])
    rng = np.random.default_rng(subsample_seed)
    class_indices = [np.flatnonzero(y == value) for value in (0, 1)]
    take = [round(len(indices) * 0.8) for indices in class_indices]
    subsample_count = Counter()
    for _ in range(resamples):
        sample = np.concatenate([
            rng.choice(indices, count, replace=False)
            for indices, count in zip(class_indices, take)
        ])
        subsample_count.update(representative_order(X.iloc[sample], y[sample], impute=True)[0][:size])
    rows = []
    for feature in X.columns:
        outer = outer_count[feature] / (OUTER_REPEATS * OUTER_FOLDS)
        subsample = subsample_count[feature] / resamples
        rows.append({
            "feature": feature, "outer_frequency": outer, "subsample_frequency": subsample,
            "consensus_frequency": (outer + subsample) / 2,
        })
    return pd.DataFrame(rows).sort_values(["consensus_frequency", "outer_frequency"], ascending=False)


def end_to_end_nested(X: pd.DataFrame, y, study_ids, seed_base: int = BASE_SEED) -> ModelEvaluation:
    y = np.asarray(y, dtype=int)
    prediction_rows, tuning_rows, coefficient_rows = [], [], []
    for repeat in range(OUTER_REPEATS):
        outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed_base + repeat)
        for fold, (outer_train, outer_test) in enumerate(outer.split(X, y), 1):
            seed = seed_base + repeat * 100 + fold
            train_x = X.iloc[outer_train].reset_index(drop=True)
            train_y = y[outer_train]
            inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
            inner_splits = list(inner.split(train_x, train_y))
            candidates = []
            for size in PANEL_SIZES:
                for c in C_GRID:
                    oof = np.full(len(train_y), np.nan)
                    losses = []
                    for inner_train, inner_validation in inner_splits:
                        order, _ = representative_order(train_x.iloc[inner_train], train_y[inner_train], impute=True)
                        selected = order[:size]
                        fitted = model_pipeline(c, "l2", seed=seed).fit(train_x.iloc[inner_train][selected], train_y[inner_train])
                        probability = fitted.predict_proba(train_x.iloc[inner_validation][selected])[:, 1]
                        oof[inner_validation] = probability
                        losses.append(brier_score_loss(train_y[inner_validation], probability))
                    candidates.append({
                        "size": size, "C": c, "mean_brier": float(np.mean(losses)),
                        "se_brier": float(np.std(losses, ddof=1) / math.sqrt(3)), "oof": oof,
                    })
            best = min(candidates, key=lambda item: item["mean_brier"])
            eligible = [item for item in candidates if item["mean_brier"] <= best["mean_brier"] + best["se_brier"]]
            chosen = min(eligible, key=lambda item: (item["size"], item["C"]))
            order, _ = representative_order(train_x, train_y, impute=True)
            selected = order[:chosen["size"]]
            fitted = model_pipeline(chosen["C"], "l2", seed=seed).fit(train_x[selected], train_y)
            raw_test = fitted.predict_proba(X.iloc[outer_test][selected])[:, 1]
            recalibrator = fit_recalibrator(train_y, chosen["oof"])
            calibrated_test = apply_recalibrator(recalibrator, raw_test)
            calibrated_oof = apply_recalibrator(recalibrator, chosen["oof"])
            threshold = operating_threshold(train_y, calibrated_oof)
            tuning_rows.append({
                "model": "end_to_end", "repeat": repeat + 1, "fold": fold,
                "panel_size": chosen["size"], "C": chosen["C"],
                "selected_features": "|".join(selected), "inner_brier": chosen["mean_brier"],
                "calibration_intercept": float(recalibrator.intercept_[0]),
                "calibration_slope": float(recalibrator.coef_[0, 0]), "threshold": threshold,
            })
            local_coefficients = fitted.named_steps["classifier"].coef_[0]
            coefficient_rows.extend({
                "model": "end_to_end", "repeat": repeat + 1, "fold": fold,
                "feature": feature, "coefficient": float(coefficient), "selected": 1,
            } for feature, coefficient in zip(selected, local_coefficients))
            for index, actual, raw_p, calibrated_p in zip(outer_test, y[outer_test], raw_test, calibrated_test):
                prediction_rows.append({
                    "model": "end_to_end", "patient_index": int(index), "study_id": str(study_ids[index]),
                    "outcome": int(actual), "repeat": repeat + 1, "fold": fold,
                    "raw_probability": float(raw_p), "calibrated_probability": float(calibrated_p),
                    "threshold": threshold, "classification": int(calibrated_p >= threshold),
                })
    predictions = pd.DataFrame(prediction_rows)
    repeats, operating_rows = [], []
    for repeat, group in predictions.groupby("repeat"):
        repeats.append({
            "model": "end_to_end", "repeat": int(repeat),
            "auc": roc_auc_score(group.outcome, group.raw_probability),
            "calibrated_auc": roc_auc_score(group.outcome, group.calibrated_probability),
            "brier": brier_score_loss(group.outcome, group.calibrated_probability),
            **calibration_stats(group.outcome.to_numpy(), group.calibrated_probability.to_numpy()),
        })
        operating_rows.append({"model": "end_to_end", "repeat": int(repeat), **binary_metrics(group.outcome, group.classification, 0.5)})
    repeats = pd.DataFrame(repeats)
    operating = pd.DataFrame(operating_rows)
    aggregated = predictions.groupby(["patient_index", "study_id", "outcome"], as_index=False).agg(
        raw_probability=("raw_probability", "mean"), calibrated_probability=("calibrated_probability", "mean")
    ).sort_values("patient_index")
    tuning = pd.DataFrame(tuning_rows)
    coefficients = pd.DataFrame(coefficient_rows)
    summary = {
        "model": "end_to_end", "n": len(y), "mean_predictors": float(tuning.panel_size.mean()),
        "aggregated_auc": float(roc_auc_score(aggregated.outcome, aggregated.calibrated_probability)),
        "aggregated_raw_auc": float(roc_auc_score(aggregated.outcome, aggregated.raw_probability)),
        "repeat_auc_mean": float(repeats.calibrated_auc.mean()), "repeat_auc_sd": float(repeats.calibrated_auc.std(ddof=1)),
        "repeat_calibrated_auc_mean": float(repeats.calibrated_auc.mean()),
        "repeat_calibrated_auc_sd": float(repeats.calibrated_auc.std(ddof=1)),
        "repeat_brier_mean": float(repeats.brier.mean()), "repeat_brier_sd": float(repeats.brier.std(ddof=1)),
        **calibration_stats(aggregated.outcome, aggregated.calibrated_probability),
    }
    return ModelEvaluation(summary, predictions, repeats, operating, tuning, coefficients, aggregated)


def fit_locked_model(X: pd.DataFrame, y, features, c: float = 3.0):
    fitted = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler(quantile_range=(10, 90))),
        ("classifier", LogisticRegression(penalty="l2", C=c, solver="lbfgs", max_iter=20_000, random_state=BASE_SEED)),
    ]).fit(X[list(features)], y)
    imputer = fitted.named_steps["imputer"]
    scaler = fitted.named_steps["scaler"]
    classifier = fitted.named_steps["classifier"]
    raw = fitted.predict_proba(X[list(features)])[:, 1]
    recalibrator = fit_recalibrator(y, raw)
    rows = []
    for index, feature in enumerate(features):
        rows.append({
            "Feature": feature, "Imputation median (center)": float(imputer.statistics_[index]),
            "Scale (P90-P10)": float(scaler.scale_[index]), "Coefficient": float(classifier.coef_[0, index]),
        })
    meta = {
        "C": c, "raw_intercept": float(classifier.intercept_[0]),
        "calibration_intercept": float(recalibrator.intercept_[0]),
        "calibration_slope": float(recalibrator.coef_[0, 0]),
    }
    return fitted, recalibrator, pd.DataFrame(rows), meta
