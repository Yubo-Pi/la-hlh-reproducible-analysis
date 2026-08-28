from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2
from scipy.special import logit
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

from .constants import BASE_SEED, CORE6, CYTOKINE3, ORGAN3
from .stats import stratified_bootstrap_indices


def _fixed_pipeline(c: float = .3):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler(quantile_range=(10, 90))),
        ("classifier", LogisticRegression(C=c, penalty="l2", solver="lbfgs", max_iter=20_000)),
    ])


def repeated_fixed_model(X: pd.DataFrame, y, features, label: str, c: float = .3, seed: int = BASE_SEED):
    y = np.asarray(y, dtype=int)
    probabilities = np.full((10, len(y)), np.nan)
    rows = []
    for repeat in range(10):
        cv = StratifiedKFold(5, shuffle=True, random_state=seed + repeat)
        for fold, (train, test) in enumerate(cv.split(X, y), 1):
            fitted = _fixed_pipeline(c).fit(X.iloc[train][list(features)], y[train])
            probabilities[repeat, test] = fitted.predict_proba(X.iloc[test][list(features)])[:, 1]
        rows.append({
            "model": label, "repeat": repeat + 1,
            "auc": roc_auc_score(y, probabilities[repeat]),
            "brier": brier_score_loss(y, probabilities[repeat]),
        })
    repeats = pd.DataFrame(rows)
    patient_probability = probabilities.mean(axis=0)
    summary = {
        "model": label, "features": ", ".join(features), "C": c,
        "mean_auc": repeats.auc.mean(), "sd_auc": repeats.auc.std(ddof=1),
        "mean_brier": repeats.brier.mean(), "sd_brier": repeats.brier.std(ddof=1),
        "patient_auc": roc_auc_score(y, patient_probability),
    }
    return summary, repeats, patient_probability


def domain_decomposition(X: pd.DataFrame, y, c: float = .3, bootstrap_repeats: int = 10_000):
    summaries, repeats, probabilities = [], [], {}
    for label, features in [("Organ injury", ORGAN3), ("Cytokine", CYTOKINE3), ("Integrated", CORE6)]:
        summary, detail, patient = repeated_fixed_model(X, y, features, label, c=c)
        summaries.append(summary); repeats.append(detail); probabilities[label] = patient
    y = np.asarray(y, dtype=int)
    increments = []
    for comparator in ["Organ injury", "Cytokine"]:
        differences = []
        for indices in stratified_bootstrap_indices(y, bootstrap_repeats, BASE_SEED + (1 if comparator == "Organ injury" else 2)):
            differences.append(
                roc_auc_score(y[indices], probabilities["Integrated"][indices])
                - roc_auc_score(y[indices], probabilities[comparator][indices])
            )
        observed = roc_auc_score(y, probabilities["Integrated"]) - roc_auc_score(y, probabilities[comparator])
        increments.append({
            "comparison": f"Integrated - {comparator}", "delta_auc": observed,
            "bootstrap_ci_low": np.quantile(differences, .025), "bootstrap_ci_high": np.quantile(differences, .975),
        })
    patient = pd.DataFrame({"outcome": y, **{name: value for name, value in probabilities.items()}})
    return pd.DataFrame(summaries), pd.concat(repeats, ignore_index=True), patient, pd.DataFrame(increments)


def beijing_sensitivity(frame, X, y, c: float = .3):
    selection = frame.center.eq("北京友谊医院").to_numpy()
    local_x = X.loc[selection].reset_index(drop=True)
    local_y = np.asarray(y)[selection]
    rows, details, probabilities = [], [], {}
    for label, features in [("Organ injury", ORGAN3), ("Cytokine", CYTOKINE3), ("Integrated", CORE6)]:
        summary, repeats, patient = repeated_fixed_model(local_x, local_y, features, label, c=c)
        rows.append(summary); repeats["cohort"] = "Beijing-only"; details.append(repeats); probabilities[label] = patient
    return pd.DataFrame(rows), pd.concat(details, ignore_index=True), pd.DataFrame({"outcome": local_y, **probabilities})


def leave_one_center_out(frame, X, y, c: float = .3):
    y = np.asarray(y, dtype=int)
    probability = np.full(len(y), np.nan)
    rows = []
    for center in frame.center.dropna().unique():
        test = np.flatnonzero(frame.center.eq(center).to_numpy())
        train = np.flatnonzero(~frame.center.eq(center).to_numpy())
        fitted = _fixed_pipeline(c).fit(X.iloc[train][list(CORE6)], y[train])
        probability[test] = fitted.predict_proba(X.iloc[test][list(CORE6)])[:, 1]
        rows.append({
            "center": center, "center_en": frame.loc[test[0], "center_en"], "n": len(test),
            "cases": int(y[test].sum()), "controls": int(len(test) - y[test].sum()),
            "auc": roc_auc_score(y[test], probability[test]) if len(np.unique(y[test])) == 2 else np.nan,
        })
    predictions = pd.DataFrame({"study_id": frame.study_id, "outcome": y, "center": frame.center, "held_out_probability": probability})
    return pd.DataFrame(rows), predictions, float(roc_auc_score(y, probability))


def non_hodgkin_adjustment(frame, signature_probability: pd.Series | np.ndarray) -> tuple[pd.DataFrame, dict]:
    probability = np.asarray(signature_probability, dtype=float)
    keep = ~frame.subtype.eq("Hodgkin").to_numpy()
    local = frame.loc[keep].reset_index(drop=True)
    y = local.y.to_numpy(dtype=int)
    signature = logit(np.clip(probability[keep], 1e-6, 1 - 1e-6))
    signature_z = StandardScaler().fit_transform(signature[:, None])[:, 0]
    age = pd.to_numeric(local.age, errors="coerce").fillna(pd.to_numeric(local.age, errors="coerce").median()).to_numpy()
    tnk = local.subtype.eq("T/NK-cell").astype(int).to_numpy()
    base = sm.add_constant(np.column_stack([age, tnk]))
    extended = sm.add_constant(np.column_stack([age, tnk, signature_z]))
    base_fit = sm.Logit(y, base).fit(disp=False)
    extended_fit = sm.Logit(y, extended).fit(disp=False)
    base_probability = base_fit.predict(base)
    extended_probability = extended_fit.predict(extended)
    beta, se = extended_fit.params[-1], extended_fit.bse[-1]
    summary = {
        "n": len(y), "cases": int(y.sum()), "controls": int((1-y).sum()),
        "signature_adjusted_or_per_sd": float(np.exp(beta)),
        "or_ci_low": float(np.exp(beta - 1.96*se)), "or_ci_high": float(np.exp(beta + 1.96*se)),
        "signature_p": float(extended_fit.pvalues[-1]), "base_auc": roc_auc_score(y, base_probability),
        "extended_auc": roc_auc_score(y, extended_probability),
        "delta_auc": roc_auc_score(y, extended_probability) - roc_auc_score(y, base_probability),
        "likelihood_ratio_chi2": float(2*(extended_fit.llf-base_fit.llf)),
        "likelihood_ratio_p": float(chi2.sf(2*(extended_fit.llf-base_fit.llf), 1)),
    }
    rows = pd.DataFrame({
        "study_id": local.study_id, "outcome": y, "base_probability": base_probability,
        "extended_probability": extended_probability, "signature_logit_z": signature_z,
    })
    return rows, summary
