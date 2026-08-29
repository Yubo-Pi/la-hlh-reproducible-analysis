from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, kruskal, mannwhitneyu, spearmanr, wilcoxon
from sklearn.metrics import roc_auc_score

from .constants import BOOTSTRAP_RESAMPLES, CORE6, CSS6, CYTOKINES9, STUDY_METADATA
from .data import FEATURE_COLUMN, numeric_series, week2_feature_matrix
from .modeling import apply_recalibrator
from .stats import bh_adjust, stratified_bootstrap_indices, wilson_interval


def _q(values, quantile):
    return float(np.quantile(np.asarray(values, dtype=float), quantile))


def _median_iqr(values, digits: int = 1) -> str:
    x = pd.Series(values, dtype=float).dropna().to_numpy()
    if not len(x):
        return "—"
    return f"{np.median(x):.{digits}f} ({_q(x, .25):.{digits}f}–{_q(x, .75):.{digits}f})"


def _p_text(p: float) -> str:
    if pd.isna(p):
        return "—"
    return "<0.001" if p < .001 else f"{p:.3f}"


def _yes(series: pd.Series, positive: str) -> pd.Series:
    return series.astype(str).str.strip().eq(positive).astype(float)


def patient_characteristics(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return publication-formatted Table 1 plus unrounded machine-readable estimates."""
    cases, controls = frame.y.eq(1), frame.y.eq(0)
    continuous = {
        "Age, y": (numeric_series(frame.age), 2),
        "WBC, ×10⁹/L": (numeric_series(frame.dx_wbc), 1),
        "GR, ×10⁹/L": (numeric_series(frame.dx_gr), 1),
        "Hemoglobin, g/L*": (numeric_series(frame.dx_hgb), 1),
        "PLT, ×10⁹/L*": (numeric_series(frame.dx_plt), 1),
        "AST, U/L": (numeric_series(frame.dx_ast), 1),
        "ALT, U/L": (numeric_series(frame.dx_alt), 1),
        "Total bilirubin, µmol/L": (numeric_series(frame.dx_tb), 1),
        "Creatinine, µmol/L": (numeric_series(frame.dx_scr), 1),
        "LDH, U/L": (numeric_series(frame.dx_ldh), 1),
        "Triglycerides, mmol/L*": (numeric_series(frame.dx_triglycerides), 1),
        # The workbook header says mg/L, but stored values and the manuscript are in g/L.
        "Fibrinogen, g/L*": (numeric_series(frame.dx_fibrinogen), 1),
        "Ferritin, ng/mL*": (numeric_series(frame.dx_ferritin), 1),
        "sCD25, pg/mL*": (numeric_series(frame.dx_scd25), 1),
        "NK-cell activity, %": (numeric_series(frame.dx_nk_activity), 1),
        "IL-6, pg/mL": (numeric_series(frame.dx_il6), 1),
        "IL-8, pg/mL": (numeric_series(frame.dx_il8), 1),
        "IL-10, pg/mL": (numeric_series(frame.dx_il10), 1),
        "IL-17A, pg/mL": (numeric_series(frame.dx_il17a), 1),
        "IL-1RA, pg/mL": (numeric_series(frame.dx_il1ra), 1),
        "TNF-α, pg/mL": (numeric_series(frame.dx_tnfa), 1),
        "IFN-γ, pg/mL": (numeric_series(frame.dx_ifng), 1),
        "CXCL9, pg/mL": (numeric_series(frame.dx_cxcl9), 1),
        "IL-18, pg/mL": (numeric_series(frame.dx_il18), 1),
    }
    categorical = {
        "Female, n (%)": frame.female,
        "B-cell lymphoma, n (%)": frame.subtype.eq("B-cell").astype(float),
        "T/NK-cell lymphoma, n (%)": frame.subtype.eq("T/NK-cell").astype(float),
        "HL, n (%)": frame.subtype.eq("Hodgkin").astype(float),
        "Ann Arbor Stage III-IV, n (%)": frame.stage_iii_iv,
        "IPI score ≥2, n (%)": frame.ipi.ge(2).astype(float),
        "Fever, n (%)*": _yes(frame.dx_fever, "是"),
        "Hemophagocytosis, n (%)*": _yes(frame.dx_hemophagocytosis, "有"),
        "Splenomegaly, n (%)": _yes(frame.dx_splenomegaly, "有"),
    }
    order = [
        ("General", None), ("Female, n (%)", "cat"), ("Age, y", "cont"),
        ("B-cell lymphoma, n (%)", "cat"), ("T/NK-cell lymphoma, n (%)", "cat"),
        ("HL, n (%)", "cat"), ("Ann Arbor Stage III-IV, n (%)", "cat"),
        ("IPI score ≥2, n (%)", "cat"), ("ECOG score ≥2, n (%)", "metadata"),
        ("Clinical features", None), ("Fever, n (%)*", "cat"),
        ("Hemophagocytosis, n (%)*", "cat"), ("Splenomegaly, n (%)", "cat"),
        ("Laboratory values, median (IQR)", None),
        *[(name, "cont") for name in list(continuous)[1:15]],
        ("Cytokine panel (pg/mL), median (IQR)", None),
        *[(name, "cont") for name in list(continuous)[15:]],
    ]
    display_rows, raw_rows = [], []
    for label, kind in order:
        if kind is None:
            display_rows.append({"Characteristics": label, "LA-HLH (n=75)": "", "Lymphoma (n=14)": "", "Missing": "", "P-value": ""})
            continue
        if kind == "metadata":
            a, b = STUDY_METADATA["ecog_ge2_case_n"], STUDY_METADATA["ecog_ge2_control_n"]
            table = [[a, 75 - a], [b, 14 - b]]
            p = fisher_exact(table)[1]
            display_rows.append({
                "Characteristics": label, "LA-HLH (n=75)": f"{a} ({100*a/75:.1f})",
                "Lymphoma (n=14)": f"{b} ({100*b/14:.1f})", "Missing": 0, "P-value": _p_text(p),
            })
            raw_rows.append({"Characteristic": label, "source": "study-level metadata; patient-level field absent from reduced workbook", "p": p})
            continue
        if kind == "cat":
            values = categorical[label]
            a, b = int(values[cases].sum()), int(values[controls].sum())
            na, nb = int(values[cases].notna().sum()), int(values[controls].notna().sum())
            p = fisher_exact([[a, na-a], [b, nb-b]])[1]
            display_rows.append({
                "Characteristics": label, "LA-HLH (n=75)": f"{a} ({100*a/na:.1f})",
                "Lymphoma (n=14)": f"{b} ({100*b/nb:.1f})", "Missing": int(values.isna().sum()),
                "P-value": _p_text(p),
            })
            raw_rows.append({"Characteristic": label, "case_n": na, "case_value": a, "control_n": nb, "control_value": b, "p": p, "source": "raw workbook"})
        else:
            values, digits = continuous[label]
            a, b = values[cases].dropna(), values[controls].dropna()
            p = mannwhitneyu(a, b, alternative="two-sided").pvalue
            display_rows.append({
                "Characteristics": label, "LA-HLH (n=75)": _median_iqr(a, digits),
                "Lymphoma (n=14)": _median_iqr(b, digits), "Missing": int(values.isna().sum()),
                "P-value": _p_text(p),
            })
            raw_rows.append({
                "Characteristic": label, "case_n": len(a), "case_median": np.median(a), "case_q1": _q(a,.25), "case_q3": _q(a,.75),
                "control_n": len(b), "control_median": np.median(b), "control_q1": _q(b,.25), "control_q3": _q(b,.75),
                "p": p, "source": "raw workbook",
            })
    return pd.DataFrame(display_rows), pd.DataFrame(raw_rows)


def candidate_derivation(X: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "Variable": X.columns,
        "Type": ["engineered" if item == "AST/ALT" else "source" for item in X.columns],
        "Missing n": X.isna().sum().to_numpy(dtype=int),
        "Missing %": (100 * X.isna().mean()).round(1).to_numpy(),
    })


def baseline_cytokines(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for marker in CYTOKINES9:
        values = numeric_series(frame[FEATURE_COLUMN[marker]])
        a, b = values[frame.y.eq(1)].dropna(), values[frame.y.eq(0)].dropna()
        test = mannwhitneyu(a, b, alternative="two-sided")
        rows.append({
            "Marker": marker, "LA-HLH n": len(a), "Control n": len(b),
            "LA-HLH median": float(np.median(a)), "Control median": float(np.median(b)),
            "AUC": float(test.statistic / (len(a) * len(b))), "Raw P": float(test.pvalue),
        })
    result = pd.DataFrame(rows)
    result["FDR q"] = bh_adjust(result["Raw P"])
    return result.sort_values("Raw P").reset_index(drop=True)


def cytokine_correlations(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    values = pd.DataFrame({marker: numeric_series(frame.loc[frame.y.eq(1), FEATURE_COLUMN[marker]]) for marker in CYTOKINES9})
    rows = []
    for first, second in itertools.combinations(CYTOKINES9, 2):
        complete = values[[first, second]].dropna()
        rho, p = spearmanr(complete[first], complete[second])
        rows.append({"Cytokine 1": first, "Cytokine 2": second, "Pairwise n": len(complete), "Spearman rho": rho, "P": p})
    result = pd.DataFrame(rows)
    result["FDR q"] = bh_adjust(result.P)
    rho = values.corr(method="spearman")
    q = pd.DataFrame(np.nan, index=CYTOKINES9, columns=CYTOKINES9)
    np.fill_diagonal(q.values, 0)
    for row in result.itertuples(index=False):
        q.loc[row[0], row[1]] = q.loc[row[1], row[0]] = row[-1]
    return result.sort_values("P").reset_index(drop=True), rho, q


def cytokine_storm_score(frame: pd.DataFrame, bootstrap_repeats: int = BOOTSTRAP_RESAMPLES) -> tuple[pd.DataFrame, dict]:
    columns = {"sCD25": "dx_scd25", "IL-6": "dx_il6", "IL-8": "dx_il8", "IL-10": "dx_il10", "TNF-α": "dx_tnfa", "IFN-γ": "dx_ifng"}
    raw = pd.DataFrame({marker: numeric_series(frame[column]) for marker, column in columns.items()}, index=frame.index)
    complete = raw.notna().all(axis=1)
    medians = raw.median()
    logged = np.log(raw.fillna(medians))
    z = (logged - logged.mean()) / logged.std(ddof=1)
    score = z.sum(axis=1)
    table = pd.DataFrame({"study_id": frame.study_id, "outcome": frame.y, "subtype": frame.subtype, "complete": complete, "CSS": score})
    analysis = table.loc[complete].copy()
    case = analysis.loc[analysis.outcome.eq(1), "CSS"].to_numpy()
    control = analysis.loc[analysis.outcome.eq(0), "CSS"].to_numpy()
    p = mannwhitneyu(case, control, alternative="two-sided").pvalue
    # The displayed medians/CI use median-imputed scores for all 89 records, while
    # the complete-case AUC and P value use the 84 fully observed records.
    all_case = table.loc[table.outcome.eq(1), "CSS"].to_numpy()
    all_control = table.loc[table.outcome.eq(0), "CSS"].to_numpy()
    observed = float(np.median(all_case) - np.median(all_control))
    y_all = table.outcome.to_numpy()
    s_all = table.CSS.to_numpy()
    differences = []
    for indices in stratified_bootstrap_indices(y_all, bootstrap_repeats, 45):
        differences.append(np.median(s_all[indices][y_all[indices] == 1]) - np.median(s_all[indices][y_all[indices] == 0]))
    summary = {
        "complete_n": int(complete.sum()), "case_n": len(case), "control_n": len(control),
        "case_median": float(np.median(all_case)), "control_median": float(np.median(all_control)),
        "median_difference": observed, "bootstrap_ci_low": float(np.quantile(differences, .025)),
        "bootstrap_ci_high": float(np.quantile(differences, .975)), "p": float(p),
        "auc": float(roc_auc_score(analysis.outcome, analysis.CSS)),
        "complete_case_case_median": float(np.median(case)),
        "complete_case_control_median": float(np.median(control)),
        "analysis_scope": "medians and bootstrap CI use all 89 median-imputed scores; AUC/P/display n use 84 complete cases",
    }
    return table, summary


def bedside_rules(frame: pd.DataFrame, css: pd.DataFrame) -> pd.DataFrame:
    ferritin = numeric_series(frame.dx_ferritin)
    il10 = numeric_series(frame.dx_il10)
    hemo = frame.dx_hemophagocytosis.map({"有": 1.0, "无": 0.0})
    complete = ferritin.notna() & il10.notna() & hemo.notna()
    score = css.set_index("study_id").loc[frame.study_id, "CSS"].to_numpy()
    definitions = {
        "Rule A": (ferritin.gt(3000) & hemo.eq(1) & il10.gt(500), "High-specificity escalation"),
        "Rule B": (ferritin.gt(500) | il10.gt(100) | (score > 1.0), "High-sensitivity screening"),
        "Rule C": (ferritin.lt(200) & il10.lt(30) & (score < 0), "Low-risk flag"),
    }
    rows = []
    for name, (flag, role) in definitions.items():
        for outcome, group in [(1, "LA-HLH"), (0, "Control")]:
            mask = complete & frame.y.eq(outcome)
            successes, total = int(np.asarray(flag)[mask].sum()), int(mask.sum())
            low, high = wilson_interval(successes, total)
            rows.append({
                "Rule": name, "Intended role": role, "Group": group, "Complete n": total,
                "Rule-positive n": successes, "Percent": 100 * successes / total,
                "Wilson low": low, "Wilson high": high,
            })
    return pd.DataFrame(rows)


def subtype_profiles(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    markers = list(CYTOKINES9) + ["Ferritin", "sCD25"]
    columns = {**FEATURE_COLUMN, "Ferritin": "dx_ferritin", "sCD25": "dx_scd25"}
    groups = ["B-cell", "T/NK-cell", "Hodgkin", "Control"]
    profile_rows, auc_rows = [], []
    for marker in markers:
        values = numeric_series(frame[columns[marker]])
        case_arrays = [values[frame.y.eq(1) & frame.subtype.eq(group)].dropna().to_numpy() for group in groups[:3]]
        control = values[frame.y.eq(0)].dropna().to_numpy()
        kw = kruskal(*case_arrays).pvalue
        row = {"Marker": marker, "P (KW)": kw}
        for group, array in zip(groups[:3], case_arrays):
            p = mannwhitneyu(array, control, alternative="two-sided").pvalue
            row[group] = _median_iqr(array, 0 if marker in {"IL-10", "IL-1RA", "IFN-γ", "CXCL9", "IL-18", "Ferritin", "sCD25"} else 1)
            row[f"P ({group})"] = p
            yy = np.r_[np.ones(len(array)), np.zeros(len(control))]
            auc_rows.append({"Marker": marker, "Subtype": group, "AUC": roc_auc_score(yy, np.r_[array, control])})
        row["Control"] = _median_iqr(control, 0 if marker in {"IL-10", "IL-1RA", "IFN-γ", "CXCL9", "IL-18", "Ferritin", "sCD25"} else 1)
        profile_rows.append(row)
    return pd.DataFrame(profile_rows), pd.DataFrame(auc_rows)


def subtype_signature_auc(frame: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    merged = frame[["study_id", "y", "subtype"]].merge(predictions[["study_id", "raw_probability"]], on="study_id")
    rows = []
    for subtype in ["B-cell", "T/NK-cell", "Hodgkin"]:
        selection = merged.y.eq(0) | (merged.y.eq(1) & merged.subtype.eq(subtype))
        subset = merged.loc[selection]
        rows.append({"Subtype": subtype, "Case n": int((subset.y == 1).sum()), "Control n": int((subset.y == 0).sum()), "AUC": roc_auc_score(subset.y, subset.raw_probability)})
    return pd.DataFrame(rows)


def _mcnemar_exact(before: np.ndarray, after: np.ndarray) -> float:
    from scipy.stats import binomtest
    b = int(np.sum((before == 1) & (after == 0)))
    c = int(np.sum((before == 0) & (after == 1)))
    return float(binomtest(min(b, c), b + c, .5).pvalue) if b + c else 1.0


def longitudinal_tables(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    cases = frame.y.eq(1) & frame.wk2_fever.notna()
    categorical = [
        ("Fever", "dx_fever", "wk2_fever", "是"),
        ("Hemophagocytosis", "dx_hemophagocytosis", "wk2_hemophagocytosis", "有"),
        ("Splenomegaly", "dx_splenomegaly", "wk2_splenomegaly", "有"),
    ]
    numeric = [
        ("WBC", "dx_wbc", "wk2_wbc"), ("GR", "dx_gr", "wk2_gr"), ("Hemoglobin", "dx_hgb", "wk2_hgb"),
        ("PLT", "dx_plt", "wk2_plt"), ("ALT", "dx_alt", "wk2_alt"), ("AST", "dx_ast", "wk2_ast"),
        ("LDH", "dx_ldh", "wk2_ldh"), ("Total bilirubin", "dx_tb", "wk2_tb"),
        ("Creatinine", "dx_scr", "wk2_scr"), ("Triglycerides", "dx_triglycerides", "wk2_triglycerides"),
        ("Fibrinogen", "dx_fibrinogen", "wk2_fibrinogen"), ("Ferritin", "dx_ferritin", "wk2_ferritin"),
        ("sCD25", "dx_scd25", "wk2_scd25"),
        ("IL-6", "dx_il6", "wk2_il6"), ("IL-8", "dx_il8", "wk2_il8"), ("IL-10", "dx_il10", "wk2_il10"),
        ("IL-17A", "dx_il17a", "wk2_il17a"), ("IL-1RA", "dx_il1ra", "wk2_il1ra"),
        ("TNF-α", "dx_tnfa", "wk2_tnfa"), ("IFN-γ", "dx_ifng", "wk2_ifng"),
        ("CXCL9", "dx_cxcl9", "wk2_cxcl9"), ("IL-18", "dx_il18", "wk2_il18"),
    ]
    rows = []
    for label, before_col, after_col, positive in categorical:
        complete = cases & frame[before_col].notna() & frame[after_col].notna()
        before = frame.loc[complete, before_col].eq(positive).to_numpy(dtype=int)
        after = frame.loc[complete, after_col].eq(positive).to_numpy(dtype=int)
        rows.append({
            "Characteristic": label, "Paired n": len(before), "At diagnosis": f"{before.sum()} ({100*before.mean():.1f}%)",
            "2 weeks": f"{after.sum()} ({100*after.mean():.1f}%)", "P": _mcnemar_exact(before, after), "Type": "categorical",
        })
    paired_cytokines = []
    for label, before_col, after_col in numeric:
        before, after = numeric_series(frame[before_col]), numeric_series(frame[after_col])
        complete = cases & before.notna() & after.notna()
        a, b = before[complete].to_numpy(), after[complete].to_numpy()
        p = float(wilcoxon(a, b, zero_method="wilcox", alternative="two-sided").pvalue) if len(a) and np.any(a != b) else 1.0
        rows.append({
            "Characteristic": label, "Paired n": len(a), "At diagnosis": _median_iqr(a, 1),
            "2 weeks": _median_iqr(b, 1), "P": p, "Type": "continuous",
        })
        if label in CYTOKINES9:
            paired_cytokines.append({"Marker": label, "Paired n": len(a), "Raw Wilcoxon P": p})
    fdr = pd.DataFrame(paired_cytokines)
    fdr["FDR q"] = bh_adjust(fdr["Raw Wilcoxon P"])
    return pd.DataFrame(rows), fdr.sort_values("Raw Wilcoxon P").reset_index(drop=True)


def locked_longitudinal(frame: pd.DataFrame, fitted, recalibrator) -> tuple[pd.DataFrame, dict]:
    diagnosis = pd.DataFrame(index=frame.index)
    diagnosis["LDH"] = numeric_series(frame.dx_ldh)
    diagnosis["IL-1RA"] = numeric_series(frame.dx_il1ra)
    diagnosis["TB"] = numeric_series(frame.dx_tb)
    diagnosis["IL-10"] = numeric_series(frame.dx_il10)
    diagnosis["AST/ALT"] = numeric_series(frame.dx_ast) / numeric_series(frame.dx_alt).replace(0, np.nan)
    diagnosis["TNF-α"] = numeric_series(frame.dx_tnfa)
    week2 = week2_feature_matrix(frame)[list(CORE6)]
    complete = frame.y.eq(1) & diagnosis.notna().all(axis=1) & week2.notna().all(axis=1)
    raw_dx = fitted.predict_proba(diagnosis.loc[complete, list(CORE6)])[:, 1]
    raw_w2 = fitted.predict_proba(week2.loc[complete, list(CORE6)])[:, 1]
    p_dx = apply_recalibrator(recalibrator, raw_dx)
    p_w2 = apply_recalibrator(recalibrator, raw_w2)
    result = pd.DataFrame({
        "study_id": frame.loc[complete, "study_id"], "diagnosis_probability": p_dx,
        "week2_probability": p_w2, "declined_any": p_w2 < p_dx,
        "declined_at_0.01_tolerance": p_w2 < p_dx - .01,
    })
    p = wilcoxon(p_dx, p_w2, alternative="two-sided").pvalue
    summary = {
        "complete_paired_n": len(result), "diagnosis_median_probability": float(np.median(p_dx)),
        "week2_median_probability": float(np.median(p_w2)),
        "patients_with_decline": int((p_w2 < p_dx - .01).sum()),
        "patients_with_any_numerical_decline": int((p_w2 < p_dx).sum()),
        "decline_tolerance": .01,
        "paired_wilcoxon_p": float(p),
    }
    return result, summary


def validation_sample_sizes() -> pd.DataFrame:
    rows = []
    for metric, p, group in [("Sensitivity", .90, "LA-HLH cases"), ("Specificity", .50, "non-HLH controls")]:
        for d in (.10, .075, .05):
            raw_required = 1.96**2 * p * (1-p) / d**2
            required = math.ceil(raw_required)
            rows.append({
                "Metric": metric, "Planning value": p, "95% CI half-width": d,
                "Required n": required,
                "Target n after 15% incomplete-data allowance": math.ceil(raw_required / .85),
                "Group": group,
            })
    return pd.DataFrame(rows)


def predictive_values(sensitivity: float, specificity: float) -> pd.DataFrame:
    rows = []
    for prevalence in (.20, .40, .60):
        ppv = sensitivity * prevalence / (sensitivity * prevalence + (1-specificity) * (1-prevalence))
        npv = specificity * (1-prevalence) / ((1-sensitivity) * prevalence + specificity * (1-prevalence))
        rows.append({
            "Pretest probability": prevalence,
            "Sensitivity input": sensitivity,
            "Specificity input": specificity,
            "PPV": ppv,
            "NPV": npv,
        })
    return pd.DataFrame(rows)


def decision_curve(y, probability, thresholds=None) -> pd.DataFrame:
    y = np.asarray(y, dtype=int)
    p = np.asarray(probability, dtype=float)
    thresholds = np.linspace(.01, .99, 99) if thresholds is None else np.asarray(thresholds)
    prevalence = y.mean()
    rows = []
    for threshold in thresholds:
        prediction = p >= threshold
        tp, fp = np.sum(prediction & (y == 1)), np.sum(prediction & (y == 0))
        weight = threshold / (1-threshold)
        rows.append({
            "threshold": threshold, "model": tp/len(y) - fp/len(y)*weight,
            "treat_all": prevalence - (1-prevalence)*weight, "treat_none": 0.0,
        })
    return pd.DataFrame(rows)
