from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn

from .analyses import (
    baseline_cytokines, bedside_rules, candidate_derivation, cytokine_correlations,
    cytokine_storm_score, locked_longitudinal, longitudinal_tables, patient_characteristics,
    predictive_values, subtype_profiles, subtype_signature_auc, validation_sample_sizes,
)
from .constants import CANDIDATES, CORE6
from .data import assay_censoring, load_study, numeric_series
from .figures import make_all_figures
from .gam import gam_sensitivity, partial_effects
from .modeling import discovery_stability, end_to_end_nested, evaluate_model, fit_locked_model
from .secondary import beijing_sensitivity, domain_decomposition, leave_one_center_out, non_hodgkin_adjustment
from .stats import delong_ci, wilson_interval


EXCLUDED_VARIABLES = [
    ("Fever", "Direct HLH-2004 criterion"), ("Tmax", "Deterministic descendant of fever"),
    ("Hemophagocytosis", "Direct HLH-2004 criterion"), ("Splenomegaly", "Direct HLH-2004 criterion"),
    ("WBC", "Constituent of cytopenia criterion"), ("GR", "Constituent of cytopenia criterion"),
    ("HGB", "Constituent of cytopenia criterion"), ("PLT", "Constituent of cytopenia criterion"),
    ("Triglycerides", "Direct HLH-2004 criterion"), ("Fibrinogen", "Direct HLH-2004 criterion"),
    ("Ferritin", "Direct HLH-2004 criterion"), ("sCD25", "Direct HLH-2004 criterion"),
    ("NK-cell activity", "Direct HLH-2004 criterion"),
    ("Days from diagnosis to treatment", "Post-diagnostic temporal variable"),
]

WORKFLOW_TABLE = [
    ("Candidate-space definition", "30 source variables; 14 circular/descendant/temporal variables excluded; 16 retained source variables plus AST/ALT", "Avoid reproducing the reference diagnosis"),
    ("Representative-feature discovery", "Relevance=|2×AUC−1|; redundancy=mean absolute Spearman correlation with retained features", "Identify informative and complementary markers"),
    ("Stability assessment", "10×5 outer folds plus 500 stratified 80% subsamples, full and LPD-excluded cohorts", "Assess persistence across resampling"),
    ("Primary signal quantification", "L2 logistic regression on LDH, TB, AST/ALT, IL-1RA, IL-10 and TNF-α", "Interpretable joint diagnostic signal"),
    ("Complexity comparator", "Elastic-net logistic regression on all 17 candidates", "Test value and stability of broader candidate space"),
    ("Tuning and evaluation", "Inner Brier minimization with one-SE rule; training-only recalibration and threshold", "Leakage-safe conditional internal evaluation"),
]


def _json_default(value):
    if isinstance(value, (np.integer,)): return int(value)
    if isinstance(value, (np.floating,)): return float(value)
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, Path): return str(value)
    raise TypeError(type(value).__name__)


def _write_json(path: Path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8")


def _write_output_manifest(output: Path):
    rows = []
    for path in sorted(output.rglob("*")):
        if path.is_file() and path.name != "MANIFEST.csv":
            rows.append({
                "path": str(path.relative_to(output)),
                "bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            })
    pd.DataFrame(rows).to_csv(output / "MANIFEST.csv", index=False)


def _save_evaluation(result, stem: str, intermediate: Path):
    result.predictions.to_csv(intermediate/f"{stem}_outer_predictions.csv", index=False)
    result.aggregated.to_csv(intermediate/f"{stem}_patient_predictions.csv", index=False)
    result.repeats.to_csv(intermediate/f"{stem}_repeat_metrics.csv", index=False)
    result.operating.to_csv(intermediate/f"{stem}_operating_by_repeat.csv", index=False)
    result.tuning.to_csv(intermediate/f"{stem}_tuning.csv", index=False)
    result.coefficients.to_csv(intermediate/f"{stem}_coefficients.csv", index=False)
    _write_json(intermediate/f"{stem}_summary.json", result.summary)


def _performance_table(evaluations):
    rows=[]
    labels={"core6_full":("Six-feature core","Full"),"elastic17_full":("17-candidate elastic net","Full"),"core6_lpd":("Six-feature core","LPD excluded")}
    for key,(model,cohort) in labels.items():
        r=evaluations[key]; auc_value,low,high=delong_ci(r.aggregated.outcome,r.aggregated.calibrated_probability)
        rows.append({
            "Model":model,"Cohort":cohort,"n":r.summary["n"],"Mean predictors":r.summary["mean_predictors"],
            "Aggregated AUC":auc_value,"AUC CI low":low,"AUC CI high":high,
            "Repeat AUC mean":r.summary["repeat_auc_mean"],"Repeat AUC SD":r.summary["repeat_auc_sd"],
            "Repeat Brier mean":r.summary["repeat_brier_mean"],"Repeat Brier SD":r.summary["repeat_brier_sd"],
            "CITL":r.summary["calibration_in_the_large"],"Slope":r.summary["calibration_slope"],
        })
    return pd.DataFrame(rows)


def _operating_table(evaluations):
    rows=[]
    for key,cohort in [("core6_full","Full"),("core6_lpd","LPD excluded")]:
        r=evaluations[key]; s=r.summary
        threshold=s["threshold_median"]
        classification=r.aggregated.calibrated_probability.ge(threshold).to_numpy()
        y=r.aggregated.outcome.to_numpy();tp=int(np.sum(classification&(y==1)));fn=int(np.sum(~classification&(y==1)));tn=int(np.sum(~classification&(y==0)));fp=int(np.sum(classification&(y==0)))
        metrics={"Sensitivity":(tp,tp+fn),"Specificity":(tn,tn+fp),"PPV":(tp,tp+fp),"NPV":(tn,tn+fn)}
        row={
            "Panel":"Six-feature core","Cohort":cohort,"n":len(y),"Threshold median":threshold,
            "Threshold Q1":s["threshold_q1"],"Threshold Q3":s["threshold_q3"],
            "Sensitivity mean":s["sensitivity_mean"],"Sensitivity SD":s["sensitivity_sd"],
            "Specificity mean":s["specificity_mean"],"Specificity SD":s["specificity_sd"],
            "PPV mean":s["ppv_mean"],"NPV mean":s["npv_mean"],
        }
        for name,(value,total) in metrics.items():
            low,high=wilson_interval(value,total);row[f"Pooled {name}"]=value/total;row[f"Pooled {name} low"]=low;row[f"Pooled {name} high"]=high
        rows.append(row)
    return pd.DataFrame(rows)


def _stability_table(full, lpd):
    merged=full.merge(lpd,on="feature",suffixes=("_full","_lpd"))
    return merged[merged.feature.isin(CORE6)].sort_values("consensus_frequency_full",ascending=False).reset_index(drop=True)


def _end_to_end_table(evaluation):
    """Export every component reported in manuscript Supplementary Table S14."""
    summary = evaluation.summary
    tuning = evaluation.tuning
    coefficients = evaluation.coefficients
    total_folds = len(tuning)
    panel_counts = tuning.panel_size.value_counts().sort_index()
    frequencies = coefficients.groupby("feature").size().div(total_folds).sort_values(ascending=False)
    rows = [
        ("Outer validation structure", f"{tuning.repeat.nunique()} repeats × {tuning.fold.nunique()} folds ({total_folds} outer tests)", "All discovery and tuning confined to outer-training data"),
        ("Mean repetition-level AUC", f"{summary['repeat_auc_mean']:.3f}±{summary['repeat_auc_sd']:.3f}", "Primary pipeline-level discrimination"),
        ("Mean repetition-level Brier score", f"{summary['repeat_brier_mean']:.3f}±{summary['repeat_brier_sd']:.3f}", "Pipeline-level probability error"),
        ("Patient-level aggregated AUC", f"{summary['aggregated_auc']:.3f}", "Predictions averaged across repeated outer tests"),
        ("Selected panel size", f"{int(tuning.panel_size.min())}–{int(tuning.panel_size.max())} features; six features in {int(panel_counts.get(6, 0))}/{total_folds} folds", "Panel-size variability reflects discovery uncertainty"),
    ]
    for feature in ["LDH", "IL-10", "TB", "IL-1RA", "AST/ALT", "TNF-α"]:
        rows.append((f"{feature} selection frequency", f"{frequencies.get(feature, 0):.0%}", "Core feature"))
    rows.append((
        "Age / AST / CXCL9 selection frequency",
        " / ".join(f"{frequencies.get(feature, 0):.0%}" for feature in ["Age", "AST", "CXCL9"]),
        "Most frequent non-core additions",
    ))
    return pd.DataFrame(rows, columns=["Component", "Estimate", "Interpretation"])


def _domain_table(domain, increments, beijing, loco_auc):
    """Export the complete manuscript Supplementary Table S10 in one CSV."""
    inc = increments.set_index("comparison")
    rows = []
    for cohort, table in [("Full cohort (n=89)", domain), ("Beijing-only (n=72; 61 LA-HLH/11 controls)", beijing)]:
        for _, row in table.iterrows():
            comparison = "Reference" if row["model"] == "Integrated" else "Sensitivity analysis"
            if cohort.startswith("Full") and row["model"] != "Integrated":
                key = f"Integrated - {row['model']}"
                delta = inc.loc[key]
                comparison = (
                    f"Integrated - {row['model'].lower()}: +{delta.delta_auc:.3f} "
                    f"(95% bootstrap CI {delta.bootstrap_ci_low:.3f} to {delta.bootstrap_ci_high:.3f})"
                )
            rows.append({
                "Cohort": cohort, "Model": row["model"], "Features": row["features"],
                "Mean AUC ± SD": f"{row.mean_auc:.3f}±{row.sd_auc:.3f}",
                "Patient-level AUC": f"{row.patient_auc:.3f}", "Incremental comparison": comparison,
            })
    rows.append({
        "Cohort": "Leave-one-center-out (all 4 centers)", "Model": "Integrated",
        "Features": "All six features", "Mean AUC ± SD": "—",
        "Patient-level AUC": f"{loco_auc:.3f}",
        "Incremental comparison": "Exploratory center-held-out sensitivity",
    })
    return pd.DataFrame(rows)


def run_pipeline(data_path: str | Path, output_dir: str | Path, mode: str = "full"):
    output=Path(output_dir);tables=output/"tables";intermediate=output/"intermediate";figures=output/"figures";models=output/"models"
    for directory in [tables,intermediate,figures,models]:directory.mkdir(parents=True,exist_ok=True)
    print("[1/8] Loading and validating source workbook",flush=True)
    data=load_study(data_path);frame=data.frame;y=data.y
    frame[["study_id","group","center","center_en","subtype","lpd_background","y"]].to_csv(intermediate/"cohort_index_deidentified.csv",index=False)
    t1,t1raw=patient_characteristics(frame);t1.to_csv(tables/"Main_Table_1_patient_characteristics.csv",index=False);t1raw.to_csv(intermediate/"table1_unrounded_statistics.csv",index=False)
    pd.DataFrame(EXCLUDED_VARIABLES,columns=["Excluded variable","Reason"]).to_csv(tables/"Table_S1_excluded_variables.csv",index=False)
    candidate_derivation(data.X).to_csv(tables/"Table_S2_candidate_derivation.csv",index=False);assay_censoring(frame).to_csv(tables/"Table_S3_assay_censoring.csv",index=False)
    print("[2/8] Descriptive, FDR, correlation, CSS, subtype and longitudinal analyses",flush=True)
    baseline=baseline_cytokines(frame);baseline.to_csv(tables/"Table_S11A_baseline_cytokine_FDR.csv",index=False)
    correlations,rho,q=cytokine_correlations(frame);correlations.head(10).to_csv(tables/"Table_S5_strongest_cytokine_correlations.csv",index=False);correlations.to_csv(intermediate/"all_cytokine_correlation_pairs.csv",index=False);rho.to_csv(intermediate/"cytokine_spearman_matrix.csv");q.to_csv(intermediate/"cytokine_FDR_q_matrix.csv")
    css,css_summary=cytokine_storm_score(frame,10_000 if mode=="full" else 1000);css.to_csv(intermediate/"cytokine_storm_scores.csv",index=False);_write_json(intermediate/"css_summary.json",css_summary)
    rules=bedside_rules(frame,css);rules.to_csv(tables/"Table_S7_bedside_rules.csv",index=False)
    subtype_table,subtype_marker_auc=subtype_profiles(frame);subtype_table.to_csv(tables/"Main_Table_5_subtype_profiles.csv",index=False);subtype_marker_auc.to_csv(intermediate/"subtype_marker_auc.csv",index=False)
    longitudinal,paired_fdr=longitudinal_tables(frame);longitudinal.to_csv(tables/"Main_Table_6_longitudinal_comparison.csv",index=False);paired_fdr.to_csv(tables/"Table_S11B_paired_cytokine_FDR.csv",index=False)
    validation_sample_sizes().to_csv(tables/"Table_S6_validation_sample_sizes.csv",index=False)
    pd.DataFrame(WORKFLOW_TABLE,columns=["Analytical stage","Implementation","Scientific role"]).to_csv(tables/"Table_S9_workflow.csv",index=False)
    print("[3/8] Conditional fixed-panel and elastic-net validation",flush=True)
    evaluations={}
    evaluations["core6_full"]=evaluate_model(data.X[list(CORE6)],y,"l2","core6_full",data.ids)
    evaluations["elastic17_full"]=evaluate_model(data.X[list(CANDIDATES)],y,"elastic","elastic17_full",data.ids)
    keep=~frame.lpd_background.to_numpy();lpd_x=data.X.loc[keep].reset_index(drop=True);lpd_y=y[keep];lpd_ids=data.ids[keep]
    evaluations["core6_lpd"]=evaluate_model(lpd_x[list(CORE6)],lpd_y,"l2","core6_lpd",lpd_ids)
    for key,result in evaluations.items():_save_evaluation(result,key,intermediate)
    performance=_performance_table(evaluations);performance.to_csv(tables/"Main_Table_2_conditional_performance.csv",index=False)
    operating=_operating_table(evaluations);operating.to_csv(tables/"Main_Table_3_operating_characteristics.csv",index=False)
    full_summary = evaluations["core6_full"].summary
    predictive_values(
        full_summary["sensitivity_mean"], full_summary["specificity_mean"]
    ).to_csv(intermediate/"prevalence_sensitivity_PPV_NPV.csv",index=False)
    print("[4/8] Stability and end-to-end feature-discovery validation",flush=True)
    stability_full=discovery_stability(data.X,y);stability_full["cohort"]="Full cohort"
    stability_lpd=discovery_stability(lpd_x,lpd_y);stability_lpd["cohort"]="LPD excluded"
    stability=pd.concat([stability_full,stability_lpd],ignore_index=True);stability.to_csv(intermediate/"all_feature_stability.csv",index=False)
    stability_table=_stability_table(stability_full,stability_lpd);stability_table.to_csv(tables/"Main_Table_4_selection_stability.csv",index=False)
    e2e=end_to_end_nested(data.X,y,data.ids);_save_evaluation(e2e,"end_to_end",intermediate)
    _end_to_end_table(e2e).to_csv(tables/"Table_S14_end_to_end_validation.csv",index=False)
    print("[5/8] Locked research specification and longitudinal probabilities",flush=True)
    locked,recalibrator,locked_table,locked_meta=fit_locked_model(data.X,y,CORE6);locked_table.to_csv(tables/"Table_S4_locked_research_specification.csv",index=False);_write_json(models/"locked_model_metadata.json",locked_meta)
    joblib.dump({"pipeline":locked,"recalibrator":recalibrator,"features":list(CORE6),"metadata":locked_meta,"research_only":True},models/"locked_research_model.joblib")
    locked_pairs,locked_long_summary=locked_longitudinal(frame,locked,recalibrator);locked_pairs.to_csv(intermediate/"locked_longitudinal_patient_probabilities.csv",index=False);pd.DataFrame([locked_long_summary]).to_csv(tables/"Table_S13_locked_longitudinal_summary.csv",index=False)
    subtype_auc=subtype_signature_auc(frame,evaluations["core6_full"].aggregated);subtype_auc.to_csv(intermediate/"subtype_signature_auc.csv",index=False)
    print("[6/8] Domain, largest-center and center-held-out sensitivities",flush=True)
    domain_summary,domain_repeats,domain_predictions,domain_increments=domain_decomposition(data.X,y,c=.3,bootstrap_repeats=10_000 if mode=="full" else 1000)
    domain_repeats.to_csv(intermediate/"domain_repeat_metrics.csv",index=False);domain_predictions.to_csv(intermediate/"domain_patient_predictions.csv",index=False);domain_increments.to_csv(intermediate/"domain_auc_bootstrap_increments.csv",index=False)
    beijing,beijing_repeats,beijing_predictions=beijing_sensitivity(frame,data.X,y,c=.3);beijing.to_csv(intermediate/"beijing_domain_summary.csv",index=False);beijing_repeats.to_csv(intermediate/"beijing_domain_repeats.csv",index=False);beijing_predictions.to_csv(intermediate/"beijing_domain_predictions.csv",index=False)
    loco_rows,loco_predictions,loco_auc=leave_one_center_out(frame,data.X,y,c=.3);loco_rows.to_csv(intermediate/"leave_one_center_out.csv",index=False);loco_predictions.to_csv(intermediate/"leave_one_center_out_predictions.csv",index=False);_write_json(intermediate/"leave_one_center_out_summary.json",{"pooled_auc":loco_auc,"C":.3})
    _domain_table(domain_summary,domain_increments,beijing,loco_auc).to_csv(tables/"Table_S10_domain_decomposition.csv",index=False)
    adjusted_rows,adjusted_summary=non_hodgkin_adjustment(frame,evaluations["core6_full"].aggregated.sort_values("patient_index").raw_probability);adjusted_rows.to_csv(intermediate/"non_hodgkin_adjusted_predictions.csv",index=False);_write_json(intermediate/"non_hodgkin_adjustment_summary.json",adjusted_summary)
    print("[7/8] Restricted-GAM and assay-boundary sensitivities",flush=True)
    gam_summary,gam_repeats,gam_predictions=gam_sensitivity(data.X,y,frame.lpd_background)
    # The matched-linear rows in Table S8 are definitionally the same primary fixed-panel
    # evaluations, not the spline module's alternative preprocessing.
    for cohort,key in [("Full cohort","core6_full"),("LPD excluded","core6_lpd")]:
        selection=(gam_summary.cohort.eq(cohort)&gam_summary.model.eq("Matched linear L2"))
        summary=evaluations[key].summary
        gam_summary.loc[selection,["auc_mean","auc_sd","brier_mean","brier_sd"]]=[
            summary["repeat_auc_mean"],summary["repeat_auc_sd"],summary["repeat_brier_mean"],summary["repeat_brier_sd"]
        ]
    gam_summary.to_csv(tables/"Table_S8_restricted_GAM.csv",index=False);gam_repeats.to_csv(intermediate/"gam_repeat_metrics.csv",index=False);gam_predictions.to_csv(intermediate/"gam_patient_predictions.csv",index=False)
    curves=partial_effects(data.X,y,200 if mode=="full" else 50);curves.to_csv(intermediate/"gam_partial_effect_curves.csv",index=False)
    lod_half=evaluate_model(data.X_lod_half[list(CORE6)],y,"l2","core6_lod_half",data.ids);_save_evaluation(lod_half,"core6_lod_half",intermediate)
    pd.DataFrame([
        {"Substitution rule":"Reported assay boundary","Mean repeated-CV AUC":evaluations["core6_full"].summary["repeat_auc_mean"],"Patient-level aggregated AUC":evaluations["core6_full"].summary["aggregated_auc"]},
        {"Substitution rule":"One-half of reported boundary (LOD/2)","Mean repeated-CV AUC":lod_half.summary["repeat_auc_mean"],"Patient-level aggregated AUC":lod_half.summary["aggregated_auc"]},
    ]).to_csv(tables/"Table_S12_assay_boundary_sensitivity.csv",index=False)
    print("[8/8] Generating all 8 main and 6 supplementary figures",flush=True)
    make_all_figures(figures,frame,evaluations,stability,rho,q,css,subtype_marker_auc,subtype_auc,locked_table,rules,curves,e2e)
    environment={"python":sys.version,"platform":platform.platform(),"numpy":np.__version__,"pandas":pd.__version__,"scipy":scipy.__version__,"scikit_learn":sklearn.__version__};_write_json(output/"environment_used.json",environment)
    _write_output_manifest(output)
    print(f"Completed. Outputs: {output}",flush=True)
    return {"output":str(output)}
