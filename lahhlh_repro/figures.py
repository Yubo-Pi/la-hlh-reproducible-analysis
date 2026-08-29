from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_auc_score, roc_curve

from .analyses import decision_curve
from .constants import CANDIDATES, COLORS, CORE6, CYTOKINES9, PANEL_SIZES
from .data import FEATURE_COLUMN, numeric_series


def _style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.5, "axes.titlesize": 11,
        "axes.labelsize": 9.5, "axes.spines.top": False, "axes.spines.right": False,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    })


def _save(fig, directory: Path, stem: str):
    directory.mkdir(parents=True, exist_ok=True)
    fig.savefig(directory / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(directory / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def _save_exact(fig, directory: Path, stem: str):
    """Save layout-sensitive figures without tight-bbox geometry changes."""
    directory.mkdir(parents=True, exist_ok=True)
    fig.savefig(directory / f"{stem}.png", dpi=300)
    fig.savefig(directory / f"{stem}.pdf")
    plt.close(fig)


def _box(ax, xy, wh, text, color, fontsize=9.5, edge=None):
    patch = FancyBboxPatch(xy, *wh, boxstyle="round,pad=0.018,rounding_size=0.018", facecolor=color,
                          edgecolor=edge or COLORS["navy"], linewidth=1.2)
    ax.add_patch(patch)
    ax.text(xy[0]+wh[0]/2, xy[1]+wh[1]/2, text, ha="center", va="center", fontsize=fontsize)


def participant_flow(directory: Path):
    _style(); fig, ax = plt.subplots(figsize=(8.4, 9.0)); ax.axis("off")
    _box(ax, (.23,.89), (.54,.065), "Patients assessed for eligibility (n=156)", "#E7F3F8", 10.5)
    _box(ax, (.08,.73), (.38,.115), "Excluded (n=67)\nNot eligible: 32 · Declined: 27 · Other: 8", "#F8ECEB", 9)
    _box(ax, (.54,.75), (.38,.075), "Prospective multicenter cohort\nEnrolled and analyzed (n=89)", "#E7F3F8", 9.5)
    _box(ax, (.08,.58), (.38,.085), "Central cytokine index testing\nBlood before treatment · blinded central assay", "#EEF5FA", 8.7)
    _box(ax, (.54,.58), (.38,.085), "Clinical reference standard\nHLH-2004 plus lymphoma pathology", "#EEF5FA", 8.7)
    _box(ax, (.08,.43), (.38,.085), "LA-HLH (n=75)\nB-cell 36 · T/NK-cell 33 · Hodgkin 6", "#DCEBFA", 9)
    _box(ax, (.54,.43), (.38,.085), "Lymphoma controls (n=14)\nB-cell 3 · T/NK-cell 6 · Hodgkin 5", "#FDEBD7", 9)
    _box(ax, (.08,.27), (.84,.09), "Primary analysis set (n=89)\nFixed-panel conditional evaluation and end-to-end nested validation", "#E9F4ED", 9.5)
    _box(ax, (.08,.11), (.40,.09), "LPD-excluded sensitivity set\n71 LA-HLH + 9 controls (n=80)", "#F3EEF8", 8.8)
    _box(ax, (.52,.11), (.40,.09), "Post-treatment follow-up\n69 clinical pairs · 7 complete six-feature pairs", "#F3EEF8", 8.8)
    arrows=[((.50,.89),(.27,.845)),((.55,.89),(.73,.825)),((.27,.73),(.27,.665)),((.73,.75),(.73,.665)),
            ((.27,.58),(.27,.515)),((.73,.58),(.73,.515)),((.27,.43),(.34,.36)),((.73,.43),(.66,.36)),
            ((.50,.27),(.28,.20)),((.50,.27),(.72,.20))]
    for start,end in arrows: ax.add_patch(FancyArrowPatch(start,end,arrowstyle="-|>",mutation_scale=13,color=COLORS["grey"],lw=1.3))
    fig.subplots_adjust(left=.02,right=.98,bottom=.02,top=.98)
    _save_exact(fig,directory,"Figure_1_participant_flow")


def workflow(directory: Path, frame: pd.DataFrame, evaluations: dict, end_to_end):
    """Recreate the manuscript's seven-box Figure 2 from live pipeline results."""
    _style()
    fixed = evaluations["core6_full"].summary
    nested = end_to_end.summary
    n = len(frame)
    cases = int(frame.y.sum())
    controls = n - cases
    centers = int(frame.center.nunique())

    fig, ax = plt.subplots(figsize=(9.02, 3.86), dpi=300)
    ax.set_xlim(0, 902)
    ax.set_ylim(386, 0)
    ax.axis("off")

    def line(points, color="#526F84", width=2.2):
        xs, ys = zip(*points)
        ax.plot(xs, ys, color=color, linewidth=width, solid_capstyle="round", zorder=1)

    def arrow(start, end, color="#526F84"):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=13,
                                     linewidth=2.2, color=color, shrinkA=0, shrinkB=0, zorder=1))

    def box(bounds, face, edge):
        x, y, width, height = bounds
        ax.add_patch(FancyBboxPatch((x, y), width, height,
                                    boxstyle="round,pad=0,rounding_size=13",
                                    facecolor=face, edgecolor=edge, linewidth=1.5, zorder=2))

    def text(value, x, y, size, color="#243746", weight="normal", va="top", spacing=1.0):
        ax.text(x, y, value, ha="center", va=va, fontsize=size, color=color,
                weight=weight, linespacing=spacing, zorder=3)

    arrow((210, 74), (235, 74)); arrow((434, 74), (459, 74)); arrow((658, 74), (683, 74))
    line([(782, 126), (782, 155), (242, 155)]); arrow((242, 155), (242, 181)); arrow((659, 155), (659, 181))
    line([(242, 272), (242, 311), (659, 311), (659, 272)]); arrow((452, 311), (452, 330))

    box((17, 22, 188, 104), "#E8F0F6", "#1B5A8A")
    box((240, 22, 189, 104), "#EAF3FB", "#2879C6")
    box((463, 22, 190, 104), "#E3F4F4", "#00989A")
    box((687, 22, 189, 104), "#EFF2EA", "#4F6A31")
    box((80, 183, 325, 89), "#EAF2F8", "#2B7BC5")
    box((497, 183, 326, 89), "#FCF1EA", "#D85B00")
    box((198, 332, 506, 37), "#FDEDEC", "#D54C43")

    text("Multicenter cohort", 111, 40, 9.3, "#1B5A8A", "bold")
    text("Criteria-reduced space", 334.5, 40, 9.3, "#2879C6", "bold")
    text("Feature discovery", 558, 40, 9.3, "#008A8E", "bold")
    text("Locked models", 781.5, 40, 9.3, "#4F6A31", "bold")
    text("Fixed-panel conditional evaluation", 242.5, 201, 9.3, "#2879C6", "bold")
    text("End-to-end nested validation", 660, 201, 9.3, "#C84E00", "bold")

    text(f"{n} treatment-naïve patients\n{cases} LA-HLH · {controls} controls\n{centers} Chinese centers", 111, 74, 7)
    text(f"{len(CANDIDATES)} biological candidates\n14 criteria-related or post-diagnostic\nvariables excluded", 334.5, 74, 7)
    text(f"Relevance ranking\nRedundancy control\nPanel sizes {min(PANEL_SIZES)}–{max(PANEL_SIZES)}\nResampling stability", 558, 66, 7, spacing=.92)
    text(f"Six-feature L2 core\n{len(CANDIDATES)}-candidate elastic-net\ncomparator", 781.5, 74, 7)
    text(f"Repeated nested cross-validation\nAUC {fixed['repeat_auc_mean']:.3f} · Brier {fixed['repeat_brier_mean']:.3f}", 242.5, 232, 7)
    text("Feature discovery repeated in every\nouter-training fold\n"
         f"Mean AUC {nested['repeat_auc_mean']:.3f}±{nested['repeat_auc_sd']:.3f}\n"
         f"Patient-level AUC {nested['aggregated_auc']:.3f}", 660, 220, 7, spacing=.92)
    text("Independent, center-diverse external validation remains required", 451, 350.5, 8,
         "#9E2925", "bold", va="center")

    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    _save_exact(fig, directory, "Figure_2_analysis_workflow")


def biological_interpretation(directory: Path, coefficients: pd.DataFrame):
    _style(); data=coefficients.copy(); order=["LDH","TB","AST/ALT","IL-1RA","IL-10","TNF-α"]
    data=data.set_index("Feature").loc[order].reset_index(); injury={"LDH","TB","AST/ALT"}
    colors=["#2B6CB0" if feature in injury else "#E68613" for feature in data.Feature]
    fig,ax=plt.subplots(figsize=(8.7,4.8)); bars=ax.barh(data.Feature,data.Coefficient,color=colors,height=.65)
    ax.invert_yaxis(); ax.set_xlabel("Standardized coefficient (locked all-data specification)"); ax.grid(axis="x",alpha=.18)
    for bar,value in zip(bars,data.Coefficient): ax.text(value+.04,bar.get_y()+bar.get_height()/2,f"{value:.2f}",va="center",fontsize=9)
    ax.legend(handles=[plt.Line2D([0],[0],color="#2B6CB0",lw=8,label="Systemic / hepatic injury"),
                       plt.Line2D([0],[0],color="#E68613",lw=8,label="Inflammatory / counter-regulatory")],frameon=False,loc="lower right")
    ax.set_xlim(0,max(data.Coefficient)*1.22); fig.tight_layout(); _save(fig,directory,"Figure_3_biological_interpretation")


def roc_figure(directory: Path, evaluations: dict):
    """Draw the manuscript's complete two-panel ROC figure."""
    _style(); fig, axes = plt.subplots(1, 2, figsize=(9.14, 4.94), dpi=300)

    def base_axis(ax, title):
        ax.plot([0, 1], [0, 1], color="#888888", linestyle=":", linewidth=1.1, zorder=1)
        ax.set_xlim(-.02, 1.02); ax.set_ylim(-.02, 1.02)
        ax.set_xticks(np.linspace(0, 1, 6)); ax.set_yticks(np.linspace(0, 1, 6))
        ax.set_xlabel("1 − Specificity", fontsize=12); ax.set_ylabel("Sensitivity", fontsize=12)
        ax.set_title(title, fontsize=15, pad=8)
        ax.tick_params(direction="out", length=4.5, width=1, labelsize=10.5)
        ax.spines["left"].set_linewidth(1); ax.spines["bottom"].set_linewidth(1)

    def add_roc(ax, key, label, color, linestyle="-"):
        result = evaluations[key].aggregated
        fpr, tpr, _ = roc_curve(result.outcome, result.calibrated_probability)
        auc_value = roc_auc_score(result.outcome, result.calibrated_probability)
        ax.step(fpr, tpr, where="post", color=color, linestyle=linestyle, linewidth=1.7,
                label=f"{label} (AUC {auc_value:.3f})", zorder=3)

    full_n = len(evaluations["core6_full"].aggregated)
    lpd_n = len(evaluations["core6_lpd"].aggregated)
    base_axis(axes[0], f"Full cohort (n={full_n})")
    add_roc(axes[0], "core6_full", "Six-feature core", "#0057A6")
    add_roc(axes[0], "elastic17_full", "17-candidate elastic net", "#999999", "--")
    axes[0].legend(frameon=False, loc="lower right", fontsize=9.5, handlelength=2.4)
    base_axis(axes[1], f"LPD excluded (n={lpd_n})")
    add_roc(axes[1], "core6_lpd", "Six-feature core", "#0057A6")
    axes[1].legend(frameon=False, loc="lower right", fontsize=9.5, handlelength=2.4)
    fig.subplots_adjust(left=.075, right=.985, bottom=.14, top=.90, wspace=.18)
    _save_exact(fig, directory, "Figure_4_roc")


def calibration_dca(directory: Path, evaluation):
    _style(); aggregated=evaluation.aggregated
    fig, axes=plt.subplots(1,2,figsize=(11.6,5.1))
    observed,predicted=calibration_curve(aggregated.outcome,aggregated.calibrated_probability,n_bins=5,strategy="quantile")
    axes[0].plot([0,1],[0,1],"--",color="#9CA3AF",label="Ideal")
    axes[0].plot(predicted,observed,"o-",lw=2.2,color=COLORS["blue"],label="Six-feature core")
    axes[0].set(xlabel="Mean predicted probability",ylabel="Observed proportion",xlim=(0,1),ylim=(0,1));axes[0].grid(alpha=.18);axes[0].legend(frameon=False);axes[0].set_title("Calibration (five quantile groups)")
    dca=decision_curve(aggregated.outcome,aggregated.calibrated_probability,np.arange(.05,.901,.01))
    axes[1].plot(dca.threshold,dca.model,color=COLORS["blue"],lw=2.2,label="Six-feature core")
    axes[1].plot(dca.threshold,dca.treat_all,color=COLORS["orange"],ls="--",label="Treat all")
    axes[1].plot(dca.threshold,dca.treat_none,color=COLORS["grey"],label="Treat none")
    axes[1].set(xlabel="Threshold probability",ylabel="Net benefit",xlim=(.05,.9),ylim=(-.1,.9));axes[1].grid(alpha=.18);axes[1].legend(frameon=False);axes[1].set_title("Exploratory decision curve")
    fig.tight_layout(w_pad=2.4);_save(fig,directory,"Figure_5_calibration_dca")


def stability_figure(directory: Path, stability: pd.DataFrame, frame: pd.DataFrame):
    """Draw the manuscript-style horizontal stability comparison."""
    _style()
    plt.rcParams.update({
        "font.family":"Arial", "font.size":11, "axes.labelsize":12,
        "xtick.labelsize":10.5, "ytick.labelsize":11,
        "figure.facecolor":"white", "axes.facecolor":"white", "savefig.facecolor":"white",
        "axes.spines.top":False, "axes.spines.right":False,
    })
    order = ["LDH", "IL-10", "AST/ALT", "TB", "IL-1RA", "TNF-α"]
    core = stability[stability.feature.isin(CORE6)].copy()
    pivot = core.pivot(index="feature", columns="cohort", values="consensus_frequency").reindex(order)
    full = pivot["Full cohort"].to_numpy()
    lpd = pivot["LPD excluded"].to_numpy()
    full_n = len(frame)
    lpd_n = int((~frame.lpd_background).sum())

    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=300)
    y = np.arange(len(order)); height = .36
    ax.barh(y-height/2, full, height=height, color="#216CB0", label=f"Full cohort (n={full_n})")
    ax.barh(y+height/2, lpd, height=height, color="#F39A78", label=f"LPD excluded (n={lpd_n})")
    ax.set_yticks(y, [f"{feature} *" for feature in order]); ax.invert_yaxis()
    ax.set_xlim(0, 1.06); ax.set_xticks(np.arange(0, 1.01, .2))
    ax.set_xlabel("Consensus selection frequency (mean of outer-fold and 500-subsample)", fontsize=12)
    ax.tick_params(axis="both", direction="out", length=4.5, width=1)
    ax.spines["left"].set_linewidth(1); ax.spines["bottom"].set_linewidth(1)
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, .075), fontsize=10)
    ax.text(.995, .02, "* six-feature core", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=9.5)
    fig.subplots_adjust(left=.13, right=.98, bottom=.17, top=.97)
    _save_exact(fig, directory, "Figure_6_selection_stability")


def correlation_figure(directory: Path, rho: pd.DataFrame, q: pd.DataFrame):
    _style(); fig,ax=plt.subplots(figsize=(8.2,7.2));im=ax.imshow(rho.loc[CYTOKINES9,CYTOKINES9],vmin=-1,vmax=1,cmap="RdBu_r")
    for i,a in enumerate(CYTOKINES9):
        for j,b in enumerate(CYTOKINES9):
            if i==j: text=""
            else:
                qq=q.loc[a,b]; stars="***" if qq<.001 else "**" if qq<.01 else "*" if qq<.05 else ""
                text=stars
            ax.text(j,i,text,ha="center",va="center",fontsize=7,color="white" if abs(rho.loc[a,b])>.55 else "black")
    ax.set_xticks(range(9),CYTOKINES9,rotation=45,ha="right");ax.set_yticks(range(9),CYTOKINES9);fig.colorbar(im,ax=ax,label="Spearman ρ",shrink=.8)
    _save(fig,directory,"Figure_7_cytokine_correlation")


def subtype_figure(directory: Path, frame: pd.DataFrame, marker_auc: pd.DataFrame,
                   signature_evaluation, subtype_auc: pd.DataFrame):
    """Draw the manuscript's vertically stacked three-panel subtype figure."""
    _style()
    plt.rcParams.update({
        "font.family":"Arial", "font.size":9.5, "axes.titlesize":11,
        "axes.labelsize":10.5, "xtick.labelsize":9.5, "ytick.labelsize":9.5,
        "figure.facecolor":"white", "axes.facecolor":"white", "savefig.facecolor":"white",
        "axes.spines.top":False, "axes.spines.right":False,
    })
    markers = list(CYTOKINES9) + ["Ferritin", "sCD25"]
    subtypes = ["B-cell", "T/NK-cell", "Hodgkin"]
    groups = subtypes + ["Control"]
    colors = {"B-cell":"#2B6CB0", "T/NK-cell":"#E68613", "Hodgkin":"#1F7A3F", "Control":"#737373"}
    columns = {**FEATURE_COLUMN, "Ferritin":"dx_ferritin", "sCD25":"dx_scd25"}

    medians = np.zeros((len(markers), len(groups)))
    for i, marker in enumerate(markers):
        values = numeric_series(frame[columns[marker]])
        for j, group in enumerate(groups):
            mask = frame.y.eq(0) if group == "Control" else (frame.y.eq(1) & frame.subtype.eq(group))
            medians[i, j] = float(np.nanmedian(values[mask]))
    log_medians = np.log10(np.maximum(medians, 1e-12))
    row_sd = log_medians.std(axis=1, keepdims=True)
    z = (log_medians-log_medians.mean(axis=1, keepdims=True))/np.where(row_sd == 0, 1, row_sd)

    predictions = signature_evaluation.aggregated
    probabilities = frame[["study_id","y","subtype"]].merge(
        predictions[["study_id","calibrated_probability"]], on="study_id", validate="one_to_one")
    threshold = float(signature_evaluation.summary["threshold_median"])
    signature_auc = subtype_auc.set_index("Subtype")

    def display_number(value):
        return f"{value:.2f}".rstrip("0").rstrip(".")

    fig = plt.figure(figsize=(8.5, 8.1), dpi=300)
    grid = GridSpec(3, 1, figure=fig, height_ratios=[1.30, 1.00, 1.05], hspace=.48)

    ax_a = fig.add_subplot(grid[0])
    im = ax_a.imshow(z, aspect="auto", cmap="RdBu_r", vmin=-1.7, vmax=1.7)
    counts = [int((frame.y.eq(1)&frame.subtype.eq(group)).sum()) for group in subtypes]
    counts.append(int(frame.y.eq(0).sum()))
    ax_a.set_xticks(range(4), [f"{group} (n={n})" for group,n in zip(groups,counts)])
    ax_a.set_yticks(range(len(markers)), markers)
    ax_a.set_title("(A) Median marker levels by subtype", loc="left", pad=8, fontsize=11)
    for i in range(len(markers)):
        for j in range(4):
            color = "white" if abs(z[i,j]) > 1.05 else "black"
            ax_a.text(j, i, display_number(medians[i,j]), ha="center", va="center", fontsize=7.3, color=color)
    cbar = fig.colorbar(im, ax=ax_a, fraction=.028, pad=.02)
    cbar.set_label(r"$\log_{10}$ median (row-standardized)", rotation=90, labelpad=7, fontsize=8.5)
    cbar.ax.tick_params(labelsize=8)

    ax_b = fig.add_subplot(grid[1])
    for subtype in subtypes:
        local = marker_auc[marker_auc.Subtype.eq(subtype)].set_index("Marker").loc[markers]
        ax_b.scatter(local.AUC, np.arange(len(markers)), s=34, color=colors[subtype],
                     edgecolor="none", label=subtype, zorder=3)
    ax_b.axvline(.5, color="#A0A0A0", linestyle=":", linewidth=1)
    ax_b.set_xlim(.4, 1.05); ax_b.set_xticks(np.arange(.4, 1.01, .1))
    ax_b.set_ylim(len(markers)-.5, -.5); ax_b.set_yticks(range(len(markers)), markers)
    ax_b.set_xlabel("Univariable AUC vs lymphoma controls", fontsize=10.5)
    ax_b.set_title("(B) Univariable discrimination by subtype", loc="left", pad=8, fontsize=11)
    ax_b.legend(frameon=False, loc="lower right", fontsize=9, handletextpad=.4)

    ax_c = fig.add_subplot(grid[2]); group_values=[]
    for group in groups:
        mask = probabilities.y.eq(0) if group == "Control" else (probabilities.y.eq(1)&probabilities.subtype.eq(group))
        group_values.append(np.clip(probabilities.loc[mask,"calibrated_probability"].to_numpy(), 1e-4, 1))
    bp = ax_c.boxplot(group_values, positions=np.arange(1,5), widths=.45, patch_artist=True,
                      showfliers=False, medianprops={"color":"#444444","linewidth":1.1},
                      boxprops={"edgecolor":"#333333","linewidth":1},
                      whiskerprops={"color":"#333333","linewidth":1},
                      capprops={"color":"#333333","linewidth":1})
    for patch in bp["boxes"]: patch.set_facecolor("white"); patch.set_alpha(.75)
    rng = np.random.default_rng(2026)
    for position,(group,values) in enumerate(zip(groups,group_values),1):
        ax_c.scatter(position+rng.normal(0,.045,len(values)), values, s=15, color=colors[group],
                     alpha=.72, edgecolor="none", zorder=3)
    ax_c.axhline(threshold, color="#C92538", linestyle="--", linewidth=1.2)
    ax_c.text(4.43, threshold*1.07, f"threshold\n{threshold:.3f}", color="#C92538",
              ha="left", va="center", fontsize=8.5)
    auc_labels = [f"{signature_auc.loc[group,'AUC']:.3f}" for group in subtypes] + ["—"]
    ax_c.set_xticks(range(1,5), [f"{group}\n{auc_value}" for group,auc_value in zip(groups,auc_labels)])
    ax_c.set_yscale("log"); ax_c.set_ylim(1e-4,1.5)
    ax_c.set_yticks([1e-4,1e-3,1e-2,1e-1,1], ["0.0001","0.001","0.01","0.1","1"])
    ax_c.set_xlim(.5,4.52); ax_c.set_ylabel("Signature probability (log scale)", fontsize=10.5)
    ax_c.set_title("(C) Cross-validated signature probability by subtype (AUC vs control)",
                   loc="left", pad=8, fontsize=11)
    fig.subplots_adjust(left=.12, right=.92, bottom=.075, top=.97)
    _save_exact(fig, directory, "Figure_8_subtype_phenotypes")


def supplementary_performance(directory: Path, evaluations: dict):
    """Draw the complete three-panel supplementary performance summary."""
    plt.rcdefaults()
    core = evaluations["core6_full"]
    elastic = evaluations["elastic17_full"]

    auc_mean = [core.repeats["auc"].mean(), elastic.repeats["auc"].mean()]
    auc_sd = [core.repeats["auc"].std(ddof=1), elastic.repeats["auc"].std(ddof=1)]
    brier_mean = [core.repeats["brier"].mean(), elastic.repeats["brier"].mean()]
    brier_sd = [core.repeats["brier"].std(ddof=1), elastic.repeats["brier"].std(ddof=1)]
    operating = core.operating
    op_mean = [operating["sensitivity"].mean(), operating["specificity"].mean()]
    op_sd = [operating["sensitivity"].std(ddof=1), operating["specificity"].std(ddof=1)]

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 6.1), dpi=180)
    color = "#3478BD"
    panels = [
        (axes[0], ["Core 6", "Elastic 17"], auc_mean, auc_sd, "AUC", "A. Discrimination", (0.82, 0.975)),
        (axes[1], ["Core 6", "Elastic 17"], brier_mean, brier_sd, "Brier score", "B. Probability error", (0.05, 0.105)),
        (axes[2], ["Sensitivity", "Specificity"], op_mean, op_sd, "Proportion", "C. Training-derived rule", (0.82, 1.02)),
    ]
    for ax, labels, means, sds, ylabel, title, ylim in panels:
        x = np.arange(len(labels))
        ax.errorbar(x, means, yerr=sds, fmt="o", color=color, ecolor=color,
                    capsize=6, markersize=9, linewidth=2)
        ax.set_xticks(x, labels)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=13)
        ax.set_ylim(*ylim)
        ax.grid(axis="y", alpha=0.25)
        for xi, mean, sd in zip(x, means, sds):
            ax.annotate(f"{mean:.3f} ± {sd:.3f}", (xi, mean), xytext=(0, 14),
                        textcoords="offset points", ha="center", fontsize=10, fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(w_pad=3.0)
    directory.mkdir(parents=True, exist_ok=True)
    fig.savefig(directory / "Figure_S1_performance_summary.png", dpi=180, bbox_inches="tight")
    fig.savefig(directory / "Figure_S1_performance_summary.pdf", bbox_inches="tight")
    plt.close(fig)


def supplementary_css(directory: Path, css: pd.DataFrame):
    _style();data=css.loc[css.complete];groups=[data.loc[data.outcome.eq(1),"CSS"],data.loc[data.outcome.eq(0),"CSS"]]
    fig,ax=plt.subplots(figsize=(6.4,5.2));bp=ax.boxplot(groups,labels=["LA-HLH","Lymphoma control"],patch_artist=True,showfliers=False);bp["boxes"][0].set_facecolor("#DCEBFA");bp["boxes"][1].set_facecolor("#FDEBD7")
    rng=np.random.default_rng(88)
    for j,values in enumerate(groups,1):ax.scatter(j+rng.normal(0,.055,len(values)),values,s=20,color=COLORS["navy"],alpha=.65)
    for j,values in enumerate(groups,1): ax.text(j,np.nanmax(data.CSS)+.45,f"median {np.median(values):.2f}",ha="center",fontsize=9)
    ax.text(.02,.02,"Mann–Whitney P<0.001; AUC 0.817",transform=ax.transAxes,fontsize=9)
    ax.set_ylabel("Cytokine Storm Score");ax.grid(axis="y",alpha=.18);_save(fig,directory,"Figure_S2_css")


def supplementary_coefficients(directory: Path, coefficients: pd.DataFrame):
    _style();data=coefficients.sort_values("Coefficient"); injury={"LDH","TB","AST/ALT"}; colors=[COLORS["blue"] if f in injury else COLORS["orange"] for f in data.Feature]
    fig,ax=plt.subplots(figsize=(7,4.7));bars=ax.barh(data.Feature,data.Coefficient,color=colors);ax.axvline(0,color=COLORS["grey"],lw=1);ax.set_xlabel("Standardized coefficient");ax.grid(axis="x",alpha=.18)
    for bar,value in zip(bars,data.Coefficient): ax.text(value+.03,bar.get_y()+bar.get_height()/2,f"{value:.2f}",va="center",fontsize=9)
    _save(fig,directory,"Figure_S3_locked_coefficients")


def supplementary_rules(directory: Path, rules: pd.DataFrame):
    _style();fig,axes=plt.subplots(1,3,figsize=(11.4,3.5));
    for ax,rule in zip(axes,["Rule A","Rule B","Rule C"]):
        subset=rules[rules.Rule.eq(rule)].set_index("Group"); case_pos=int(subset.loc["LA-HLH","Rule-positive n"]); control_pos=int(subset.loc["Control","Rule-positive n"])
        case_n=int(subset.loc["LA-HLH","Complete n"]); control_n=int(subset.loc["Control","Complete n"])
        matrix=np.array([[case_pos,case_n-case_pos],[control_pos,control_n-control_pos]])
        ax.imshow(matrix,cmap="Blues",vmin=0,vmax=max(1,matrix.max()))
        for i in range(2):
            for j in range(2): ax.text(j,i,f"{matrix[i,j]}\n({matrix[i,j]/[case_n,control_n][i]:.1%})",ha="center",va="center",color="white" if matrix[i,j]>.55*matrix.max() else "black")
        ax.set_xticks([0,1],["Rule+","Rule−"]);ax.set_yticks([0,1],["LA-HLH","Control"]);ax.set_title(rule)
    fig.tight_layout(w_pad=2);_save(fig,directory,"Figure_S4_bedside_rules")


def supplementary_partial_effects(directory: Path, curves: pd.DataFrame):
    _style()
    for feature, number, label in [("TB",5,"Total bilirubin"),("LDH",6,"LDH")]:
        data=curves[curves.feature.eq(feature)];fig,ax=plt.subplots(figsize=(7.5,4.5));ax.fill_between(data.grid,data.lower_95,data.upper_95,color="#B9D5E7",alpha=.65,label="Restricted GAM bootstrap 95% interval");ax.plot(data.grid,data.gam_effect,color=COLORS["blue"],lw=2.3,label="Restricted GAM");ax.plot(data.grid,data.linear_effect,color=COLORS["orange"],lw=2.1,label="Matched linear L2");ax.axhline(0,color=COLORS["grey"],lw=1);ax.set_xscale("log");ax.set_xlabel(label);ax.set_ylabel("Adjusted log-odds difference from median");ax.grid(alpha=.18);ax.legend(frameon=False);fig.tight_layout();_save(fig,directory,f"Figure_S{number}_{feature.lower()}_partial_effect")


def make_all_figures(directory: str | Path, frame, evaluations, stability, rho, q, css, subtype_marker_auc,
                     subtype_auc, locked_coefficients, rules, curves, end_to_end):
    directory=Path(directory)
    participant_flow(directory);workflow(directory,frame,evaluations,end_to_end);biological_interpretation(directory,locked_coefficients)
    roc_figure(directory,evaluations);calibration_dca(directory,evaluations["core6_full"]);stability_figure(directory,stability,frame)
    correlation_figure(directory,rho,q);subtype_figure(directory,frame,subtype_marker_auc,evaluations["core6_full"],subtype_auc)
    supplementary_performance(directory,evaluations);supplementary_css(directory,css);supplementary_coefficients(directory,locked_coefficients)
    supplementary_rules(directory,rules);supplementary_partial_effects(directory,curves)
