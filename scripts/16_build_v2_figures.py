#!/usr/bin/env python3
"""Generate publication-grade 300-DPI figures for Physiologia Plantarum v2.1 submission."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drought_audit import modified_kh_and_pi95

V2_DIR = ROOT / "results/v2_experiments"
REV_DIR = ROOT / "results/revision_audit"
FIG_DIR = ROOT / "submission_physiol_plant_v2/Figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

PALETTE = {
    "CONCORDANT_POSITIVE": "#1f77b4",
    "WEAK_OR_MIXED": "#ff7f0e",
    "INVERTED_POLARITY": "#d62728",
}


def fig1_cmpas_and_cdri():
    cmpas = pd.read_csv(V2_DIR / "cmpas_polarity_audit.tsv", sep="\t")
    dsi = pd.read_csv(V2_DIR / "continuous_dsi_all18_contrasts.tsv", sep="\t")
    merged = cmpas.merge(dsi[["contrast_id", "dsi_delta", "dsi_roc_auc"]], on="contrast_id")
    merged = merged.sort_values("cmpas_stouffer_z", ascending=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 6.2), sharey=True)
    y = np.arange(len(merged))
    colors = [PALETTE[f] for f in merged["polarity_flag"]]

    z_vals = merged["cmpas_stouffer_z"].to_numpy()
    z_signed_log = np.sign(z_vals) * np.log10(1.0 + np.abs(z_vals))
    ax1.barh(y, z_signed_log, color=colors, edgecolor="#222222", linewidth=0.5, height=0.72)
    ax1.axvline(0, color="#333333", linewidth=0.9)
    ax1.axvline(-np.log10(3.0), color="#d62728", linestyle="--", linewidth=0.8, alpha=0.7)
    ax1.axvline(np.log10(3.0), color="#1f77b4", linestyle="--", linewidth=0.8, alpha=0.7)
    for yi, zv, zl in zip(y, z_vals, z_signed_log):
        offset = 0.06 if zl >= 0 else -0.06
        ha = "left" if zl >= 0 else "right"
        ax1.text(zl + offset, yi, f"z={zv:+.1f}", va="center", ha=ha, fontsize=7.5)
    ax1.set_yticks(y)
    ax1.set_yticklabels([f"{r.contrast_id} ({r.split.replace('_',' ')})" for r in merged.itertuples()], fontsize=8.2)
    ax1.set_xlabel("Signed log10(1 + |CMPAS Stouffer z|)")
    ax1.set_title("A. Canonical-Marker Polarity Audit (CMPAS)")
    ax1.set_xlim(-1.85, 2.85)

    d_vals = merged["dsi_delta"].to_numpy()
    ax2.barh(y, d_vals, color=colors, edgecolor="#222222", linewidth=0.5, height=0.72)
    ax2.axvline(0, color="#333333", linewidth=0.9)
    for yi, dv, auc in zip(y, d_vals, merged["dsi_roc_auc"]):
        offset = 0.012 if dv >= 0 else -0.012
        ha = "left" if dv >= 0 else "right"
        ax2.text(dv + offset, yi, f"{dv:+.2f} (AUC {auc:.2f})", va="center", ha=ha, fontsize=7.5)
    ax2.set_xlabel("Canonical Drought-Marker Response Index Shift (ΔCDRI = Treated − Control)")
    ax2.set_title("B. Single-Sample Continuous CDRI Across 18 Contrasts")
    ax2.set_xlim(-0.36, 0.68)

    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor=PALETTE["CONCORDANT_POSITIVE"], edgecolor="#222", label="Concordant Positive (z > +2, ≥65% pos)"),
        Patch(facecolor=PALETTE["WEAK_OR_MIXED"], edgecolor="#222", label="Weak / Mixed (intermediate z or 35%–65% pos)"),
        Patch(facecolor=PALETTE["INVERTED_POLARITY"], edgecolor="#222", label="Inverted Polarity (z < −2, <35% pos)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8.2, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"Fig_v2_1_CMPAS_Polarity_and_DSI.{ext}")
    plt.close(fig)


def fig2_polarity_meta_and_pi95():
    m6, _ = modified_kh_and_pi95(pd.read_csv(ROOT / "results/meta/meta_soil_discovery.tsv", sep="\t", index_col="AGI"))
    m5, _ = modified_kh_and_pi95(pd.read_csv(REV_DIR / "meta_soil_no_GSE134945_k4.tsv", sep="\t", index_col="AGI"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9))

    # Panel A: Soil6 vs Polarity-Audited Soil5 REML Meta-Analysis Inference Comparison
    cats = ["REML Wald\nFDR < 0.05", "Exploratory\nWald Cands", "95% PI ≠ 0\n(Core Cands)", "Unmod. / Mod.\nKH FDR < 0.05"]
    c6_mask = (m6["padj_reml"] < 0.05) & (m6["beta"].abs() >= 0.5) & (m6["direction_concordance"] >= 0.75)
    c5_mask = (m5["padj_reml"] < 0.05) & (m5["beta"].abs() >= 0.5) & (m5["direction_concordance"] >= 0.75)
    s6 = [int((m6["padj_reml"] < 0.05).sum()), int(c6_mask.sum()), int((c6_mask & m6["pi95_excludes_zero"]).sum()), 0]
    s5 = [int((m5["padj_reml"] < 0.05).sum()), int(c5_mask.sum()), int((c5_mask & m5["pi95_excludes_zero"]).sum()), 0]

    x = np.arange(len(cats))
    w = 0.36
    b1 = ax1.bar(x - w/2, s6, width=w, color="#7f8c8d", edgecolor="#222", label="Soil6 (incl. inverted GSE134945; med I²=61.0%)")
    b2 = ax1.bar(x + w/2, s5, width=w, color="#1f77b4", edgecolor="#222", label="Soil5 (polarity-audited; med I²=53.6%)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2, h + 35, f"{int(h)}", ha="center", va="bottom", fontsize=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=8.3)
    ax1.set_ylabel("Number of Genes (k ≥ 4)")
    ax1.set_title("A. Impact of Polarity Audit on Small-k REML Meta-Analysis")
    ax1.set_ylim(0, max(s5) * 1.20)
    ax1.legend(frameon=False, fontsize=8.0, loc="upper right")

    # Panel B: Polarity-Audited Soil5 REML Wald Volcano + 75 Core 95% PI≠0 genes
    neglogp = -np.log10(np.clip(m5["pval_reml"].to_numpy(), 1e-30, 1.0))
    beta = m5["beta"].to_numpy()
    pi_mask = c5_mask & m5["pi95_excludes_zero"]

    ax2.scatter(beta[~c5_mask], neglogp[~c5_mask], s=6, color="#cccccc", alpha=0.5, label="Background")
    ax2.scatter(beta[c5_mask & ~pi_mask], neglogp[c5_mask & ~pi_mask], s=11, color="#1f77b4", alpha=0.65,
                label=f"Exploratory Wald Cands (n={int(c5_mask.sum())})")
    ax2.scatter(beta[pi_mask], neglogp[pi_mask], s=22, color="#d62728", edgecolor="#222", linewidth=0.4,
                label=f"95% PI Excludes Zero (n={int(pi_mask.sum())})")

    labels = {
        "AT5G52310": ("RD29A", (24, 18)),
        "AT2G33380": ("RD20", (26, 24)),
        "AT2G39800": ("P5CS1", (18, 12)),
        "AT3G11410": ("PP2CA", (26, 2)),
        "AT3G14440": ("NCED3", (-46, 26)),
        "AT4G34000": ("ABF3", (-46, 40)),
        "AT1G45249": ("ABF2", (-48, 8)),
    }
    for agi, (sym, offset) in labels.items():
        if agi in m5.index:
            bx = m5.loc[agi, "beta"]
            by = -np.log10(max(m5.loc[agi, "pval_reml"], 1e-30))
            ax2.annotate(
                sym, (bx, by), xytext=offset, textcoords="offset points",
                fontsize=7.6, fontweight="bold",
                arrowprops=dict(arrowstyle="-", color="#444444", lw=0.6),
            )
    ax2.axvline(0.5, color="#666", linestyle=":", linewidth=0.8)
    ax2.axvline(-0.5, color="#666", linestyle=":", linewidth=0.8)
    ax2.set_xlabel("Pooled REML log2 Fold Change (β̂)")
    ax2.set_ylabel("−log10(REML Wald P-value)")
    ax2.set_title("B. Polarity-Audited Soil5 Volcano (7/10 Canonical Markers)")
    ax2.legend(frameon=False, fontsize=7.8, loc="upper left")

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"Fig_v2_2_Moderated_KH_Meta.{ext}")
    plt.close(fig)


def fig3_unconfounded_leakage():
    df = pd.read_csv(REV_DIR / "unconfounded_fixed_k100_leakage.tsv", sep="\t")
    perm = pd.read_csv(V2_DIR / "empirical_null_200perm_fixed_k100.tsv", sep="\t")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.8))
    protos = ["L0_Nested_LOSO", "L1_Unsup_Var100", "L1_Sup_PreScreen100", "L2_RandomCV", "L3_DoubleLeak100"]
    plabels = ["L0\nNested\nLOSO", "L1-Unsup\nVar Top100\n(Control)", "L1-Sup\nPreScreen\n(Leak)", "L2\nRandom CV\n(Within-Study)", "L3\nDouble\nLeak"]
    x = np.arange(len(protos))
    w = 0.36

    for ax, metric, sd_col, title, ylabel in [
        (ax1, "roc_auc", "roc_auc_sd", "A. Unconfounded Fixed-k=100 Audit: ROC-AUC", "Study-Macro ROC-AUC"),
        (ax2, "bacc", "bacc_sd", "B. Unconfounded Fixed-k=100 Audit: Balanced Accuracy", "Study-Macro Balanced Accuracy (0.5)"),
    ]:
        s6 = df.loc[df["cohort"].eq("Soil6_Full")].set_index("protocol").loc[protos]
        s5 = df.loc[df["cohort"].eq("Soil5_noGSE134945")].set_index("protocol").loc[protos]
        b1 = ax.bar(x - w/2, s6[metric], yerr=s6[sd_col], capsize=3, width=w, color="#e67e22", edgecolor="#222",
                    label="Soil6 (incl. GSE134945)")
        b2 = ax.bar(x + w/2, s5[metric], yerr=s5[sd_col], capsize=3, width=w, color="#1f77b4", edgecolor="#222",
                    label="Soil5 (polarity-audited)")
        null_col = "null_auc_mean" if metric == "roc_auc" else "null_bacc_mean"
        p_col = "empirical_p_auc" if metric == "roc_auc" else "empirical_p_bacc"
        p5 = perm.loc[perm["cohort"].eq("Soil5_noGSE134945")].iloc[0]
        ax.axhline(p5[null_col], color="#555555", linestyle="--", linewidth=1.0,
                   label=f"200-Perm Null ({p5[null_col]:.3f}; Soil5 p={p5[p_col]:.3f})")
        for bars, errs in ((b1, s6[sd_col].to_numpy()), (b2, s5[sd_col].to_numpy())):
            for bar, err in zip(bars, errs):
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2, h + err + 0.014, f"{h:.3f}", ha="center", va="bottom", fontsize=7.3)
        ax.set_xticks(x)
        ax.set_xticklabels(plabels, fontsize=8.0)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_ylim(0.38, 1.12)

    handles, leg_labels = ax1.get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="lower center", ncol=3, frameon=False, fontsize=8.3, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"Fig_v2_3_Unconfounded_Leakage_and_200Perm.{ext}")
    plt.close(fig)


def fig4_calibration_and_dropout():
    sens = pd.read_csv(REV_DIR / "provenance_tissue_calibration_sensitivity.tsv", sep="\t")
    ind = pd.read_csv(V2_DIR / "inductive_universe_and_dropout.tsv", sep="\t")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    models = ["KnownMarkers_LR", "Frozen_L1", "Rank+RF"]
    raw_vals = [
        sens.loc[(sens["scenario"] == "Soil6_Full_KnownMarkers") & (sens["contrast_id"] == "GSE248433"), "bacc_05"].iloc[0],
        sens.loc[(sens["scenario"] == "Soil6_Full") & (sens["contrast_id"] == "GSE248433"), "bacc_05"].iloc[0],
        sens.loc[(sens["scenario"] == "Soil6_Full_RankRF") & (sens["contrast_id"] == "GSE248433"), "bacc_05"].iloc[0],
    ]
    med_vals = [
        sens.loc[(sens["scenario"] == "Soil6_Full_KnownMarkers") & (sens["contrast_id"] == "GSE248433"), "bacc_labelfree_median_cal"].iloc[0],
        sens.loc[(sens["scenario"] == "Soil6_Full") & (sens["contrast_id"] == "GSE248433"), "bacc_labelfree_median_cal"].iloc[0],
        sens.loc[(sens["scenario"] == "Soil6_Full_RankRF") & (sens["contrast_id"] == "GSE248433"), "bacc_labelfree_median_cal"].iloc[0],
    ]
    auc_vals = [
        sens.loc[(sens["scenario"] == "Soil6_Full_KnownMarkers") & (sens["contrast_id"] == "GSE248433"), "roc_auc"].iloc[0],
        sens.loc[(sens["scenario"] == "Soil6_Full") & (sens["contrast_id"] == "GSE248433"), "roc_auc"].iloc[0],
        sens.loc[(sens["scenario"] == "Soil6_Full_RankRF") & (sens["contrast_id"] == "GSE248433"), "roc_auc"].iloc[0],
    ]
    x = np.arange(len(models))
    w = 0.25
    b1 = ax1.bar(x - w, auc_vals, width=w, color="#2ecc71", edgecolor="#222", label="ROC-AUC (Ranking)")
    b2 = ax1.bar(x, raw_vals, width=w, color="#95a5a6", edgecolor="#222", label="Raw BAcc @0.5")
    b3 = ax1.bar(x + w, med_vals, width=w, color="#1f77b4", edgecolor="#222", label="Label-Free Median-Cal BAcc")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2, h + 0.018, f"{h:.3f}", ha="center", va="bottom", fontsize=7.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, fontsize=9)
    ax1.set_ylabel("Score on External GSE248433 (n=12)")
    ax1.set_title("A. External Calibration Shift Recovery (GSE248433)")
    ax1.set_ylim(0.35, 1.12)
    ax1.legend(frameon=False, fontsize=8, loc="upper right")

    for mname, label, color, marker in [
        ("Inductive_KnownMarkers_LR", "Inductive KnownMarkers_LR (AUC)", "#1f77b4", "o"),
        ("Inductive_L1_LogReg", "Inductive L1_LogReg (AUC)", "#d62728", "s"),
    ]:
        sub = ind.loc[(ind["model"] == mname) & (ind["contrast_id"] == "GSE248433")].sort_values("dropout_rate")
        y_m = sub["roc_auc_mean"].to_numpy()
        y_sd = sub["roc_auc_sd"].to_numpy()
        yerr_hi = np.minimum(y_sd, 1.0 - y_m)
        ax2.errorbar(sub["dropout_rate"] * 100, y_m, yerr=[y_sd, yerr_hi],
                     marker=marker, linewidth=2.0, capsize=4, color=color, label=label)
        ax2.plot(sub["dropout_rate"] * 100, sub["labelfree_medcal_bacc_mean"],
                 marker=marker, linestyle="--", linewidth=1.5, color=color, alpha=0.7,
                 label=f"{label.replace('(AUC)', '(LF-MedCal BAcc)')}")
    ax2.set_xlabel("Random Missing-Gene Dropout (%) in 23,485-Gene Training Universe")
    ax2.set_ylabel("Performance on External GSE248433")
    ax2.set_title("B. Strictly Inductive Missing-Gene Dropout Stress Test")
    ax2.set_xticks([0, 5, 10, 20])
    ax2.set_ylim(0.45, 1.09)
    ax2.legend(frameon=False, fontsize=7.6, loc="lower left")

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"Fig_v2_4_Calibration_Inductive_Dropout.{ext}")
    plt.close(fig)


def main():
    fig1_cmpas_and_cdri()
    fig2_polarity_meta_and_pi95()
    fig3_unconfounded_leakage()
    fig4_calibration_and_dropout()
    print(f"Generated all 4 polished v2.1 figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
