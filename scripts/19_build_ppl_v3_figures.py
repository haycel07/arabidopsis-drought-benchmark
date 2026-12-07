#!/usr/bin/env python3
"""Generate Physiologia Plantarum compliant figures:
- Width <= 178 mm (7.0 inches)
- Font: Arial (TrueType embedded, pdf.fonttype=42; zero DejaVu Sans)
- Print font size: 8-10 pt at 178 mm
- Vector PDF + 600 DPI PNG exports
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import t as t_dist

ROOT = Path(__file__).resolve().parents[1]
V2_DIR = ROOT / "results/v2_experiments"
V3_DIR = ROOT / "results/v3_ppl_remediation"
REV_DIR = ROOT / "results/revision_audit"
FIG_DIR = ROOT.parent / "Figures" if (ROOT.parent / "Figures").exists() else (ROOT / "Figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 8.0,
    "axes.titlesize": 8.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})

# Exact 178 mm = 7.007 inches
W_IN = 7.0

PALETTE_V3 = {
    "CONCORDANT_POSITIVE": "#1f77b4",
    "WEAK_OR_MIXED": "#ff7f0e",
    "INVERTED_POLARITY": "#d62728",
    "INCONCLUSIVE": "#95a5a6",
}


def save_both(fig, stem):
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=600)
    plt.close(fig)


def fig1_cmpas_v3_and_cdri():
    cmpas = pd.read_csv(V3_DIR / "cmpas_v3_sig_gated.tsv", sep="\t")
    dsi = pd.read_csv(V2_DIR / "continuous_dsi_all18_contrasts.tsv", sep="\t")
    merged = cmpas.merge(dsi[["contrast_id", "dsi_delta", "dsi_roc_auc"]], on="contrast_id")
    merged = merged.sort_values("cmpas_descriptive_index", ascending=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W_IN, 4.9), sharey=True)
    y = np.arange(len(merged))
    colors = [PALETTE_V3[f] for f in merged["polarity_flag_v3"]]

    z_vals = merged["cmpas_descriptive_index"].to_numpy()
    z_log = np.sign(z_vals) * np.log10(1.0 + np.abs(z_vals))
    ax1.barh(y, z_log, color=colors, edgecolor="#222", linewidth=0.4, height=0.72)
    ax1.axvline(0, color="#222", linewidth=0.7)
    for yi, zv, zl, ns in zip(y, z_vals, z_log, merged["n_sig_pos"] + merged["n_sig_neg"]):
        off = 0.07 if zl >= 0 else -0.07
        ha = "left" if zl >= 0 else "right"
        ax1.text(zl + off, yi, f"{zv:+.1f} ({ns}s)", va="center", ha=ha, fontsize=6.4)
    ax1.set_yticks(y)
    ax1.set_yticklabels([f"{r.contrast_id}" for r in merged.itertuples()], fontsize=7.0)
    ax1.set_xlabel("Signed log10(1 + |CMPAS index|)")
    ax1.set_title("A. Significance-gated CMPAS")
    ax1.set_xlim(-2.1, 3.25)

    d_vals = merged["dsi_delta"].to_numpy()
    ax2.barh(y, d_vals, color=colors, edgecolor="#222", linewidth=0.4, height=0.72)
    ax2.axvline(0, color="#222", linewidth=0.7)
    for yi, dv, auc in zip(y, d_vals, merged["dsi_roc_auc"]):
        off = 0.015 if dv >= 0 else -0.015
        ha = "left" if dv >= 0 else "right"
        ax2.text(dv + off, yi, f"{dv:+.2f} ({auc:.2f})", va="center", ha=ha, fontsize=6.4)
    ax2.set_xlabel("Delta CDRI (Treated - Control)")
    ax2.set_title("B. Continuous CDRI (ROC-AUC)")
    ax2.set_xlim(-0.34, 0.72)

    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor=PALETTE_V3["CONCORDANT_POSITIVE"], edgecolor="#222", label="Concordant (+)"),
        Patch(facecolor=PALETTE_V3["WEAK_OR_MIXED"], edgecolor="#222", label="Weak/Mixed"),
        Patch(facecolor=PALETTE_V3["INVERTED_POLARITY"], edgecolor="#222", label="Inverted (-)"),
        Patch(facecolor=PALETTE_V3["INCONCLUSIVE"], edgecolor="#222", label="Inconclusive (<2 sig)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=7.0, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout()
    save_both(fig, "Figure 1")


def fig2_flip_and_kh_power():
    fold = pd.read_csv(V3_DIR / "a1_a2_paired_per_fold_loso.tsv", sep="\t")
    piv = fold.pivot(index="contrast_id", columns="arm", values="roc_auc")
    studies = ["GSE134945", "GSE181083", "GSE196602", "GSE201379", "GSE206890", "GSE220276"]
    piv = piv.loc[studies]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W_IN, 3.4))

    # Panel A: Paired per-fold LOSO AUC across AsIs, Excluded, Flipped
    x = np.arange(len(studies))
    w = 0.26
    ax1.bar(x - w, piv["Soil6_AsIs"].fillna(0), width=w, color="#d62728", edgecolor="#222", linewidth=0.4, label="Soil6 As-Is")
    ax1.bar(x, piv["Soil5_Excluded"].fillna(0), width=w, color="#1f77b4", edgecolor="#222", linewidth=0.4, label="Soil5 Excluded")
    ax1.bar(x + w, piv["Soil6_Flipped134945"].fillna(0), width=w, color="#2ecc71", edgecolor="#222", linewidth=0.4, label="Soil6 Flipped")
    ax1.text(x[0] + w, 1.02, "*", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#111")
    ax1.text(x[0] + w, 1.09, "test\nflipped", ha="center", va="bottom", fontsize=5.5, color="#333")

    ax1.set_xticks(x)
    ax1.set_xticklabels(studies, rotation=28, ha="right", fontsize=7.0)
    ax1.set_ylabel("Per-study LOSO ROC-AUC")
    ax1.set_title("A. GSE134945 flip vs exclusion")
    ax1.set_ylim(0, 1.28)
    ax1.legend(frameon=False, fontsize=6.6, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.01))

    # Panel B: Exact KH rank-1 BH reference thresholds (|t| vs -log10(p)) for df=3 (k=4), df=4 (k=5), df=5 (k=6)
    t_grid = np.linspace(2, 95, 500)
    m_tests = 15458
    p_rank1 = 0.05 / m_tests
    bh_thresh = -np.log10(p_rank1)
    t_df3 = float(t_dist.isf(p_rank1 / 2.0, df=3))
    t_df4 = float(t_dist.isf(p_rank1 / 2.0, df=4))
    t_df5 = float(t_dist.isf(p_rank1 / 2.0, df=5))
    ax2.plot(t_grid, -np.log10(2 * t_dist.sf(t_grid, df=3)), color="#9b59b6", linewidth=1.5, label="KH df=3 (k=4)")
    ax2.plot(t_grid, -np.log10(2 * t_dist.sf(t_grid, df=4)), color="#1f77b4", linewidth=1.5, label="KH df=4 (k=5)")
    ax2.plot(t_grid, -np.log10(2 * t_dist.sf(t_grid, df=5)), color="#2ecc71", linewidth=1.5, label="KH df=5 (k=6)")
    ax2.axhline(bh_thresh, color="#d62728", linestyle="--", linewidth=1.0, label="Rank-1 BH (p=3.2e-6)")
    for tv, col in [(t_df3, "#9b59b6"), (t_df4, "#1f77b4"), (t_df5, "#2ecc71")]:
        ax2.axvline(tv, color=col, linestyle=":", linewidth=0.9)
    ax2.text(t_df3 - 1.5, 1.2, f"|t|={t_df3:.1f}", rotation=90, va="bottom", ha="right", fontsize=6.4, color="#9b59b6")
    ax2.text(t_df4 - 1.5, 1.2, f"|t|={t_df4:.1f}", rotation=90, va="bottom", ha="right", fontsize=6.4, color="#1f77b4")
    ax2.text(t_df5 - 1.5, 1.2, f"|t|={t_df5:.1f}", rotation=90, va="bottom", ha="right", fontsize=6.4, color="#2ecc71")
    ax2.set_xlabel("|t| statistic")
    ax2.set_ylabel("-log10(two-sided P)")
    ax2.set_title("B. Rank-1 BH reference thresholds (m=15,458)")
    ax2.set_ylim(0, 7.2)
    ax2.legend(frameon=False, fontsize=6.3, loc="upper left")

    fig.tight_layout()
    save_both(fig, "Figure 2")


def fig3_unconfounded_leakage():
    df = pd.read_csv(REV_DIR / "unconfounded_fixed_k100_leakage.tsv", sep="\t")
    perm = pd.read_csv(V2_DIR / "empirical_null_200perm_fixed_k100.tsv", sep="\t")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W_IN, 3.4))
    protos = ["L0_Nested_LOSO", "L1_Unsup_Var100", "L1_Sup_PreScreen100", "L2_RandomCV", "L3_DoubleLeak100"]
    plabels = ["L0\nLOSO", "L1-Unsup\nVar100", "L1-Sup\nScreen", "L2\nRandCV", "L3\nDouble"]
    x = np.arange(len(protos))
    w = 0.36

    for ax, metric, sd_col, title, ylabel in [
        (ax1, "roc_auc", "roc_auc_sd", "A. Fixed-k=100 ROC-AUC", "Study-macro ROC-AUC"),
        (ax2, "bacc", "bacc_sd", "B. Fixed-k=100 BAcc (0.5)", "Study-macro BAcc (0.5)"),
    ]:
        s6 = df.loc[df["cohort"].eq("Soil6_Full")].set_index("protocol").loc[protos]
        s5 = df.loc[df["cohort"].eq("Soil5_noGSE134945")].set_index("protocol").loc[protos]
        b1 = ax.bar(x - w/2, s6[metric], yerr=s6[sd_col], capsize=2, width=w, color="#e67e22", edgecolor="#222", linewidth=0.4, label="Soil6 As-Is")
        b2 = ax.bar(x + w/2, s5[metric], yerr=s5[sd_col], capsize=2, width=w, color="#1f77b4", edgecolor="#222", linewidth=0.4, label="Soil5 Excluded")
        null_col = "null_auc_mean" if metric == "roc_auc" else "null_bacc_mean"
        p5 = perm.loc[perm["cohort"].eq("Soil5_noGSE134945")].iloc[0]
        p6 = perm.loc[perm["cohort"].eq("Soil6_Full")].iloc[0]
        p_lbl = "Soil5 L0 p=0.005; Soil6 L0 p=0.015" if metric == "roc_auc" else "Soil5 L0 p=0.005; Soil6 L0 p=0.050"
        ax.axhline(p5[null_col], color="#555", linestyle="--", linewidth=0.9, label=f"200-perm L0 null ({p_lbl})")
        if metric == "roc_auc":
            ax.axhline(p6[null_col], color="#888", linestyle=":", linewidth=0.8)
        for bars, errs in ((b1, s6[sd_col].to_numpy()), (b2, s5[sd_col].to_numpy())):
            for bar, err in zip(bars, errs):
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2, h + err + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=6.4)
        ax.set_xticks(x)
        ax.set_xticklabels(plabels, fontsize=7.0)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_ylim(0.38, 1.13)

    handles, leg_labels = ax1.get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="lower center", ncol=3, frameon=False, fontsize=6.8, bbox_to_anchor=(0.5, -0.05))
    fig.tight_layout()
    save_both(fig, "Figure 3")


def fig4_calibration_and_dropout():
    sens = pd.read_csv(REV_DIR / "provenance_tissue_calibration_sensitivity.tsv", sep="\t")
    ind = pd.read_csv(V2_DIR / "inductive_universe_and_dropout.tsv", sep="\t")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W_IN, 3.3))
    models = ["KnownMarkers", "Frozen L1", "Rank+RF"]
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
    b1 = ax1.bar(x - w, auc_vals, width=w, color="#2ecc71", edgecolor="#222", linewidth=0.4, label="ROC-AUC")
    b2 = ax1.bar(x, raw_vals, width=w, color="#95a5a6", edgecolor="#222", linewidth=0.4, label="Raw BAcc@0.5")
    b3 = ax1.bar(x + w, med_vals, width=w, color="#1f77b4", edgecolor="#222", linewidth=0.4, label="LF-MedCal BAcc")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2, h + 0.018, f"{h:.2f}", ha="center", va="bottom", fontsize=6.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, fontsize=7.5)
    ax1.set_ylabel("GSE248433 score (n=12)")
    ax1.set_title("A. Threshold adaptation (GSE248433)")
    ax1.set_ylim(0.35, 1.14)
    ax1.legend(frameon=False, fontsize=6.6, loc="upper right")

    for mname, label, color, marker in [
        ("Inductive_KnownMarkers_LR", "KnownMarkers (AUC)", "#1f77b4", "o"),
        ("Inductive_L1_LogReg", "L1 LogReg (AUC)", "#d62728", "s"),
    ]:
        sub = ind.loc[(ind["model"] == mname) & (ind["contrast_id"] == "GSE248433")].sort_values("dropout_rate")
        rates = sub["dropout_rate"].to_numpy() * 100
        y_m = sub["roc_auc_mean"].to_numpy()
        y_sd = sub["roc_auc_sd"].to_numpy()
        n_rep = sub["n_repeats"].to_numpy()
        ax2.plot(rates, y_m, marker=marker, markersize=4, linewidth=1.5, color=color, label=label)
        rep_mask = n_rep > 1
        yerr_lo = y_sd[rep_mask]
        yerr_hi = np.minimum(y_sd[rep_mask], 1.0 - y_m[rep_mask])
        ax2.errorbar(rates[rep_mask], y_m[rep_mask], yerr=[yerr_lo, yerr_hi],
                     fmt="none", capsize=3, elinewidth=1.1, color=color)
        ax2.plot(rates, sub["labelfree_medcal_bacc_mean"],
                 marker=marker, markersize=3.5, linestyle="--", linewidth=1.2, color=color, alpha=0.75,
                 label=label.replace("(AUC)", "(LF-MedCal)"))
    ax2.set_xlabel("Random gene dropout (%)")
    ax2.set_ylabel("GSE248433 score")
    ax2.set_title("B. Inductive 23,485-gene dropout")
    ax2.set_xticks([0, 5, 10, 20])
    ax2.set_ylim(0.45, 1.09)
    ax2.legend(frameon=False, fontsize=6.3, loc="lower left")

    fig.tight_layout()
    save_both(fig, "Figure 4")


def main():
    fig1_cmpas_v3_and_cdri()
    fig2_flip_and_kh_power()
    fig3_unconfounded_leakage()
    fig4_calibration_and_dropout()
    print(f"Generated 4 PPL-compliant 178mm Arial vector figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
