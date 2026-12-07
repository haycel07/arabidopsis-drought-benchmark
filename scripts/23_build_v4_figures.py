#!/usr/bin/env python3
"""Generate 6 Physiologia Plantarum v4.1 Resource Article compliant figures:
- Width <= 178 mm (7.0 inches; trimmed 172-176 mm)
- Font: Arial (TrueType embedded, pdf.fonttype=42)
- Colorblind-safe Okabe-Ito inspired palette (zero red-green confusion)
- Vector PDF + 600 DPI PNG exports

Figures:
  Figure 1: Soil-to-Mimic Translation Atlas, Custom-Background Pathways & 18-Contrast Stress Manifold (E1)
  Figure 2: Two-Tier Polarity Auditing (CMPAS + Non-Canonical Falsifiability Control) & CDRI Gradient (E3B)
  Figure 3: GSE134945 Genome-Wide Sensitivity Arm & Small-k Knapp-Hartung Power Atlas (E3 + E5a)
  Figure 4: Component-Wise Leakage Audit (P0-P3) & 1,000 Circadian-Blocked Permutations (E5f)
  Figure 5: Mechanistic Dissection of the Parsimony Paradox & Challenge Stability (E4 + E5d + E5e)
  Figure 6: External Generalization, Inductive Dropout & Prevalence-Imbalance Stress Test (E2)
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

PROJ_ROOT = Path(r"E:\Projects\arabidopsis-drought")
V2_DIR = PROJ_ROOT / "results/v2_experiments"
V3_DIR = PROJ_ROOT / "results/v3_ppl_remediation"
REV_DIR = PROJ_ROOT / "results/revision_audit"
V4_RES = Path(r"F:\PPL_Submission_v3_2_Optimization\experiments\results_v4")
FIG_DIR = Path(r"F:\PPL_Submission_v3_2_Optimization\figures_v4")
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Colorblind-safe Okabe-Ito palette
C_BLUE = "#0072B2"
C_ORANGE = "#E69F00"
C_VERM = "#D55E00"
C_TEAL = "#009E73"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_GRAY = "#8C8C8C"
C_DARK = "#222222"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 7.8,
    "axes.titlesize": 8.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.8,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})

W_IN = 6.95  # <= 178 mm (7.007 in)


def save_both(fig, stem: str):
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=600)
    plt.close(fig)


# =============================================================================
# FIGURE 1: Soil-to-Mimic Translation Atlas, Pathways & 18-Contrast Manifold
# =============================================================================
def build_fig1():
    q_aba = pd.read_csv(V4_RES / "e1_soil5_vs_aba_quadrants.tsv", sep="\t")
    ora = pd.read_csv(V4_RES / "e1_gprofiler_translation_regimes.tsv", sep="\t")
    man = pd.read_csv(V4_RES / "e1_stress_manifold_18contrasts.tsv", sep="\t")
    qsum = pd.read_csv(V4_RES / "e1_translation_quadrant_summary.tsv", sep="\t")

    fig = plt.figure(figsize=(W_IN, 6.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], width_ratios=[1.05, 1.0], hspace=0.38, wspace=0.32)

    # Panel A: Soil5_no134945 vs Mimic_ABA 2D Translation Plane
    axA = fig.add_subplot(gs[0, 0])
    bg = q_aba[q_aba["regime"] == "Background"]
    axA.scatter(bg["soil5_beta"], bg["aba_beta"], s=2.5, c="#DCDCDC", alpha=0.35, rasterized=True, edgecolors="none", label="Background")
    for reg, col, mk, lbl, sz in [
        ("ABA_Excess_Artifact", C_ORANGE, "s", "ABA-amplified (n=951)", 6.0),
        ("Conserved_Soil_ABA", C_BLUE, "o", "Conserved core (n=380)", 7.5),
        ("Soil_Exclusive", C_TEAL, "^", "Soil-exclusive (n=197)", 10.0),
        ("Antagonistic", C_VERM, "D", "Opposite sign (n=31)", 10.0),
    ]:
        sub = q_aba[q_aba["regime"] == reg]
        axA.scatter(sub["soil5_beta"], sub["aba_beta"], s=sz, c=col, marker=mk, alpha=0.80, edgecolors="none", label=lbl)

    axA.axhline(0, color="#555", lw=0.6, ls="--")
    axA.axvline(0, color="#555", lw=0.6, ls="--")
    # Annotate key physiological landmark genes
    landmarks = {
        "AT5G52310": ("RD29A", (0.2, 0.35)),
        "AT3G14440": ("NCED3", (0.2, -0.8)),
        "AT3G11410": ("PP2CA", (0.2, -0.55)),
        "AT5G37300": ("WSD1", (-0.6, 0.55)),
        "AT4G08950": ("EXO", (-1.5, -1.1)),
    }
    q_idx = q_aba.set_index("AGI")
    for agi, (sym, (dx, dy)) in landmarks.items():
        if agi in q_idx.index:
            xv = float(q_idx.loc[agi, "soil5_beta"])
            yv = float(q_idx.loc[agi, "aba_beta"])
            axA.scatter([xv], [yv], s=18, c=C_DARK, zorder=6)
            axA.annotate(sym, xy=(xv, yv), xytext=(xv + dx, yv + dy),
                         fontsize=6.2, fontweight="bold", color=C_DARK,
                         arrowprops=dict(arrowstyle="-", color="#444", lw=0.5))

    axA.set_xlim(-5.5, 6.2)
    axA.set_ylim(-6.5, 8.8)
    axA.set_xlabel(r"Soil5_no134945 REML $\hat{\beta}$ ($\log_2$FC)")
    axA.set_ylabel(r"Exogenous ABA meta $\hat{\beta}$ ($\log_2$FC)")
    axA.set_title("A. Soil vs. ABA translation geometry (r = 0.557)")
    axA.legend(frameon=False, fontsize=5.8, loc="upper left", markerscale=1.4, handletextpad=0.3)

    # Panel B: Cross-paradigm translation breakdown bar (Conserved vs Soil-Exclusive vs Non-translating target load)
    axB = fig.add_subplot(gs[0, 1])
    order_t = ["External_GSE222529", "Mimic_ABA", "Challenge_Salt_60m", "Paired_Plate_Bulk3", "Mimic_Mannitol", "Challenge_Heat_39C"]
    short_t = ["Ext. Soil\n(222529)", "Exog.\nABA", "NaCl\n(60 m)", "Plate\n(Bulk3)", "Mannitol\n(3x)", "Heat\n(39°C)"]
    qs = qsum.set_index("target").loc[order_t]
    x = np.arange(len(order_t))
    w = 0.36
    b1 = axB.bar(x - w/2, qs["pct_soil_conserved"], width=w, color=C_BLUE, edgecolor=C_DARK, lw=0.4, label="% Soil5 cands conserved")
    b2 = axB.bar(x + w/2, qs["pct_target_non_translating"], width=w, color=C_ORANGE, edgecolor=C_DARK, lw=0.4, label="% Target DEGs non-translating")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axB.text(bar.get_x() + bar.get_width()/2, h + 1.3, f"{h:.0f}%", ha="center", va="bottom", fontsize=5.5)
    axB.set_xticks(x)
    axB.set_xticklabels(short_t, fontsize=6.0)
    axB.set_ylabel("Percentage of genes (%)")
    axB.set_ylim(0, 72)
    axB.set_title("B. Conservation vs. non-translating mimic load")
    axB.legend(frameon=False, fontsize=6.2, loc="upper left")

    # Panel C: Custom-background GO/KEGG functional anatomy of translation regimes
    axC = fig.add_subplot(gs[1, 0])
    # Curate top non-redundant representative terms from verified g:Profiler output
    picks = [
        ("Conserved_Soil_ABA_Up", "GO:0009414", "Conserved Up: Water deprivation", C_BLUE),
        ("Conserved_Soil_ABA_Up", "GO:0009737", "Conserved Up: Response to ABA", C_BLUE),
        ("Soil_Exclusive_vs_ABA_Up", "GO:0005983", "Soil-Only Up: Starch catabolism", C_TEAL),
        ("Soil_Exclusive_vs_ABA_Down", "GO:0006952", "Soil-Only Dn: Defense response", C_TEAL),
        ("Soil_Exclusive_vs_Mannitol", "GO:0005840", "Missed by Mannitol: Ribosome", C_SKY),
        ("Soil_Exclusive_vs_Mannitol", "GO:0009532", "Missed by Mannitol: Plastid stroma", C_SKY),
        ("ABA_Excess_Artifact", "GO:0022402", "ABA-Amplified: Cell cycle process", C_ORANGE),
    ]
    bar_labels, bar_vals, bar_cols, bar_ks = [], [], [], []
    for gs_name, native_id, lbl, col in picks:
        m = ora[(ora["gene_set"] == gs_name) & (ora["native"] == native_id)]
        if len(m):
            row = m.iloc[0]
            bar_labels.append(lbl)
            bar_vals.append(-np.log10(float(row["p_value_fdr"])))
            bar_cols.append(col)
            bar_ks.append(int(row["intersection_size"]))
    yc = np.arange(len(bar_labels))[::-1]
    axC.barh(yc, bar_vals, color=bar_cols, edgecolor=C_DARK, lw=0.4, height=0.68)
    axC.axvline(-np.log10(0.05), color=C_VERM, ls="--", lw=0.7)
    for yi, v, k in zip(yc, bar_vals, bar_ks):
        axC.text(v + 0.25, yi, f"k={k}", va="center", ha="left", fontsize=6.0)
    axC.set_yticks(yc)
    axC.set_yticklabels(bar_labels, fontsize=6.2)
    axC.set_xlabel(r"$-\log_{10}(\mathrm{FDR})$ (exact measured background)")
    axC.set_xlim(0, max(bar_vals) + 2.8)
    axC.set_title("C. Functional anatomy of translation regimes")

    # Panel D: 18-Contrast Transcriptomic Stress Manifold (PC1 vs PC2 + PERMANOVA)
    axD = fig.add_subplot(gs[1, 1])
    pmap = {
        "soil_drought": (C_BLUE, "o", "Soil drought"),
        "aba": (C_ORANGE, "s", "Exogenous ABA"),
        "mannitol": (C_PURPLE, "^", "Mannitol"),
        "plate_low_water": (C_SKY, "D", "Low-water plate"),
        "salt": (C_TEAL, "P", "Acute NaCl"),
        "heat": (C_VERM, "X", "Thermal stress"),
    }
    for parad, (col, mk, lbl) in pmap.items():
        sub = man[man["paradigm"] == parad]
        axD.scatter(sub["PC1"], sub["PC2"], c=col, marker=mk, s=36, edgecolor=C_DARK, lw=0.4, label=lbl, zorder=4)
    # Highlight GSE134945 outlier with unmistakable dashed vermilion ring on top
    g134 = man[man["contrast_id"] == "GSE134945"].iloc[0]
    axD.scatter([g134["PC1"]], [g134["PC2"]], s=290, facecolors="none", edgecolors=C_VERM, linewidths=2.2, linestyle="--", zorder=12)
    # Annotate key contrasts without overlap
    ann_map = {
        "GSE134945": ("GSE134945 (r=-0.41)", (26, 4)),
        "GSE222529": ("GSE222529", (-14, -22)),
        "GSE196602": ("GSE196602", (-40, -10)),
        "GSE220276_Bulk3": ("Bulk3 plate", (-42, 4)),
        "GSE339580_heat": ("39°C heat", (-38, -16)),
        "GSE339580_salt": ("NaCl 60m", (12, 6)),
        "GSE135607": ("ABA (135607)", (12, -4)),
    }
    for cid, (txt, (ox, oy)) in ann_map.items():
        r = man[man["contrast_id"] == cid].iloc[0]
        axD.annotate(txt, xy=(r["PC1"], r["PC2"]), xytext=(ox, oy), textcoords="offset points",
                     fontsize=5.4, color=C_DARK, arrowprops=dict(arrowstyle="-", color="#666", lw=0.45))

    axD.text(0.98, 0.04, "PERMANOVA (Paradigm adj-R²):\nAll 18: 0.115 (p=0.077)\nNo 134945 (n=17): 0.273 (p=0.002)\n15 unique SGs: 0.315 (p=0.0005)",
             transform=axD.transAxes, fontsize=5.0, va="bottom", ha="right",
             bbox=dict(boxstyle="round,pad=0.24", fc="#F7F7F7", ec="#CCCCCC", lw=0.5))
    axD.set_xlim(-38, 114)
    axD.set_ylim(-84, 62)
    axD.set_xlabel("PC1 (23.0% variance)")
    axD.set_ylabel("PC2 (21.3% variance)")
    axD.set_title("D. 18-contrast stress manifold (10,225 genes)")
    axD.legend(frameon=False, fontsize=5.2, loc="upper center", ncol=2, bbox_to_anchor=(0.50, 1.01), handletextpad=0.2, columnspacing=0.5)

    save_both(fig, "Figure 1")


# =============================================================================
# FIGURE 2: Two-Tier Polarity Auditing (CMPAS + Falsifiability) & CDRI
# =============================================================================
def build_fig2():
    cmpas = pd.read_csv(V3_DIR / "cmpas_v3_sig_gated.tsv", sep="\t")
    dsi = pd.read_csv(V2_DIR / "continuous_dsi_all18_contrasts.tsv", sep="\t")
    fals = pd.read_csv(V4_RES / "e3_falsifiability_flip_control.tsv", sep="\t")
    m = cmpas.merge(dsi[["contrast_id", "dsi_delta", "dsi_roc_auc"]], on="contrast_id")
    m = m.sort_values(["frac_positive", "cmpas_descriptive_index"], ascending=[True, True])

    PAL = {
        "CONCORDANT_POSITIVE": C_BLUE,
        "WEAK_OR_MIXED": C_ORANGE,
        "INVERTED_POLARITY": C_VERM,
        "INCONCLUSIVE": C_GRAY,
    }
    fig = plt.figure(figsize=(W_IN, 5.1))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.0, 0.95], wspace=0.24)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1], sharey=ax1)
    ax3 = fig.add_subplot(gs[0, 2])

    y = np.arange(len(m))
    cols = [PAL[f] for f in m["polarity_flag_v3"]]

    # Panel A: Tier-1 CMPAS positive-direction fraction (fixed 9-marker reference, showing n_sig / n_det)
    ax1.hlines(y, 0.5, m["frac_positive"], color=cols, lw=1.6)
    ax1.scatter(m["frac_positive"], y, c=cols, s=26, edgecolor=C_DARK, lw=0.4, zorder=4)
    ax1.axvline(0.35, color=C_VERM, ls=":", lw=0.8)
    ax1.axvline(0.65, color=C_BLUE, ls=":", lw=0.8)
    for yi, r in zip(y, m.itertuples()):
        ns = int(r.n_sig_pos + r.n_sig_neg)
        nd = int(r.n_markers_detected)
        if r.frac_positive >= 0.5:
            ax1.text(r.frac_positive + 0.05, yi, f"{int(r.n_pos)}/{nd} ({ns}s)", va="center", ha="left", fontsize=5.5, color=C_DARK)
        else:
            ax1.text(0.54, yi, f"{int(r.n_pos)}/{nd} ({ns}s)", va="center", ha="left", fontsize=5.5, color=C_DARK)
    ax1.set_yticks(y)
    ax1.set_yticklabels(["GSE220276_Bulk1" if c == "GSE220276" else c for c in m["contrast_id"].tolist()], fontsize=6.4)
    ax1.set_xlim(-0.08, 1.48)
    ax1.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax1.set_xlabel("Positive-marker fraction (f+)")
    ax1.set_title("A. Tier-1 CMPAS (9 markers)")

    # Panel B: Single-sample Delta CDRI (ROC-AUC)
    ax2.barh(y, m["dsi_delta"], color=cols, edgecolor=C_DARK, lw=0.35, height=0.68)
    ax2.axvline(0, color=C_DARK, lw=0.7)
    for yi, dv, auc in zip(y, m["dsi_delta"], m["dsi_roc_auc"]):
        off = 0.015 if dv >= 0 else -0.015
        ha = "left" if dv >= 0 else "right"
        dv_str = f"{dv:+.3f}" if abs(dv) < 0.01 else f"{dv:+.2f}"
        ax2.text(dv + off, yi, f"{dv_str} ({auc:.2f})", va="center", ha=ha, fontsize=5.4)
    plt.setp(ax2.get_yticklabels(), visible=False)
    ax2.set_xlim(-0.42, 0.78)
    ax2.set_xlabel(r"$\Delta$CDRI (Treated $-$ Control)")
    ax2.set_title("B. Single-sample CDRI (AUC)")

    # Panel C: Tier-2 Non-Canonical Genome-Wide Falsifiability Control (GSE134945 vs GSE311803)
    c_labels = ["GSE134945\n(Soil, n=15,333\nnon-canon)", "GSE311803\n(31°C root, n=14,540\nnon-canon)"]
    asis_r = [
        float(fals[(fals["contrast"].str.contains("GSE134945")) & (fals["mode"] == "AsIs")]["pearson_non_canonical"].iloc[0]),
        float(fals[(fals["contrast"].str.contains("GSE311803")) & (fals["mode"] == "AsIs")]["pearson_non_canonical"].iloc[0]),
    ]
    flip_r = [
        float(fals[(fals["contrast"].str.contains("GSE134945")) & (fals["mode"] == "Flipped")]["pearson_non_canonical"].iloc[0]),
        float(fals[(fals["contrast"].str.contains("GSE311803")) & (fals["mode"] == "Flipped")]["pearson_non_canonical"].iloc[0]),
    ]
    asis_dir = [
        float(fals[(fals["contrast"].str.contains("GSE134945")) & (fals["mode"] == "AsIs")]["dir_conc_soil5_cands_noncanon"].iloc[0]) * 100,
        float(fals[(fals["contrast"].str.contains("GSE311803")) & (fals["mode"] == "AsIs")]["dir_conc_soil5_cands_noncanon"].iloc[0]) * 100,
    ]
    flip_dir = [
        float(fals[(fals["contrast"].str.contains("GSE134945")) & (fals["mode"] == "Flipped")]["dir_conc_soil5_cands_noncanon"].iloc[0]) * 100,
        float(fals[(fals["contrast"].str.contains("GSE311803")) & (fals["mode"] == "Flipped")]["dir_conc_soil5_cands_noncanon"].iloc[0]) * 100,
    ]
    x3 = np.arange(2)
    w3 = 0.34
    b_a = ax3.bar(x3 - w3/2, asis_r, width=w3, color=C_VERM, edgecolor=C_DARK, lw=0.4, label="As-Is labels")
    b_f = ax3.bar(x3 + w3/2, flip_r, width=w3, color=C_TEAL, edgecolor=C_DARK, lw=0.4, label="Flipped labels")
    ax3.axhline(0, color=C_DARK, lw=0.7)
    for i in range(2):
        va_a = "top" if asis_r[i] < 0 else "bottom"
        off_a = -0.03 if asis_r[i] < 0 else 0.03
        ax3.text(x3[i] - w3/2, asis_r[i] + off_a, f"r={asis_r[i]:+.2f}\n({asis_dir[i]:.0f}%)", ha="center", va=va_a, fontsize=5.8)
        va_f = "top" if flip_r[i] < 0 else "bottom"
        off_f = -0.03 if flip_r[i] < 0 else 0.03
        ax3.text(x3[i] + w3/2, flip_r[i] + off_f, f"r={flip_r[i]:+.2f}\n({flip_dir[i]:.0f}%)", ha="center", va=va_f, fontsize=5.8)
    ax3.set_xticks(x3)
    ax3.set_xticklabels(c_labels, fontsize=6.1)
    ax3.set_ylim(-0.62, 0.65)
    ax3.set_ylabel("Non-canonical Pearson r vs. Soil5")
    ax3.set_title("C. Tier-2 sign-reversal check")
    ax3.legend(frameon=False, fontsize=6.0, loc="upper right")

    handles = [
        Patch(facecolor=C_BLUE, edgecolor=C_DARK, label="Concordant (+)"),
        Patch(facecolor=C_ORANGE, edgecolor=C_DARK, label="Weak/Mixed"),
        Patch(facecolor=C_VERM, edgecolor=C_DARK, label="Inverted (-)"),
        Patch(facecolor=C_GRAY, edgecolor=C_DARK, label="Inconclusive (<2 sig)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=6.8, bbox_to_anchor=(0.38, -0.05))
    save_both(fig, "Figure 2")


# =============================================================================
# FIGURE 3: GSE134945 Sensitivity Arm & Small-k Knapp-Hartung Power Atlas
# =============================================================================
def build_fig3():
    fold = pd.read_csv(V3_DIR / "a1_a2_paired_per_fold_loso.tsv", sep="\t")
    piv = fold.pivot(index="contrast_id", columns="arm", values="roc_auc")
    studies = ["GSE134945", "GSE181083", "GSE196602", "GSE201379", "GSE206890", "GSE220276"]
    piv = piv.loc[studies]
    pwr = pd.read_csv(V4_RES / "e3_small_k_power_atlas.tsv", sep="\t")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W_IN, 3.45))

    # Panel A: Per-study LOSO AUC across GSE134945 arms
    x = np.arange(len(studies))
    w = 0.26
    ax1.bar(x - w, piv["Soil6_AsIs"].fillna(0), width=w, color=C_VERM, edgecolor=C_DARK, lw=0.4, label="Soil6_AsIs")
    ax1.bar(x, piv["Soil5_Excluded"].fillna(0), width=w, color=C_BLUE, edgecolor=C_DARK, lw=0.4, label="Soil5_no134945")
    ax1.bar(x + w, piv["Soil6_Flipped134945"].fillna(0), width=w, color=C_TEAL, edgecolor=C_DARK, lw=0.4, label="Soil6_Flipped")
    ax1.text(x[0] - w - 0.03, 0.03, "0.00", ha="center", va="bottom", fontsize=5.5, fontweight="bold", color=C_VERM)
    ax1.text(x[0] + 0.02, 0.03, "n/a", ha="center", va="bottom", fontsize=5.3, color="#555")
    ax1.text(x[0] + w, 1.02, "*test\nflipped", ha="center", va="bottom", fontsize=5.4, color=C_DARK)

    ax1.set_xticks(x)
    ax1.set_xticklabels(studies, rotation=26, ha="right", fontsize=6.8)
    ax1.set_ylabel("Per-study LOSO ROC-AUC (p=100)")
    ax1.set_title("A. GSE134945 sensitivity arm (LOSO)")
    ax1.set_ylim(0, 1.28)
    ax1.legend(frameon=False, fontsize=6.2, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.01))

    # Panel B: Small-k KH Power Atlas (Rank-500 BH, ~3.2% true DEGs, empirical within-study SE^2 = 0.071)
    sub500 = pwr[pwr["threshold_regime"] == "Rank500_BH_500hits"]
    specs = [
        (0.05, 1.0, C_BLUE, "-", "o", r"$\tau^2=0.05, |\beta|=1.0$ ($k^*=7$)"),
        (0.25, 1.5, C_TEAL, "-", "s", r"$\tau^2=0.25, |\beta|=1.5$ ($k^*=7$)"),
        (0.25, 1.0, C_ORANGE, "-", "^", r"$\tau^2=0.25, |\beta|=1.0$ ($k^*=10$)"),
        (0.50, 1.0, C_VERM, "-", "D", r"$\tau^2=0.50, |\beta|=1.0$ ($k^*=15$)"),
    ]
    for tau2, beta, col, ls, mk, lbl in specs:
        blk = sub500[(sub500["tau2"] == tau2) & (sub500["beta_true"] == beta)].sort_values("k_studies")
        ax2.plot(blk["k_studies"], blk["power_kh"], color=col, ls=ls, marker=mk, ms=3.5, lw=1.4, label=lbl)

    # Also show Rank-1 BH (Bonferroni) for tau2=0.25, |beta|=1.5 as dashed reference
    sub1 = pwr[(pwr["threshold_regime"] == "Rank1_BH_Bonf") & (pwr["tau2"] == 0.25) & (pwr["beta_true"] == 1.5)].sort_values("k_studies")
    ax2.plot(sub1["k_studies"], sub1["power_kh"], color=C_PURPLE, ls="--", marker="x", ms=3.5, lw=1.2,
             label=r"Rank-1 BH: $\tau^2=0.25, |\beta|=1.5$ ($k^*=15$)")

    ax2.axhline(0.80, color="#444", ls=":", lw=0.9)
    ax2.axvspan(4, 6, color="#EEEEEE", alpha=0.8, zorder=0)
    ax2.text(5.0, 0.84, "k=4–6\ncorpus", ha="center", va="bottom", fontsize=5.8, color="#444")
    ax2.set_xlabel(r"Number of independent studies ($k_{\mathrm{studies}}$)")
    ax2.set_ylabel("Knapp–Hartung statistical power")
    ax2.set_title("B. Small-k meta-analysis power atlas (m=15,458)")
    ax2.set_xlim(3.5, 26)
    ax2.set_ylim(-0.02, 1.05)
    ax2.legend(frameon=False, fontsize=5.6, loc="lower right")

    fig.tight_layout()
    save_both(fig, "Figure 3")


# =============================================================================
# FIGURE 4: Component-Wise Leakage Audit (P0-P3) & 1,000 Circadian Permutations
# =============================================================================
def build_fig4():
    df = pd.read_csv(REV_DIR / "unconfounded_fixed_k100_leakage.tsv", sep="\t")
    perm = pd.read_csv(V4_RES / "e5f_1000perm_circadian_blocked.tsv", sep="\t")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W_IN, 3.4))
    protos = ["L0_Nested_LOSO", "L1_Unsup_Var100", "L1_Sup_PreScreen100", "L2_RandomCV", "L3_DoubleLeak100"]
    plabels = ["P0\nLOSO", "P1-Unsup\nVar100", "P1-Sup\nScreen", "P2\nRandCV", "P3\nDouble"]
    x = np.arange(len(protos))
    w = 0.36

    p5 = perm[perm["arm"] == "Soil5_no134945"].iloc[0]
    p6 = perm[perm["arm"] == "Soil6_AsIs"].iloc[0]

    for ax, metric, sd_col, title, ylabel, null_val, ptxt in [
        (ax1, "roc_auc", "roc_auc_sd", "A. Fixed-p=100 ROC-AUC (P0–P3)", "Study-macro ROC-AUC",
         float(p5["null_auc_mean"]), "1,000-perm circadian null (Soil5 p=0.001; Soil6 p=0.010)"),
        (ax2, "bacc", "bacc_sd", "B. Fixed-p=100 Balanced Accuracy (0.5)", "Study-macro BAcc (0.5)",
         float(p5["null_bacc_mean"]), "1,000-perm circadian null (Soil5 p=0.001; Soil6 p=0.028)"),
    ]:
        s6 = df.loc[df["cohort"].eq("Soil6_Full")].set_index("protocol").loc[protos]
        s5 = df.loc[df["cohort"].eq("Soil5_noGSE134945")].set_index("protocol").loc[protos]
        b1 = ax.bar(x - w/2, s6[metric], yerr=s6[sd_col], capsize=2, width=w, color=C_ORANGE, edgecolor=C_DARK, lw=0.4, label="Soil6_AsIs")
        b2 = ax.bar(x + w/2, s5[metric], yerr=s5[sd_col], capsize=2, width=w, color=C_BLUE, edgecolor=C_DARK, lw=0.4, label="Soil5_no134945")
        ax.axhline(null_val, color="#555", ls="--", lw=0.9, label=ptxt)
        for bars, errs in ((b1, s6[sd_col].to_numpy()), (b2, s5[sd_col].to_numpy())):
            for bar, err in zip(bars, errs):
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2, h + err + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=6.2)
        ax.set_xticks(x)
        ax.set_xticklabels(plabels, fontsize=6.7)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_ylim(0.38, 1.14)

    handles = [
        Patch(facecolor=C_ORANGE, edgecolor=C_DARK, label="Soil6_AsIs"),
        Patch(facecolor=C_BLUE, edgecolor=C_DARK, label="Soil5_no134945"),
        Line2D([0], [0], color="#555", ls="--", lw=1.0, label="1,000-perm circadian null (AUC: S5 p=0.001, S6 p=0.010; BAcc: 0.001, 0.028)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=6.4, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    save_both(fig, "Figure 4")


# =============================================================================
# FIGURE 5: Mechanistic Dissection of the Parsimony Paradox & Challenge Stability
# =============================================================================
def build_fig5():
    vsum = pd.read_csv(V4_RES / "m4_additive_mean_variance_decomp.tsv", sep="\t")
    mp = pd.read_csv(V4_RES / "e5e_matched_p_and_random_controls.tsv", sep="\t")
    chal = pd.read_csv(V4_RES / "e5d_leave_one_study_out_challenge_stability.tsv", sep="\t")

    fig = plt.figure(figsize=(W_IN, 3.65))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 0.95], wspace=0.52)
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1])
    axC = fig.add_subplot(gs[0, 2])

    # Panel A: Exact additive MEAN variance shares (sum == 100.0% by ANOVA SS identity!)
    order_g = ["All_Expressed_Genes", "Canonical_Markers_6of9", "Pooled_Top100_FStat", "Frozen_Soil_Lasso_6"]
    glbls = ["All genes\n(n=19,890)", "Canonical\n(6 of 9)", "Pooled\nTop-100 F", "Frozen\nLasso (6)"]
    vs = vsum.set_index("gene_group").loc[order_g]
    ya = np.arange(len(order_g))[::-1]
    p_dr = vs["mean_frac_drought"].to_numpy() * 100.0
    p_st = vs["mean_frac_study"].to_numpy() * 100.0
    p_in = vs["mean_frac_inter"].to_numpy() * 100.0
    p_re = vs["mean_frac_resid"].to_numpy() * 100.0

    axA.barh(ya, p_dr, color=C_BLUE, edgecolor=C_DARK, lw=0.35, height=0.58, label="Shared drought")
    axA.barh(ya, p_st, left=p_dr, color=C_ORANGE, edgecolor=C_DARK, lw=0.35, height=0.58, label="Study batch")
    axA.barh(ya, p_in, left=p_dr+p_st, color=C_PURPLE, edgecolor=C_DARK, lw=0.35, height=0.58, label="Study×Drought")
    axA.barh(ya, p_re, left=p_dr+p_st+p_in, color="#D0D0D0", edgecolor=C_DARK, lw=0.35, height=0.58, label="Residual")
    for yi, r in zip(ya, vs.itertuples()):
        lbl_p = f"P{r.median_sbr_pct:.1f}\n({r.min_sbr_pct:.1f}–{r.max_sbr_pct:.1f})" if r.Index == "Canonical_Markers_6of9" else f"P{r.median_sbr_pct:.1f}"
        axA.text(101.8, yi, lbl_p, va="center", ha="left", fontsize=5.0, fontweight="bold", color=C_DARK)
    axA.text(101.8, 3.42, "SBR pct", va="bottom", ha="left", fontsize=5.2, fontweight="bold", color="#555")
    axA.set_yticks(ya)
    axA.set_yticklabels(glbls, fontsize=6.3)
    axA.set_xlim(0, 134)
    axA.set_ylim(-0.55, 3.65)
    axA.set_xticks([0, 25, 50, 75, 100])
    axA.set_xlabel("Mean variance share (%)")
    axA.set_title("A. Soil5 additive variance")
    axA.legend(frameon=False, fontsize=5.5, loc="lower center", ncol=2, bbox_to_anchor=(0.45, -0.34))

    # Panel B: Matched feature count (p=6,9,20,100) + Random 6-gene null
    m_order = ["Canonical_Markers_6", "DeNovo_Lasso_p6", "DeNovo_Lasso_p9", "DeNovo_Lasso_p20", "DeNovo_Lasso_p100", "Random_6Gene_Null_200x"]
    m_lbls = ["Canon\n(6)", "Lasso\n(6)", "Lasso\n(9)", "Lasso\n(20)", "Lasso\n(100)", "Rand\n(6)"]
    mp_s = mp.set_index("model").loc[m_order]
    xb = np.arange(len(m_order))
    wb = 0.28
    axB.bar(xb - wb, mp_s["loso_auc"], width=wb, color=C_BLUE, edgecolor=C_DARK, lw=0.35, label="Soil5 LOSO AUC")
    axB.bar(xb, mp_s["ext248_auc"], width=wb, color=C_TEAL, edgecolor=C_DARK, lw=0.35, label="GSE248433 AUC")
    axB.bar(xb + wb, mp_s["fold_jaccard"], width=wb, color=C_VERM, edgecolor=C_DARK, lw=0.35, label="Fold Jaccard")
    axB.text(xb[0] + wb, 1.01, "fixed\n(design)", ha="center", va="bottom", fontsize=4.6, style="italic", color=C_DARK)
    axB.set_xticks(xb)
    axB.set_xticklabels(m_lbls, fontsize=5.7)
    axB.set_ylim(0, 1.16)
    axB.set_ylabel("Score (0–1)")
    axB.set_title("B. Matched-p stability vs. null")
    axB.legend(frameon=False, fontsize=5.6, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.34))

    # Panel C: Leave-one-training-study-out challenge stability on 39C Heat
    heat_s5 = chal[(chal["challenge"] == "GSE339580_heat") & (chal["train_config"].str.startswith("Soil5_no134"))]
    heat_s6 = chal[(chal["challenge"] == "GSE339580_heat") & (chal["train_config"].str.startswith("Soil6"))]
    all_h = pd.concat([heat_s6, heat_s5], ignore_index=True)
    short_c = [c.replace("Soil6_AsIs", "S6:Full").replace("Soil6_drop_", "S6−").replace("Soil5_no134945", "S5:Full").replace("Soil5_no134_drop_", "S5−")
               for c in all_h["train_config"]]
    yc = np.arange(len(all_h))
    axC.scatter(all_h["KM_AUC"], yc, c=C_BLUE, marker="o", s=26, edgecolor=C_DARK, lw=0.35, label="KnownMarkers (0/3 in 11/12)")
    axC.scatter(all_h["Lasso_AUC"], yc, c=C_VERM, marker="s", s=26, edgecolor=C_DARK, lw=0.35, label="Lasso p=100 (S6:3/3; S5:0/3)")
    for yi, kma, la in zip(yc, all_h["KM_AUC"], all_h["Lasso_AUC"]):
        axC.plot([kma, la], [yi, yi], color="#AAAAAA", lw=0.6, zorder=1)
    axC.set_yticks(yc)
    axC.set_yticklabels(short_c, fontsize=5.5)
    axC.set_xlim(-0.08, 1.08)
    axC.set_xlabel("39°C heat challenge ROC-AUC")
    axC.set_title("C. Training-set heat instability")
    axC.legend(frameon=False, fontsize=5.4, loc="lower center", ncol=1, bbox_to_anchor=(0.5, -0.34))

    save_both(fig, "Figure 5")


# =============================================================================
# FIGURE 6: External Generalization, Inductive Dropout & Prevalence Imbalance
# =============================================================================
def build_fig6():
    sens = pd.read_csv(REV_DIR / "provenance_tissue_calibration_sensitivity.tsv", sep="\t")
    ind = pd.read_csv(V2_DIR / "inductive_universe_and_dropout.tsv", sep="\t")
    imb = pd.read_csv(V4_RES / "e2_prevalence_imbalance_stress_test.tsv", sep="\t")

    fig = plt.figure(figsize=(W_IN, 3.45))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.05], wspace=0.40)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])

    # Panel A: Threshold adaptation on time-confounded case study GSE248433 (n=12)
    models = ["Known\nMarkers", "Frozen\nLasso", "Rank_RF"]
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
    x = np.arange(3)
    w = 0.25
    b1 = ax1.bar(x - w, auc_vals, width=w, color=C_TEAL, edgecolor=C_DARK, lw=0.35, label="ROC-AUC")
    b2 = ax1.bar(x, raw_vals, width=w, color=C_GRAY, edgecolor=C_DARK, lw=0.35, label="Raw BAcc@0.5")
    b3 = ax1.bar(x + w, med_vals, width=w, color=C_BLUE, edgecolor=C_DARK, lw=0.35, label="LF-MedCal BAcc")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2, h + 0.018, f"{h:.2f}", ha="center", va="bottom", fontsize=5.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, fontsize=6.5)
    ax1.set_ylabel("GSE248433 AUC / BAcc (n=12)")
    ax1.set_ylim(0.35, 1.15)
    ax1.set_title("A. Balanced threshold adaptation")
    ax1.legend(frameon=False, fontsize=5.6, loc="upper right")

    # Panel B: Inductive 23,485-gene dropout
    for mname, label, color, marker in [
        ("Inductive_KnownMarkers_LR", "KnownMarkers (AUC)", C_BLUE, "o"),
        ("Inductive_L1_LogReg", "Lasso (AUC)", C_VERM, "s"),
    ]:
        sub = ind.loc[(ind["model"] == mname) & (ind["contrast_id"] == "GSE248433")].sort_values("dropout_rate")
        rates = sub["dropout_rate"].to_numpy() * 100
        y_m = sub["roc_auc_mean"].to_numpy()
        y_sd = sub["roc_auc_sd"].to_numpy()
        n_rep = sub["n_repeats"].to_numpy()
        ax2.plot(rates, y_m, marker=marker, ms=3.5, lw=1.4, color=color, label=label)
        rep_mask = n_rep > 1
        ax2.errorbar(rates[rep_mask], y_m[rep_mask], yerr=[y_sd[rep_mask], np.minimum(y_sd[rep_mask], 1.0 - y_m[rep_mask])],
                     fmt="none", capsize=2.5, elinewidth=0.9, color=color)
        ax2.plot(rates, sub["labelfree_medcal_bacc_mean"], marker=marker, ms=3.0, ls="--", lw=1.1, color=color, alpha=0.8,
                 label=label.replace("(AUC)", "(LF-MedCal)"))
    ax2.set_xlabel("Random gene dropout (%)")
    ax2.set_ylabel("GSE248433 score")
    ax2.set_xticks([0, 5, 10, 20])
    ax2.set_ylim(0.45, 1.09)
    ax2.set_title("B. Inductive 23,485-gene dropout")
    ax2.legend(frameon=False, fontsize=5.4, loc="lower left")

    # Panel C: Prevalence Imbalance Stress Test (Pooled External Soil, n=18, 14%-86% drought prevalence)
    sub_imb = imb[imb["cohort"] == "Pooled_External_Soil_n18"]
    for mname, lbl, col, mk, ls in [
        ("KnownMarkers_LFMedCal", "LF-MedCal (batch)", C_ORANGE, "o", "-"),
        ("kTSP_15_SingleSample", "k-TSP-15 (single-sample)", C_BLUE, "s", "-"),
        ("cCDRI_SingleSample", "cCDRI (single-sample)", C_TEAL, "^", "--"),
        ("KnownMarkers_Raw05", "Raw p=0.5 (uncalibrated)", C_GRAY, "d", ":"),
    ]:
        blk = sub_imb[sub_imb["model"] == mname].sort_values("drought_prevalence")
        ax3.plot(blk["drought_prevalence"] * 100, blk["bacc_mean"], color=col, marker=mk, ms=3.5, ls=ls, lw=1.4, label=lbl)
    ax3.axvline(50, color="#666", ls=":", lw=0.7)
    ax3.text(0.03, 0.04, "GSE248433-only:\nLF-MedCal 0.80–1.00\nk-TSP / cCDRI 0.50",
             transform=ax3.transAxes, fontsize=5.0, va="bottom", ha="left",
             bbox=dict(boxstyle="round,pad=0.22", fc="#F7F7F7", ec="#CCCCCC", lw=0.5))
    ax3.set_xlabel("Target drought prevalence (%)")
    ax3.set_ylabel("Balanced Accuracy")
    ax3.set_xlim(10, 90)
    ax3.set_ylim(0.55, 0.85)
    ax3.set_title("C. Prevalence imbalance")
    ax3.legend(frameon=False, fontsize=5.4, loc="upper right")

    save_both(fig, "Figure 6")


def main():
    build_fig1()
    build_fig2()
    build_fig3()
    build_fig4()
    build_fig5()
    build_fig6()
    print(f"Generated 6 PPL-compliant 174-mm Arial vector figures (PDF + 600 DPI PNG) in {FIG_DIR}")


if __name__ == "__main__":
    main()
