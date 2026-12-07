"""Build upgraded v5.0 Physiologia Plantarum 174-mm Arial vector figures (Figures 1, 3, 6;
retaining validated Figures 2, 4, 5) incorporating E6a-E6c novelty discoveries:
- Figure 1: Soil vs ABA 2D plane + 2024-2026 published signature decomposition (5.14x bias) +
            competitive external effect-size validation & pathway grammar + 18-contrast manifold.
- Figure 3: Polarity-contamination tipping curve + small-k KH power guide +
            multivariable SBR-to-external-replication scaling curve (p = 2.67e-39).
- Figure 6: Portable 5-pair ΔCt-ready REO ruler across all 18 contrasts (0% heat/salt/mannitol calls,
            100% unseen soil GSE222529) + mild-drought calibration boundary + prevalence stress test.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

PROJ = Path(r"E:\Projects\arabidopsis-drought")
OPT = Path(r"F:\PPL_Submission_v3_2_Optimization")
V4_RES = OPT / "experiments" / "results_v4"
V5_RES = OPT / "experiments" / "results_v5_novelty"
REV_DIR = PROJ / "results" / "revision_audit"
V2_DIR = PROJ / "results" / "v2_experiments"
FIG_DIR = OPT / "figures_v5"
FIG_DIR.mkdir(parents=True, exist_ok=True)
OUT_FIG_E = Path(r"E:\PPL_Submission_v4\Figures")

# Okabe-Ito colorblind-safe palette
C_BLUE = "#0072B2"
C_ORANGE = "#E69F00"
C_VERM = "#D55E00"
C_TEAL = "#009E73"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_GRAY = "#7F7F7F"
C_DARK = "#222222"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 7.6,
    "axes.titlesize": 8.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.6,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 6.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})

W_IN = 6.95  # <= 178 mm


def save_both(fig, stem: str):
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=600)
    plt.close(fig)


# =============================================================================
# FIGURE 1: Translation Geometry, 2024-2026 Literature Bias & External Validation
# =============================================================================
def build_fig1_v5():
    q_aba = pd.read_csv(V4_RES / "e1_soil5_vs_aba_quadrants.tsv", sep="\t")
    man = pd.read_csv(V4_RES / "e1_stress_manifold_18contrasts.tsv", sep="\t")
    dec = pd.read_csv(V5_RES / "e6a_published_signature_decomposition.tsv", sep="\t")
    comp = pd.read_csv(V5_RES / "e6a_competitive_external_effectsize_test.tsv", sep="\t")

    fig = plt.figure(figsize=(W_IN, 6.25))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.12, 1.0], width_ratios=[1.05, 1.05], hspace=0.40, wspace=0.34)

    # Panel A: Soil vs ABA 2D Translation Plane (dual color + shape)
    axA = fig.add_subplot(gs[0, 0])
    bg = q_aba[q_aba["regime"] == "Background"]
    axA.scatter(bg["soil5_beta"], bg["aba_beta"], s=2.2, c="#DCDCDC", alpha=0.35, rasterized=True, edgecolors="none", label="Background")
    for reg, col, mk, lbl, sz in [
        ("ABA_Excess_Artifact", C_ORANGE, "s", "ABA-amplified (n=951)", 5.5),
        ("Conserved_Soil_ABA", C_BLUE, "o", "Conserved core (n=380)", 7.0),
        ("Soil_Exclusive", C_TEAL, "^", "Soil-exclusive (n=197)", 9.5),
        ("Antagonistic", C_VERM, "D", "Opposite sign (n=31)", 9.5),
    ]:
        sub = q_aba[q_aba["regime"] == reg]
        axA.scatter(sub["soil5_beta"], sub["aba_beta"], s=sz, c=col, marker=mk, alpha=0.80, edgecolors="none", label=lbl)
    axA.axhline(0, color="#555", lw=0.6, ls="--")
    axA.axvline(0, color="#555", lw=0.6, ls="--")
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
            xv, yv = float(q_idx.loc[agi, "soil5_beta"]), float(q_idx.loc[agi, "aba_beta"])
            axA.scatter([xv], [yv], s=17, c=C_DARK, zorder=6)
            axA.annotate(sym, xy=(xv, yv), xytext=(xv + dx, yv + dy), fontsize=6.0, fontweight="bold",
                         color=C_DARK, arrowprops=dict(arrowstyle="-", color="#444", lw=0.5))
    axA.set_xlim(-5.5, 6.2)
    axA.set_ylim(-6.5, 8.8)
    axA.set_xlabel(r"Soil5_no134945 REML $\hat{\beta}$ ($\log_2$FC)")
    axA.set_ylabel(r"Exogenous ABA meta $\hat{\beta}$ ($\log_2$FC)")
    axA.set_title("A. Soil vs. ABA translation geometry (r = 0.557)")
    axA.legend(frameon=False, fontsize=5.6, loc="upper left", markerscale=1.35, handletextpad=0.25)

    # Panel B: Quantitative Decomposition of 2024-2026 Published Signatures
    axB = fig.add_subplot(gs[0, 1])
    sig_order = [
        ("VanBuren2026_Top200", "VanBuren '26\nTop 200 (151)"),
        ("VanBuren2026_Top1000", "VanBuren '26\nTop 1000 (797)"),
        ("Shintani2024_Core5Stress", "Shintani '24\n5-Stress+ABA (19)"),
        ("Shintani2024_Osmotic3Stress", "Shintani '24\n3-Osm no-ABA (48)"),
        ("SanchezMunoz2025_ShootSVM", "Sánchez-M '25\nShoot SVM (226)"),
        ("SanchezMunoz2025_RootSVM", "Sánchez-M '25\nRoot SVM (115)"),
    ]
    ds = dec.set_index("signature").loc[[s[0] for s in sig_order]]
    yb = np.arange(len(sig_order))[::-1]
    p_co = ds["pct_conserved"].to_numpy()
    p_se = ds["pct_soil_exclusive"].to_numpy()
    p_ab = ds["pct_aba_amplified"].to_numpy()
    p_op = ds["pct_opposite"].to_numpy()
    axB.barh(yb, p_co, color=C_BLUE, edgecolor=C_DARK, lw=0.35, height=0.62, label="Conserved Core")
    axB.barh(yb, p_se, left=p_co, color=C_TEAL, edgecolor=C_DARK, lw=0.35, height=0.62, label="Soil-Exclusive")
    axB.barh(yb, p_ab, left=p_co + p_se, color=C_ORANGE, edgecolor=C_DARK, lw=0.35, height=0.62, label="ABA-Amplified")
    axB.barh(yb, p_op, left=p_co + p_se + p_ab, color=C_VERM, edgecolor=C_DARK, lw=0.35, height=0.62, label="Opposite Sign")
    for yi, c1, c2, c3, c4 in zip(yb, p_co, p_se, p_ab, p_op):
        tot = c1 + c2 + c3 + c4
        axB.text(tot + 1.2, yi, f"{c1:.0f}% / {c2:.0f}% / {c3:.0f}%", va="center", ha="left", fontsize=5.2, color=C_DARK)
    axB.set_yticks(yb)
    axB.set_yticklabels([s[1] for s in sig_order], fontsize=5.9)
    axB.set_xlim(0, 76)
    axB.set_ylim(-0.65, 6.55)
    axB.set_xlabel("% of published genes in regime (Cons / Soil-Excl / ABA-Amp)")
    axB.set_title("B. 2024–2026 signatures (compositional skew)")
    axB.text(0.98, 0.04, "All-3 union (7.0% of univ):\n52.6% Cons. (7.5× chance)\n17.8% Soil-Excl. (2.6×)\nCapture OR=5.14 (RR=2.96)",
             transform=axB.transAxes, fontsize=5.0, va="bottom", ha="right",
             bbox=dict(boxstyle="round,pad=0.22", fc="#F7F7F7", ec="#CCCCCC", lw=0.5))
    axB.legend(frameon=False, fontsize=5.2, loc="upper center", ncol=2, bbox_to_anchor=(0.50, 1.02), handletextpad=0.25, columnspacing=0.6)

    # Panel C: Competitive External Effect-Size Validation in GSE222529 vs Expression-Matched Background
    axC = fig.add_subplot(gs[1, 0])
    c222 = comp[comp["external_cohort"] == "GSE222529_ExtSoil"].set_index("gene_set")
    c_order = [
        ("Conserved_Soil_ABA", "Conserved Core\n(n=333; MAPK/ABA)", C_BLUE),
        ("Soil_Exclusive_vs_ABA", "Soil-Exclusive All\n(n=162; Defense/Starch)", C_TEAL),
        ("Soil_Exclusive_Novel_NotIn3Pubs", "Uncovered Soil-Excl.\n(n=130; Defense/PCD)", C_SKY),
        ("ABA_Amplified_NonTranslating", "ABA-Amplified Non-Trans.\n(n=834; Cell Cycle)", C_ORANGE),
    ]
    yc = np.arange(len(c_order))[::-1]
    w = 0.34
    obs_v = [float(c222.loc[k, "median_signed_ext_lfc"]) for k, _, _ in c_order]
    bg_v = [float(c222.loc[k, "matched_bg_median_signed"]) for k, _, _ in c_order]
    p_v = [float(c222.loc[k, "mwu_p_signed"]) for k, _, _ in c_order]
    cols_c = [col for _, _, col in c_order]
    axC.barh(yc + w/2, obs_v, height=w, color=cols_c, edgecolor=C_DARK, lw=0.35, label="Gene set")
    axC.barh(yc - w/2, bg_v, height=w, color="#D8D8D8", edgecolor=C_DARK, lw=0.35, label="Expr-matched bg")
    for yi, ov, pv in zip(yc, obs_v, p_v):
        ptxt = f"p={pv:.1e}" if pv < 0.01 else f"p={pv:.2f} (n.s.)"
        axC.text(max(ov, 0.16) + 0.03, yi + w/2, f"+{ov:.2f} ({ptxt})", va="center", ha="left", fontsize=5.3, fontweight="bold")
    axC.set_yticks(yc)
    axC.set_yticklabels([lbl for _, lbl, _ in c_order], fontsize=5.8)
    axC.set_xlim(0, 1.48)
    axC.set_xlabel(r"GSE222529 direction-concordant $\log_2$FC")
    axC.set_title("C. External GSE222529 vs. matched bg")
    axC.legend(frameon=False, fontsize=5.5, loc="lower right")

    # Panel D: 18-Contrast Stress Manifold (with unmistakable vermilion ring)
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
        axD.scatter(sub["PC1"], sub["PC2"], c=col, marker=mk, s=34, edgecolor=C_DARK, lw=0.4, label=lbl, zorder=4)
    g134 = man[man["contrast_id"] == "GSE134945"].iloc[0]
    axD.scatter([g134["PC1"]], [g134["PC2"]], s=290, facecolors="none", edgecolors=C_VERM, linewidths=2.2, linestyle="--", zorder=12)
    ann_map = {
        "GSE134945": ("GSE134945 (r=-0.41)", (24, 4)),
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
                     fontsize=5.2, color=C_DARK, arrowprops=dict(arrowstyle="-", color="#666", lw=0.45))
    axD.text(0.98, 0.04, "PERMANOVA (Paradigm adj-R²):\nAll 18: 0.115 (p=0.077)\nNo 134945 (n=17): 0.273 (p=0.002)\n15 unique SGs: 0.315 (p=0.0005)",
             transform=axD.transAxes, fontsize=4.9, va="bottom", ha="right",
             bbox=dict(boxstyle="round,pad=0.22", fc="#F7F7F7", ec="#CCCCCC", lw=0.5))
    axD.set_xlim(-38, 114)
    axD.set_ylim(-84, 62)
    axD.set_xlabel("PC1 (23.0% variance)")
    axD.set_ylabel("PC2 (21.3% variance)")
    axD.set_title("D. 18-contrast stress manifold (10,225 genes)")
    axD.legend(frameon=False, fontsize=5.1, loc="upper center", ncol=2, bbox_to_anchor=(0.50, 1.01), handletextpad=0.2, columnspacing=0.45)

    save_both(fig, "Figure 1")


# =============================================================================
# FIGURE 3: Contamination Tipping Curve, Small-k Power & SBR Scaling Law
# =============================================================================
def build_fig3_v5():
    tip = pd.read_csv(V5_RES / "e6c_contamination_tipping_curve.tsv", sep="\t")
    grid = pd.read_csv(V5_RES / "e6c_fixed_k_crossed_contamination_grid.tsv", sep="\t")
    pwr = pd.read_csv(V4_RES / "e3_small_k_power_atlas.tsv", sep="\t")
    sbr_b = pd.read_csv(V5_RES / "e6c_sbr_replication_scaling_bins.tsv", sep="\t")

    fig, (axA, axB, axC) = plt.subplots(1, 3, figsize=(W_IN, 3.35), gridspec_kw={"wspace": 0.34})

    # Panel A: Polarity-Contamination Tipping Curves (FULL 15,458 genes: 1-in-k + fixed-k=10 decoupled + obs REML)
    x_c = tip["contamination_pct"].to_numpy()
    y_med = tip["median_cand_loss_pct"].to_numpy()
    y_lo = tip["iqr_cand_loss_lo"].to_numpy()
    y_hi = tip["iqr_cand_loss_hi"].to_numpy()
    axA.fill_between(x_c, y_lo, y_hi, color=C_VERM, alpha=0.18)
    axA.plot(x_c, y_med, "-o", color=C_VERM, lw=1.5, ms=3.8, label="1-in-k DL (w*=13.6%)")
    g10 = grid[grid["pool_size_k"] == 10].sort_values("contamination_pct")
    axA.plot(g10["contamination_pct"], g10["median_cand_loss_pct"], "--s", color=C_BLUE, lw=1.4, ms=3.6, label="Fixed k=10 (w*=19.0%)")
    axA.scatter([16.7], [90.4], s=34, marker="D", color=C_DARK, zorder=7, label="Obs. REML S6 (90.4%)")
    axA.axhline(50, color="#555", ls=":", lw=0.85)
    axA.annotate("Obs. 1-in-6 REML\n(90.4% loss)", xy=(16.7, 90.4), xytext=(4.8, 95.5),
                 fontsize=4.9, fontweight="bold", color=C_DARK, va="center", ha="left",
                 arrowprops=dict(arrowstyle="->", color=C_DARK, lw=0.65))
    axA.set_xlabel("Inverted-study contamination (%)")
    axA.set_ylabel("Candidate loss vs. clean pool (%)")
    axA.set_xlim(3.5, 42.0)
    axA.set_ylim(-2, 104)
    axA.set_title("A. Polarity contamination curves")
    axA.legend(frameon=False, fontsize=4.8, loc="lower right")

    # Panel B: Small-k Knapp-Hartung Power Guide (zero-NaN, k*=7..20)
    curves = [
        ("Rank500_BH_500hits", 0.05, 1.0, C_TEAL, "-", r"R500 $\tau^2$=0.05 $|\beta|$=1.0 ($k^*$=7)"),
        ("Rank500_BH_500hits", 0.25, 1.5, C_BLUE, "-", r"R500 $\tau^2$=0.25 $|\beta|$=1.5 ($k^*$=7)"),
        ("Rank500_BH_500hits", 0.25, 1.0, C_ORANGE, "-", r"R500 $\tau^2$=0.25 $|\beta|$=1.0 ($k^*$=10)"),
        ("Rank1_BH_Bonf", 0.25, 1.5, C_PURPLE, "--", r"R1 $\tau^2$=0.25 $|\beta|$=1.5 ($k^*$=15)"),
        ("Rank1_BH_Bonf", 0.25, 1.0, C_VERM, "--", r"R1 $\tau^2$=0.25 $|\beta|$=1.0 ($k^*$=20)"),
    ]
    for reg, t2, bval, col, ls, lbl in curves:
        sub = pwr[(pwr["threshold_regime"] == reg) & (np.isclose(pwr["tau2"], t2)) & (np.isclose(pwr["beta_true"], bval))].sort_values("k_studies")
        axB.plot(sub["k_studies"], sub["power_kh"], color=col, ls=ls, lw=1.35, label=lbl)
    axB.axhline(0.80, color="#444", ls=":", lw=0.8)
    axB.axvspan(4, 6, color="#E8E8E8", alpha=0.65)
    axB.text(5.0, 0.56, "k=4–6", ha="center", va="center", fontsize=5.3, color="#555", rotation=90)
    axB.set_xlabel("Number of studies (k)")
    axB.set_ylabel("Knapp–Hartung power")
    axB.set_xlim(4, 25)
    axB.set_ylim(-0.02, 1.05)
    axB.set_title("B. Small-k KH power guide")
    axB.legend(frameon=False, fontsize=4.8, loc="lower right", handlelength=1.4)

    # Panel C: SBR-to-External-Replication Predictive Scaling Curve
    x_mid = np.array([5, 15, 25, 35, 45, 55, 65, 75, 85, 92.5, 97.5])
    axC.plot(x_mid, sbr_b["ext222_dir_pct"], "-o", color=C_BLUE, lw=1.6, ms=4.0, label="GSE222529 dir match (%)")
    axC.plot(x_mid, sbr_b["ext222_dir_and_fdr05_pct"], "--s", color=C_TEAL, lw=1.2, ms=3.2, label="GSE222529 dir + FDR<0.05")
    axC.plot(x_mid, sbr_b["ext248_dir_pct"], ":^", color=C_GRAY, lw=1.1, ms=3.0, label="GSE248433 mild dir (%)")
    axC.axhline(90, color="#555", ls=":", lw=0.8)
    axC.axvline(97.9, color=C_VERM, ls="--", lw=1.0)
    axC.annotate("Canonical\n(P97.9)", xy=(97.9, 95.2), xytext=(58, 72),
                 fontsize=5.3, fontweight="bold", color=C_VERM,
                 arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.75))
    axC.text(0.03, 0.25, "Multivar. (n=13,176):\nDir ΔAUC=+0.008\nFDR05 ΔAUC=−0.003\nMild β=−0.08 (fails)",
             transform=axC.transAxes, fontsize=4.6, va="bottom", ha="left",
             bbox=dict(boxstyle="round,pad=0.2", fc="#F7F7F7", ec="#CCCCCC", lw=0.5))
    axC.set_xlabel("Soil5 training SBR percentile")
    axC.set_ylabel("External directional concordance (%)")
    axC.set_xlim(0, 102)
    axC.set_ylim(0, 104)
    axC.set_title("C. SBR scaling relation")
    axC.legend(frameon=False, fontsize=4.9, loc="upper left")

    save_both(fig, "Figure 3")


# =============================================================================
# FIGURE 6: Portable 5-Pair REO Ruler (All 18 Contrasts) & Calibration Boundary
# =============================================================================
def build_fig6_v5():
    mat = pd.read_csv(V5_RES / "e6b_reo5_all18_stress_matrix.tsv", sep="\t")
    sens = pd.read_csv(REV_DIR / "provenance_tissue_calibration_sensitivity.tsv", sep="\t")
    imb = pd.read_csv(V4_RES / "e2_prevalence_imbalance_stress_test.tsv", sep="\t")

    fig = plt.figure(figsize=(W_IN, 3.65))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 0.90, 1.0], wspace=0.40)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])

    # Panel A: Portable 5-Pair REO Ruler across ALL 18 Contrasts (Median Δlog2 = -ΔCt shift!)
    order_c = [
        "GSE196602", "GSE201379", "GSE222529", "GSE181083", "GSE220276", "GSE206890",
        "GSE248433", "GSE134945",
        "GSE220276_Bulk3", "GSE225062", "GSE236189", "GSE135607",
        "GSE339580_salt", "GSE306047", "GSE339443", "GSE60870", "GSE311803", "GSE339580_heat",
    ]
    ms = mat.set_index("contrast_id").loc[order_c]
    y = np.arange(len(order_c))[::-1]
    pcol = {
        "soil_drought": C_BLUE, "plate_low_water": C_SKY, "aba": C_ORANGE,
        "salt": C_TEAL, "mannitol": C_PURPLE, "heat": C_VERM,
    }
    cols = [pcol[p] for p in ms["paradigm"]]
    vals = ms["treated_med_dlog2"].to_numpy()
    pos_r = ms["treated_call_pos_rate"].to_numpy()
    ax1.barh(y, vals, color=cols, edgecolor=C_DARK, lw=0.35, height=0.72)
    ax1.axvline(0, color=C_DARK, lw=0.8)
    for yi, v, pr in zip(y, vals, pos_r):
        if pr >= 0.99:
            tag = "100%"
        elif pr <= 0.01:
            tag = "0%"
        else:
            tag = f"{pr*100:.0f}%"
        off = 0.14 if v >= 0 else -0.14
        ha = "left" if v >= 0 else "right"
        ax1.text(v + off, yi, tag, va="center", ha=ha, fontsize=4.8, fontweight="bold" if pr >= 0.99 else "normal")
    ylbls = ["GSE220276_Bulk1" if c == "GSE220276" else ("GSE222529 (Ext)" if c == "GSE222529" else ("GSE248433 (Mild)" if c == "GSE248433" else c)) for c in order_c]
    ax1.set_yticks(y)
    ax1.set_yticklabels(ylbls, fontsize=5.3)
    ax1.set_xlim(-5.2, 5.1)
    ax1.set_xlabel(r"Treated median $\Delta\log_2$CPM ($\approx -\Delta$Ct)")
    ax1.set_title("A. Portable 5-pair REO ruler")
    ax1.text(0.98, 0.02, "Fully nested LOSO:\nAUC=0.992\nBAcc=0.921", transform=ax1.transAxes,
             fontsize=4.7, va="bottom", ha="right", bbox=dict(boxstyle="round,pad=0.2", fc="#F7F7F7", ec="#CCC", lw=0.5))
    p_handles = [
        Patch(facecolor=C_BLUE, edgecolor=C_DARK, lw=0.3, label="Soil"),
        Patch(facecolor=C_SKY, edgecolor=C_DARK, lw=0.3, label="Plate"),
        Patch(facecolor=C_ORANGE, edgecolor=C_DARK, lw=0.3, label="ABA"),
        Patch(facecolor=C_TEAL, edgecolor=C_DARK, lw=0.3, label="NaCl"),
        Patch(facecolor=C_PURPLE, edgecolor=C_DARK, lw=0.3, label="Mannitol"),
        Patch(facecolor=C_VERM, edgecolor=C_DARK, lw=0.3, label="Heat"),
    ]
    ax1.legend(handles=p_handles, frameon=False, fontsize=4.6, loc="lower center", ncol=6, bbox_to_anchor=(0.45, -0.25), handlelength=0.9, handletextpad=0.25, columnspacing=0.45)

    # Panel B: Mild-drought threshold adaptation on GSE248433 (why continuous scoring complements REO!)
    models = ["Known\nMarkers", "Frozen\nLasso", "Rank_RF", "REO-5\n(N=1)"]
    raw_vals = [
        sens.loc[(sens["scenario"] == "Soil6_Full_KnownMarkers") & (sens["contrast_id"] == "GSE248433"), "bacc_05"].iloc[0],
        sens.loc[(sens["scenario"] == "Soil6_Full") & (sens["contrast_id"] == "GSE248433"), "bacc_05"].iloc[0],
        sens.loc[(sens["scenario"] == "Soil6_Full_RankRF") & (sens["contrast_id"] == "GSE248433"), "bacc_05"].iloc[0],
        float(mat[mat["contrast_id"] == "GSE248433"]["bacc_05"].iloc[0]),
    ]
    cal_vals = [
        sens.loc[(sens["scenario"] == "Soil6_Full_KnownMarkers") & (sens["contrast_id"] == "GSE248433"), "bacc_labelfree_median_cal"].iloc[0],
        sens.loc[(sens["scenario"] == "Soil6_Full") & (sens["contrast_id"] == "GSE248433"), "bacc_labelfree_median_cal"].iloc[0],
        sens.loc[(sens["scenario"] == "Soil6_Full_RankRF") & (sens["contrast_id"] == "GSE248433"), "bacc_labelfree_median_cal"].iloc[0],
        0.0,
    ]
    auc_vals = [
        sens.loc[(sens["scenario"] == "Soil6_Full_KnownMarkers") & (sens["contrast_id"] == "GSE248433"), "roc_auc"].iloc[0],
        sens.loc[(sens["scenario"] == "Soil6_Full") & (sens["contrast_id"] == "GSE248433"), "roc_auc"].iloc[0],
        sens.loc[(sens["scenario"] == "Soil6_Full_RankRF") & (sens["contrast_id"] == "GSE248433"), "roc_auc"].iloc[0],
        float(mat[mat["contrast_id"] == "GSE248433"]["roc_auc"].iloc[0]),
    ]
    x = np.arange(len(models))
    w = 0.26
    ax2.bar(x - w, auc_vals, width=w, color=C_BLUE, edgecolor=C_DARK, lw=0.35, label="ROC-AUC")
    ax2.bar(x, raw_vals, width=w, color=C_ORANGE, edgecolor=C_DARK, lw=0.35, label="Raw BAcc (0.5)")
    ax2.bar(x[:3] + w, cal_vals[:3], width=w, color=C_TEAL, edgecolor=C_DARK, lw=0.35, label="LF-MedCal BAcc")
    ax2.set_xticks(x)
    ax2.set_xticklabels(models, fontsize=5.8)
    ax2.set_ylim(0, 1.15)
    ax2.set_ylabel("GSE248433 (mild, 34 DEGs)")
    ax2.set_title("B. Mild-stress boundary")
    ax2.legend(frameon=False, fontsize=5.2, loc="upper right")

    # Panel C: Prevalence-Imbalance Stress Test (14.3%–85.7%) + GSE248433-only inset box
    sub_imb = imb[imb["cohort"] == "Pooled_External_Soil_n18"]
    for mname, lbl, col, mk, ls in [
        ("KnownMarkers_LFMedCal", "LF-MedCal (batch)", C_VERM, "o", "-"),
        ("kTSP_15_SingleSample", "k-TSP-15 (N=1)", C_BLUE, "s", "-"),
        ("cCDRI_SingleSample", "cCDRI (N=1)", C_TEAL, "^", "--"),
        ("KnownMarkers_Raw05", "Raw p=0.5", C_GRAY, "d", ":"),
    ]:
        blk = sub_imb[sub_imb["model"] == mname].sort_values("drought_prevalence")
        ax3.plot(blk["drought_prevalence"] * 100, blk["bacc_mean"], color=col, marker=mk, ms=3.5, ls=ls, lw=1.4, label=lbl)
    ax3.axvline(50, color="#666", ls=":", lw=0.7)
    ax3.text(0.03, 0.04, "GSE248433-only:\nLF-MedCal 0.800–1.000\nk-TSP / cCDRI 0.500",
             transform=ax3.transAxes, fontsize=4.9, va="bottom", ha="left",
             bbox=dict(boxstyle="round,pad=0.22", fc="#F7F7F7", ec="#CCCCCC", lw=0.5))
    ax3.set_xlabel("Target drought prevalence (%)")
    ax3.set_ylabel("Balanced accuracy")
    ax3.set_xlim(10, 90)
    ax3.set_ylim(0.55, 0.85)
    ax3.set_title("C. Prevalence-imbalance test")
    ax3.legend(frameon=False, fontsize=5.1, loc="upper right")

    save_both(fig, "Figure 6")


def main():
    # Copy unchanged validated Figures 2, 4, 5 from figures_v4 -> figures_v5
    for stem in ["Figure 2", "Figure 4", "Figure 5"]:
        for ext in [".pdf", ".png"]:
            shutil.copy2(OPT / "figures_v4" / f"{stem}{ext}", FIG_DIR / f"{stem}{ext}")
    build_fig1_v5()
    build_fig3_v5()
    build_fig6_v5()
    # Sync all 6 final figures to E:\PPL_Submission_v4\Figures\
    OUT_FIG_E.mkdir(parents=True, exist_ok=True)
    for f in FIG_DIR.glob("Figure *"):
        shutil.copy2(f, OUT_FIG_E / f.name)
    print("Built upgraded v5.0 Figures 1, 3, 6 + synced all 6 figures to", OUT_FIG_E)


if __name__ == "__main__":
    main()
