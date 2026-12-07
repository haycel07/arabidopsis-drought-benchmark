"""Build the five Physiologia Plantarum Resource Article figures (v5.5 / Swap Round 2).

Strictly 5 Figures + 2 Main Tables = 7 data displays.
165 mm double-column width (<= 166 mm), Arial TrueType (pdf.fonttype = 42),
Okabe-Ito colorblind-safe palette, vector PDF + 600-DPI PNG.

Swap Round 2 additions (Figures 1, 3 and 5 only; Figures 2 and 4 unchanged):
  Figure 1E  overlap-merged positional cis-architecture (+5 bp physical-gap null)
  Figure 1F  direction-locked within-module cis-stratified TF wiring
  Figure 3D  severity-normalized defense-to-core ratio across study designs
  Figure 5D  TRUE out-of-sample TM3-Soil-REO-5 plus GSE248433 AUC reconciliation
"""
from __future__ import annotations

from pathlib import Path
from decimal import Decimal, ROUND_HALF_UP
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
V2_DIR = PROJ / "results" / "v2_experiments"
V3_DIR = PROJ / "results" / "v3_ppl_remediation"
REV_DIR = PROJ / "results" / "revision_audit"
R2_RES = OPT / "swap_r2" / "results"
FIG_DIR = OPT / "swap_r2" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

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
    "font.size": 7.4,
    "axes.titlesize": 8.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.4,
    "xtick.labelsize": 6.6,
    "ytick.labelsize": 6.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.pad_inches": 0.04,
})

W_IN = 6.50  # 165.1 mm (strictly <= 166 mm PPL double-column width!)


def fmt_signed3(value: float) -> str:
    """Round half-up to three signed decimals, matching the manuscript text."""
    q = Decimal(str(value)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)
    return f"{q:+.3f}"


def save_both(fig, stem: str):
    # No tight bounding box: the physical canvas must be exactly 165 mm (6.50 in).
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches=None, pad_inches=0)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=600, bbox_inches=None, pad_inches=0)
    plt.close(fig)


# =============================================================================
# FIGURE 1: Translation Plane, 2024-2026 Skew, CAMERA-VIF External, & TAIR10 Cis-Grammar
# =============================================================================
def build_fig1():
    q_aba = pd.read_csv(V4_RES / "e1_soil5_vs_aba_quadrants.tsv", sep="\t")
    dec = pd.read_csv(V5_RES / "e6a_published_signature_decomposition.tsv", sep="\t")
    comp = pd.read_csv(V5_RES / "e6a_competitive_external_effectsize_test.tsv", sep="\t")
    cam = pd.read_csv(V5_RES / "e7c_camera_vif_and_block_bootstrap_gse222529.tsv", sep="\t").set_index("regime")
    mot = pd.read_csv(V5_RES / "e7a_promoter_gc_adjusted_and_cooccurrence.tsv", sep="\t")

    fig = plt.figure(figsize=(W_IN, 8.55))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.02, 1.00, 0.98], width_ratios=[1.02, 1.05],
                          hspace=0.46, wspace=0.36)

    # Panel A: Soil vs ABA 2D Translation Plane
    axA = fig.add_subplot(gs[0, 0])
    bg = q_aba[q_aba["regime"] == "Background"]
    axA.scatter(bg["soil5_beta"], bg["aba_beta"], s=2.0, c="#DCDCDC", alpha=0.35, rasterized=True, edgecolors="none")
    for reg, col, mk, lbl, sz in [
        ("ABA_Excess_Artifact", C_ORANGE, "s", "ABA-amplified (951)", 5.0),
        ("Conserved_Soil_ABA", C_BLUE, "o", "Conserved core (380)", 6.5),
        ("Soil_Exclusive", C_TEAL, "^", "Soil-exclusive (197)", 8.5),
        ("Antagonistic", C_VERM, "D", "Opposite sign (31)", 8.5),
    ]:
        sub = q_aba[q_aba["regime"] == reg]
        axA.scatter(sub["soil5_beta"], sub["aba_beta"], s=sz, c=col, marker=mk, alpha=0.80, edgecolors="none", label=lbl)
    axA.axhline(0, color="#555", lw=0.6, ls="--")
    axA.axvline(0, color="#555", lw=0.6, ls="--")
    landmarks = {
        "AT5G52310": ("RD29A", (0.25, 0.35)),
        "AT3G14440": ("NCED3", (0.25, -0.85)),
        "AT3G11410": ("PP2CA", (0.25, -0.55)),
        "AT5G37300": ("WSD1", (-0.75, 0.65)),
        "AT4G08950": ("EXO", (-1.55, -1.15)),
    }
    q_idx = q_aba.set_index("AGI")
    for agi, (sym, (dx, dy)) in landmarks.items():
        if agi in q_idx.index:
            xv, yv = float(q_idx.loc[agi, "soil5_beta"]), float(q_idx.loc[agi, "aba_beta"])
            axA.scatter([xv], [yv], s=15, c=C_DARK, zorder=6)
            axA.annotate(sym, xy=(xv, yv), xytext=(xv + dx, yv + dy), fontsize=5.8, fontweight="bold",
                         color=C_DARK, arrowprops=dict(arrowstyle="-", color="#444", lw=0.45))
    axA.set_xlim(-5.5, 6.2)
    axA.set_ylim(-6.5, 8.8)
    axA.set_xlabel(r"Soil5_no134945 REML $\hat{\beta}$ ($\log_2$FC)")
    axA.set_ylabel(r"Exogenous ABA meta $\hat{\beta}$ ($\log_2$FC)")
    axA.set_title("A. Soil vs. ABA translation plane (r = 0.557)")
    axA.legend(frameon=False, fontsize=5.3, loc="upper left", markerscale=1.3, handletextpad=0.2)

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
    axB.barh(yb, p_co, color=C_BLUE, edgecolor=C_DARK, lw=0.35, height=0.62, label="Conserved")
    axB.barh(yb, p_se, left=p_co, color=C_TEAL, edgecolor=C_DARK, lw=0.35, height=0.62, label="Soil-Excl.")
    axB.barh(yb, p_ab, left=p_co + p_se, color=C_ORANGE, edgecolor=C_DARK, lw=0.35, height=0.62, label="ABA-Amp.")
    axB.barh(yb, p_op, left=p_co + p_se + p_ab, color=C_VERM, edgecolor=C_DARK, lw=0.35, height=0.62, label="Opposite")
    for yi, c1, c2, c3, c4 in zip(yb, p_co, p_se, p_ab, p_op):
        tot = c1 + c2 + c3 + c4
        axB.text(tot + 1.0, yi, f"{c1:.0f}/{c2:.0f}/{c3:.0f}%", va="center", ha="left", fontsize=5.1, color=C_DARK)
    axB.set_yticks(yb)
    axB.set_yticklabels([s[1] for s in sig_order], fontsize=5.6)
    axB.set_xlim(0, 74)
    axB.set_ylim(-0.65, 6.55)
    axB.set_xlabel("% of published genes (Cons/Soil-Excl/ABA)")
    axB.set_title("B. 2024–2026 signatures (compositional skew)")
    axB.text(0.98, 0.03, "All-3 union (7.0% univ):\n52.6% Cons vs 17.8% SE\nOR=5.14 [block 3.35–8.67]\nRR=2.96 [block 2.18–4.55]",
             transform=axB.transAxes, fontsize=4.8, va="bottom", ha="right",
             bbox=dict(boxstyle="round,pad=0.2", fc="#F7F7F7", ec="#CCCCCC", lw=0.5))
    axB.legend(frameon=False, fontsize=5.0, loc="upper center", ncol=2, bbox_to_anchor=(0.50, 1.02), handletextpad=0.25, columnspacing=0.55)

    # Panel C: External GSE222529 vs Expression-Matched Background + CAMERA VIF p-values
    axC = fig.add_subplot(gs[1, 0])
    c222 = comp[comp["external_cohort"] == "GSE222529_ExtSoil"].set_index("gene_set")
    c_order = [
        ("Conserved_Soil_ABA", "Conserved_Core", "Conserved Core\n(n=333; VIF=14.8)", C_BLUE),
        ("Soil_Exclusive_vs_ABA", "Soil_Exclusive_All", "Soil-Excl. All\n(n=162; VIF=8.5)", C_TEAL),
        ("Soil_Exclusive_Novel_NotIn3Pubs", "Uncovered_Soil_Exclusive", "Uncovered Soil-Excl.\n(n=130; VIF=6.7)", C_SKY),
        ("ABA_Amplified_NonTranslating", "ABA_Amplified_NonTranslating", "ABA-Non-Translating\n(n=834; VIF=69.7)", C_ORANGE),
    ]
    yc = np.arange(len(c_order))[::-1]
    w = 0.34
    obs_v = [float(c222.loc[k, "median_signed_ext_lfc"]) for k, _, _, _ in c_order]
    bg_v = [float(c222.loc[k, "matched_bg_median_signed"]) for k, _, _, _ in c_order]
    cam_p = [float(cam.loc[ck, "p_camera_onesided"]) for _, ck, _, _ in c_order]
    cols_c = [col for _, _, _, col in c_order]
    axC.barh(yc + w/2, obs_v, height=w, color=cols_c, edgecolor=C_DARK, lw=0.35, label="Gene set")
    axC.barh(yc - w/2, bg_v, height=w, color="#D8D8D8", edgecolor=C_DARK, lw=0.35, label="1:5 matched bg")
    for yi, ov, pv in zip(yc, obs_v, cam_p):
        ptxt = f"p_CAM={pv:.1e}" if pv < 0.01 else f"p_CAM={pv:.2f} n.s."
        axC.text(max(ov, 0.14) + 0.03, yi + w/2, f"+{ov:.2f} ({ptxt})", va="center", ha="left", fontsize=4.9, fontweight="bold")
    axC.set_yticks(yc)
    axC.set_yticklabels([lbl for _, _, lbl, _ in c_order], fontsize=5.5)
    axC.set_xlim(0, 1.56)
    axC.set_xlabel(r"GSE222529 direction-concordant $\log_2$FC")
    axC.set_title("C. External GSE222529 (CAMERA VIF-adjusted)")
    axC.legend(frameon=False, fontsize=5.2, loc="lower right")

    # Panel D: TAIR10 1-kb GC-Adjusted Multi-Site & Co-Occurrence Architecture (15,346 genes!)
    axD = fig.add_subplot(gs[1, 1])
    m_order = [
        ("ABRE_core_ge3_dense", "Dense ABRE\n(≥3 sites/kb)"),
        ("ABRE_ext_ge1", "Ext. ABRE\n([CT]ACGTGGC)"),
        ("COOCCUR_Gbox_plus_NACRS", "ABRE/G-box\n+ NACRS"),
        ("ABRE_Gbox_ge1", "ABRE/G-box\n(CACGTG)"),
        ("COOCCUR_ABRE_core_plus_DRE", "ABRE core\n+ DRE/CRT"),
        ("W_box_ge2_multicopy", "Multi W-box\n(≥2 sites/kb)"),
    ]
    regs_plot = [
        ("Conserved_Core_Up", "Conserved Up (n=263)", C_BLUE, "o", +0.22),
        ("Soil_Exclusive_Down_Defense", "Soil-Excl. Defense Dn (n=140)", C_TEAL, "^", 0.0),
        ("ABA_Amplified_NonTranslating", "ABA-Non-Translating (n=951)", C_ORANGE, "s", -0.22),
    ]
    yd = np.arange(len(m_order))[::-1]
    axD.axvline(1.0, color="#666", ls="--", lw=0.75)
    for rkey, rlbl, rcol, rmk, dy in regs_plot:
        sub = mot[mot["regime"] == rkey].set_index("feature")
        ors = [float(sub.loc[mid, "gc_adj_logit_OR"]) for mid, _ in m_order]
        fdrs = [float(sub.loc[mid, "gc_adj_fdr_bh"]) for mid, _ in m_order]
        axD.scatter(ors, yd + dy, c=rcol, marker=rmk, s=28, edgecolor=C_DARK, lw=0.35, label=rlbl, zorder=5)
        for yi, ov, fv in zip(yd, ors, fdrs):
            axD.plot([1.0, ov], [yi + dy, yi + dy], color=rcol, lw=1.1, alpha=0.75, zorder=3)
            if fv < 0.05:
                star = "***" if fv < 1e-4 else ("**" if fv < 1e-2 else "*")
                axD.text(ov + 0.07, yi + dy, star, va="center", ha="left", fontsize=5.8, fontweight="bold", color=rcol)
    axD.set_yticks(yd)
    axD.set_yticklabels([lbl for _, lbl in m_order], fontsize=5.4)
    axD.set_xlim(0.55, 3.85)
    axD.set_ylim(-0.65, 6.75)
    axD.set_xlabel("GC-adjusted logit OR vs. 15,346-gene univ.")
    axD.set_title("D. TAIR10 1-kb GC-adjusted promoter architecture")
    axD.text(0.98, 0.03, "Head-to-head (Cons Up vs SE Dn):\nG-box+NACRS: 14.5% vs 3.6% (OR 4.56)\nABRE≥3: 33.1% vs 13.6% (OR 3.15)\nW-box≥2: SE Dn enriched (FDR=0.024)",
             transform=axD.transAxes, fontsize=4.4, va="bottom", ha="right",
             bbox=dict(boxstyle="round,pad=0.2", fc="#F7F7F7", ec="#CCCCCC", lw=0.5))
    axD.legend(frameon=False, fontsize=4.8, loc="upper center", ncol=1, bbox_to_anchor=(0.52, 1.02), handletextpad=0.2)

    # Panel E: Overlap-merged positional architecture and the >=5 bp physical-gap null
    axE = fig.add_subplot(gs[2, 0])
    ft = pd.read_csv(R2_RES / "e9a_promoter_features_15346.tsv", sep="\t")
    cu = ft[(ft["regime"] == "Conserved_Soil_ABA") & (ft["soil5_beta"] > 0)]
    sd = ft[(ft["regime"] == "Soil_Exclusive") & (ft["soil5_beta"] < 0)]
    bgf = ft[ft["regime"] == "Background"]
    box_data = [
        cu.loc[cu["ABRE_core_nonoverlap_n_sites"] >= 1, "ABRE_core_nonoverlap_nearest_bp"].dropna(),
        bgf.loc[bgf["ABRE_core_nonoverlap_n_sites"] >= 1, "ABRE_core_nonoverlap_nearest_bp"].dropna(),
        sd.loc[sd["W_box_n_sites"] >= 1, "W_box_nearest_bp"].dropna(),
        bgf.loc[bgf["W_box_n_sites"] >= 1, "W_box_nearest_bp"].dropna(),
    ]
    bp = axE.boxplot(box_data, widths=0.55, patch_artist=True, showfliers=False,
                     medianprops=dict(color=C_DARK, lw=1.1),
                     whiskerprops=dict(color="#555", lw=0.6), capprops=dict(color="#555", lw=0.6))
    for patch, col in zip(bp["boxes"], [C_BLUE, "#D8D8D8", C_TEAL, "#D8D8D8"]):
        patch.set_facecolor(col); patch.set_edgecolor(C_DARK); patch.set_linewidth(0.45)
    meds = [float(np.median(d)) for d in box_data]
    for i, (m, d) in enumerate(zip(meds, box_data), start=1):
        axE.text(i, m + 14, f"{m:.1f}", ha="center", va="bottom", fontsize=5.1, fontweight="bold")
    axE.set_xticks([1, 2, 3, 4])
    axE.set_xticklabels([f"Conserved\nABRE (n={len(box_data[0])})",
                         f"Background\nABRE (n={len(box_data[1])})",
                         f"Soil-Excl.\nW-box (n={len(box_data[2])})",
                         f"Background\nW-box (n={len(box_data[3])})"], fontsize=5.0)
    axE.set_ylim(0, 1460)
    axE.set_ylabel("Nearest site to TSS (bp)")
    axE.set_title("E. Overlap-merged positional architecture")
    axE.text(0.02, 0.97,
             "Proximal frac: 0.50 vs 0.00\n(MWU P=2.2e-4; FDR=0.0033)",
             transform=axE.transAxes, fontsize=4.6, va="top", ha="left",
             bbox=dict(boxstyle="round,pad=0.18", fc="#F7F7F7", ec="#CCCCCC", lw=0.5))
    axE.text(0.98, 0.97,
             "Gap null (>=5 bp):\nABRE 123.8 vs 186.7 bp, P=0.002\nW-box 215.5 vs 206.1 bp, P=0.64",
             transform=axE.transAxes, fontsize=4.5, va="top", ha="right",
             bbox=dict(boxstyle="round,pad=0.18", fc="#F7F7F7", ec="#CCCCCC", lw=0.5))

    # Panel F: direction-locked within-module cis-stratified TF wiring
    axF = fig.add_subplot(gs[2, 1])
    wi = pd.read_csv(R2_RES / "e9b_within_module_cis_stratification.tsv", sep="\t")
    order = [
        ("Soil_Ex_Down", "WRKY_all", "WRKY\n(W-box >=2 vs 0)"),
        ("Soil_Ex_Down", "defense_GroupIIa_III_WRKY", "Defense WRKY\n(IIa/III)"),
        ("Conserved_Up", "bZIP_all", "bZIP\n(ABRE+ vs ABRE0)"),
        ("Conserved_Up", "GroupA_AREB_ABF_bZIP", "Group-A\nAREB/ABF"),
    ]
    vals, ps, labs, cols = [], [], [], []
    for parent, sname, lab in order:
        row = wi[(wi["parent_module"] == parent) & (wi["tf_set"] == sname)].iloc[0]
        vals.append(float(row["median_delta_r_a_minus_b"]))
        ps.append(float(row["paired_wilcoxon_p_greater"]))
        labs.append(lab)
        cols.append(C_TEAL if float(row["median_delta_r_a_minus_b"]) >= 0 else C_VERM)
    xf = np.arange(len(vals))
    axF.bar(xf, vals, color=cols, edgecolor=C_DARK, lw=0.4, width=0.66)
    axF.axhline(0, color=C_DARK, lw=0.7)
    for xi, v, pv in zip(xf, vals, ps):
        star = "***" if pv < 1e-4 else ("**" if pv < 1e-2 else ("*" if pv < 0.05 else "n.s."))
        axF.text(xi, v + (0.008 if v >= 0 else -0.008), f"{fmt_signed3(v)}\n{star}",
                 ha="center", va="bottom" if v >= 0 else "top", fontsize=4.9)
    axF.set_xticks(xf)
    axF.set_xticklabels(labs, fontsize=5.2)
    axF.set_ylim(-0.09, 0.245)
    axF.set_ylabel(r"Median $\Delta r$ (cis$^+$ $-$ cis$^-$)")
    axF.set_title("F. Direction-locked within-module wiring")

    save_both(fig, "Figure 1")


# =============================================================================
# FIGURE 2: 18-Contrast PCA Manifold + Two-Tier Polarity Auditing & CDRI
# =============================================================================
def build_fig2():
    man = pd.read_csv(V4_RES / "e1_stress_manifold_18contrasts.tsv", sep="\t")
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
    fig = plt.figure(figsize=(W_IN, 6.55))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.95, 1.25], width_ratios=[1.15, 0.95], hspace=0.38, wspace=0.34)
    fig.subplots_adjust(bottom=0.10, top=0.96, left=0.24, right=0.985)

    # Panel A: 18-Contrast PCA Manifold
    axA = fig.add_subplot(gs[0, 0])
    pmap = {
        "soil_drought": (C_BLUE, "o", "Soil"),
        "aba": (C_ORANGE, "s", "ABA"),
        "mannitol": (C_PURPLE, "^", "Mannitol"),
        "plate_low_water": (C_SKY, "D", "Plate"),
        "salt": (C_TEAL, "P", "NaCl"),
        "heat": (C_VERM, "X", "Heat"),
    }
    for parad, (col, mk, lbl) in pmap.items():
        sub = man[man["paradigm"] == parad]
        axA.scatter(sub["PC1"], sub["PC2"], c=col, marker=mk, s=30, edgecolor=C_DARK, lw=0.4, label=lbl, zorder=4)
    g134 = man[man["contrast_id"] == "GSE134945"].iloc[0]
    axA.scatter([g134["PC1"]], [g134["PC2"]], s=240, facecolors="none", edgecolors=C_VERM, linewidths=2.0, linestyle="--", zorder=12)
    ann_map = {
        "GSE134945": ("GSE134945 (r=-0.41)", (18, 4)),
        "GSE222529": ("GSE222529", (-12, -18)),
        "GSE196602": ("GSE196602", (-38, -8)),
        "GSE220276_Bulk3": ("Bulk3 plate", (-38, 4)),
        "GSE339580_heat": ("39°C heat", (-34, -14)),
        "GSE339580_salt": ("NaCl 60m", (10, 5)),
        "GSE135607": ("ABA (135607)", (10, -4)),
    }
    for cid, (txt, (ox, oy)) in ann_map.items():
        r = man[man["contrast_id"] == cid].iloc[0]
        axA.annotate(txt, xy=(r["PC1"], r["PC2"]), xytext=(ox, oy), textcoords="offset points",
                     fontsize=5.0, color=C_DARK, arrowprops=dict(arrowstyle="-", color="#666", lw=0.4))
    axA.text(0.98, 0.03, "PERMANOVA adj-R²:\nAll 18: 0.115 (p=0.077)\nNo 134945: 0.273 (p=0.002)\n15 SGs: 0.315 (p=0.0005)",
             transform=axA.transAxes, fontsize=4.6, va="bottom", ha="right",
             bbox=dict(boxstyle="round,pad=0.2", fc="#F7F7F7", ec="#CCCCCC", lw=0.5))
    axA.set_xlim(-38, 118)
    axA.set_ylim(-84, 64)
    axA.set_xlabel("PC1 (23.0% variance)")
    axA.set_ylabel("PC2 (21.3% variance)")
    axA.set_title("A. 18-contrast stress manifold (10,225 genes)")
    axA.legend(frameon=False, fontsize=4.9, loc="upper center", ncol=3, bbox_to_anchor=(0.50, 1.02), handletextpad=0.15, columnspacing=0.4)

    # Panel B: Tier-2 Non-Canonical Verification
    axB = fig.add_subplot(gs[0, 1])
    c_labels = ["GSE134945\n(Soil; n=15,333\nnon-canon)", "GSE311803\n(31°C root; n=14,540\nnon-canon)"]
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
    axB.bar(x3 - w3/2, asis_r, width=w3, color=C_VERM, edgecolor=C_DARK, lw=0.4, label="As-Is labels")
    axB.bar(x3 + w3/2, flip_r, width=w3, color=C_TEAL, edgecolor=C_DARK, lw=0.4, label="Flipped labels")
    axB.axhline(0, color=C_DARK, lw=0.7)
    for i in range(2):
        va_a = "top" if asis_r[i] < 0 else "bottom"
        off_a = -0.03 if asis_r[i] < 0 else 0.03
        axB.text(x3[i] - w3/2, asis_r[i] + off_a, f"r={asis_r[i]:+.2f}\n({asis_dir[i]:.0f}%)", ha="center", va=va_a, fontsize=5.3)
        va_f = "top" if flip_r[i] < 0 else "bottom"
        off_f = -0.03 if flip_r[i] < 0 else 0.03
        axB.text(x3[i] + w3/2, flip_r[i] + off_f, f"r={flip_r[i]:+.2f}\n({flip_dir[i]:.0f}%)", ha="center", va=va_f, fontsize=5.3)
    axB.set_xticks(x3)
    axB.set_xticklabels(c_labels, fontsize=5.7)
    axB.set_ylim(-0.65, 0.68)
    axB.set_ylabel("Non-canonical Pearson r vs. Soil5")
    axB.set_title("B. Tier-2 non-canonical verification")
    axB.legend(frameon=False, fontsize=5.6, loc="upper right")

    # Panel C: Tier-1 CMPAS across all 18 contrasts
    axC = fig.add_subplot(gs[1, 0])
    y = np.arange(len(m))
    cols = [PAL[f] for f in m["polarity_flag_v3"]]
    axC.hlines(y, 0.5, m["frac_positive"], color=cols, lw=1.5)
    axC.scatter(m["frac_positive"], y, c=cols, s=22, edgecolor=C_DARK, lw=0.35, zorder=4)
    axC.axvline(0.35, color=C_VERM, ls=":", lw=0.8)
    axC.axvline(0.65, color=C_BLUE, ls=":", lw=0.8)
    for yi, r in zip(y, m.itertuples()):
        ns = int(r.n_sig_pos + r.n_sig_neg)
        nd = int(r.n_markers_detected)
        xpos = r.frac_positive + 0.04 if r.frac_positive >= 0.5 else 0.54
        axC.text(xpos, yi, f"{int(r.n_pos)}/{nd} ({ns}s)", va="center", ha="left", fontsize=5.0, color=C_DARK)
    axC.set_yticks(y)
    axC.set_yticklabels(["GSE220276_Bulk1" if c == "GSE220276" else c for c in m["contrast_id"].tolist()], fontsize=5.6)
    axC.set_xlim(-0.08, 1.48)
    axC.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    axC.set_xlabel("Positive-marker fraction (f+)")
    axC.set_title("C. Tier-1 CMPAS (9 canonical markers)")

    # Panel D: Single-sample Delta CDRI (ROC-AUC)
    axD = fig.add_subplot(gs[1, 1], sharey=axC)
    axD.barh(y, m["dsi_delta"], color=cols, edgecolor=C_DARK, lw=0.35, height=0.68)
    axD.axvline(0, color=C_DARK, lw=0.7)
    for yi, dv, auc in zip(y, m["dsi_delta"], m["dsi_roc_auc"]):
        off = 0.015 if dv >= 0 else -0.015
        ha = "left" if dv >= 0 else "right"
        dv_str = f"{dv:+.3f}" if abs(dv) < 0.01 else f"{dv:+.2f}"
        axD.text(dv + off, yi, f"{dv_str} ({auc:.2f})", va="center", ha=ha, fontsize=4.9)
    plt.setp(axD.get_yticklabels(), visible=False)
    axD.set_xlim(-0.38, 0.78)
    axD.set_xlabel(r"$\Delta$CDRI (Treated $-$ Control)")
    axD.set_title("D. Single-sample CDRI (AUC)")

    handles = [
        Patch(facecolor=C_BLUE, edgecolor=C_DARK, label="Concordant (+)"),
        Patch(facecolor=C_ORANGE, edgecolor=C_DARK, label="Weak/Mixed"),
        Patch(facecolor=C_VERM, edgecolor=C_DARK, label="Inverted (-)"),
        Patch(facecolor=C_GRAY, edgecolor=C_DARK, label="Inconclusive (<2 sig)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=6.0, bbox_to_anchor=(0.50, 0.012))
    save_both(fig, "Figure 2")


# =============================================================================
# FIGURE 3: Contamination Curves (with both CIs), Small-k Power, & SBR Scaling
# =============================================================================
def build_fig3():
    tip = pd.read_csv(V5_RES / "e6c_contamination_tipping_curve.tsv", sep="\t")
    grid = pd.read_csv(V5_RES / "e6c_fixed_k_crossed_contamination_grid.tsv", sep="\t")
    pwr = pd.read_csv(V4_RES / "e3_small_k_power_atlas.tsv", sep="\t")
    sbr_b = pd.read_csv(V5_RES / "e6c_sbr_replication_scaling_bins.tsv", sep="\t")

    fig = plt.figure(figsize=(W_IN, 6.30))
    gs = fig.add_gridspec(2, 2, hspace=0.44, wspace=0.34)
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1])
    axC = fig.add_subplot(gs[1, 0])
    axD = fig.add_subplot(gs[1, 1])

    # Panel A: Polarity-Contamination Tipping Curves
    x_c = tip["contamination_pct"].to_numpy()
    y_med = tip["median_cand_loss_pct"].to_numpy()
    y_lo = tip["iqr_cand_loss_lo"].to_numpy()
    y_hi = tip["iqr_cand_loss_hi"].to_numpy()
    axA.fill_between(x_c, y_lo, y_hi, color=C_VERM, alpha=0.18)
    axA.plot(x_c, y_med, "-o", color=C_VERM, lw=1.4, ms=3.5, label="1-in-k (w*=13.6% [13.3–13.9])")
    g10 = grid[grid["pool_size_k"] == 10].sort_values("contamination_pct")
    axA.plot(g10["contamination_pct"], g10["median_cand_loss_pct"], "--s", color=C_BLUE, lw=1.35, ms=3.4, label="Fixed k=10 (w*=19.0% [18.0–20.5])")
    axA.scatter([16.7], [90.4], s=32, marker="D", color=C_DARK, zorder=7, label="Obs. REML S6 (90.4%)")
    axA.axhline(50, color="#555", ls=":", lw=0.8)
    axA.annotate("Obs. 1-in-6 REML\n(90.4%; 90.2% univ.)", xy=(16.7, 90.4), xytext=(4.5, 95.5),
                 fontsize=4.6, fontweight="bold", color=C_DARK, va="center", ha="left",
                 arrowprops=dict(arrowstyle="->", color=C_DARK, lw=0.6))
    axA.set_xlabel("Inverted-study contamination (%)")
    axA.set_ylabel("Candidate loss vs. clean pool (%)")
    axA.set_xlim(3.5, 42.0)
    axA.set_ylim(-2, 105)
    axA.set_title("A. Polarity contamination curves")
    axA.legend(frameon=False, fontsize=4.3, loc="lower right")

    # Panel B: Small-k KH Power Guide
    curves = [
        ("Rank500_BH_500hits", 0.05, 1.0, C_TEAL, "-", r"R500 $\tau^2$=0.05 $|\beta|$=1.0 ($k^*$=7)"),
        ("Rank500_BH_500hits", 0.25, 1.5, C_BLUE, "-", r"R500 $\tau^2$=0.25 $|\beta|$=1.5 ($k^*$=7)"),
        ("Rank500_BH_500hits", 0.25, 1.0, C_ORANGE, "-", r"R500 $\tau^2$=0.25 $|\beta|$=1.0 ($k^*$=10)"),
        ("Rank1_BH_Bonf", 0.25, 1.5, C_PURPLE, "--", r"R1 $\tau^2$=0.25 $|\beta|$=1.5 ($k^*$=15)"),
        ("Rank1_BH_Bonf", 0.25, 1.0, C_VERM, "--", r"R1 $\tau^2$=0.25 $|\beta|$=1.0 ($k^*$=20)"),
    ]
    for reg, t2, bval, col, ls, lbl in curves:
        sub = pwr[(pwr["threshold_regime"] == reg) & (np.isclose(pwr["tau2"], t2)) & (np.isclose(pwr["beta_true"], bval))].sort_values("k_studies")
        axB.plot(sub["k_studies"], sub["power_kh"], color=col, ls=ls, lw=1.3, label=lbl)
    axB.axhline(0.80, color="#444", ls=":", lw=0.8)
    axB.axvspan(4, 6, color="#E8E8E8", alpha=0.65)
    axB.text(5.0, 0.56, "k=4–6", ha="center", va="center", fontsize=5.1, color="#555", rotation=90)
    axB.set_xlabel("Number of studies (k)")
    axB.set_ylabel("Knapp–Hartung power")
    axB.set_xlim(4, 25)
    axB.set_ylim(-0.02, 1.05)
    axB.set_title("B. Small-k KH power guide")
    axB.legend(frameon=False, fontsize=4.5, loc="lower right", handlelength=1.3)

    # Panel C: SBR Scaling Relation
    x_mid = np.array([5, 15, 25, 35, 45, 55, 65, 75, 85, 92.5, 97.5])
    axC.plot(x_mid, sbr_b["ext222_dir_pct"], "-o", color=C_BLUE, lw=1.5, ms=3.6, label="GSE222529 dir (%)")
    axC.plot(x_mid, sbr_b["ext222_dir_and_fdr05_pct"], "--s", color=C_TEAL, lw=1.15, ms=3.0, label="GSE222529 dir+FDR<0.05")
    axC.plot(x_mid, sbr_b["ext248_dir_pct"], ":^", color=C_GRAY, lw=1.1, ms=2.8, label="GSE248433 mild dir (%)")
    axC.axhline(90, color="#555", ls=":", lw=0.75)
    axC.axvline(97.9, color=C_VERM, ls="--", lw=0.95)
    axC.annotate("Canonical\n(P97.9)", xy=(97.9, 95.2), xytext=(56, 72),
                 fontsize=5.0, fontweight="bold", color=C_VERM,
                 arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.7))
    axC.text(0.03, 0.24, "Multivar. (n=13,176):\nDir ΔAUC=+0.008\nFDR05 ΔAUC=−0.003\nMild β=−0.08 (fails)",
             transform=axC.transAxes, fontsize=4.4, va="bottom", ha="left",
             bbox=dict(boxstyle="round,pad=0.18", fc="#F7F7F7", ec="#CCCCCC", lw=0.5))
    axC.set_xlabel("Soil5 training SBR percentile")
    axC.set_ylabel("External directional concordance (%)")
    axC.set_xlim(0, 102)
    axC.set_ylim(0, 104)
    axC.set_title("C. SBR scaling relation")
    axC.legend(frameon=False, fontsize=4.6, loc="upper left")

    # Panel D: Severity-normalized defense/core ratio across designs
    sev = pd.read_csv(R2_RES / "e9c_severity_normalized_ratio.tsv", sep="\t")
    order_d = ["TM3_GSE181083", "TM3_GSE196602", "TM3_GSE206890",
               "TC2_GSE201379", "TC2_GSE220276", "TM3_pooled", "TC2_pooled"]
    short_d = ["181083\nTM3", "196602\nTM3", "206890\nTM3",
               "201379\nTC2", "220276\nTC2", "TM3\npooled", "TC2\npooled"]
    sv = sev.set_index("design").loc[order_d]
    xd = np.arange(len(order_d))
    wd = 0.36
    axD.bar(xd - wd / 2, sv["mean_beta_soil_exclusive"].abs(), width=wd,
            color=C_TEAL, edgecolor=C_DARK, lw=0.35)
    axD.bar(xd + wd / 2, sv["mean_beta_conserved_up"].abs(), width=wd,
            color=C_BLUE, edgecolor=C_DARK, lw=0.35)
    axD.axvspan(0.5, 1.5, color=C_ORANGE, alpha=0.13, zorder=0)
    axD.set_xticks(xd)
    axD.set_xticklabels(short_d, fontsize=5.0)
    for lbl, xi in zip(axD.get_xticklabels(), xd):
        if xi == 1:
            lbl.set_color(C_VERM); lbl.set_fontweight("bold")
    axD.set_ylim(0, 2.55)
    axD.set_ylabel(r"Mean $|\log_2$FC$|$ (bars)")
    axD.set_title("D. Severity-normalized defense/core ratio")

    axD2 = axD.twinx()
    axD2.plot(xd, sv["severity_normalized_ratio_abs_SE_over_CU"], "-D", color=C_DARK,
              lw=0.9, ms=3.6, mfc="white", mew=0.8, zorder=8)
    for xi, rv in zip(xd, sv["severity_normalized_ratio_abs_SE_over_CU"]):
        axD2.text(xi, rv + 0.07, f"{rv:.2f}", ha="center", va="bottom", fontsize=4.5,
                  color=C_DARK, zorder=10,
                  bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="white", alpha=1.0))
    axD2.set_ylim(0, 2.55)
    axD2.set_ylabel(r"Ratio $|\beta_{SE}|/|\beta_{CU}|$ (diamonds)", fontsize=6.6)
    axD2.spines["top"].set_visible(False)
    axD.text(0.02, 0.97,
             "Green: Soil-Exclusive down; blue: Conserved Core up.\n"
             "Ratio TM3 0.790 vs TC2 0.698; Delta=0.092, 95% CI [0.017, 0.167]; P=0.015.\n"
             "Absolute |beta| inflates ~1.9x; the relative ratio is comparatively conserved.",
             transform=axD.transAxes, fontsize=4.35, va="top", ha="left",
             bbox=dict(boxstyle="round,pad=0.18", fc="#F7F7F7", ec="#CCCCCC", lw=0.5))

    save_both(fig, "Figure 3")


# =============================================================================
# FIGURE 4: Leakage Audit (P0-P3), Additive Variance Anatomy, & Heat Stability
# =============================================================================
def build_fig4():
    df_l = pd.read_csv(REV_DIR / "unconfounded_fixed_k100_leakage.tsv", sep="\t")
    perm = pd.read_csv(V4_RES / "e5f_1000perm_circadian_blocked.tsv", sep="\t")
    vsum = pd.read_csv(V4_RES / "m4_additive_mean_variance_decomp.tsv", sep="\t")
    mp = pd.read_csv(V4_RES / "e5e_matched_p_and_random_controls.tsv", sep="\t")
    chal = pd.read_csv(V4_RES / "e5d_leave_one_study_out_challenge_stability.tsv", sep="\t")

    fig = plt.figure(figsize=(W_IN, 6.1))
    gs = fig.add_gridspec(2, 2, hspace=0.45, wspace=0.38)

    # Panel A: Fixed-p=100 Leakage Audit (P0-P3) + 1,000 circadian permutation null
    axA = fig.add_subplot(gs[0, 0])
    protos = ["L0_Nested_LOSO", "L1_Unsup_Var100", "L1_Sup_PreScreen100", "L2_RandomCV", "L3_DoubleLeak100"]
    plabels = ["P0\nLOSO", "P1-Unsup\nVar100", "P1-Sup\nScreen", "P2\nRandCV", "P3\nDouble"]
    x = np.arange(len(protos))
    w = 0.36
    p5 = perm[perm["arm"] == "Soil5_no134945"].iloc[0]
    s6 = df_l.loc[df_l["cohort"].eq("Soil6_Full")].set_index("protocol").loc[protos]
    s5 = df_l.loc[df_l["cohort"].eq("Soil5_noGSE134945")].set_index("protocol").loc[protos]
    b1 = axA.bar(x - w/2, s6["roc_auc"], yerr=s6["roc_auc_sd"], capsize=2, width=w, color=C_ORANGE, edgecolor=C_DARK, lw=0.35, label="Soil6_AsIs")
    b2 = axA.bar(x + w/2, s5["roc_auc"], yerr=s5["roc_auc_sd"], capsize=2, width=w, color=C_BLUE, edgecolor=C_DARK, lw=0.35, label="Soil5_no134945")
    axA.axhline(float(p5["null_auc_mean"]), color="#555", ls="--", lw=0.85, label="1,000-perm null (p=0.001)")
    for bars, errs in ((b1, s6["roc_auc_sd"].to_numpy()), (b2, s5["roc_auc_sd"].to_numpy())):
        for bar, err in zip(bars, errs):
            h = bar.get_height()
            axA.text(bar.get_x() + bar.get_width()/2, h + err + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=5.2)
    axA.set_xticks(x)
    axA.set_xticklabels(plabels, fontsize=5.8)
    axA.set_ylabel("Study-macro ROC-AUC (p=100)")
    axA.set_ylim(0.38, 1.24)
    axA.set_title("A. Leakage decomposition (P0–P3)")
    axA.legend(frameon=False, fontsize=4.8, loc="upper center", ncol=2, bbox_to_anchor=(0.50, 1.01), handletextpad=0.25, columnspacing=0.6)

    # Panel B: Exact Additive Variance Decomposition
    axB = fig.add_subplot(gs[0, 1])
    order_g = ["All_Expressed_Genes", "Canonical_Markers_6of9", "Pooled_Top100_FStat", "Frozen_Soil_Lasso_6"]
    glbls = ["All genes\n(19,890)", "Canonical\n(6 of 9)", "Pooled\nTop-100 F", "Frozen\nLasso (6)"]
    vs = vsum.set_index("gene_group").loc[order_g]
    ya = np.arange(len(order_g))[::-1]
    p_dr = vs["mean_frac_drought"].to_numpy() * 100.0
    p_st = vs["mean_frac_study"].to_numpy() * 100.0
    p_in = vs["mean_frac_inter"].to_numpy() * 100.0
    p_re = vs["mean_frac_resid"].to_numpy() * 100.0
    axB.barh(ya, p_dr, color=C_BLUE, edgecolor=C_DARK, lw=0.35, height=0.58, label="Drought")
    axB.barh(ya, p_st, left=p_dr, color=C_ORANGE, edgecolor=C_DARK, lw=0.35, height=0.58, label="Study batch")
    axB.barh(ya, p_in, left=p_dr+p_st, color=C_PURPLE, edgecolor=C_DARK, lw=0.35, height=0.58, label="Study×Drought")
    axB.barh(ya, p_re, left=p_dr+p_st+p_in, color="#D0D0D0", edgecolor=C_DARK, lw=0.35, height=0.58, label="Residual")
    for yi, r in zip(ya, vs.itertuples()):
        lbl_p = f"P{r.median_sbr_pct:.1f}\n({r.min_sbr_pct:.0f}–{r.max_sbr_pct:.0f})" if r.Index == "Canonical_Markers_6of9" else f"P{r.median_sbr_pct:.1f}"
        axB.text(101.8, yi, lbl_p, va="center", ha="left", fontsize=4.9, fontweight="bold", color=C_DARK)
    axB.text(101.8, 3.40, "SBR pct", va="bottom", ha="left", fontsize=5.0, fontweight="bold", color="#555")
    axB.set_yticks(ya)
    axB.set_yticklabels(glbls, fontsize=5.8)
    axB.set_xlim(0, 134)
    axB.set_ylim(-0.55, 3.68)
    axB.set_xticks([0, 25, 50, 75, 100])
    axB.set_xlabel("Mean variance share (%)")
    axB.set_title("B. Soil5 additive variance anatomy")
    axB.legend(frameon=False, fontsize=4.9, loc="upper center", ncol=2, bbox_to_anchor=(0.45, -0.18))

    # Panel C: Matched-p Stability vs Random 6-Gene Null
    axC = fig.add_subplot(gs[1, 0])
    m_order = ["Canonical_Markers_6", "DeNovo_Lasso_p6", "DeNovo_Lasso_p9", "DeNovo_Lasso_p20", "DeNovo_Lasso_p100", "Random_6Gene_Null_200x"]
    m_lbls = ["Canon\n(6)", "Lasso\n(6)", "Lasso\n(9)", "Lasso\n(20)", "Lasso\n(100)", "Rand\n(6)"]
    mp_s = mp.set_index("model").loc[m_order]
    xb = np.arange(len(m_order))
    wb = 0.27
    axC.bar(xb - wb, mp_s["loso_auc"], width=wb, color=C_BLUE, edgecolor=C_DARK, lw=0.35, label="Soil5 LOSO AUC")
    axC.bar(xb, mp_s["ext248_auc"], width=wb, color=C_TEAL, edgecolor=C_DARK, lw=0.35, label="GSE248433 AUC")
    axC.bar(xb + wb, mp_s["fold_jaccard"], width=wb, color=C_VERM, edgecolor=C_DARK, lw=0.35, label="Fold Jaccard")
    axC.text(xb[0] + wb, 1.01, "fixed", ha="center", va="bottom", fontsize=4.8, style="italic", color=C_DARK)
    axC.set_xticks(xb)
    axC.set_xticklabels(m_lbls, fontsize=5.6)
    axC.set_ylim(0, 1.16)
    axC.set_ylabel("Score (0–1)")
    axC.set_title("C. Parsimony–stability trade-off")
    axC.legend(frameon=False, fontsize=5.0, loc="upper right")

    # Panel D: 12-Subset 39C Heat Challenge Stability
    axD = fig.add_subplot(gs[1, 1])
    heat_s5 = chal[(chal["challenge"] == "GSE339580_heat") & (chal["train_config"].str.startswith("Soil5_no134"))]
    heat_s6 = chal[(chal["challenge"] == "GSE339580_heat") & (chal["train_config"].str.startswith("Soil6"))]
    all_h = pd.concat([heat_s6, heat_s5], ignore_index=True)
    short_c = [c.replace("Soil6_AsIs", "S6:Full").replace("Soil6_drop_", "S6−").replace("Soil5_no134945", "S5:Full").replace("Soil5_no134_drop_", "S5−")
               for c in all_h["train_config"]]
    yc = np.arange(len(all_h))
    axD.scatter(all_h["KM_AUC"], yc, c=C_BLUE, marker="o", s=24, edgecolor=C_DARK, lw=0.35, label="KnownMarkers (0/3 in 11/12)")
    axD.scatter(all_h["Lasso_AUC"], yc, c=C_VERM, marker="s", s=24, edgecolor=C_DARK, lw=0.35, label="Lasso p=100 (S6:3/3; S5:0/3)")
    for yi, kma, la in zip(yc, all_h["KM_AUC"], all_h["Lasso_AUC"]):
        axD.plot([kma, la], [yi, yi], color="#AAAAAA", lw=0.6, zorder=1)
    axD.set_yticks(yc)
    axD.set_yticklabels(short_c, fontsize=5.2)
    axD.set_xlim(-0.08, 1.08)
    axD.set_xlabel("39°C heat challenge ROC-AUC")
    axD.set_title("D. 12-subset 39°C heat stability")
    axD.legend(frameon=False, fontsize=4.8, loc="upper center", ncol=1, bbox_to_anchor=(0.50, -0.18))

    save_both(fig, "Figure 4")


# =============================================================================
# FIGURE 5: Contrastive Ordinal Rulers (REO-5 vs Soil-REO-5 Pareto Frontier) & Calibration
# =============================================================================
def build_fig5():
    mat_r = pd.read_csv(V5_RES / "e6b_reo5_all18_stress_matrix.tsv", sep="\t").set_index("contrast_id")
    mat_s = pd.read_csv(V5_RES / "e7b_soil_reo5_all18_matrix.tsv", sep="\t").set_index("contrast_id")
    sens = pd.read_csv(REV_DIR / "provenance_tissue_calibration_sensitivity.tsv", sep="\t")
    imb = pd.read_csv(V4_RES / "e2_prevalence_imbalance_stress_test.tsv", sep="\t")

    fig = plt.figure(figsize=(W_IN, 8.55))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.20, 0.92, 0.86], width_ratios=[1.12, 0.98],
                          hspace=0.44, wspace=0.36)

    # Panel A: REO-5 vs Soil-REO-5 Treated Median Δlog2CPM across ALL 18 Contrasts (Pareto Frontier!)
    axA = fig.add_subplot(gs[0, :])
    order_c = [
        "GSE196602", "GSE201379", "GSE222529", "GSE181083", "GSE220276", "GSE206890",
        "GSE248433", "GSE134945",
        "GSE220276_Bulk3", "GSE225062", "GSE236189", "GSE135607",
        "GSE339580_salt", "GSE306047", "GSE339443", "GSE60870", "GSE311803", "GSE339580_heat",
    ]
    short_x = [
        "196602\nSoil", "201379\nSoil", "222529\nExtSoil", "181083\nSoil", "220276\nBulk1", "206890\nSoil",
        "248433\nMild", "134945\nInvert",
        "Bulk3\nPlate", "225062\nABA4h", "236189\nABA4h*", "135607\nABA3h",
        "339580\nNaCl", "306047\nManSd", "339443\nMan7d", "60870\nMan25", "311803\n31°C", "339580\n39°C",
    ]
    x = np.arange(len(order_c))
    w = 0.37
    v_reo = [float(mat_r.loc[c, "treated_med_dlog2"]) for c in order_c]
    v_sreo = [float(mat_s.loc[c, "t_med_delta"]) for c in order_c]
    p_reo = [float(mat_r.loc[c, "treated_call_pos_rate"]) for c in order_c]
    p_sreo = [float(mat_s.loc[c, "t_pos_rate"]) for c in order_c]

    axA.bar(x - w/2, v_reo, width=w, color=C_BLUE, edgecolor=C_DARK, lw=0.35, label="REO-5 (Heat-excl.; LOSO AUC=0.992, BAcc=0.921)")
    axA.bar(x + w/2, v_sreo, width=w, color=C_TEAL, edgecolor=C_DARK, lw=0.35, label="Soil-REO-5 (Heat+ABA-excl., WSD1>EXO; LOSO AUC=1.000, BAcc=0.900)")
    axA.axhline(0, color=C_DARK, lw=0.8)
    # Vertical group separators
    for sep_x in [5.5, 7.5, 8.5, 11.5]:
        axA.axvline(sep_x, color="#BBBBBB", ls=":", lw=0.7)
    # Highlight unseen 4-h ABA GSE236189 & unseen soil GSE222529!
    axA.axvspan(9.55, 10.45, color=C_ORANGE, alpha=0.14, zorder=0)
    axA.axvspan(1.55, 2.45, color=C_SKY, alpha=0.14, zorder=0)
    axA.annotate("Unseen 4-h ABA:\nREO-5 100% →\nSoil-REO-5 0%", xy=(10.18, -2.35), xytext=(11.9, -5.7),
                 fontsize=5.2, fontweight="bold", color=C_VERM,
                 arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.75))
    axA.annotate("Soil-vs-ABA trade-off:\nExt. GSE222529\nAUC=1.00 both;\n100% vs 33% @≥3/5", xy=(2.18, -0.89), xytext=(2.7, -5.8),
                 fontsize=5.0, fontweight="bold", color=C_BLUE,
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.7))

    for xi, vr, pr, vs, ps in zip(x, v_reo, p_reo, v_sreo, p_sreo):
        if pr >= 0.99:
            axA.plot(xi - w/2, max(vr, 0) + 0.24, marker="o", ms=3.4, color=C_BLUE, markeredgecolor=C_DARK, markeredgewidth=0.35)
        if ps >= 0.99:
            axA.plot(xi + w/2, max(vs, 0) + 0.24, marker="o", ms=3.4, color=C_TEAL, markeredgecolor=C_DARK, markeredgewidth=0.35)

    axA.set_xticks(x)
    axA.set_xticklabels(short_x, fontsize=5.1)
    axA.set_ylim(-6.8, 4.9)
    axA.set_ylabel(r"Treated median $\Delta\log_2$CPM ($\approx -\Delta$Ct)")
    axA.set_title("A. Contrastive ordinal rulers across 18 contrasts (dot = 100% treated positive at ≥3/5; *unseen 4-h ABA)")
    axA.legend(frameon=False, fontsize=5.3, loc="upper right")

    # Panel B: Mild GSE248433 Boundary (adding Soil-REO-5 AUC=0.806 vs REO-5 AUC=0.500!)
    axB = fig.add_subplot(gs[1, 0])
    models = ["Known\nMarkers", "Frozen\nLasso", "Rank_RF", "REO-5\n(N=1)", "Soil-REO-5\n(N=1)"]
    raw_vals = [
        sens.loc[(sens["scenario"] == "Soil6_Full_KnownMarkers") & (sens["contrast_id"] == "GSE248433"), "bacc_05"].iloc[0],
        sens.loc[(sens["scenario"] == "Soil6_Full") & (sens["contrast_id"] == "GSE248433"), "bacc_05"].iloc[0],
        sens.loc[(sens["scenario"] == "Soil6_Full_RankRF") & (sens["contrast_id"] == "GSE248433"), "bacc_05"].iloc[0],
        float(mat_r.loc["GSE248433", "bacc_05"]),
        float(mat_s.loc["GSE248433", "bacc"]),
    ]
    cal_vals = [
        sens.loc[(sens["scenario"] == "Soil6_Full_KnownMarkers") & (sens["contrast_id"] == "GSE248433"), "bacc_labelfree_median_cal"].iloc[0],
        sens.loc[(sens["scenario"] == "Soil6_Full") & (sens["contrast_id"] == "GSE248433"), "bacc_labelfree_median_cal"].iloc[0],
        sens.loc[(sens["scenario"] == "Soil6_Full_RankRF") & (sens["contrast_id"] == "GSE248433"), "bacc_labelfree_median_cal"].iloc[0],
        0.0, 0.0,
    ]
    auc_vals = [
        sens.loc[(sens["scenario"] == "Soil6_Full_KnownMarkers") & (sens["contrast_id"] == "GSE248433"), "roc_auc"].iloc[0],
        sens.loc[(sens["scenario"] == "Soil6_Full") & (sens["contrast_id"] == "GSE248433"), "roc_auc"].iloc[0],
        sens.loc[(sens["scenario"] == "Soil6_Full_RankRF") & (sens["contrast_id"] == "GSE248433"), "roc_auc"].iloc[0],
        float(mat_r.loc["GSE248433", "roc_auc"]),
        float(mat_s.loc["GSE248433", "auc"]),
    ]
    xb = np.arange(len(models))
    wb = 0.25
    b1 = axB.bar(xb - wb, auc_vals, width=wb, color=C_BLUE, edgecolor=C_DARK, lw=0.35, label="ROC-AUC")
    b2 = axB.bar(xb, raw_vals, width=wb, color=C_ORANGE, edgecolor=C_DARK, lw=0.35, label="Raw BAcc")
    b3 = axB.bar(xb[:3] + wb, cal_vals[:3], width=wb, color=C_TEAL, edgecolor=C_DARK, lw=0.35, label="LF-MedCal BAcc")
    for xi, av in zip(xb, auc_vals):
        axB.text(xi - wb, av + 0.02, f"{av:.2f}", ha="center", va="bottom", fontsize=4.8, color=C_DARK)
    axB.text(xb[4] + 0.05, raw_vals[4] + 0.02, "0% sens\n(0% FPR)", ha="left", va="bottom", fontsize=4.2, color=C_VERM, fontweight="bold")
    axB.text(xb[3] + 0.04, raw_vals[3] + 0.02, "33% sens\n(50% FPR)", ha="left", va="bottom", fontsize=4.1, color=C_DARK)
    axB.set_xticks(xb)
    axB.set_xticklabels(models, fontsize=5.5)
    axB.set_ylim(0, 1.18)
    axB.set_ylabel("GSE248433 (mild, 34 DEGs)")
    axB.set_title("B. Mild-drought ranking vs. threshold boundary")
    axB.legend(frameon=False, fontsize=5.0, loc="upper right", ncol=3, handletextpad=0.25, columnspacing=0.45)

    # Panel C: Prevalence-Imbalance Stress Test
    axC = fig.add_subplot(gs[1, 1])
    sub_imb = imb[imb["cohort"] == "Pooled_External_Soil_n18"]
    for mname, lbl, col, mk, ls in [
        ("KnownMarkers_LFMedCal", "LF-MedCal (batch)", C_VERM, "o", "-"),
        ("kTSP_15_SingleSample", "k-TSP-15 (N=1)", C_BLUE, "s", "-"),
        ("cCDRI_SingleSample", "cCDRI (N=1)", C_TEAL, "^", "--"),
        ("KnownMarkers_Raw05", "Raw p=0.5", C_GRAY, "d", ":"),
    ]:
        blk = sub_imb[sub_imb["model"] == mname].sort_values("drought_prevalence")
        axC.plot(blk["drought_prevalence"] * 100, blk["bacc_mean"], color=col, marker=mk, ms=3.4, ls=ls, lw=1.35, label=lbl)
    axC.axvline(50, color="#666", ls=":", lw=0.7)
    axC.text(0.03, 0.04, "GSE248433-only:\nLF-MedCal 0.800–1.000\nk-TSP / cCDRI 0.500",
             transform=axC.transAxes, fontsize=4.8, va="bottom", ha="left",
             bbox=dict(boxstyle="round,pad=0.2", fc="#F7F7F7", ec="#CCCCCC", lw=0.5))
    axC.set_xlabel("Target drought prevalence (%)")
    axC.set_ylabel("Balanced accuracy")
    axC.set_xlim(10, 90)
    axC.set_ylim(0.55, 0.85)
    axC.set_title("C. Prevalence-imbalance test (n = 18)")
    axC.legend(frameon=False, fontsize=5.0, loc="upper right")

    # Panel D: TRUE out-of-sample TM3-Soil-REO-5 and GSE248433 AUC reconciliation
    axD = fig.add_subplot(gs[2, :])
    ext = pd.read_csv(R2_RES / "e9c_tm3_trained_reo_external.tsv", sep="\t")
    ext = ext[(ext["panel"] == "TM3-Soil-REO-5") & (ext["contrast_id"] != "POOLED")]
    cohorts = ["GSE201379", "GSE220276", "GSE222529", "GSE248433", "GSE236189"]
    labels = ["GSE201379\nTC2 (unseen)", "GSE220276\nTC2 (unseen)", "GSE222529\nsoil (unseen)",
              "GSE248433\nmild (unseen)",
              "GSE236189\n4-h ABA (unseen)\n0/3 treated (0/6 total) calls"]
    es = ext.set_index("contrast_id").loc[cohorts]
    xo = np.arange(len(cohorts))
    wo = 0.26
    axD.bar(xo - wo, es["auc_vote_fraction"], width=wo, color=C_BLUE,
            edgecolor=C_DARK, lw=0.35, label="ROC-AUC (vote fraction)")
    axD.bar(xo, es["sensitivity_at_ge3of5"], width=wo, color=C_TEAL,
            edgecolor=C_DARK, lw=0.35, label="Sensitivity at >=3/5")
    axD.bar(xo + wo, es["specificity_at_ge3of5"], width=wo, color=C_ORANGE,
            edgecolor=C_DARK, lw=0.35, label="Specificity at >=3/5")
    for xi, r in zip(xo, es.itertuples()):
        axD.text(xi - wo, r.auc_vote_fraction + 0.02, f"{r.auc_vote_fraction:.2f}",
                 ha="center", va="bottom", fontsize=4.5)
    axD.set_xticks(xo)
    axD.set_xticklabels(labels, fontsize=5.3)
    axD.set_ylim(0, 1.28)
    axD.set_ylabel("Score (0-1)")
    axD.set_title("D. TRUE out-of-sample TM3-Soil-REO-5 (trained on 3 TM3 cohorts only)")
    axD.legend(frameon=False, fontsize=5.0, loc="upper right", ncol=3, handletextpad=0.25, columnspacing=0.5)
    axD.text(0.015, -0.30,
             "GSE248433 frozen Soil-REO-5 estimands: discrete 0-5/5 vote AUC = 0.750; "
             "tie-broken hybrid (5 x vote + 0.01 x median Delta) AUC = 0.806; pure median-Delta AUC = 0.556.",
             transform=axD.transAxes, fontsize=4.5, va="top", ha="left")

    save_both(fig, "Figure 5")


def main():
    build_fig1()
    build_fig2()
    build_fig3()
    build_fig4()
    build_fig5()
    print(f"Generated all 5 PPL-compliant 165-mm 600-DPI figures (PDF + PNG) in {FIG_DIR}")


if __name__ == "__main__":
    main()
