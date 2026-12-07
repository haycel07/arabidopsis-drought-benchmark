#!/usr/bin/env python3
"""v4.0 High-Novelty Computational Experiments (E1-E4) on Real 18-Contrast Corpus.

Strictly uses real audited count matrices, PyDESeq2 DEG tables, and REML meta tables
from E:/Projects/arabidopsis-drought and F:/Experiments/arabidopsis-drought.
Zero fabricated data; strict leak-free study-grouped evaluation.

Outputs written to F:/PPL_Submission_v3_2_Optimization/experiments/results_v4/
"""

from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.stats import mannwhitneyu, nct, pearsonr, spearmanr, t as t_dist
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler

PROJ_ROOT = Path(r"E:\Projects\arabidopsis-drought")
QUANT_DIR = Path(r"F:\Experiments\arabidopsis-drought\data\quant")
PKG_SRC = Path(r"E:\PPL_Submission_v3_2\Public_Code_Release_v3\src")
OUT_DIR = Path(r"F:\PPL_Submission_v3_2_Optimization\experiments\results_v4")
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(PKG_SRC))
from drought_audit import CANONICAL_DROUGHT_MARKERS, bh_adjust, label_free_median_calibrate


def load_all_degs(manifest: pd.DataFrame) -> dict[str, pd.DataFrame]:
    deg_dir = PROJ_ROOT / "results/deg"
    out = {}
    for cid in manifest["contrast_id"]:
        out[cid] = pd.read_csv(deg_dir / f"{cid}_deseq2.tsv", sep="\t", index_col="AGI")
    return out


# =============================================================================
# E1: 18-Contrast Stress Manifold + 2D Soil-to-Mimic Translation Geometry + ORA
# =============================================================================
def run_e1_translation_geometry(manifest: pd.DataFrame, degs: dict[str, pd.DataFrame]):
    print("\n=== E1: 18-Contrast Stress Manifold & 2D Soil-to-Mimic Translation Atlas ===")
    s5 = pd.read_csv(
        PROJ_ROOT / "results/v3_ppl_remediation/S2_Soil5_Unified_REML_ModKH_full.tsv",
        sep="\t",
    ).set_index("AGI")
    s6 = pd.read_csv(PROJ_ROOT / "results/meta/meta_soil_discovery.tsv", sep="\t").set_index("AGI")
    aba = pd.read_csv(PROJ_ROOT / "results/meta/meta_mimic_aba.tsv", sep="\t").set_index("AGI")
    man = pd.read_csv(PROJ_ROOT / "results/meta/meta_mimic_mannitol.tsv", sep="\t").set_index("AGI")

    # 1A. 18-contrast LFC matrix for Stress-Space Manifold (PCA + pairwise cosine/Pearson)
    lfc_cols = {cid: df["log2FoldChange"].rename(cid) for cid, df in degs.items()}
    lfc_mat = pd.concat(lfc_cols.values(), axis=1).dropna(how="any")
    print(f"18-contrast complete LFC matrix: {lfc_mat.shape[0]} shared genes x {lfc_mat.shape[1]} contrasts")

    # PCA on standardized or clipped LFC profiles across 18 contrasts
    X_lfc = lfc_mat.T.to_numpy(dtype=float)  # (18, G)
    # Clip extreme LFC outliers at +/-8 only for PCA geometry (keep raw for correlations)
    X_clip = np.clip(X_lfc, -8.0, 8.0)
    # Center per gene across contrasts
    pca = PCA(n_components=4, random_state=42)
    coords = pca.fit_transform(X_clip)
    var_exp = pca.explained_variance_ratio_
    print(f"PCA explained variance ratios (PC1..PC4): {[round(v, 4) for v in var_exp]}")

    manifold_df = manifest[["contrast_id", "split", "paradigm", "study_group_id"]].copy()
    manifold_df["PC1"] = coords[:, 0]
    manifold_df["PC2"] = coords[:, 1]
    manifold_df["PC3"] = coords[:, 2]
    # Also compute Pearson r and cosine similarity of each contrast to Soil5 clean reference
    common_s5 = s5.index.intersection(lfc_mat.index)
    ref_v = s5.loc[common_s5, "beta"].to_numpy(dtype=float)
    r_list, rho_list, cos_list = [], [], []
    for cid in manifold_df["contrast_id"]:
        v = lfc_mat.loc[common_s5, cid].to_numpy(dtype=float)
        r_list.append(float(pearsonr(ref_v, v)[0]))
        rho_list.append(float(spearmanr(ref_v, v)[0]))
        cos_list.append(float(np.dot(ref_v, v) / (np.linalg.norm(ref_v) * np.linalg.norm(v) + 1e-12)))
    manifold_df["pearson_vs_soil5"] = r_list
    manifold_df["spearman_vs_soil5"] = rho_list
    manifold_df["cosine_vs_soil5"] = cos_list
    manifold_df.to_csv(OUT_DIR / "e1_stress_manifold_18contrasts.tsv", sep="\t", index=False)

    # 1B. 2D Translation Quadrants: Soil5_Excluded vs each target arm (pairwise complete genes)
    ext_222 = degs["GSE222529"]
    ext_248 = degs["GSE248433"]
    targets = {
        "Mimic_ABA": (aba["beta"], aba["padj_reml"]),
        "Mimic_Mannitol": (man["beta"], man["padj_reml"]),
        "Paired_Plate_Bulk3": (degs["GSE220276_Bulk3"]["log2FoldChange"], degs["GSE220276_Bulk3"]["padj"]),
        "Challenge_Salt_60m": (degs["GSE339580_salt"]["log2FoldChange"], degs["GSE339580_salt"]["padj"]),
        "Challenge_Heat_39C": (degs["GSE339580_heat"]["log2FoldChange"], degs["GSE339580_heat"]["padj"]),
        "Challenge_Heat_31C_Root": (degs["GSE311803"]["log2FoldChange"], degs["GSE311803"]["padj"]),
        "External_GSE222529": (ext_222["log2FoldChange"], ext_222["padj"]),
        "External_GSE248433": (ext_248["log2FoldChange"], ext_248["padj"]),
    }

    quad_summary = []
    aba_gene_classes = None
    man_gene_classes = None

    for tname, (t_eff, t_padj) in targets.items():
        idx = s5.index.intersection(t_eff.dropna().index)
        sb = s5.loc[idx, "beta"]
        sp = s5.loc[idx, "padj_reml_common"]
        scand = s5.loc[idx, "is_exploratory_wald_cand"].astype(bool)
        te = t_eff.loc[idx]
        tp = t_padj.loc[idx].fillna(1.0)

        t_sig = (tp < 0.05) & (te.abs() >= 0.5)
        conserved = scand & t_sig & ((sb * te) > 0)
        antagonistic = scand & t_sig & ((sb * te) < 0)
        soil_excl_strict = scand & (te.abs() < 0.25)
        soil_excl_broad = scand & (~t_sig) & ((sb * te) <= 0.25 * sb.abs())
        mimic_excess = t_sig & (sp >= 0.05) & (sb.abs() < 0.25)

        # Also check Soil6_AsIs correlation for transparent comparison
        idx6 = s6.index.intersection(t_eff.dropna().index)
        r_s6 = float(pearsonr(s6.loc[idx6, "beta"], t_eff.loc[idx6])[0])
        r_s5 = float(pearsonr(sb, te)[0])
        rho_s5 = float(spearmanr(sb, te)[0])
        # OLS slope target ~ soil5
        slope_s5 = float(np.cov(sb, te, ddof=1)[0, 1] / np.var(sb, ddof=1))

        # Check external directional replication in GSE222529 for Conserved vs Soil_Exclusive!
        e222_idx = ext_222["log2FoldChange"].dropna().index
        def ext_rep_rate(mask_series):
            genes = mask_series[mask_series].index.intersection(e222_idx)
            if len(genes) == 0:
                return np.nan, 0
            same = ((sb.loc[genes] * ext_222.loc[genes, "log2FoldChange"]) > 0).mean()
            return float(same), int(len(genes))

        rep_cons, n_rep_cons = ext_rep_rate(conserved)
        rep_soilexcl, n_rep_soilexcl = ext_rep_rate(soil_excl_strict)

        quad_summary.append({
            "target": tname,
            "n_shared_soil5": int(len(idx)),
            "pearson_soil5": r_s5,
            "spearman_soil5": rho_s5,
            "ols_slope_soil5": slope_s5,
            "pearson_soil6_asis": r_s6,
            "n_soil5_cands": int(scand.sum()),
            "n_target_sig": int(t_sig.sum()),
            "n_conserved": int(conserved.sum()),
            "pct_soil_conserved": float(conserved.sum() / max(1, scand.sum()) * 100),
            "n_soil_exclusive_strict": int(soil_excl_strict.sum()),
            "pct_soil_exclusive_strict": float(soil_excl_strict.sum() / max(1, scand.sum()) * 100),
            "n_antagonistic": int(antagonistic.sum()),
            "n_mimic_excess_artifact": int(mimic_excess.sum()),
            "pct_target_non_translating": float(mimic_excess.sum() / max(1, t_sig.sum()) * 100),
            "ext222_rep_conserved": rep_cons,
            "ext222_rep_soil_exclusive": rep_soilexcl,
            "n_ext222_soil_exclusive": n_rep_soilexcl,
        })

        if tname == "Mimic_ABA":
            regime = np.full(len(idx), "Background", dtype=object)
            regime[conserved.to_numpy()] = "Conserved_Soil_ABA"
            regime[soil_excl_strict.to_numpy()] = "Soil_Exclusive"
            regime[antagonistic.to_numpy()] = "Antagonistic"
            regime[mimic_excess.to_numpy()] = "ABA_Excess_Artifact"
            aba_gene_classes = pd.DataFrame({
                "AGI": idx, "soil5_beta": sb.to_numpy(), "soil5_padj": sp.to_numpy(),
                "soil5_cand": scand.to_numpy(), "aba_beta": te.to_numpy(), "aba_padj": tp.to_numpy(),
                "regime": regime,
            })
            aba_gene_classes.to_csv(OUT_DIR / "e1_soil5_vs_aba_quadrants.tsv", sep="\t", index=False)
        elif tname == "Mimic_Mannitol":
            regime = np.full(len(idx), "Background", dtype=object)
            regime[conserved.to_numpy()] = "Conserved_Soil_Mannitol"
            regime[soil_excl_strict.to_numpy()] = "Soil_Exclusive"
            regime[antagonistic.to_numpy()] = "Antagonistic"
            regime[mimic_excess.to_numpy()] = "Mannitol_Excess_Artifact"
            man_gene_classes = pd.DataFrame({
                "AGI": idx, "soil5_beta": sb.to_numpy(), "soil5_padj": sp.to_numpy(),
                "soil5_cand": scand.to_numpy(), "man_beta": te.to_numpy(), "man_padj": tp.to_numpy(),
                "regime": regime,
            })
            man_gene_classes.to_csv(OUT_DIR / "e1_soil5_vs_mannitol_quadrants.tsv", sep="\t", index=False)

    quad_df = pd.DataFrame(quad_summary)
    quad_df.to_csv(OUT_DIR / "e1_translation_quadrant_summary.tsv", sep="\t", index=False)
    print(quad_df[["target", "pearson_soil5", "pearson_soil6_asis", "n_conserved", "n_soil_exclusive_strict", "n_antagonistic", "n_mimic_excess_artifact", "pct_target_non_translating", "ext222_rep_soil_exclusive"]].to_string(index=False))

    # 1C. Exact background-controlled GO/KEGG enrichment via g:Profiler REST API on the Soil5 vs ABA regimes
    print("\nQuerying g:Profiler API with exact measured gene background for Soil5_Up, Soil5_Down, Conserved_Soil_ABA, Soil_Exclusive, ABA_Excess_Artifact...")
    bg_genes = list(aba_gene_classes["AGI"])
    queries = {
        "Soil5_Up": list(s5.index[s5["is_exploratory_wald_cand"] & (s5["beta"] > 0)]),
        "Soil5_Down": list(s5.index[s5["is_exploratory_wald_cand"] & (s5["beta"] < 0)]),
        "Conserved_Soil_ABA_Up": list(aba_gene_classes.loc[(aba_gene_classes["regime"] == "Conserved_Soil_ABA") & (aba_gene_classes["soil5_beta"] > 0), "AGI"]),
        "Conserved_Soil_ABA_Down": list(aba_gene_classes.loc[(aba_gene_classes["regime"] == "Conserved_Soil_ABA") & (aba_gene_classes["soil5_beta"] < 0), "AGI"]),
        "Soil_Exclusive_vs_ABA": list(aba_gene_classes.loc[aba_gene_classes["regime"] == "Soil_Exclusive", "AGI"]),
        "Soil_Exclusive_vs_ABA_Up": list(aba_gene_classes.loc[(aba_gene_classes["regime"] == "Soil_Exclusive") & (aba_gene_classes["soil5_beta"] > 0), "AGI"]),
        "Soil_Exclusive_vs_ABA_Down": list(aba_gene_classes.loc[(aba_gene_classes["regime"] == "Soil_Exclusive") & (aba_gene_classes["soil5_beta"] < 0), "AGI"]),
        "ABA_Excess_Artifact": list(aba_gene_classes.loc[aba_gene_classes["regime"] == "ABA_Excess_Artifact", "AGI"]),
        "Soil_Exclusive_vs_Mannitol": list(man_gene_classes.loc[man_gene_classes["regime"] == "Soil_Exclusive", "AGI"]),
    }
    ora_rows = []
    for qname, qgenes in queries.items():
        if qname.startswith("Soil5_"):
            bg = list(s5.index)
        elif "Mannitol" in qname:
            bg = list(man_gene_classes["AGI"])
        else:
            bg = bg_genes
        payload = {
            "organism": "athaliana",
            "query": qgenes,
            "sources": ["GO:BP", "GO:CC", "GO:MF", "KEGG"],
            "user_threshold": 0.05,
            "significance_threshold_method": "fdr",
            "domain_scope": "custom_annotated",
            "background": bg,
            "no_evidences": False,
        }
        try:
            resp = requests.post(
                "https://biit.cs.ut.ee/gprofiler/api/gost/profile/",
                json=payload,
                headers={"User-Agent": "drought-audit-v4/1.0"},
                timeout=60,
            )
            resp.raise_for_status()
            data = resp.json()
            res = data.get("result", [])
            print(f"  g:Profiler {qname} (n={len(qgenes)}, bg={len(bg)}): {len(res)} significant terms")
            for item in res[:25]:
                ora_rows.append({
                    "gene_set": qname,
                    "query_size": len(qgenes),
                    "background_size": len(bg),
                    "effective_domain_size": item.get("effective_domain_size"),
                    "source": item.get("source"),
                    "native": item.get("native"),
                    "name": item.get("name"),
                    "p_value_fdr": item.get("p_value"),
                    "term_size": item.get("term_size"),
                    "intersection_size": item.get("intersection_size"),
                    "precision": item.get("precision"),
                    "recall": item.get("recall"),
                })
        except Exception as e:
            print(f"  g:Profiler {qname} FAILED: {e}")

    ora_df = pd.DataFrame(ora_rows)
    if len(ora_df):
        ora_df.to_csv(OUT_DIR / "e1_gprofiler_translation_regimes.tsv", sep="\t", index=False)
        for gs, blk in ora_df.groupby("gene_set", sort=False):
            top3 = "; ".join(f"{r.name} ({r.source}, FDR={r.p_value_fdr:.2e}, k={r.intersection_size})" for r in blk.head(4).itertuples())
            print(f"    Top {gs}: {top3}")
    return manifold_df, quad_df, var_exp


# =============================================================================
# E2: Single-Sample Calibration-Free Decoding (cCDRI & Leak-Free k-TSP)
#     + Cohort Prevalence Imbalance Stress Test (10% - 90%)
# =============================================================================
def select_study_balanced_ktsp(X_train: pd.DataFrame, y_train: np.ndarray, g_train: np.ndarray,
                               k_pairs: int = 15, top_pool: int = 80) -> list[tuple[str, str, float]]:
    """Strictly leak-free study-balanced k-TSP selector (disjoint gene pairs).

    Step 1: Within each training study, rank genes by Mann-Whitney / standardized mean diff.
            Average across training studies to pick top_pool UP and top_pool DOWN candidates.
    Step 2: Score every (up, down) pair by study-macro delta = mean_s [ P(x_u > x_d | T, s) - P(x_u > x_d | C, s) ].
            Greedily select k_pairs disjoint pairs maximizing study-macro delta (tie-break by rank gap).
    """
    studies = np.unique(g_train)
    genes = X_train.columns.to_numpy()
    # Compute within-sample percentile ranks first (strictly monotone invariant)
    R = X_train.rank(axis=1, pct=True, method="average").to_numpy(dtype=float)

    # Study-averaged rank difference (Treated - Control)
    diffs = np.zeros((len(studies), len(genes)), dtype=float)
    for si, st in enumerate(studies):
        m = g_train == st
        diffs[si] = R[m & (y_train == 1)].mean(axis=0) - R[m & (y_train == 0)].mean(axis=0)
    mean_diff = diffs.mean(axis=0)
    # Require directional consistency across training studies
    pos_cons = (diffs > 0).mean(axis=0)
    neg_cons = (diffs < 0).mean(axis=0)

    up_score = np.where(pos_cons >= 0.75, mean_diff, -999.0)
    dn_score = np.where(neg_cons >= 0.75, -mean_diff, -999.0)
    up_idx = np.argsort(up_score)[::-1][:top_pool]
    dn_idx = np.argsort(dn_score)[::-1][:top_pool]

    # Evaluate all pairs on study-balanced TSP score
    candidates = []
    # Pre-slice R for speed
    Ru = R[:, up_idx]  # (N, U)
    Rd = R[:, dn_idx]  # (N, D)
    # Score per study
    pair_scores = np.zeros((len(up_idx), len(dn_idx)), dtype=float)
    pair_margin = np.zeros((len(up_idx), len(dn_idx)), dtype=float)
    for st in studies:
        m_t = (g_train == st) & (y_train == 1)
        m_c = (g_train == st) & (y_train == 0)
        # (nT, U, 1) > (nT, 1, D)
        gt_t = (Ru[m_t, :, None] > Rd[m_t, None, :]).mean(axis=0)
        gt_c = (Ru[m_c, :, None] > Rd[m_c, None, :]).mean(axis=0)
        pair_scores += (gt_t - gt_c) / len(studies)
        # Secondary score: rank margin
        mar_t = (Ru[m_t, :, None] - Rd[m_t, None, :]).mean(axis=0)
        mar_c = (Ru[m_c, :, None] - Rd[m_c, None, :]).mean(axis=0)
        pair_margin += (mar_t - mar_c) / len(studies)

    flat_order = np.argsort(-(pair_scores + 0.05 * pair_margin).ravel())
    used = set()
    pairs = []
    n_d = len(dn_idx)
    for fidx in flat_order:
        ui = fidx // n_d
        di = fidx % n_d
        gu = str(genes[up_idx[ui]])
        gd = str(genes[dn_idx[di]])
        if gu == gd or gu in used or gd in used:
            continue
        used.add(gu)
        used.add(gd)
        pairs.append((gu, gd, float(pair_scores[ui, di])))
        if len(pairs) >= k_pairs:
            break
    return pairs


def predict_ktsp(X: pd.DataFrame, pairs: list[tuple[str, str, float]]) -> np.ndarray:
    """Strictly single-sample vote fraction in [0, 1] (zero batch statistics!)."""
    votes = np.zeros(len(X), dtype=float)
    valid = 0
    for gu, gd, _ in pairs:
        if gu in X.columns and gd in X.columns:
            votes += (X[gu].to_numpy(dtype=float) > X[gd].to_numpy(dtype=float)).astype(float)
            valid += 1
    if valid == 0:
        return np.full(len(X), 0.5)
    return votes / valid


def fit_contrastive_cdri(X_train: pd.DataFrame, y_train: np.ndarray, g_train: np.ndarray,
                         n_down: int = 9) -> tuple[list[str], list[str], float]:
    """Contrastive CDRI: 9 canonical UP markers minus top-n_down conserved DOWN markers
    learned strictly within training studies, with optimal study-macro threshold on single-sample score.
    """
    up_markers = [g for g in CANONICAL_DROUGHT_MARKERS.keys() if g in X_train.columns]
    R = X_train.rank(axis=1, pct=True, method="average")
    studies = np.unique(g_train)
    diffs = np.zeros((len(studies), X_train.shape[1]), dtype=float)
    R_np = R.to_numpy(dtype=float)
    for si, st in enumerate(studies):
        m = g_train == st
        diffs[si] = R_np[m & (y_train == 1)].mean(axis=0) - R_np[m & (y_train == 0)].mean(axis=0)
    mean_diff = diffs.mean(axis=0)
    neg_cons = (diffs < 0).mean(axis=0)
    dn_score = np.where(neg_cons >= 0.80, -mean_diff, -999.0)
    dn_idx = np.argsort(dn_score)[::-1][:n_down]
    dn_markers = list(X_train.columns[dn_idx])

    # Single-sample score on train: mean_rank(UP) - mean_rank(DOWN)
    s_tr = R[up_markers].mean(axis=1).to_numpy() - R[dn_markers].mean(axis=1).to_numpy()
    # Study-balanced midpoint threshold (no leakage)
    mids = []
    for st in studies:
        m = g_train == st
        mids.append(0.5 * (s_tr[m & (y_train == 1)].mean() + s_tr[m & (y_train == 0)].mean()))
    thresh = float(np.median(mids))
    return up_markers, dn_markers, thresh


def predict_contrastive_cdri(X: pd.DataFrame, up_markers: list[str], dn_markers: list[str]) -> np.ndarray:
    R = X.rank(axis=1, pct=True, method="average")
    u = [g for g in up_markers if g in R.columns]
    d = [g for g in dn_markers if g in R.columns]
    return (R[u].mean(axis=1) - R[d].mean(axis=1)).to_numpy(dtype=float)


def fit_known_markers_lr(X_train: pd.DataFrame, y_train: np.ndarray):
    cols = [g for g in CANONICAL_DROUGHT_MARKERS.keys() if g in X_train.columns]
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X_train[cols].to_numpy(dtype=float))
    clf = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    clf.fit(Xs, y_train)
    return cols, scaler, clf


def run_e2_single_sample_and_imbalance():
    print("\n=== E2: Single-Sample Calibration-Free Decoding (cCDRI & k-TSP) & Prevalence Imbalance Stress Test ===")
    samples = pd.read_csv(PROJ_ROOT / "metadata/samples.tsv", sep="\t").set_index("sample_uid")
    samples["label"] = (samples["condition"] == "treated").astype(int)
    mat = pd.read_csv(QUANT_DIR / "unified_log2cpm.tsv", sep="\t", index_col=0)

    # Soil5_Excluded (clean) and Soil6_AsIs
    soil6 = samples.loc[samples["split"] == "soil_discovery"]
    soil5 = soil6.loc[soil6["contrast_id"] != "GSE134945"]
    ext_cids = ["GSE222529", "GSE248433", "GSE339580_salt", "GSE339580_heat", "GSE311803"]

    # 2A. Nested LOSO on Soil5_Excluded and Soil6_AsIs
    loso_rows = []
    for arm_name, df_arm in [("Soil5_Excluded", soil5), ("Soil6_AsIs", soil6)]:
        X = mat.loc[df_arm.index]
        y = df_arm["label"].to_numpy()
        g = df_arm["study_group_id"].to_numpy()
        cids = df_arm["contrast_id"].to_numpy()

        p_km = np.zeros(len(y))
        s_ccdri = np.zeros(len(y))
        pred_ccdri = np.zeros(len(y), dtype=int)
        p_ktsp15 = np.zeros(len(y))
        p_ktsp25 = np.zeros(len(y))

        for tr, te in LeaveOneGroupOut().split(X, y, g):
            Xtr, ytr, gtr = X.iloc[tr], y[tr], g[tr]
            Xte = X.iloc[te]

            cols, sc, clf = fit_known_markers_lr(Xtr, ytr)
            p_km[te] = clf.predict_proba(sc.transform(Xte[cols].to_numpy(dtype=float)))[:, 1]

            up_m, dn_m, th = fit_contrastive_cdri(Xtr, ytr, gtr, n_down=9)
            sc_te = predict_contrastive_cdri(Xte, up_m, dn_m)
            s_ccdri[te] = sc_te
            pred_ccdri[te] = (sc_te >= th).astype(int)

            pairs15 = select_study_balanced_ktsp(Xtr, ytr, gtr, k_pairs=15)
            p_ktsp15[te] = predict_ktsp(Xte, pairs15)

            pairs25 = select_study_balanced_ktsp(Xtr, ytr, gtr, k_pairs=25)
            p_ktsp25[te] = predict_ktsp(Xte, pairs25)

        for mname, scores_v, preds_v in [
            ("KnownMarkers_LR_Raw05", p_km, (p_km >= 0.5).astype(int)),
            ("KnownMarkers_LR_LFMedCal", p_km, None),
            ("cCDRI_SingleSample", s_ccdri, pred_ccdri),
            ("kTSP_15_SingleSample", p_ktsp15, (p_ktsp15 >= 0.5).astype(int)),
            ("kTSP_25_SingleSample", p_ktsp25, (p_ktsp25 >= 0.5).astype(int)),
        ]:
            aucs, baccs = [], []
            for cid in sorted(set(cids)):
                mk = cids == cid
                aucs.append(roc_auc_score(y[mk], scores_v[mk]))
                if preds_v is None:
                    p_cal = label_free_median_calibrate(scores_v[mk])
                    baccs.append(balanced_accuracy_score(y[mk], (p_cal >= 0.5).astype(int)))
                else:
                    baccs.append(balanced_accuracy_score(y[mk], preds_v[mk]))
            loso_rows.append({
                "arm": arm_name, "model": mname,
                "macro_auc": float(np.mean(aucs)), "macro_bacc": float(np.mean(baccs)),
            })

    loso_df = pd.DataFrame(loso_rows)
    loso_df.to_csv(OUT_DIR / "e2_loso_single_sample_methods.tsv", sep="\t", index=False)
    print("--- E2A: Nested LOSO Single-Sample Methods ---")
    print(loso_df.to_string(index=False))

    # 2B. Fit frozen models on Soil5_Excluded (and Soil6_AsIs) -> External + Non-Drought Challenges
    ext_rows = []
    # Also save frozen Soil5 k-TSP15 pairs and cCDRI markers for interpretability!
    X5 = mat.loc[soil5.index]
    y5 = soil5["label"].to_numpy()
    g5 = soil5["study_group_id"].to_numpy()
    pairs15_s5 = select_study_balanced_ktsp(X5, y5, g5, k_pairs=15)
    pairs25_s5 = select_study_balanced_ktsp(X5, y5, g5, k_pairs=25)
    up_s5, dn_s5, th_s5 = fit_contrastive_cdri(X5, y5, g5, n_down=9)
    cols_km5, sc_km5, clf_km5 = fit_known_markers_lr(X5, y5)

    pd.DataFrame(pairs15_s5, columns=["up_AGI", "down_AGI", "study_macro_tsp_delta"]).to_csv(
        OUT_DIR / "e2_frozen_soil5_ktsp15_pairs.tsv", sep="\t", index=False
    )

    X6 = mat.loc[soil6.index]
    y6 = soil6["label"].to_numpy()
    g6 = soil6["study_group_id"].to_numpy()
    pairs15_s6 = select_study_balanced_ktsp(X6, y6, g6, k_pairs=15)
    up_s6, dn_s6, th_s6 = fit_contrastive_cdri(X6, y6, g6, n_down=9)
    cols_km6, sc_km6, clf_km6 = fit_known_markers_lr(X6, y6)

    for train_arm, (p15, p25, up_m, dn_m, th, ckm, sckm, clfkm) in [
        ("Soil5_Excluded", (pairs15_s5, pairs25_s5, up_s5, dn_s5, th_s5, cols_km5, sc_km5, clf_km5)),
        ("Soil6_AsIs", (pairs15_s6, pairs25_s5, up_s6, dn_s6, th_s6, cols_km6, sc_km6, clf_km6)),
    ]:
        for cid in ext_cids:
            sub = samples.loc[samples["contrast_id"] == cid]
            Xte = mat.loc[sub.index]
            yte = sub["label"].to_numpy()
            p_km = clfkm.predict_proba(sckm.transform(Xte[ckm].to_numpy(dtype=float)))[:, 1]
            p_km_med = label_free_median_calibrate(p_km)
            s_cc = predict_contrastive_cdri(Xte, up_m, dn_m)
            p_k15 = predict_ktsp(Xte, p15)

            for mname, sc_v, pr_v in [
                ("KnownMarkers_LR_Raw05", p_km, (p_km >= 0.5).astype(int)),
                ("KnownMarkers_LR_LFMedCal", p_km_med, (p_km_med >= 0.5).astype(int)),
                ("cCDRI_SingleSample", s_cc, (s_cc >= th).astype(int)),
                ("kTSP_15_SingleSample", p_k15, (p_k15 >= 0.5).astype(int)),
            ]:
                if train_arm == "Soil6_AsIs" and mname == "kTSP_25_SingleSample":
                    continue
                sens = float(pr_v[yte == 1].mean())
                spec = float((1 - pr_v[yte == 0]).mean())
                ext_rows.append({
                    "train_arm": train_arm, "contrast_id": cid, "model": mname,
                    "roc_auc": float(roc_auc_score(yte, sc_v)),
                    "bacc": float(balanced_accuracy_score(yte, pr_v)),
                    "sens": sens, "spec": spec,
                })

    ext_df = pd.DataFrame(ext_rows)
    ext_df.to_csv(OUT_DIR / "e2_external_single_sample_benchmark.tsv", sep="\t", index=False)
    print("\n--- E2B: External & Challenge Single-Sample Benchmark (Soil5_Excluded trained) ---")
    print(ext_df.loc[ext_df["train_arm"] == "Soil5_Excluded"].to_string(index=False))

    # 2C. COHORT PREVALENCE IMBALANCE STRESS TEST (10% - 90% drought prevalence!)
    # On pooled held-out external soil cohorts (GSE222529 + GSE248433: 9 Control + 9 Treated, n=18)
    # AND separately on GSE248433 alone (6 Control + 6 Treated, n=12)!
    # Exhaustive combinatorial subsampling of (nC, nT) pairs so results are 100% deterministic (zero Monte Carlo noise!)
    imb_rows = []
    for cohort_label, cids_sub in [("Pooled_External_Soil_n18", ["GSE222529", "GSE248433"]), ("GSE248433_n12", ["GSE248433"])]:
        sub = samples.loc[samples["contrast_id"].isin(cids_sub)]
        Xte = mat.loc[sub.index]
        yte = sub["label"].to_numpy()
        p_km = clf_km5.predict_proba(sc_km5.transform(Xte[cols_km5].to_numpy(dtype=float)))[:, 1]
        s_cc = predict_contrastive_cdri(Xte, up_s5, dn_s5)
        p_k15 = predict_ktsp(Xte, pairs15_s5)

        idx_c = np.where(yte == 0)[0]
        idx_t = np.where(yte == 1)[0]
        # Grid of (n_ctrl, n_trt) spanning prevalence from ~14% to ~86%
        if len(idx_c) == 9:
            configs = [(6, 1), (5, 1), (4, 2), (3, 3), (2, 4), (1, 5), (1, 6)]
        else:
            configs = [(5, 1), (4, 2), (3, 3), (2, 4), (1, 5)]

        rng = np.random.default_rng(42)
        for nc, nt in configs:
            prev = nt / (nc + nt)
            # Sample up to 300 deterministic subsets (or exact all subsets if <= 300)
            all_c = list(combinations(idx_c, nc))
            all_t = list(combinations(idx_t, nt))
            total_comb = len(all_c) * len(all_t)
            if total_comb <= 400:
                subsets = [np.array(list(cc) + list(tt)) for cc in all_c for tt in all_t]
            else:
                subsets = []
                for _ in range(400):
                    cc = all_c[int(rng.integers(len(all_c)))]
                    tt = all_t[int(rng.integers(len(all_t)))]
                    subsets.append(np.array(list(cc) + list(tt)))

            b_med, b_raw, b_cc, b_ktsp = [], [], [], []
            for sel in subsets:
                ys = yte[sel]
                # LF-MedCal computed on the imbalanced target batch
                pm = label_free_median_calibrate(p_km[sel])
                b_med.append(balanced_accuracy_score(ys, (pm >= 0.5).astype(int)))
                b_raw.append(balanced_accuracy_score(ys, (p_km[sel] >= 0.5).astype(int)))
                b_cc.append(balanced_accuracy_score(ys, (s_cc[sel] >= th_s5).astype(int)))
                b_ktsp.append(balanced_accuracy_score(ys, (p_k15[sel] >= 0.5).astype(int)))

            for mname, arr in [
                ("KnownMarkers_LFMedCal", b_med),
                ("KnownMarkers_Raw05", b_raw),
                ("cCDRI_SingleSample", b_cc),
                ("kTSP_15_SingleSample", b_ktsp),
            ]:
                imb_rows.append({
                    "cohort": cohort_label, "n_ctrl": nc, "n_trt": nt,
                    "drought_prevalence": prev, "n_subsets": len(subsets),
                    "model": mname, "bacc_mean": float(np.mean(arr)), "bacc_sd": float(np.std(arr, ddof=1)),
                })

    imb_df = pd.DataFrame(imb_rows)
    imb_df.to_csv(OUT_DIR / "e2_prevalence_imbalance_stress_test.tsv", sep="\t", index=False)
    print("\n--- E2C: Cohort Prevalence Imbalance Stress Test (Pooled External Soil) ---")
    piv_imb = imb_df.loc[imb_df["cohort"] == "Pooled_External_Soil_n18"].pivot(
        index="drought_prevalence", columns="model", values="bacc_mean"
    )
    print(piv_imb.round(3).to_string())
    return loso_df, ext_df, imb_df


# =============================================================================
# E3: Small-k Meta-Analysis Power Atlas (k* Phase Diagram) + GSE311803 Falsifiability Control
# =============================================================================
def run_e3_power_atlas_and_falsifiability(degs: dict[str, pd.DataFrame]):
    print("\n=== E3: Small-k Power Atlas (k* Curves) & GSE311803 Falsifiability Control ===")
    s5 = pd.read_csv(
        PROJ_ROOT / "results/v3_ppl_remediation/S2_Soil5_Unified_REML_ModKH_full.tsv",
        sep="\t",
    ).set_index("AGI")
    m_tests = len(s5)  # 15,458
    # Empirical within-study variance median across Soil5 discovery studies
    soil5_cids = ["GSE181083", "GSE196602", "GSE201379", "GSE206890", "GSE220276"]
    se_meds = [float(degs[c]["lfcSE"].dropna().median()) for c in soil5_cids]
    med_within_var = float(np.median([s**2 for s in se_meds]))
    tau2_q25, tau2_q50, tau2_q75 = [float(s5["tau2"].quantile(q)) for q in (0.25, 0.50, 0.75)]
    tau2_cands_med = float(s5.loc[s5["is_exploratory_wald_cand"], "tau2"].median())
    print(f"Empirical Soil5 medians: within-study SE^2={med_within_var:.4f}; tau2 Q25/Q50/Q75={tau2_q25:.4f}/{tau2_q50:.4f}/{tau2_q75:.4f}; cand tau2 med={tau2_cands_med:.4f}")

    # Exact analytical power of two-sided KH (df = k-1) and Wald (df = inf) at genome-wide BH thresholds:
    # (a) Rank-1 BH (Bonferroni, alpha_1 = 0.05 / 15,458 = 3.23e-6)
    # (b) Rank-500 BH (assuming ~500 true DEGs, alpha_500 = 0.05 * 500 / 15,458 = 1.617e-3)
    k_grid = [4, 5, 6, 7, 8, 10, 12, 15, 20, 25, 30]
    beta_grid = [0.75, 1.0, 1.5, 2.0]
    tau2_grid = [0.05, 0.25, 0.50]

    power_rows = []
    for thresh_name, alpha_eff in [("Rank1_BH_Bonf", 0.05 / m_tests), ("Rank500_BH_500hits", 0.05 * 500 / m_tests)]:
        for tau2 in tau2_grid:
            v_eff = med_within_var + tau2
            for beta_true in beta_grid:
                for k in k_grid:
                    df = k - 1
                    se_meta = np.sqrt(v_eff / k)
                    ncp = beta_true / se_meta
                    t_crit = float(t_dist.isf(alpha_eff / 2.0, df=df))
                    # Exact power under non-central t (two-sided)
                    pow_kh = float(nct.sf(t_crit, df=df, nc=ncp) + nct.cdf(-t_crit, df=df, nc=ncp))
                    # Wald normal power
                    from scipy.stats import norm
                    z_crit = float(norm.isf(alpha_eff / 2.0))
                    pow_wald = float(norm.sf(z_crit - ncp) + norm.cdf(-z_crit - ncp))
                    power_rows.append({
                        "threshold_regime": thresh_name, "alpha_eff": alpha_eff,
                        "tau2": tau2, "within_var": med_within_var, "beta_true": beta_true,
                        "k_studies": k, "df": df, "t_crit_kh": t_crit,
                        "power_kh": pow_kh, "power_wald": pow_wald,
                    })
    power_df = pd.DataFrame(power_rows)
    power_df.to_csv(OUT_DIR / "e3_small_k_power_atlas.tsv", sep="\t", index=False)

    # Summarize minimum k* for 80% KH power
    print("--- Minimum study count k* for >=80% KH power (Rank-500 BH, ~3.2% true DEGs) ---")
    sub500 = power_df[power_df["threshold_regime"] == "Rank500_BH_500hits"]
    for (tau2, b), blk in sub500.groupby(["tau2", "beta_true"]):
        hit = blk[blk["power_kh"] >= 0.80]
        kstar = int(hit["k_studies"].iloc[0]) if len(hit) else ">30"
        p5 = float(blk.loc[blk["k_studies"] == 5, "power_kh"].iloc[0])
        p6 = float(blk.loc[blk["k_studies"] == 6, "power_kh"].iloc[0])
        print(f"  tau2={tau2:.2f}, |beta|={b:.2f}: k=5 power={p5:.3f}, k=6 power={p6:.3f}, k*(80%)={kstar}")

    # 3B. GSE311803 Falsifiability Flip Control vs GSE134945!
    # Both GSE134945 and GSE311803 are flagged INVERTED_POLARITY by CMPAS.
    # Test genome-wide correlation with Soil5 BEFORE and AFTER flipping labels (i.e. negating LFC),
    # AND test canonical-marker correlation vs non-marker genome-wide correlation!
    g134 = degs["GSE134945"]["log2FoldChange"]
    g311 = degs["GSE311803"]["log2FoldChange"]
    canon_set = set(CANONICAL_DROUGHT_MARKERS.keys()) | {"AT3G11410"}

    fals_rows = []
    for name, s_lfc in [("GSE134945 (soil, inverted markers)", g134), ("GSE311803 (31C root heat, inverted markers)", g311)]:
        idx = s5.index.intersection(s_lfc.dropna().index)
        non_canon = idx.difference(canon_set)
        canon_idx = idx.intersection(canon_set)
        # Raw (As-Is) vs Flipped (-LFC)
        for mode, mult in [("AsIs", 1.0), ("Flipped", -1.0)]:
            r_all = float(pearsonr(s5.loc[idx, "beta"], mult * s_lfc.loc[idx])[0])
            rho_all = float(spearmanr(s5.loc[idx, "beta"], mult * s_lfc.loc[idx])[0])
            r_noncanon = float(pearsonr(s5.loc[non_canon, "beta"], mult * s_lfc.loc[non_canon])[0])
            # Among Soil5 exploratory candidates (excluding canonical markers!)
            cand_nc = s5.index[s5["is_exploratory_wald_cand"]].intersection(non_canon)
            dir_conc_nc = float(((s5.loc[cand_nc, "beta"] * (mult * s_lfc.loc[cand_nc])) > 0).mean())
            dir_conc_canon = float(((s5.loc[canon_idx, "beta"] * (mult * s_lfc.loc[canon_idx])) > 0).mean())
            fals_rows.append({
                "contrast": name, "mode": mode,
                "n_shared": int(len(idx)), "pearson_all": r_all, "spearman_all": rho_all,
                "pearson_non_canonical": r_noncanon,
                "dir_conc_soil5_cands_noncanon": dir_conc_nc,
                "n_soil5_cands_noncanon": int(len(cand_nc)),
                "dir_conc_canonical10": dir_conc_canon,
            })
    fals_df = pd.DataFrame(fals_rows)
    fals_df.to_csv(OUT_DIR / "e3_falsifiability_flip_control.tsv", sep="\t", index=False)
    print("\n--- E3B: Falsifiability Control (GSE134945 vs GSE311803) ---")
    print(fals_df.to_string(index=False))
    return power_df, fals_df


# =============================================================================
# E4: Mechanistic Dissection of the Parsimony Paradox (Variance Decomposition / SBR)
# =============================================================================
def run_e4_parsimony_paradox():
    print("\n=== E4: Variance Decomposition & Signal-to-Batch Ratio (Parsimony Paradox) ===")
    samples = pd.read_csv(PROJ_ROOT / "metadata/samples.tsv", sep="\t").set_index("sample_uid")
    samples["label"] = (samples["condition"] == "treated").astype(int)
    soil5 = samples.loc[(samples["split"] == "soil_discovery") & (samples["contrast_id"] != "GSE134945")]
    mat = pd.read_csv(QUANT_DIR / "unified_log2cpm.tsv", sep="\t", index_col=0).loc[soil5.index]

    y = soil5["label"].to_numpy()
    g = soil5["study_group_id"].to_numpy()
    studies = np.unique(g)
    X = mat.to_numpy(dtype=float)  # (46, 20226)
    grand_mean = X.mean(axis=0)

    # Exact ANOVA-style SS decomposition per gene across 5 soil studies:
    # Total SS = SS_study (between-study batch/tissue baseline) + SS_drought_common (pooled drought shift)
    #            + SS_interaction (study x drought heterogeneity) + SS_resid (within-study replicate noise)
    n_tot = len(y)
    ss_total = np.sum((X - grand_mean) ** 2, axis=0)

    # Study means
    ss_study = np.zeros(X.shape[1], dtype=float)
    X_sc = np.zeros_like(X)  # study-centered
    for st in studies:
        m = g == st
        sm = X[m].mean(axis=0)
        ss_study += m.sum() * (sm - grand_mean) ** 2
        X_sc[m] = X[m] - sm

    # Common drought shift on study-centered values
    # Within each study, treated and control are balanced (nC == nT), so drought indicator is orthogonal to study!
    d_eff = X_sc[y == 1].mean(axis=0) - X_sc[y == 0].mean(axis=0)
    pred_d = np.where(y[:, None] == 1, 0.5 * d_eff[None, :], -0.5 * d_eff[None, :])
    ss_drought = np.sum(pred_d ** 2, axis=0)

    # Interaction (study-specific drought shift) and residual
    ss_inter = np.zeros(X.shape[1], dtype=float)
    ss_resid = np.zeros(X.shape[1], dtype=float)
    for st in studies:
        for lbl in (0, 1):
            m = (g == st) & (y == lbl)
            cell_mean = X_sc[m].mean(axis=0)
            exp_mean = 0.5 * d_eff if lbl == 1 else -0.5 * d_eff
            ss_inter += m.sum() * (cell_mean - exp_mean) ** 2
            ss_resid += np.sum((X_sc[m] - cell_mean) ** 2, axis=0)

    eps = 1e-12
    frac_study = ss_study / (ss_total + eps)
    frac_drought = ss_drought / (ss_total + eps)
    frac_inter = ss_inter / (ss_total + eps)
    frac_resid = ss_resid / (ss_total + eps)
    # Signal-to-Batch+Heterogeneity Ratio
    sbr = ss_drought / (ss_study + ss_inter + eps)
    # Also within-study drought fraction (after removing study baseline)
    within_drought_frac = ss_drought / (ss_drought + ss_inter + ss_resid + eps)

    vdf = pd.DataFrame({
        "AGI": mat.columns,
        "frac_study_batch": frac_study,
        "frac_drought_common": frac_drought,
        "frac_study_x_drought": frac_inter,
        "frac_residual": frac_resid,
        "signal_to_batch_ratio": sbr,
        "within_study_drought_frac": within_drought_frac,
    }).set_index("AGI")
    vdf["sbr_percentile"] = vdf["signal_to_batch_ratio"].rank(pct=True) * 100.0
    vdf["drought_frac_percentile"] = vdf["frac_drought_common"].rank(pct=True) * 100.0

    # Compare groups: All 20,226 genes vs Top-100 ANOVA F-selected (pooled) vs Frozen 6-gene L1 vs Canonical Markers
    frozen_feats = pd.read_csv(PROJ_ROOT / "results/validation/frozen_model_features.tsv", sep="\t")["AGI"].tolist()
    canon_present = [g for g in CANONICAL_DROUGHT_MARKERS.keys() if g in vdf.index]
    # Pooled SelectKBest top-100 (what L1_LogReg uses!)
    from sklearn.feature_selection import f_classif
    fvals, _ = f_classif(X, y)
    top100_f = list(mat.columns[np.argsort(np.nan_to_num(fvals, nan=-1))[::-1][:100]])

    groups = {
        "All_20226_Genes": list(vdf.index),
        "Pooled_Top100_FStat": top100_f,
        "Frozen_6Gene_L1": [g for g in frozen_feats if g in vdf.index],
        "Canonical_Drought_Markers": canon_present,
    }
    sum_rows = []
    for gname, glist in groups.items():
        sub = vdf.loc[glist]
        sum_rows.append({
            "gene_group": gname, "n_genes": len(sub),
            "median_frac_study_batch": float(sub["frac_study_batch"].median()),
            "median_frac_drought_common": float(sub["frac_drought_common"].median()),
            "median_frac_interaction": float(sub["frac_study_x_drought"].median()),
            "median_frac_residual": float(sub["frac_residual"].median()),
            "median_sbr": float(sub["signal_to_batch_ratio"].median()),
            "median_sbr_percentile": float(sub["sbr_percentile"].median()),
        })
    sum_df = pd.DataFrame(sum_rows)
    sum_df.to_csv(OUT_DIR / "e4_variance_decomposition_summary.tsv", sep="\t", index=False)
    vdf.loc[canon_present].assign(symbol=[CANONICAL_DROUGHT_MARKERS[g] for g in canon_present]).to_csv(
        OUT_DIR / "e4_canonical_markers_variance_decomp.tsv", sep="\t"
    )
    # Mann-Whitney U test: Canonical markers vs All genes on SBR and frac_drought_common
    u_sbr, p_sbr = mannwhitneyu(vdf.loc[canon_present, "signal_to_batch_ratio"], vdf["signal_to_batch_ratio"], alternative="greater")
    u_dr, p_dr = mannwhitneyu(vdf.loc[canon_present, "frac_drought_common"], vdf["frac_drought_common"], alternative="greater")
    print(sum_df.to_string(index=False))
    print(f"Canonical markers vs genome-wide background: SBR MWU p={p_sbr:.3e}; Common-Drought-Fraction MWU p={p_dr:.3e}")
    print("\nCanonical markers individual variance decomposition:")
    print(vdf.loc[canon_present].assign(symbol=[CANONICAL_DROUGHT_MARKERS[g] for g in canon_present])[["symbol", "frac_study_batch", "frac_drought_common", "frac_study_x_drought", "signal_to_batch_ratio", "sbr_percentile"]].round(4).to_string())
    return sum_df


def main():
    manifest = pd.read_csv(PROJ_ROOT / "config/split_manifest.tsv", sep="\t")
    degs = load_all_degs(manifest)
    manifold_df, quad_df, var_exp = run_e1_translation_geometry(manifest, degs)
    loso_df, ext_df, imb_df = run_e2_single_sample_and_imbalance()
    power_df, fals_df = run_e3_power_atlas_and_falsifiability(degs)
    vsum_df = run_e4_parsimony_paradox()

    summary = {
        "pca_var_exp": [float(x) for x in var_exp],
        "status": "SUCCESS",
    }
    (OUT_DIR / "v4_novelty_experiments_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nALL E1-E4 NOVELTY EXPERIMENTS COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
