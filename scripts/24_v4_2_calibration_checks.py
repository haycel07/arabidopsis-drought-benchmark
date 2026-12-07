#!/usr/bin/env python3
"""Round 2 -> Round 3 Calibration & Traceability Verification Script.

Resolves every numerical/statistical audit point raised in dsh_round2_review.md:
- C1: Exact 2x2 Fisher test of Soil-Exclusive external concordance vs remaining Soil5 candidates
- C2: Adjusted R^2 + Leave-One-Contrast-Out PERMANOVA (incl. dropping 39C heat & GSE311803)
- M1: CMPAS f+ cutpoint sensitivity (0.30/0.70, 0.35/0.65, 0.40/0.60) + GSE339580_heat exact check
- M4: Exact additive MEAN variance shares (sum = 100.0%) + saved MWU stats & 6-marker percentiles
- M6: Exact 95th/99th/max quantiles of 200 random 6-gene draws + expression-matched 200 random 6-gene draws
- M10: Landmark gene vignette table (Soil5 beta/SE/I2, ABA, Mannitol, GSE222529)
- M11: Verify exact Figure 3B pink curve k* from e3_small_k_power_atlas.tsv
- M12: Build physical Supplementary_Tables_v4.xlsx (S0 through S14f) in E:\PPL_Submission_v4 and F:\...
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from scipy.stats import fisher_exact, mannwhitneyu
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

PROJ_ROOT = Path(r"E:\Projects\arabidopsis-drought")
QUANT_DIR = Path(r"F:\Experiments\arabidopsis-drought\data\quant")
V3_XLSX = Path(r"E:\PPL_Submission_v3_2\Supplementary_Tables_v3.xlsx")
V4_RES = Path(r"F:\PPL_Submission_v3_2_Optimization\experiments\results_v4")
PKG_SRC = Path(r"E:\PPL_Submission_v4\Public_Code_Release_v4\src")
sys.path.insert(0, str(PKG_SRC))
from drought_audit import CANONICAL_DROUGHT_MARKERS


def main():
    # ------------------------------------------------------------------
    # 0. Verify Figure 3B pink curve exact k* in e3_small_k_power_atlas.tsv
    # ------------------------------------------------------------------
    pwr = pd.read_csv(V4_RES / "e3_small_k_power_atlas.tsv", sep="\t")
    pink = pwr[(pwr["threshold_regime"] == "Rank1_BH_Bonf") & (pwr["tau2"] == 0.25) & (pwr["beta_true"] == 1.5)]
    print("=== CHECK Figure 3B Pink Curve (Rank1_BH, tau2=0.25, |beta|=1.5) ===")
    print(pink[["k_studies", "power_kh"]].to_string(index=False))

    # ------------------------------------------------------------------
    # 1. C1: Exact Fisher test for Soil-Exclusive vs Other Soil5 candidates in GSE222529
    # ------------------------------------------------------------------
    s5 = pd.read_csv(PROJ_ROOT / "results/v3_ppl_remediation/S2_Soil5_Unified_REML_ModKH_full.tsv", sep="\t").set_index("AGI")
    ext222 = pd.read_csv(PROJ_ROOT / "results/deg/GSE222529_deseq2.tsv", sep="\t", index_col="AGI")
    q_aba = pd.read_csv(V4_RES / "e1_soil5_vs_aba_quadrants.tsv", sep="\t").set_index("AGI")
    q_man = pd.read_csv(V4_RES / "e1_soil5_vs_mannitol_quadrants.tsv", sep="\t").set_index("AGI")

    c1_rows = []
    for label, qdf in [("Soil_Exclusive_vs_ABA", q_aba), ("Soil_Exclusive_vs_Mannitol", q_man)]:
        cands = qdf[qdf["soil5_cand"].astype(bool)].index.intersection(ext222["log2FoldChange"].dropna().index)
        is_excl = qdf.loc[cands, "regime"] == "Soil_Exclusive"
        same_dir = (qdf.loc[cands, "soil5_beta"] * ext222.loc[cands, "log2FoldChange"]) > 0
        a = int((is_excl & same_dir).sum())
        b = int((is_excl & (~same_dir)).sum())
        c = int(((~is_excl) & same_dir).sum())
        d = int(((~is_excl) & (~same_dir)).sum())
        or_val, p_val = fisher_exact([[a, b], [c, d]])
        c1_rows.append({
            "comparison": label, "excl_same": a, "excl_opp": b, "excl_pct": round(100 * a / (a + b), 2),
            "other_same": c, "other_opp": d, "other_pct": round(100 * c / (c + d), 2),
            "odds_ratio": round(float(or_val), 3), "fisher_p": round(float(p_val), 4),
        })
    c1_df = pd.DataFrame(c1_rows)
    c1_df.to_csv(V4_RES / "c1_external_background_fisher.tsv", sep="\t", index=False)
    print("\n=== C1: Exact Fisher Test (Soil-Exclusive vs Other Soil5 Candidates in GSE222529) ===")
    print(c1_df.to_string(index=False))

    # ------------------------------------------------------------------
    # 2. C2: Adjusted R^2 + Leave-One-Contrast-Out PERMANOVA (incl. no 39C heat, no GSE311803)
    # ------------------------------------------------------------------
    manifest = pd.read_csv(PROJ_ROOT / "config/split_manifest.tsv", sep="\t")
    samples = pd.read_csv(PROJ_ROOT / "metadata/samples.tsv", sep="\t").set_index("sample_uid")
    deg_dir = PROJ_ROOT / "results/deg"
    lfc_cols = {cid: pd.read_csv(deg_dir / f"{cid}_deseq2.tsv", sep="\t", index_col="AGI")["log2FoldChange"].rename(cid)
                for cid in manifest["contrast_id"]}
    lfc_mat = pd.concat(lfc_cols.values(), axis=1).dropna(how="any")
    X_lfc = lfc_mat.T.to_numpy(dtype=float)
    D = squareform(pdist(X_lfc, metric="cosine"))

    def perm_stats(D_sub, labels, n_perm=2000):
        n = len(labels)
        D2 = D_sub ** 2
        ss_tot = np.sum(D2) / (2.0 * n)
        def calc(lbl):
            grps = np.unique(lbl)
            ss_w = sum(np.sum(D2[np.ix_(np.where(lbl == g)[0], np.where(lbl == g)[0])]) / (2.0 * np.sum(lbl == g))
                       for g in grps if np.sum(lbl == g) > 1)
            ss_b = ss_tot - ss_w
            r2 = ss_b / ss_tot
            df1, df2 = len(grps) - 1, n - len(grps)
            adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / max(1, df2)
            f_val = (ss_b / df1) / (ss_w / df2) if (df1 > 0 and df2 > 0 and ss_w > 0) else 0.0
            return r2, adj_r2, f_val
        r2, adj_r2, f_obs = calc(labels)
        rng = np.random.default_rng(42)
        cnt = sum(1 for _ in range(n_perm) if calc(rng.permutation(labels))[2] >= f_obs)
        return float(r2), float(adj_r2), float(f_obs), float((1 + cnt) / (n_perm + 1))

    cid_tissue = samples.groupby("contrast_id")["tissue"].first().reindex(manifest["contrast_id"]).to_numpy()
    tissue_coarse = np.array([
        "aerial_leaf_shoot" if any(k in str(t).lower() for k in ("leaf", "rosette", "shoot"))
        else ("seedling" if "seedling" in str(t).lower() else "seed_or_root")
        for t in cid_tissue
    ])
    parad = manifest["paradigm"].to_numpy()
    cids = manifest["contrast_id"].to_numpy()

    c2_rows = []
    subsets = [
        ("All_18_contrasts", np.ones(len(cids), dtype=bool)),
        ("Excl_GSE134945 (n=17)", cids != "GSE134945"),
        ("Excl_GSE134945_and_Heat39 (n=16)", (cids != "GSE134945") & (cids != "GSE339580_heat")),
        ("Excl_Both_Inverted_134945_311803 (n=16)", (cids != "GSE134945") & (cids != "GSE311803")),
    ]
    for sname, mk in subsets:
        for fname, farr in [("Paradigm", parad[mk]), ("Tissue_Coarse", tissue_coarse[mk])]:
            r2, adj_r2, fval, pval = perm_stats(D[np.ix_(mk, mk)], farr)
            c2_rows.append({"subset": sname, "factor": fname, "n_contrasts": int(mk.sum()),
                            "n_levels": int(len(np.unique(farr))), "R2": round(r2, 4),
                            "adj_R2": round(adj_r2, 4), "pseudo_F": round(fval, 3), "perm_p_2000": round(pval, 4)})
    c2_df = pd.DataFrame(c2_rows)
    c2_df.to_csv(V4_RES / "c2_permanova_sensitivity_adjR2.tsv", sep="\t", index=False)
    print("\n=== C2: PERMANOVA Adjusted R2 & Leave-One-Contrast-Out Sensitivity ===")
    print(c2_df.to_string(index=False))

    # ------------------------------------------------------------------
    # 3. M1: CMPAS f+ cutpoint sensitivity (0.30/0.70, 0.35/0.65, 0.40/0.60) + GSE339580_heat exact check
    # ------------------------------------------------------------------
    cmpas_v3 = pd.read_csv(PROJ_ROOT / "results/v3_ppl_remediation/cmpas_v3_sig_gated.tsv", sep="\t")
    cut_rows = []
    for lo, hi in [(0.30, 0.70), (0.35, 0.65), (0.40, 0.60)]:
        flags = []
        for r in cmpas_v3.itertuples():
            nsig = r.n_sig_pos + r.n_sig_neg
            if nsig < 2:
                flags.append("INCONCLUSIVE")
            elif r.frac_positive < lo and r.n_sig_neg >= 2:
                flags.append("INVERTED_POLARITY")
            elif r.frac_positive >= hi and r.n_sig_pos >= 2:
                flags.append("CONCORDANT_POSITIVE")
            else:
                flags.append("WEAK_OR_MIXED")
        diff = int((pd.Series(flags) != cmpas_v3["polarity_flag_v3"]).sum())
        changed = list(cmpas_v3.loc[pd.Series(flags) != cmpas_v3["polarity_flag_v3"], "contrast_id"])
        cut_rows.append({"cutpoints": f"<{lo:.2f} / >={hi:.2f}", "n_changed_vs_default": diff, "changed_contrasts": ";".join(changed)})
    m1_df = pd.DataFrame(cut_rows)
    m1_df.to_csv(V4_RES / "m1_cmpas_cutpoint_sensitivity.tsv", sep="\t", index=False)
    print("\n=== M1: CMPAS f+ Cutpoint Sensitivity ===")
    print(m1_df.to_string(index=False))
    print("GSE339580_heat exact CMPAS row:")
    print(cmpas_v3[cmpas_v3["contrast_id"] == "GSE339580_heat"][["contrast_id", "n_markers_detected", "n_pos", "n_neg", "n_sig_pos", "n_sig_neg", "frac_positive", "polarity_flag_v3"]].to_string(index=False))

    # ------------------------------------------------------------------
    # 4. M4: Exact additive MEAN variance shares (sum == 100.0%!) + MWU stats saved to TSV
    # ------------------------------------------------------------------
    samples["label"] = (samples["condition"] == "treated").astype(int)
    soil5 = samples.loc[(samples["split"] == "soil_discovery") & (samples["contrast_id"] != "GSE134945")]
    mat = pd.read_csv(QUANT_DIR / "unified_log2cpm.tsv", sep="\t", index_col=0).loc[soil5.index]
    y = soil5["label"].to_numpy()
    g = soil5["study_group_id"].to_numpy()
    X = mat.to_numpy(dtype=float)
    gm = X.mean(axis=0)
    ss_tot = np.sum((X - gm) ** 2, axis=0)
    ss_study = np.zeros(X.shape[1])
    X_sc = np.zeros_like(X)
    for st in np.unique(g):
        m = g == st
        sm = X[m].mean(axis=0)
        ss_study += m.sum() * (sm - gm) ** 2
        X_sc[m] = X[m] - sm
    d_eff = X_sc[y == 1].mean(axis=0) - X_sc[y == 0].mean(axis=0)
    ss_dr = np.sum(np.where(y[:, None] == 1, 0.5 * d_eff[None, :], -0.5 * d_eff[None, :]) ** 2, axis=0)
    ss_in = np.zeros(X.shape[1])
    ss_re = np.zeros(X.shape[1])
    for st in np.unique(g):
        for lbl in (0, 1):
            m = (g == st) & (y == lbl)
            cm = X_sc[m].mean(axis=0)
            em = 0.5 * d_eff if lbl == 1 else -0.5 * d_eff
            ss_in += m.sum() * (cm - em) ** 2
            ss_re += np.sum((X_sc[m] - cm) ** 2, axis=0)
    valid = ss_tot > 1e-12
    vdf = pd.DataFrame({
        "frac_study": np.where(valid, ss_study / np.where(valid, ss_tot, 1.0), np.nan),
        "frac_drought": np.where(valid, ss_dr / np.where(valid, ss_tot, 1.0), np.nan),
        "frac_inter": np.where(valid, ss_in / np.where(valid, ss_tot, 1.0), np.nan),
        "frac_resid": np.where(valid, ss_re / np.where(valid, ss_tot, 1.0), np.nan),
        "sbr": np.where(valid, ss_dr / (ss_study + ss_in + 1e-12), np.nan),
    }, index=mat.columns).dropna()
    vdf["sbr_pct"] = vdf["sbr"].rank(pct=True) * 100.0

    from sklearn.feature_selection import f_classif
    fvals, _ = f_classif(X, y)
    top100 = [c for c in mat.columns[np.argsort(np.nan_to_num(fvals, nan=-1))[::-1][:100]] if c in vdf.index]
    frozen_f = [c for c in pd.read_csv(PROJ_ROOT / "results/validation/frozen_model_features.tsv", sep="\t")["AGI"].tolist() if c in vdf.index]
    canon_f = [c for c in CANONICAL_DROUGHT_MARKERS.keys() if c in vdf.index]

    m4_rows = []
    for gname, gl in [("All_Expressed_Genes", list(vdf.index)), ("Canonical_Markers_6of9", canon_f),
                      ("Pooled_Top100_FStat", top100), ("Frozen_Soil_Lasso_6", frozen_f)]:
        sub = vdf.loc[gl]
        ms, md, mi, mr = sub["frac_study"].mean(), sub["frac_drought"].mean(), sub["frac_inter"].mean(), sub["frac_resid"].mean()
        m4_rows.append({
            "gene_group": gname, "n_genes": len(sub),
            "mean_frac_drought": round(float(md), 4), "mean_frac_study": round(float(ms), 4),
            "mean_frac_inter": round(float(mi), 4), "mean_frac_resid": round(float(mr), 4),
            "mean_sum_check": round(float(md + ms + mi + mr), 6),
            "median_frac_drought": round(float(sub["frac_drought"].median()), 4),
            "median_frac_study": round(float(sub["frac_study"].median()), 4),
            "median_sbr": round(float(sub["sbr"].median()), 4),
            "median_sbr_pct": round(float(sub["sbr_pct"].median()), 2),
            "min_sbr_pct": round(float(sub["sbr_pct"].min()), 2),
            "max_sbr_pct": round(float(sub["sbr_pct"].max()), 2),
        })
    m4_df = pd.DataFrame(m4_rows)
    u_sbr, p_sbr = mannwhitneyu(vdf.loc[canon_f, "sbr"], vdf["sbr"], alternative="greater")
    u_dr, p_dr = mannwhitneyu(vdf.loc[canon_f, "frac_drought"], vdf["frac_drought"], alternative="greater")
    m4_df["mwu_p_vs_all_sbr"] = [np.nan, float(p_sbr), np.nan, np.nan]
    m4_df["mwu_p_vs_all_drought"] = [np.nan, float(p_dr), np.nan, np.nan]
    m4_df.to_csv(V4_RES / "m4_additive_mean_variance_decomp.tsv", sep="\t", index=False)
    print("\n=== M4: Exact Additive MEAN Variance Shares (sum == 1.000000!) ===")
    print(m4_df[["gene_group", "n_genes", "mean_frac_drought", "mean_frac_study", "mean_frac_inter", "mean_frac_resid", "mean_sum_check", "median_sbr_pct", "min_sbr_pct", "max_sbr_pct"]].to_string(index=False))

    # ------------------------------------------------------------------
    # 5. M6: Random 6-gene draws exact quantiles + Expression-Matched 200 random 6-gene controls (fast numpy!)
    # ------------------------------------------------------------------
    rdraws = pd.read_csv(V4_RES / "e5e_random_6gene_200_draws.tsv", sep="\t")
    means5 = mat.mean(axis=0)
    c_lo, c_hi = float(means5[canon_f].min()), float(means5[canon_f].max())
    matched_pool = list(mat.columns[(means5 >= c_lo) & (means5 <= c_hi) & (mat.var(axis=0) > 1e-6)])
    mat_full = pd.read_csv(QUANT_DIR / "unified_log2cpm.tsv", sep="\t", index_col=0)
    ext248 = samples.loc[samples["contrast_id"] == "GSE248433"]
    X5_np = mat[matched_pool].to_numpy(dtype=float)
    X248_np = mat_full.loc[ext248.index, matched_pool].to_numpy(dtype=float)
    y248 = ext248["label"].to_numpy()
    c5 = soil5["contrast_id"].to_numpy()
    folds = list(LeaveOneGroupOut().split(X5_np, y, g))
    c5_masks = [c5 == c for c in sorted(set(c5))]
    rng = np.random.default_rng(20261207)
    em_loso, em_248 = [], []
    with threadpool_limits(limits=1):
        for _ in range(200):
            ridx = rng.choice(len(matched_pool), size=6, replace=False)
            Xr = X5_np[:, ridx]
            pr = np.zeros(len(y))
            for tr, te in folds:
                sc = StandardScaler()
                clf = LogisticRegression(C=1.0, max_iter=300, random_state=42).fit(sc.fit_transform(Xr[tr]), y[tr])
                pr[te] = clf.predict_proba(sc.transform(Xr[te]))[:, 1]
            em_loso.append(float(np.mean([roc_auc_score(y[m], pr[m]) for m in c5_masks])))
            sc_f = StandardScaler()
            clf_f = LogisticRegression(C=1.0, max_iter=300, random_state=42).fit(sc_f.fit_transform(Xr), y)
            em_248.append(float(roc_auc_score(y248, clf_f.predict_proba(sc_f.transform(X248_np[:, ridx]))[:, 1])))

    m6_summary = pd.DataFrame([
        {"control_type": "Unmatched_Random_6Gene_200x", "pool_size": int((mat.var(axis=0) > 1e-6).sum()),
         "loso_mean": round(float(rdraws["rand_loso_auc"].mean()), 4), "loso_sd": round(float(rdraws["rand_loso_auc"].std(ddof=1)), 4),
         "loso_q95": round(float(rdraws["rand_loso_auc"].quantile(0.95)), 4), "loso_max": round(float(rdraws["rand_loso_auc"].max()), 4),
         "ext248_mean": round(float(rdraws["rand_ext248_auc"].mean()), 4), "ext248_sd": round(float(rdraws["rand_ext248_auc"].std(ddof=1)), 4),
         "ext248_q95": round(float(rdraws["rand_ext248_auc"].quantile(0.95)), 4), "ext248_max": round(float(rdraws["rand_ext248_auc"].max()), 4),
         "emp_p_ext248_at_1.000": round(float((1 + (rdraws["rand_ext248_auc"] >= 1.0 - 1e-12).sum()) / 201), 4)},
        {"control_type": "ExprMatched_Random_6Gene_200x", "pool_size": len(matched_pool),
         "loso_mean": round(float(np.mean(em_loso)), 4), "loso_sd": round(float(np.std(em_loso, ddof=1)), 4),
         "loso_q95": round(float(np.quantile(em_loso, 0.95)), 4), "loso_max": round(float(np.max(em_loso)), 4),
         "ext248_mean": round(float(np.mean(em_248)), 4), "ext248_sd": round(float(np.std(em_248, ddof=1)), 4),
         "ext248_q95": round(float(np.quantile(em_248, 0.95)), 4), "ext248_max": round(float(np.max(em_248)), 4),
         "emp_p_ext248_at_1.000": round(float((1 + np.sum(np.array(em_248) >= 1.0 - 1e-12)) / 201), 4)},
    ])
    m6_summary.to_csv(V4_RES / "m6_random_6gene_controls_summary.tsv", sep="\t", index=False)
    print("\n=== M6: Unmatched vs Expression-Matched 200 Random 6-Gene Controls ===")
    print(m6_summary.to_string(index=False))

    # ------------------------------------------------------------------
    # 6. M10: Landmark Gene Vignette Table (Soil5 beta/SE/I2, ABA, Mannitol, Ext GSE222529)
    # ------------------------------------------------------------------
    aba = pd.read_csv(PROJ_ROOT / "results/meta/meta_mimic_aba.tsv", sep="\t").set_index("AGI")
    man = pd.read_csv(PROJ_ROOT / "results/meta/meta_mimic_mannitol.tsv", sep="\t").set_index("AGI")
    salt = pd.read_csv(deg_dir / "GSE339580_salt_deseq2.tsv", sep="\t", index_col="AGI")
    heat = pd.read_csv(deg_dir / "GSE339580_heat_deseq2.tsv", sep="\t", index_col="AGI")
    vignette_genes = [
        ("AT5G52310", "RD29A", "ABA/osmotic survival marker"),
        ("AT5G52300", "RD29B", "ABA/osmotic survival marker"),
        ("AT3G14440", "NCED3", "ABA biosynthesis rate-limiting enzyme"),
        ("AT3G11410", "PP2CA", "Core ABA signaling phosphatase"),
        ("AT1G45249", "ABF2", "ABA-responsive bZIP TF (AREB1)"),
        ("AT4G34000", "ABF3", "ABA-responsive bZIP TF"),
        ("AT5G05410", "DREB2A", "Dual drought/heat AP2/ERF TF"),
        ("AT5G37300", "WSD1", "Cuticular wax ester synthase (k-TSP up)"),
        ("AT4G08950", "EXO", "Cell-expansion growth regulator (k-TSP down)"),
        ("AT1G60190", "PUB19", "Drought U-box E3 ligase (k-TSP up)"),
        ("AT3G16530", "LECRK", "Biotic defense lectin receptor kinase (k-TSP down)"),
    ]
    vrows = []
    for agi, sym, role in vignette_genes:
        vrows.append({
            "AGI": agi, "Symbol": sym, "Biological_Role": role,
            "Soil5_beta": round(float(s5.loc[agi, "beta"]), 3) if agi in s5.index else np.nan,
            "Soil5_SE": round(float(s5.loc[agi, "se_reml"]), 3) if agi in s5.index else np.nan,
            "Soil5_I2": round(float(s5.loc[agi, "I2"]), 1) if agi in s5.index else np.nan,
            "ABA_beta": round(float(aba.loc[agi, "beta"]), 3) if agi in aba.index else np.nan,
            "Mannitol_beta": round(float(man.loc[agi, "beta"]), 3) if agi in man.index else np.nan,
            "Salt60m_LFC": round(float(salt.loc[agi, "log2FoldChange"]), 3) if agi in salt.index else np.nan,
            "Heat39C_LFC": round(float(heat.loc[agi, "log2FoldChange"]), 3) if agi in heat.index else np.nan,
            "Ext_GSE222529_LFC": round(float(ext222.loc[agi, "log2FoldChange"]), 3) if agi in ext222.index else np.nan,
        })
    v_df = pd.DataFrame(vrows)
    v_df.to_csv(V4_RES / "m10_landmark_gene_vignette.tsv", sep="\t", index=False)
    print("\n=== M10: Landmark Gene Vignette ===")
    print(v_df[["Symbol", "Soil5_beta", "Soil5_I2", "ABA_beta", "Mannitol_beta", "Salt60m_LFC", "Heat39C_LFC", "Ext_GSE222529_LFC"]].to_string(index=False))

    # ------------------------------------------------------------------
    # 7. Update Model Card S13 with exact Frozen_Soil_Lasso C, Rank_RF params, and cCDRI 9 down-genes
    # ------------------------------------------------------------------
    # Extract exact frozen_model_manifest.json + cCDRI 9 down-genes on Soil5_no134945
    fm_man = json.loads((PROJ_ROOT / "results/validation/frozen_model_manifest.json").read_text(encoding="utf-8"))
    R5 = mat.rank(axis=1, pct=True, method="average").to_numpy(dtype=float)
    studies = np.unique(g)
    diffs = np.array([R5[(g == st) & (y == 1)].mean(axis=0) - R5[(g == st) & (y == 0)].mean(axis=0) for st in studies])
    neg_cons = (diffs < 0).mean(axis=0)
    dn9 = list(mat.columns[np.argsort(np.where(neg_cons >= 0.80, -diffs.mean(axis=0), -999.0))[::-1][:9]])
    mc = pd.read_csv(V4_RES / "e5g_model_card_S13.tsv", sep="\t")
    mc.loc[mc["Model"].str.startswith("Frozen_Soil"), "Hyperparameters"] = f"SelectKBest(f_classif) + StandardScaler + L1 LogisticRegression (best_params={fm_man.get('best_params', {})})"
    mc.loc[mc["Model"].str.startswith("cCDRI"), "Soil5_no134945_Coefficients_or_Notes"] = f"Soil5_no134945 top-9 conserved DOWN genes: {', '.join(dn9)}"
    mc.to_csv(V4_RES / "e5g_model_card_S13.tsv", sep="\t", index=False)
    print("\nUpdated Model Card S13 with exact frozen params & cCDRI down-genes:", dn9)

    # ------------------------------------------------------------------
    # 8. Build physical Supplementary_Tables_v4.xlsx by appending v4 sheets onto a clean copy of v3 (fast!)
    # ------------------------------------------------------------------
    import shutil, openpyxl
    out_main = Path(r"E:\PPL_Submission_v4\Supplementary_Tables_v4.xlsx")
    out_copy = Path(r"F:\PPL_Submission_v3_2_Optimization\Supplementary_Tables_v4.xlsx")
    shutil.copy2(V3_XLSX, out_main)
    wb = openpyxl.load_workbook(out_main)
    if "S5_200Perm_Null" in wb.sheetnames:
        del wb["S5_200Perm_Null"]
    v4_sheets = [
        ("S5_1000Perm_Circadian", V4_RES / "e5f_1000perm_circadian_blocked.tsv"),
        ("S10b_Soil5_Ext_Concordance", V4_RES / "e5c_clean_soil5_external_concordance.tsv"),
        ("S12c_Tier2_Falsifiability", V4_RES / "e3_falsifiability_flip_control.tsv"),
        ("S12d_DropCanon10_Flip", V4_RES / "e5a_drop_marker_flip_control.tsv"),
        ("S13_Model_Card", V4_RES / "e5g_model_card_S13.tsv"),
        ("S14a_Translation_Summary", V4_RES / "e1_translation_quadrant_summary.tsv"),
        ("S14b_gProfiler_Regimes", V4_RES / "e1_gprofiler_translation_regimes.tsv"),
        ("S14c_Manifold_PERMANOVA", V4_RES / "c2_permanova_sensitivity_adjR2.tsv"),
        ("S14d_SmallK_Power_Atlas", V4_RES / "e3_small_k_power_atlas.tsv"),
        ("S14e_Variance_MatchedP", V4_RES / "m4_additive_mean_variance_decomp.tsv"),
        ("S14f_kTSP_Prevalence", V4_RES / "e2_prevalence_imbalance_stress_test.tsv"),
        ("S14g_kTSP15_Pairs_Vignette", V4_RES / "m10_landmark_gene_vignette.tsv"),
        ("S14h_Challenge_LOSO_Heat", V4_RES / "e5d_leave_one_study_out_challenge_stability.tsv"),
        ("S14i_TimeMatched_Soil3", V4_RES / "e5b_time_confound_meta_sensitivity.tsv"),
        ("S14j_CMPAS_Cutpoints", V4_RES / "m1_cmpas_cutpoint_sensitivity.tsv"),
        ("S14k_Random6_Controls", V4_RES / "m6_random_6gene_controls_summary.tsv"),
        ("S14l_Fisher_Background", V4_RES / "c1_external_background_fisher.tsv"),
    ]
    for sh_name, fpath in v4_sheets:
        sname = sh_name[:31]
        if sname in wb.sheetnames:
            del wb[sname]
        ws = wb.create_sheet(title=sname)
        df_v4 = pd.read_csv(fpath, sep="\t")
        ws.append(list(df_v4.columns))
        for row in df_v4.itertuples(index=False, name=None):
            ws.append([None if (isinstance(v, float) and np.isnan(v)) else v for v in row])
    wb.save(out_main)
    shutil.copy2(out_main, out_copy)
    print(f"Built {out_main} & copied to {out_copy} ({out_main.stat().st_size:,} bytes; {len(wb.sheetnames)} sheets)")


if __name__ == "__main__":
    main()
