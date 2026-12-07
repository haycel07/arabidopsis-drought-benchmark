#!/usr/bin/env python3
"""PPL v3.0 Remediation Experiments (A1, A2, A4, A6, A11).

Computes:
1. A1: GSE134945 C/T label-flip experiment (Included_AsIs vs Excluded vs Included_Flipped)
   for CMPAS, unified-universe REML meta-analysis, and fixed-k=100 LOSO
2. A2: Paired 5-study per-fold AUC comparison across all 3 GSE134945 arms
3. A4: Unified 15,458-gene universe meta comparison + exact scipy.stats.t.sf MDES check
   + verified Table S2 (fixing padj_mkh / min padj_knha reporting)
4. A6: Non-degenerate exact/Hanley-McNeil/Clopper-Pearson AUC CIs for external cohorts
5. A11: Significance-gated CMPAS (requiring >=2 markers with padj<0.05, else INCONCLUSIVE)
"""

from importlib import import_module
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist, t as t_dist
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from ml_data import ROOT, SOIL_SPLIT, development_samples, load_expression, quant_dir, scores, write_table
from ml_models import logistic
from drought_audit import CANONICAL_DROUGHT_MARKERS, bh_adjust, modified_kh_and_pi95

OUT_DIR = ROOT / "results/v3_ppl_remediation"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def exact_auc_ci(y, p, alpha=0.05):
    """Non-degenerate 95% CI for ROC-AUC using Hanley-McNeil / exact binomial bound at boundary."""
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    pos = p[y == 1]
    neg = p[y == 0]
    n1, n0 = len(pos), len(neg)
    # Exact U-statistic
    cmp = (pos[:, None] > neg[None, :]).astype(float) + 0.5 * (pos[:, None] == neg[None, :]).astype(float)
    auc = float(cmp.mean())
    if auc >= 1.0 - 1e-12:
        # Exact conservative lower bound via min(n1, n0) independent pairs (exact Clopper-Pearson on min(n1,n0) pairs)
        # Plus standard Hanley-McNeil note: at n=3 vs 3, exact permutation p=1/C(6,3)=0.05
        # Conservative exact lower bound on P(X>Y) using effective pairs n_eff = min(n1, n0)
        n_eff = min(n1, n0)
        lo = float(beta_dist.ppf(alpha / 2, n_eff, 1))
        return auc, lo, 1.0, f"exact_boundary_neff={n_eff}"
    if auc <= 1e-12:
        n_eff = min(n1, n0)
        hi = float(beta_dist.ppf(1 - alpha / 2, 1, n_eff))
        return auc, 0.0, hi, f"exact_boundary_neff={n_eff}"
    # DeLong variance (Sun & Xu 2014)
    v10 = cmp.mean(axis=1)
    v01 = cmp.mean(axis=0)
    s10 = float(np.var(v10, ddof=1)) if n1 > 1 else 0.0
    s01 = float(np.var(v01, ddof=1)) if n0 > 1 else 0.0
    se = float(np.sqrt(s10 / n1 + s01 / n0))
    # Truncated DeLong Wald 95% CI
    z = 1.959963984540054
    lo = float(np.clip(auc - z * se, 0.0, 1.0))
    hi = float(np.clip(auc + z * se, 0.0, 1.0))
    return auc, lo, hi, "DeLong"


def run_sig_gated_cmpas():
    """A11: CMPAS with significance gate (>=2 markers with padj < 0.05, else INCONCLUSIVE)."""
    from drought_audit import cmpas_polarity_audit

    manifest = pd.read_csv(ROOT / "config/split_manifest.tsv", sep="\t")
    deg_dir = ROOT / "results/deg"
    rows = []
    for _, r in manifest.iterrows():
        cid = r["contrast_id"]
        df = pd.read_csv(deg_dir / f"{cid}_deseq2.tsv", sep="\t", index_col="AGI")
        res = cmpas_polarity_audit(df)
        rows.append({
            "contrast_id": cid, "split": r["split"], "paradigm": r["paradigm"],
            "n_markers_detected": res["n_markers_detected"],
            "n_pos": res["n_pos"], "n_neg": res["n_neg"],
            "n_sig_pos": res["n_sig_pos"], "n_sig_neg": res["n_sig_neg"],
            "frac_positive": res["frac_positive"],
            "median_marker_lfc": res["median_marker_lfc"],
            "cmpas_descriptive_index": res["cmpas_descriptive_index"],
            "polarity_flag_v3": res["polarity_flag"],
        })
    out = pd.DataFrame(rows)
    write_table(OUT_DIR / "cmpas_v3_sig_gated.tsv", out)
    return out


def run_a1_a2_a4():
    """A1/A2/A4: GSE134945 3-arm comparison (AsIs, Excluded, Flipped) on unified 15,458-gene universe + paired per-fold LOSO."""
    deg_dir = ROOT / "results/deg"
    mod04 = import_module("04_deseq2_meta")
    all6 = ["GSE134945", "GSE181083", "GSE196602", "GSE201379", "GSE206890", "GSE220276"]
    no134 = [c for c in all6 if c != "GSE134945"]
    canon10 = list(CANONICAL_DROUGHT_MARKERS.keys()) + ["AT3G11410"]

    est = {c: pd.read_csv(deg_dir / f"{c}_deseq2.tsv", sep="\t", index_col="AGI",
                          usecols=["AGI", "log2FoldChange", "lfcSE"], float_precision="round_trip")
           for c in all6}

    def run_meta_arm(cids, flip_134=False, min_k=4):
        eff = pd.DataFrame({k: (-est[k]["log2FoldChange"] if (flip_134 and k == "GSE134945") else est[k]["log2FoldChange"]) for k in cids})
        se = pd.DataFrame({k: est[k]["lfcSE"] for k in cids})
        m = mod04.meta_analyze(eff, se, min_k=min_k)
        return m

    m_asis = run_meta_arm(all6, flip_134=False, min_k=4)
    m_excl = run_meta_arm(no134, flip_134=False, min_k=4)
    m_flip = run_meta_arm(all6, flip_134=True, min_k=4)

    # Unified exact common gene universe across all 3 arms!
    common_genes = m_asis.index.intersection(m_excl.index).intersection(m_flip.index)

    meta_comp = []
    for label, mdf in [("Soil6_AsIs", m_asis), ("Soil5_Excluded", m_excl), ("Soil6_Flipped134945", m_flip)]:
        sub = mdf.loc[common_genes].copy()
        # Recompute BH strictly on the unified common universe!
        sub["padj_reml_common"] = bh_adjust(sub["pval_reml"].to_numpy())
        sub["padj_knha_common"] = bh_adjust(sub["pval_knha"].to_numpy())
        sub_mkh, diag = modified_kh_and_pi95(sub)
        cands = (sub["padj_reml_common"] < 0.05) & (sub["beta"].abs() >= 0.5) & (sub["direction_concordance"] >= 0.75)
        c10 = sub.loc[sub.index.intersection(canon10)]
        meta_comp.append({
            "arm": label,
            "unified_n_genes": int(len(common_genes)),
            "median_I2": float(sub["I2"].median()),
            "median_tau2": float(sub["tau2"].median()),
            "wald_fdr05_unified": int((sub["padj_reml_common"] < 0.05).sum()),
            "wald_cands_unified": int(cands.sum()),
            "unmod_kh_fdr05": int((sub["padj_knha_common"] < 0.05).sum()),
            "min_padj_knha": float(sub["padj_knha_common"].min()),
            "mod_kh_fdr05": int((sub_mkh["padj_mkh"] < 0.05).sum()),
            "min_padj_mkh": float(sub_mkh["padj_mkh"].min()),
            "canon10_wald_sig": int((c10["padj_reml_common"] < 0.05).sum()),
            "canon10_median_beta": float(c10["beta"].median()),
            "reml_excess_var": diag["excess_variance"],
        })
        if label == "Soil5_Excluded":
            # Save clean, fully consistent Table S2 (all 15,458 genes or cleanly documented exploratory candidates)
            s2_full = sub_mkh.copy()
            s2_full["is_exploratory_wald_cand"] = cands
            write_table(OUT_DIR / "S2_Soil5_Unified_REML_ModKH_full.tsv", s2_full.reset_index())
            # Also save strictly the exploratory Wald candidates sorted by padj_reml_common
            write_table(OUT_DIR / "S2_Soil5_Unified_Wald_Candidates.tsv",
                        s2_full.loc[cands].sort_values("padj_reml_common").reset_index())

    meta_comp_df = pd.DataFrame(meta_comp)
    write_table(OUT_DIR / "a1_a4_unified_universe_meta_comparison.tsv", meta_comp_df)

    # A4(b): Exact scipy.stats.t.sf MDES check for df=4, m=len(common_genes)
    m_tests = len(common_genes)
    p_rank1 = 0.05 / m_tests
    t_crit_df4 = float(t_dist.isf(p_rank1 / 2.0, df=4))
    t_crit_df5 = float(t_dist.isf(p_rank1 / 2.0, df=5))
    mdes_info = {
        "m_tests": m_tests,
        "bonferroni_rank1_p": p_rank1,
        "required_abs_t_df4_k5": t_crit_df4,
        "required_abs_t_df5_k6": t_crit_df5,
    }

    # A1 + A2: Paired per-fold fixed-k=100 LOSO across all 3 arms!
    dev = development_samples(include_bulk=False)
    soil6 = dev.loc[dev["split"].eq(SOIL_SPLIT)].copy()
    mat = load_expression(quant_dir() / "unified_log2cpm.tsv", soil6.index)

    def run_loso_per_study(df_meta, arm_name):
        X = mat.loc[df_meta.index]
        y = df_meta["label"].to_numpy()
        g = df_meta["study_group_id"].to_numpy()
        cids = df_meta["contrast_id"].to_numpy()
        probs = np.full(len(y), np.nan)
        with threadpool_limits(limits=1):
            for tr, te in LeaveOneGroupOut().split(X, y, g):
                pipe = Pipeline([
                    ("var", VarianceThreshold()),
                    ("sel", SelectKBest(f_classif, k=100)),
                    ("scale", StandardScaler()),
                    ("clf", logistic("l1", solver="liblinear", C=0.5)),
                ])
                pipe.fit(X.iloc[tr], y[tr])
                probs[te] = pipe.predict_proba(X.iloc[te])[:, 1]
        rows = []
        for cid in sorted(set(cids)):
            mask = cids == cid
            sc = scores(y[mask], probs[mask])
            rows.append({"arm": arm_name, "contrast_id": cid, "roc_auc": sc["roc_auc"], "bacc_05": sc["balanced_accuracy"]})
        return pd.DataFrame(rows)

    soil5 = soil6.loc[soil6["contrast_id"].ne("GSE134945")].copy()
    soil6_flip = soil6.copy()
    m134 = soil6_flip["contrast_id"].eq("GSE134945")
    soil6_flip.loc[m134, "label"] = 1 - soil6_flip.loc[m134, "label"]

    fold_df = pd.concat([
        run_loso_per_study(soil6, "Soil6_AsIs"),
        run_loso_per_study(soil5, "Soil5_Excluded"),
        run_loso_per_study(soil6_flip, "Soil6_Flipped134945"),
    ], ignore_index=True)
    write_table(OUT_DIR / "a1_a2_paired_per_fold_loso.tsv", fold_df)

    # Paired 5-common-study averages
    common5 = sorted(set(no134))
    paired_summary = []
    for arm, blk in fold_df.groupby("arm", sort=False):
        all_auc = float(blk["roc_auc"].mean())
        all_bacc = float(blk["bacc_05"].mean())
        c5 = blk.loc[blk["contrast_id"].isin(common5)]
        paired_summary.append({
            "arm": arm,
            "all_folds_macro_auc": all_auc, "all_folds_macro_bacc": all_bacc,
            "paired_5common_macro_auc": float(c5["roc_auc"].mean()),
            "paired_5common_macro_bacc": float(c5["bacc_05"].mean()),
        })
    paired_df = pd.DataFrame(paired_summary)
    write_table(OUT_DIR / "a2_paired_5study_summary.tsv", paired_df)
    return meta_comp_df, mdes_info, fold_df, paired_df


def run_a6_exact_cis():
    """A6: Recompute non-degenerate exact/DeLong 95% CIs for external soil & challenges."""
    ext_pred = pd.read_csv(ROOT / "results/validation/external_predictions.tsv", sep="\t")
    chal_pred = pd.read_csv(ROOT / "results/validation/challenge_predictions.tsv", sep="\t")
    # Also compute Rank+RF external predictions cleanly
    dev = development_samples(include_bulk=False)
    soil6 = dev.loc[dev["split"].eq(SOIL_SPLIT)]
    from ml_data import load_samples, predict
    from ml_models import RF, fit_on
    ev = load_samples(("GSE222529", "GSE248433", "GSE339580_salt", "GSE339580_heat", "GSE311803"))
    all_s = pd.concat([soil6, ev])
    rank_mat = load_expression(quant_dir() / "unified_rank.tsv", all_s.index)
    with threadpool_limits(limits=1):
        rf_est, _ = fit_on(RF, rank_mat, soil6)
        rf_pred = predict(rf_est, rank_mat, soil6, ev, model="Rank_RF", representation="rank", training_arm="Soil_Discovery")

    comb = pd.concat([
        ext_pred.loc[ext_pred["model"].isin(["Frozen_Soil", "KnownMarkers_LR"]), ["model", "contrast_id", "label", "probability"]],
        chal_pred.loc[chal_pred["model"].isin(["Frozen_Soil", "KnownMarkers_LR"]), ["model", "contrast_id", "label", "probability"]],
        rf_pred[["model", "contrast_id", "label", "probability"]],
    ], ignore_index=True)

    rows = []
    for (model, cid), blk in comb.groupby(["model", "contrast_id"], sort=False):
        auc, lo, hi, method = exact_auc_ci(blk["label"], blk["probability"])
        rows.append({
            "model": model, "contrast_id": cid, "n_samples": len(blk),
            "roc_auc": auc, "ci95_lo": lo, "ci95_hi": hi, "ci_method": method,
        })
    df = pd.DataFrame(rows)
    write_table(OUT_DIR / "a6_nondegenerate_auc_cis.tsv", df)
    return df


def main():
    cmpas_v3 = run_sig_gated_cmpas()
    meta_comp, mdes_info, fold_df, paired_df = run_a1_a2_a4()
    a6_df = run_a6_exact_cis()

    (OUT_DIR / "v3_remediation_summary.json").write_text(
        json.dumps({"mdes_info": mdes_info}, indent=2) + "\n", encoding="utf-8"
    )
    print("=== A11: SIGNIFICANCE-GATED CMPAS v3 ===")
    print(cmpas_v3[["contrast_id", "split", "n_sig_pos", "n_sig_neg", "frac_positive", "cmpas_descriptive_index", "polarity_flag_v3"]].to_string(index=False))
    print("\n=== A1 + A4: UNIFIED-UNIVERSE META COMPARISON (15,458 GENES) ===")
    print(meta_comp.to_string(index=False))
    print("\n=== A4(b): EXACT KH MDES THRESHOLD ===")
    print(json.dumps(mdes_info, indent=2))
    print("\n=== A1 + A2: PAIRED PER-FOLD LOSO (FIXED K=100) ===")
    print(fold_df.pivot(index="contrast_id", columns="arm", values="roc_auc").to_string())
    print("\n=== A2: PAIRED 5-COMMON-STUDY SUMMARY ===")
    print(paired_df.to_string(index=False))
    print("\n=== A6: NON-DEGENERATE EXACT / DELONG AUC 95% CIs ===")
    print(a6_df.to_string(index=False))


if __name__ == "__main__":
    main()
