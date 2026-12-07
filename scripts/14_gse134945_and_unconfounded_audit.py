#!/usr/bin/env python3
"""Diagnostic audit for GSE134945 inversion + unconfounded fixed-k=100 leakage audit."""

from importlib import import_module
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from ml_data import ROOT, SOIL_SPLIT, development_samples, load_expression, quant_dir, scores, write_table
from ml_models import L1, RF, SEED, logistic, fit_select

OUT_DIR = ROOT / "results/revision_audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run_gse134945_meta_check():
    deg_dir = ROOT / "results/deg"
    mod04 = import_module("04_deseq2_meta")
    all6 = ["GSE134945", "GSE181083", "GSE196602", "GSE201379", "GSE206890", "GSE220276"]
    no134 = [c for c in all6 if c != "GSE134945"]
    clean4 = [c for c in no134 if c != "GSE181083"]

    ref_genes = ["AT5G52310", "AT5G52300", "AT5G66400", "AT5G05410", "AT3G14440",
                 "AT2G33380", "AT1G45249", "AT4G34000", "AT2G39800", "AT3G11410"]

    res = {}
    for label, cids, min_k in [
        ("Full_6_studies", all6, 4),
        ("No_GSE134945_5_studies_k3", no134, 3),
        ("No_GSE134945_5_studies_k4", no134, 4),
        ("No_GSE134945_No_GSE181083_4_studies_k3", clean4, 3),
    ]:
        est = {c: pd.read_csv(deg_dir / f"{c}_deseq2.tsv", sep="\t", index_col="AGI",
                              usecols=["AGI", "log2FoldChange", "lfcSE"], float_precision="round_trip")
               for c in cids}
        eff = pd.DataFrame({k: v["log2FoldChange"] for k, v in est.items()})
        se = pd.DataFrame({k: v["lfcSE"] for k, v in est.items()})
        meta = mod04.meta_analyze(eff, se, min_k=min_k)
        cands = meta.loc[meta["padj_reml"].lt(0.05) & meta["beta"].abs().ge(0.5) & meta["direction_concordance"].ge(0.75)]
        ref_sub = meta.loc[meta.index.intersection(ref_genes), ["k", "beta", "I2", "padj_reml", "padj_knha"]]
        res[label] = {
            "n_eligible": int(len(meta)),
            "median_I2": float(meta["I2"].median()),
            "wald_fdr05": int(meta["padj_reml"].lt(0.05).sum()),
            "wald_candidates": int(len(cands)),
            "knha_fdr05": int(meta["padj_knha"].lt(0.05).sum()),
            "ref_genes_wald_sig": int(ref_sub["padj_reml"].lt(0.05).sum()),
            "ref_genes_median_beta": float(ref_sub["beta"].median()),
            "ref_genes_median_I2": float(ref_sub["I2"].median()),
        }
        if label == "No_GSE134945_5_studies_k4":
            write_table(OUT_DIR / "meta_soil_no_GSE134945_k4.tsv", meta.reset_index())
            print("\n=== CANONICAL MARKERS WITHOUT GSE134945 (k>=4) ===")
            print(ref_sub.to_string())
    print("=== GSE134945 EXCLUSION META SENSITIVITY ===")
    print(json.dumps(res, indent=2))
    return res


def fixed_k_leakage_audit(matrix, y, groups, cohort_label, k_fixed=100):
    """Unconfounded fixed-k=100 leakage audit comparing L0, L1_Unsup, L1_Sup, L2, L3."""
    def eval_protocol(proto, seed=42):
        X = matrix.copy()
        if proto == "L1_Unsup_Var100":
            top_cols = X.var(axis=0).nlargest(k_fixed).index
            X = X[top_cols]
        elif proto in ("L1_Sup_PreScreen100", "L3_DoubleLeak100"):
            sel = fit_select(SelectKBest(f_classif, k=k_fixed), X, y)
            X = X.loc[:, sel.get_support()]

        random_cv = proto in ("L2_RandomCV", "L3_DoubleLeak100")
        splits = (StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(X, y)
                  if random_cv else LeaveOneGroupOut().split(X, y, groups))
        probs = np.full(len(y), np.nan)
        for tr, te in splits:
            if proto in ("L0_Nested_LOSO", "L2_RandomCV"):
                pipe = Pipeline([
                    ("var", VarianceThreshold()),
                    ("sel", SelectKBest(f_classif, k=k_fixed)),
                    ("scale", StandardScaler()),
                    ("clf", logistic("l1", solver="liblinear", C=0.5)),
                ])
            else:
                pipe = Pipeline([
                    ("scale", StandardScaler()),
                    ("clf", logistic("l1", solver="liblinear", C=0.5)),
                ])
            pipe.fit(X.iloc[tr], y[tr])
            probs[te] = pipe.predict_proba(X.iloc[te])[:, 1]
        by_s = [scores(y[groups == g], probs[groups == g]) for g in sorted(set(groups))]
        return float(np.mean([r["roc_auc"] for r in by_s])), float(np.mean([r["balanced_accuracy"] for r in by_s]))

    rows = []
    for proto, seeds in [
        ("L0_Nested_LOSO", [42]),
        ("L1_Unsup_Var100", [42]),
        ("L1_Sup_PreScreen100", [42]),
        ("L2_RandomCV", list(range(42, 52))),
        ("L3_DoubleLeak100", list(range(42, 52))),
    ]:
        vals = [eval_protocol(proto, s) for s in seeds]
        aucs = [v[0] for v in vals]
        baccs = [v[1] for v in vals]
        rows.append({
            "cohort": cohort_label, "protocol": proto, "n_repeats": len(seeds),
            "roc_auc": float(np.mean(aucs)), "roc_auc_sd": float(np.std(aucs, ddof=1)) if len(aucs) > 1 else 0.0,
            "bacc": float(np.mean(baccs)), "bacc_sd": float(np.std(baccs, ddof=1)) if len(baccs) > 1 else 0.0,
        })
    df = pd.DataFrame(rows)
    l0_auc = df.loc[df["protocol"].eq("L0_Nested_LOSO"), "roc_auc"].iloc[0]
    l0_bacc = df.loc[df["protocol"].eq("L0_Nested_LOSO"), "bacc"].iloc[0]
    df["delta_auc"] = df["roc_auc"] - l0_auc
    df["delta_bacc"] = df["bacc"] - l0_bacc
    return df


def main():
    meta_res = run_gse134945_meta_check()
    dev = development_samples(include_bulk=False)
    soil6 = dev.loc[dev["split"].eq(SOIL_SPLIT)]
    soil5 = soil6.loc[soil6["contrast_id"].ne("GSE134945")]
    mat = load_expression(quant_dir() / "unified_log2cpm.tsv", soil6.index)

    with threadpool_limits(limits=1):
        df6 = fixed_k_leakage_audit(mat.loc[soil6.index], soil6["label"].to_numpy(), soil6["study_group_id"].to_numpy(), "Soil6_Full")
        df5 = fixed_k_leakage_audit(mat.loc[soil5.index], soil5["label"].to_numpy(), soil5["study_group_id"].to_numpy(), "Soil5_noGSE134945")
    comb = pd.concat([df6, df5], ignore_index=True)
    write_table(OUT_DIR / "unconfounded_fixed_k100_leakage.tsv", comb)
    print("\n=== UNCONFOUNDED FIXED-K=100 LEAKAGE AUDIT (L1_LogReg C=0.5) ===")
    print(comb.to_string(index=False))

    # Also print External_Soil2 and Challenge_NonDrought3 from previous audit table
    prev = pd.read_csv(OUT_DIR / "provenance_tissue_calibration_sensitivity.tsv", sep="\t")
    sub = prev.loc[prev["target_set"].isin(["External_Soil2", "Challenge_NonDrought3"])]
    print("\n=== EXTERNAL & CHALLENGE CALIBRATION + RANK+RF SUMMARY ===")
    cols = ["scenario", "contrast_id", "roc_auc", "auc_boot_ci_lo", "auc_boot_ci_hi",
            "bacc_05", "sens_05", "brier", "bacc_labelfree_median_cal", "bacc_oracle_ctrl_cal"]
    print(sub[cols].to_string(index=False))


if __name__ == "__main__":
    main()
