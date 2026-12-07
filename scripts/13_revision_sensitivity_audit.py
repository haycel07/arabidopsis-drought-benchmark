#!/usr/bin/env python3
"""Comprehensive methodological sensitivity and diagnostic audit for major revision.

Computes:
1. Count-provenance exclusion sensitivity (excluding rounded RSEM GSE181083/GSE225062 and ambiguous GSE236189)
2. Tissue/stage-stratified and leave-one-mimic-study-out cross-paradigm sensitivity
3. 2x2 factorial leakage decomposition (pre-screening vs partition/estimand vs interaction) + CIs
4. External calibration diagnostics (Brier score, label-free cohort-median centering, control-centering oracle)
5. Exact small-sample Clopper-Pearson CIs + Rank+RF external/challenge comparison
6. Non-circular discovery-only candidate stratification vs held-out external replication
"""

from importlib import import_module
from itertools import combinations
import json
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist
from sklearn.metrics import brier_score_loss, roc_auc_score
from threadpoolctl import threadpool_limits

from ml_data import (
    ABA_SPLIT, BULK_SPLIT, MANNITOL_SPLIT, ROOT, SOIL_SPLIT,
    development_samples, load_expression, load_samples, predict, quant_dir,
    scores, study_and_macro, study_metrics, write_table,
)
from ml_models import ELASTIC, L1, MARKERS, RF, SEED, fit_on


OUT_DIR = ROOT / "results/revision_audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def clopper_pearson(k, n, alpha=0.05):
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def bootstrap_auc_ci(y, p, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    p = np.asarray(p)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    aucs = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos), replace=True),
                              rng.choice(neg, len(neg), replace=True)])
        aucs.append(roc_auc_score(y[idx], p[idx]))
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def run_meta_sensitivity():
    """1. REML meta-analysis excluding rounded RSEM GSE181083."""
    deg_dir = ROOT / "results/deg"
    mod04 = import_module("04_deseq2_meta")
    full_ids = ["GSE134945", "GSE181083", "GSE196602", "GSE201379", "GSE206890", "GSE220276"]
    clean_ids = [c for c in full_ids if c != "GSE181083"]

    def load_effects(cids):
        est = {c: pd.read_csv(deg_dir / f"{c}_deseq2.tsv", sep="\t", index_col="AGI",
                              usecols=["AGI", "log2FoldChange", "lfcSE"], float_precision="round_trip")
               for c in cids}
        return (pd.DataFrame({k: v["log2FoldChange"] for k, v in est.items()}),
                pd.DataFrame({k: v["lfcSE"] for k, v in est.items()}))

    eff_clean, se_clean = load_effects(clean_ids)
    meta_clean = mod04.meta_analyze(eff_clean, se_clean, min_k=3)
    meta_full = pd.read_csv(ROOT / "results/meta/meta_soil_discovery.tsv", sep="\t", index_col="AGI")

    cand_full = set(meta_full.index[
        meta_full["padj_reml"].lt(0.05) & meta_full["beta"].abs().ge(0.5) & meta_full["direction_concordance"].ge(0.75)
    ])
    cand_clean = set(meta_clean.index[
        meta_clean["padj_reml"].lt(0.05) & meta_clean["beta"].abs().ge(0.5) & meta_clean["direction_concordance"].ge(0.75)
    ])
    # Also check k>=4 on clean 5 studies
    meta_clean_k4 = mod04.meta_analyze(eff_clean, se_clean, min_k=4)
    cand_clean_k4 = set(meta_clean_k4.index[
        meta_clean_k4["padj_reml"].lt(0.05) & meta_clean_k4["beta"].abs().ge(0.5) & meta_clean_k4["direction_concordance"].ge(0.75)
    ])

    common = meta_full.index.intersection(meta_clean.index)
    r_beta = float(meta_full.loc[common, "beta"].corr(meta_clean.loc[common, "beta"]))
    rho_beta = float(meta_full.loc[common, "beta"].corr(meta_clean.loc[common, "beta"], method="spearman"))

    summary = {
        "full_6_studies": {
            "n_eligible": int(len(meta_full)),
            "median_I2": float(meta_full["I2"].median()),
            "wald_fdr_hits": int(meta_full["padj_reml"].lt(0.05).sum()),
            "wald_candidates": int(len(cand_full)),
            "knha_fdr_hits": int(meta_full["padj_knha"].lt(0.05).sum()),
        },
        "clean_5_studies_no_GSE181083_min_k3": {
            "n_eligible": int(len(meta_clean)),
            "median_I2": float(meta_clean["I2"].median()),
            "wald_fdr_hits": int(meta_clean["padj_reml"].lt(0.05).sum()),
            "wald_candidates": int(len(cand_clean)),
            "knha_fdr_hits": int(meta_clean["padj_knha"].lt(0.05).sum()),
            "overlap_with_full_110": int(len(cand_full & cand_clean)),
            "sign_agreement_among_full_110": int(
                (np.sign(meta_full.loc[list(cand_full & set(meta_clean.index)), "beta"]) ==
                 np.sign(meta_clean.loc[list(cand_full & set(meta_clean.index)), "beta"])).sum()
            ),
            "beta_pearson_r_vs_full": r_beta,
            "beta_spearman_rho_vs_full": rho_beta,
        },
        "clean_5_studies_no_GSE181083_min_k4": {
            "n_eligible": int(len(meta_clean_k4)),
            "median_I2": float(meta_clean_k4["I2"].median()),
            "wald_fdr_hits": int(meta_clean_k4["padj_reml"].lt(0.05).sum()),
            "wald_candidates": int(len(cand_clean_k4)),
            "knha_fdr_hits": int(meta_clean_k4["padj_knha"].lt(0.05).sum()),
            "overlap_with_full_110": int(len(cand_full & cand_clean_k4)),
        },
    }
    return summary, meta_full


def run_non_circular_candidates(meta_full):
    """6. Separate discovery-only candidate strata from held-out external replication."""
    loso = pd.read_csv(ROOT / "results/meta/meta_soil_loso_sensitivity.tsv", sep="\t")
    ev = pd.read_csv(ROOT / "results/candidates/evidence_table.tsv", sep="\t")
    deg_222 = pd.read_csv(ROOT / "results/deg/GSE222529_deseq2.tsv", sep="\t", index_col="AGI")
    deg_248 = pd.read_csv(ROOT / "results/deg/GSE248433_deseq2.tsv", sep="\t", index_col="AGI")

    # Discovery-only strata among 110 Wald candidates
    loso_agg = loso.set_index("AGI")[["loso_n_sig_of_6"]].rename(columns={"loso_n_sig_of_6": "n_sig_folds"})
    cand110 = meta_full.loc[
        meta_full["padj_reml"].lt(0.05) & meta_full["beta"].abs().ge(0.5) & meta_full["direction_concordance"].ge(0.75)
    ].join(loso_agg)

    strata = {
        "All_110_Wald_Discovery_Candidates": cand110.index,
        "Core_19_All_6_LOSO_FDR_Sig": cand110.index[cand110["n_sig_folds"].eq(6)],
        "Remaining_91_Partial_LOSO_FDR": cand110.index[cand110["n_sig_folds"].lt(6)],
    }
    rows = []
    for label, genes in strata.items():
        g222 = [g for g in genes if g in deg_222.index and pd.notna(deg_222.loc[g, "log2FoldChange"])]
        g248 = [g for g in genes if g in deg_248.index and pd.notna(deg_248.loc[g, "log2FoldChange"])]
        dir222 = sum(np.sign(meta_full.loc[g, "beta"]) == np.sign(deg_222.loc[g, "log2FoldChange"]) for g in g222)
        sig222 = sum(
            (np.sign(meta_full.loc[g, "beta"]) == np.sign(deg_222.loc[g, "log2FoldChange"]))
            and (deg_222.loc[g, "padj"] < 0.05)
            for g in g222 if pd.notna(deg_222.loc[g, "padj"])
        )
        dir248 = sum(np.sign(meta_full.loc[g, "beta"]) == np.sign(deg_248.loc[g, "log2FoldChange"]) for g in g248)
        sig248 = sum(
            (np.sign(meta_full.loc[g, "beta"]) == np.sign(deg_248.loc[g, "log2FoldChange"]))
            and (deg_248.loc[g, "padj"] < 0.05)
            for g in g248 if pd.notna(deg_248.loc[g, "padj"])
        )
        rows.append({
            "discovery_stratum": label,
            "n_genes": len(genes),
            "gse222529_tested": len(g222),
            "gse222529_dir_match": dir222,
            "gse222529_dir_rate": dir222 / len(g222) if g222 else np.nan,
            "gse222529_full_fdr05_dir_match": sig222,
            "gse248433_tested": len(g248),
            "gse248433_dir_match": dir248,
            "gse248433_dir_rate": dir248 / len(g248) if g248 else np.nan,
            "gse248433_full_fdr05_dir_match": sig248,
        })
    df = pd.DataFrame(rows)
    write_table(OUT_DIR / "non_circular_candidate_replication.tsv", df)
    return df


def run_factorial_leakage():
    """3. 2x2 factorial leakage decomposition from existing leakage_audit_comparison.tsv."""
    tbl = pd.read_csv(ROOT / "results/ml/leakage_audit_comparison.tsv", sep="\t")
    rows = []
    for model, grp in tbl.groupby("model", sort=False):
        by_p = grp.set_index("protocol")
        for metric in ("roc_auc", "balanced_accuracy"):
            l0 = float(by_p.loc["L0_LeakFree_Nested_LOSO", metric])
            l1 = float(by_p.loc["L1_PreScreen_Leak_LOSO", metric])
            l2 = float(by_p.loc["L2_RandomSampleCV_Leak", metric])
            l3 = float(by_p.loc["L3_DoubleLeak_PreScreen_RandomCV", metric])
            l2_sd = float(by_p.loc["L2_RandomSampleCV_Leak", f"{metric}_sd"])
            l3_sd = float(by_p.loc["L3_DoubleLeak_PreScreen_RandomCV", f"{metric}_sd"])
            null_m = float(by_p.loc["Permuted_Null_L0", metric])
            null_sd = float(by_p.loc["Permuted_Null_L0", f"{metric}_sd"])
            rows.append({
                "model": model, "metric": metric,
                "L0": l0, "L1": l1, "L2": l2, "L2_sd": l2_sd, "L3": l3, "L3_sd": l3_sd,
                "Null_mean": null_m, "Null_sd": null_sd,
                "prescreen_effect_LOSO_L1_minus_L0": l1 - l0,
                "prescreen_effect_RandomCV_L3_minus_L2": l3 - l2,
                "partition_effect_NoPreScreen_L2_minus_L0": l2 - l0,
                "partition_effect_WithPreScreen_L3_minus_L1": l3 - l1,
                "interaction_term": (l3 - l2) - (l1 - l0),
                "total_L3_minus_L0": l3 - l0,
            })
    df = pd.DataFrame(rows)
    write_table(OUT_DIR / "factorial_leakage_decomposition.tsv", df)
    return df


def run_ml_sensitivities():
    """1b, 2, 4, 5: Provenance/tissue sensitivity, calibration diagnostics, exact CIs, Rank+RF external."""
    dev = development_samples(include_bulk=True)
    eval_ids = ("GSE222529", "GSE248433", "GSE339580_salt", "GSE339580_heat", "GSE311803")
    ev = load_samples(eval_ids)
    all_samples = pd.concat([dev, ev])
    matrices = {
        rep: load_expression(quant_dir() / f"unified_{rep}.tsv", all_samples.index)
        for rep in ("log2cpm", "rank")
    }

    soil_all = dev.loc[dev["split"].eq(SOIL_SPLIT)]
    soil_clean = soil_all.loc[soil_all["contrast_id"].ne("GSE181083")]  # also mature aerial only!
    aba_all = dev.loc[dev["split"].eq(ABA_SPLIT)]
    aba_clean = aba_all.loc[aba_all["contrast_id"].eq("GSE135607")]
    man_all = dev.loc[dev["split"].eq(MANNITOL_SPLIT)]
    man_aerial = man_all.loc[man_all["contrast_id"].ne("GSE306047")]  # exclude seeds
    ext_soil = ev.loc[ev["split"].eq("soil_external")]
    challenge = ev.loc[ev["split"].eq("challenge_non_drought")]

    sens_rows = []
    with threadpool_limits(limits=1):
        # A. Train L1_LogReg, KnownMarkers_LR, and Rank+RF on (1) Full 6 soil, (2) Clean/Aerial 5 soil
        configs = [
            ("Soil6_Full", soil_all, "log2cpm", L1),
            ("Soil5_CleanAerial_noGSE181083", soil_clean, "log2cpm", L1),
            ("Soil6_Full_KnownMarkers", soil_all, "log2cpm", MARKERS),
            ("Soil5_CleanAerial_KnownMarkers", soil_clean, "log2cpm", MARKERS),
            ("Soil6_Full_RankRF", soil_all, "rank", RF),
            ("Soil5_CleanAerial_RankRF", soil_clean, "rank", RF),
        ]
        target_sets = [
            ("ABA_All3", aba_all),
            ("ABA_Clean1_GSE135607", aba_clean),
            ("Mannitol_All3", man_all),
            ("Mannitol_Aerial2_noSeeds", man_aerial),
            ("External_Soil2", ext_soil),
            ("Challenge_NonDrought3", challenge),
        ]
        pred_frames = []
        for tag, tr, rep, model_name in configs:
            est, params = fit_on(model_name, matrices[rep], tr)
            for tname, te in target_sets:
                p = predict(est, matrices[rep], tr, te, scenario=tag, target_set=tname,
                            representation=rep, model=model_name)
                pred_frames.append(p)
                for cid, blk in p.groupby("contrast_id", sort=False):
                    sc = scores(blk["label"], blk["probability"])
                    auc_lo, auc_hi = bootstrap_auc_ci(blk["label"], blk["probability"], n_boot=2000, seed=SEED)
                    y = blk["label"].to_numpy()
                    pr = blk["probability"].to_numpy()
                    brier = float(brier_score_loss(y, pr))
                    # Label-free cohort-median calibration diagnostic (center logits around cohort median -> prob 0.5)
                    med = float(np.median(pr))
                    # Rank/median-centered decision: >= cohort median (strictly label-free!)
                    dec_med = (pr > med).astype(int) if (pr == med).sum() == 1 else (pr >= med).astype(int)
                    # Better: exact top-50% or median-centered logit
                    eps = 1e-6
                    logits = np.log(np.clip(pr, eps, 1 - eps) / (1 - np.clip(pr, eps, 1 - eps)))
                    pr_med_cal = 1.0 / (1.0 + np.exp(-(logits - np.median(logits))))
                    sc_med = scores(y, pr_med_cal)
                    # Oracle control-mean centering diagnostic (uses control labels; diagnostic only)
                    ctrl_mean_logit = float(np.mean(logits[y == 0]))
                    pr_ctrl_cal = 1.0 / (1.0 + np.exp(-(logits - ctrl_mean_logit)))
                    sc_ctrl = scores(y, pr_ctrl_cal)

                    n_t = int((y == 1).sum())
                    n_c = int((y == 0).sum())
                    tp = int(((y == 1) & (pr >= 0.5)).sum())
                    fp = int(((y == 0) & (pr >= 0.5)).sum())
                    tp_lo, tp_hi = clopper_pearson(tp, n_t)
                    fp_lo, fp_hi = clopper_pearson(fp, n_c)

                    sens_rows.append({
                        "scenario": tag, "representation": rep, "model": model_name,
                        "target_set": tname, "contrast_id": cid,
                        "n_control": n_c, "n_treated": n_t,
                        "roc_auc": sc["roc_auc"], "auc_boot_ci_lo": auc_lo, "auc_boot_ci_hi": auc_hi,
                        "bacc_05": sc["balanced_accuracy"],
                        "sens_05": sc["sensitivity"], "sens_cp_lo": tp_lo, "sens_cp_hi": tp_hi,
                        "spec_05": sc["specificity"], "fp_rate_05": fp / n_c,
                        "fp_cp_lo": fp_lo, "fp_cp_hi": fp_hi,
                        "brier": brier,
                        "mean_prob_control": float(pr[y == 0].mean()),
                        "mean_prob_treated": float(pr[y == 1].mean()),
                        "bacc_labelfree_median_cal": sc_med["balanced_accuracy"],
                        "sens_labelfree_median_cal": sc_med["sensitivity"],
                        "spec_labelfree_median_cal": sc_med["specificity"],
                        "bacc_oracle_ctrl_cal": sc_ctrl["balanced_accuracy"],
                    })

        # B. Leave-One-Mimic-Study-Out reverse transfer to Soil_Discovery
        lomo_rows = []
        for arm_name, arm_df in (("Mimic_ABA", aba_all), ("Mimic_Mannitol", man_all)):
            cids = sorted(arm_df["contrast_id"].unique())
            for drop_cid in cids:
                sub = arm_df.loc[arm_df["contrast_id"].ne(drop_cid)]
                est, _ = fit_on(L1, matrices["log2cpm"], sub)
                p = predict(est, matrices["log2cpm"], sub, soil_all, arm=arm_name, dropped=drop_cid)
                by_s = study_metrics(p, ["arm", "dropped"])
                lomo_rows.append({
                    "source_arm": arm_name, "dropped_study": drop_cid,
                    "kept_studies": "|".join(sorted(sub["contrast_id"].unique())),
                    "soil_macro_auc": float(by_s["roc_auc"].mean()),
                    "soil_min_auc": float(by_s["roc_auc"].min()),
                    "soil_max_auc": float(by_s["roc_auc"].max()),
                    "soil_macro_bacc": float(by_s["balanced_accuracy"].mean()),
                })

    sens_df = pd.DataFrame(sens_rows)
    lomo_df = pd.DataFrame(lomo_rows)
    write_table(OUT_DIR / "provenance_tissue_calibration_sensitivity.tsv", sens_df)
    write_table(OUT_DIR / "leave_one_mimic_out_transfer.tsv", lomo_df)
    return sens_df, lomo_df


def main():
    meta_summary, meta_full = run_meta_sensitivity()
    non_circ = run_non_circular_candidates(meta_full)
    fact = run_factorial_leakage()
    sens_df, lomo_df = run_ml_sensitivities()

    # Summarize thermal exact CIs (0/16 pooled, 0/6 GSE339580_heat, 0/10 GSE311803)
    exact_cis = {
        "thermal_pooled_0_of_16": clopper_pearson(0, 16),
        "thermal_treated_0_of_8": clopper_pearson(0, 8),
        "gse339580_heat_0_of_6": clopper_pearson(0, 6),
        "gse311803_heat_0_of_10": clopper_pearson(0, 10),
        "gse339580_salt_treated_3_of_3": clopper_pearson(3, 3),
        "gse248433_frozen_sens_1_of_6": clopper_pearson(1, 6),
        "gse222529_frozen_sens_3_of_3": clopper_pearson(3, 3),
    }
    report = {
        "meta_provenance_sensitivity": meta_summary,
        "exact_clopper_pearson_95ci": exact_cis,
    }
    (OUT_DIR / "revision_audit_summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("=== META PROVENANCE SENSITIVITY ===")
    print(json.dumps(meta_summary, indent=2))
    print("\n=== NON-CIRCULAR CANDIDATE REPLICATION ===")
    print(non_circ.to_string(index=False))
    print("\n=== 2x2 FACTORIAL LEAKAGE DECOMPOSITION ===")
    print(fact[["model", "metric", "L0", "L1", "L2", "L3",
                "prescreen_effect_LOSO_L1_minus_L0", "partition_effect_NoPreScreen_L2_minus_L0",
                "interaction_term", "total_L3_minus_L0"]].to_string(index=False))
    print("\n=== KEY PROVENANCE / CALIBRATION / RANK+RF SENSITIVITY ===")
    cols = ["scenario", "target_set", "contrast_id", "roc_auc", "bacc_05", "sens_05",
            "brier", "bacc_labelfree_median_cal", "bacc_oracle_ctrl_cal"]
    print(sens_df[cols].to_string(index=False))
    print("\n=== LEAVE-ONE-MIMIC-STUDY-OUT REVERSE TRANSFER ===")
    print(lomo_df.to_string(index=False))


if __name__ == "__main__":
    main()
