#!/usr/bin/env python3
"""v2.0 Innovative Methodological Experiments for Physiologia Plantarum (SCI Q2).

Implements and verifies:
1. Canonical-Marker Polarity Audit Score (CMPAS) across all 18 contrasts
2. Empirical Bayes Moderated Knapp-Hartung (Moderated-KH, Smyth 2004 squeezeVar)
   vs REML Wald vs Unmodified KH vs Modified KH (q* = max(1, q)) + 95% Prediction Intervals
3. Strictly Inductive Training-Only Gene Universe + Missing-Gene Dropout Stress Test (5/10/20%)
4. Cross-Study Calibration Benchmark (Raw@0.5, LF-MedCal, LF-GeneZ, Oracle) + Continuous
   Single-Sample Drought Severity Index (DSI) across all 18 contrasts
5. Unconfounded Fixed-k=100 200-Permutation Empirical Null Test (Soil6 & Soil5_noGSE134945)
"""

from importlib import import_module
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import digamma, polygamma
from scipy.stats import norm, t as t_dist
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from ml_data import (
    ABA_SPLIT, BULK_SPLIT, MANNITOL_SPLIT, ROOT, SOIL_SPLIT,
    development_samples, load_expression, load_samples, predict, quant_dir,
    scores, write_table,
)
from ml_models import L1, MARKERS, REFERENCE_GENES, RF, SEED, fit_on, logistic

OUT_DIR = ROOT / "results/v2_experiments"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CANONICAL_9 = {
    "AT5G52310": "RD29A",
    "AT5G52300": "RD29B",
    "AT5G66400": "RAB18",
    "AT5G05410": "DREB2A",
    "AT3G14440": "NCED3",
    "AT2G33380": "RD20",
    "AT1G45249": "ABF2",
    "AT4G34000": "ABF3",
    "AT2G39800": "P5CS1",
}


def bh_adjust(pvals):
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    adj = np.empty(n, dtype=float)
    adj[order] = np.minimum.accumulate((ranked * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.clip(adj, 0.0, 1.0)


# ---------------------------------------------------------------------------
# 1. Canonical-Marker Polarity Audit Score (CMPAS)
# ---------------------------------------------------------------------------
def run_cmpas():
    manifest = pd.read_csv(ROOT / "config/split_manifest.tsv", sep="\t")
    deg_dir = ROOT / "results/deg"
    rows = []
    for _, r in manifest.iterrows():
        cid = r["contrast_id"]
        df = pd.read_csv(deg_dir / f"{cid}_deseq2.tsv", sep="\t", index_col="AGI")
        sub = df.loc[df.index.intersection(CANONICAL_9.keys())].dropna(subset=["log2FoldChange", "lfcSE"])
        lfcs = sub["log2FoldChange"].to_numpy()
        ses = sub["lfcSE"].to_numpy()
        zs = lfcs / np.maximum(ses, 1e-6)
        n_det = len(sub)
        n_pos = int((lfcs > 0).sum())
        n_neg = int((lfcs < 0).sum())
        n_sig_pos = int(((lfcs > 0) & (sub["padj"] < 0.05)).sum())
        n_sig_neg = int(((lfcs < 0) & (sub["padj"] < 0.05)).sum())
        # Stouffer combined z across canonical markers (positive = canonical drought polarity)
        stouffer_z = float(np.sum(zs) / np.sqrt(n_det)) if n_det > 0 else np.nan
        median_lfc = float(np.median(lfcs)) if n_det > 0 else np.nan
        frac_pos = n_pos / n_det if n_det > 0 else np.nan
        flag = "INVERTED_POLARITY" if (stouffer_z < -2.0 and frac_pos < 0.35) else (
            "CONCORDANT_POSITIVE" if (stouffer_z > 2.0 and frac_pos >= 0.65) else "WEAK_OR_MIXED"
        )
        rows.append({
            "contrast_id": cid, "split": r["split"], "paradigm": r["paradigm"],
            "n_markers_detected": n_det, "n_pos": n_pos, "n_neg": n_neg,
            "n_sig_pos": n_sig_pos, "n_sig_neg": n_sig_neg,
            "frac_positive": frac_pos, "median_marker_lfc": median_lfc,
            "cmpas_stouffer_z": stouffer_z, "polarity_flag": flag,
        })
    out = pd.DataFrame(rows)
    write_table(OUT_DIR / "cmpas_polarity_audit.tsv", out)
    return out


# ---------------------------------------------------------------------------
# 2. Empirical Bayes Moderated Knapp-Hartung (Moderated-KH)
# ---------------------------------------------------------------------------
def fit_eb_moderated_kh(meta_df):
    """Apply Smyth (2004) Empirical Bayes variance moderation to KH scaling factors q_g."""
    df = meta_df.copy()
    k = df["k"].to_numpy(dtype=float)
    df_g = k - 1.0
    # Reconstruct KH scaling factor q_g from se_knha / se_reml
    # In 04_deseq2_meta.py: se_knha = sqrt(q) * se_reml => q = (se_knha / se_reml)^2
    q_raw = (df["se_knha"].to_numpy() / np.maximum(df["se_reml"].to_numpy(), 1e-12)) ** 2
    q_mod_floor = np.maximum(1.0, q_raw)

    # Smyth (2004) method of moments on log(q_g) for positive q_g
    eps = 1e-4
    q_pos = np.maximum(q_raw, eps)
    z = np.log(q_pos) - digamma(df_g / 2.0) + np.log(df_g / 2.0)
    var_z = float(np.var(z, ddof=1))
    mean_trigamma = float(np.mean(polygamma(1, df_g / 2.0)))
    target_trigamma = max(1e-4, var_z - mean_trigamma)

    # Solve polygamma(1, d0/2) = target_trigamma
    if target_trigamma >= float(polygamma(1, 0.05)):
        d0 = 0.1
    elif target_trigamma <= float(polygamma(1, 500.0)):
        d0 = 1000.0
    else:
        d0 = 2.0 * brentq(lambda x: float(polygamma(1, x)) - target_trigamma, 0.05, 500.0)
    q0 = float(np.exp(np.mean(z) + digamma(d0 / 2.0) - np.log(d0 / 2.0)))

    # Posterior moderated KH factor with Sidik-Jonkman >= 1 floor (never anti-conservative!)
    q_eb = np.maximum(1.0, (d0 * q0 + df_g * q_raw) / (d0 + df_g))
    df_eb = d0 + df_g

    beta = df["beta"].to_numpy()
    se_reml = df["se_reml"].to_numpy()
    tau2 = df["tau2"].to_numpy()

    # Modified KH (q* = max(1, q), df = k-1)
    se_mkh = np.sqrt(q_mod_floor) * se_reml
    p_mkh = 2.0 * t_dist.sf(np.abs(beta / np.maximum(se_mkh, 1e-12)), df=df_g)
    padj_mkh = bh_adjust(p_mkh)

    # Empirical Bayes Moderated-KH (q_eb >= 1, df = d0 + k - 1)
    se_eb = np.sqrt(q_eb) * se_reml
    p_eb = 2.0 * t_dist.sf(np.abs(beta / np.maximum(se_eb, 1e-12)), df=df_eb)
    padj_eb = bh_adjust(p_eb)

    # 95% Prediction Interval (valid for k >= 3, df = k - 2)
    t_pi = t_dist.ppf(0.975, df=np.maximum(1.0, k - 2.0))
    pi_half = t_pi * np.sqrt(tau2 + se_eb ** 2)

    df["q_raw"] = q_raw
    df["q_eb"] = q_eb
    df["se_mkh"] = se_mkh
    df["pval_mkh"] = p_mkh
    df["padj_mkh"] = padj_mkh
    df["se_eb_kh"] = se_eb
    df["df_eb_kh"] = df_eb
    df["pval_eb_kh"] = p_eb
    df["padj_eb_kh"] = padj_eb
    df["pi95_lo"] = beta - pi_half
    df["pi95_hi"] = beta + pi_half
    df["pi95_excludes_zero"] = (df["pi95_lo"] > 0) | (df["pi95_hi"] < 0)
    return df, {"d0": float(d0), "q0": float(q0)}


def run_moderated_meta():
    deg_dir = ROOT / "results/deg"
    mod04 = import_module("04_deseq2_meta")
    meta6 = pd.read_csv(ROOT / "results/meta/meta_soil_discovery.tsv", sep="\t", index_col="AGI")
    meta5 = pd.read_csv(ROOT / "results/revision_audit/meta_soil_no_GSE134945_k4.tsv", sep="\t", index_col="AGI")

    deg_222 = pd.read_csv(deg_dir / "GSE222529_deseq2.tsv", sep="\t", index_col="AGI")
    deg_248 = pd.read_csv(deg_dir / "GSE248433_deseq2.tsv", sep="\t", index_col="AGI")

    summary = {}
    for label, mdf in [("Soil6_Full_k4", meta6), ("Soil5_noGSE134945_k4", meta5)]:
        res, hyper = fit_eb_moderated_kh(mdf)
        write_table(OUT_DIR / f"moderated_kh_{label}.tsv", res.reset_index())

        # Evaluate candidate sets + independent external replication on GSE222529
        def eval_set(mask):
            genes = res.index[mask]
            g222 = [g for g in genes if g in deg_222.index and pd.notna(deg_222.loc[g, "log2FoldChange"])]
            dir222 = sum(np.sign(res.loc[g, "beta"]) == np.sign(deg_222.loc[g, "log2FoldChange"]) for g in g222)
            sig222 = sum(
                (np.sign(res.loc[g, "beta"]) == np.sign(deg_222.loc[g, "log2FoldChange"]))
                and (deg_222.loc[g, "padj"] < 0.05)
                for g in g222 if pd.notna(deg_222.loc[g, "padj"])
            )
            g248 = [g for g in genes if g in deg_248.index and pd.notna(deg_248.loc[g, "log2FoldChange"])]
            dir248 = sum(np.sign(res.loc[g, "beta"]) == np.sign(deg_248.loc[g, "log2FoldChange"]) for g in g248)
            canon_hits = int(res.index[mask].isin(list(CANONICAL_9.keys()) + ["AT3G11410"]).sum())
            return {
                "n_genes": int(mask.sum()),
                "canonical_hits_of_10": canon_hits,
                "gse222529_dir_rate": round(dir222 / len(g222), 4) if g222 else None,
                "gse222529_fdr05_rate": round(sig222 / len(g222), 4) if g222 else None,
                "gse248433_dir_rate": round(dir248 / len(g248), 4) if g248 else None,
            }

        summary[label] = {
            "eb_hyperparams": hyper,
            "Wald_FDR05": eval_set(res["padj_reml"] < 0.05),
            "Unmodified_KH_FDR05": eval_set(res["padj_knha"] < 0.05),
            "Modified_KH_FDR05": eval_set(res["padj_mkh"] < 0.05),
            "EB_Moderated_KH_FDR05": eval_set(res["padj_eb_kh"] < 0.05),
            "EB_Moderated_KH_Candidates": eval_set(
                (res["padj_eb_kh"] < 0.05) & (res["beta"].abs() >= 0.5) & (res["direction_concordance"] >= 0.75)
            ),
            "PI95_Excludes_Zero_among_EB_Cands": int(
                ((res["padj_eb_kh"] < 0.05) & (res["beta"].abs() >= 0.5) &
                 (res["direction_concordance"] >= 0.75) & res["pi95_excludes_zero"]).sum()
            ),
        }
    return summary


# ---------------------------------------------------------------------------
# 3. Continuous Single-Sample Drought Severity Index (DSI) + Inductive/Dropout + Calibration
# ---------------------------------------------------------------------------
def compute_dsi_and_inductive():
    dev = development_samples(include_bulk=True)
    ev = load_samples(("GSE222529", "GSE248433", "GSE339580_salt", "GSE339580_heat", "GSE311803"))
    all_samples = pd.concat([dev, ev])
    rank_mat = load_expression(quant_dir() / "unified_rank.tsv", all_samples.index)
    log_mat = load_expression(quant_dir() / "unified_log2cpm.tsv", all_samples.index)

    # A. Single-sample Continuous Drought Severity Index (DSI) = mean rank of 9 canonical markers
    # (zero training, single-sample, strictly bounded [0, 1], background mean = 0.5)
    markers = [g for g in REFERENCE_GENES if g in rank_mat.columns]
    dsi = rank_mat[markers].mean(axis=1)
    dsi_df = all_samples[["contrast_id", "split", "paradigm", "condition", "label"]].copy()
    dsi_df["dsi_rank_score"] = dsi

    dsi_rows = []
    for cid, blk in dsi_df.groupby("contrast_id", sort=False):
        y = blk["label"].to_numpy()
        s = blk["dsi_rank_score"].to_numpy()
        auc = float(roc_auc_score(y, s))
        c_mean, t_mean = float(s[y == 0].mean()), float(s[y == 1].mean())
        # Label-free cohort-median thresholded BAcc for DSI
        med = float(np.median(s))
        sc_med = scores(y, (s > med).astype(float))
        dsi_rows.append({
            "contrast_id": cid, "split": blk["split"].iloc[0], "paradigm": blk["paradigm"].iloc[0],
            "n_control": int((y == 0).sum()), "n_treated": int((y == 1).sum()),
            "dsi_control_mean": c_mean, "dsi_treated_mean": t_mean,
            "dsi_delta": t_mean - c_mean, "dsi_roc_auc": auc,
            "dsi_labelfree_median_bacc": sc_med["balanced_accuracy"],
        })
    dsi_summary = pd.DataFrame(dsi_rows)
    write_table(OUT_DIR / "continuous_dsi_all18_contrasts.tsv", dsi_summary)

    # B. Strictly Inductive Training-Only Gene Universe + Missing-Gene Dropout (0%, 5%, 10%, 20%)
    # Build log2(CPM+1) solely from the 6 soil_discovery count files' intersection!
    soil_cids = ["GSE134945", "GSE181083", "GSE196602", "GSE201379", "GSE206890", "GSE220276"]
    ext_cids = ["GSE222529", "GSE248433"]
    qdir = quant_dir()
    soil_tables = {c: pd.read_csv(qdir / f"{c}_counts.tsv", sep="\t", index_col="AGI") for c in soil_cids}
    train_universe = sorted(set.intersection(*(set(t.index) for t in soil_tables.values())))

    def to_inductive_log2cpm(count_df, universe, drop_genes=None):
        df = count_df.reindex(universe, fill_value=0.0).astype(float)
        if drop_genes is not None:
            df.loc[drop_genes, :] = 0.0
        lib = df.sum(axis=0).replace(0, 1.0)
        cpm = df.div(lib, axis=1) * 1e6
        return np.log2(cpm + 1.0).T

    soil_train_df = dev.loc[dev["split"].eq(SOIL_SPLIT)]
    X_train_ind = pd.concat([to_inductive_log2cpm(soil_tables[c], train_universe) for c in soil_cids]).loc[soil_train_df.index]
    ext_tables = {c: pd.read_csv(qdir / f"{c}_counts.tsv", sep="\t", index_col="AGI") for c in ext_cids}
    ext_df = ev.loc[ev["split"].eq("soil_external")]

    ind_rows = []
    with threadpool_limits(limits=1):
        l1_ind, _ = fit_on(L1, X_train_ind, soil_train_df)
        km_ind, _ = fit_on(MARKERS, X_train_ind, soil_train_df)

        for drop_rate in (0.0, 0.05, 0.10, 0.20):
            seeds = [42] if drop_rate == 0.0 else list(range(42, 52))
            for mname, est in [("Inductive_L1_LogReg", l1_ind), ("Inductive_KnownMarkers_LR", km_ind)]:
                for cid in ext_cids:
                    blk_meta = ext_df.loc[ext_df["contrast_id"].eq(cid)]
                    aucs, baccs, med_baccs = [], [], []
                    for s in seeds:
                        if drop_rate > 0:
                            rng = np.random.default_rng(s)
                            n_drop = int(round(drop_rate * len(train_universe)))
                            drop_g = rng.choice(train_universe, size=n_drop, replace=False)
                        else:
                            drop_g = None
                        X_ext = to_inductive_log2cpm(ext_tables[cid], train_universe, drop_genes=drop_g).loc[blk_meta.index]
                        pr = est.predict_proba(X_ext)[:, 1]
                        y = blk_meta["label"].to_numpy()
                        sc = scores(y, pr)
                        eps = 1e-6
                        logits = np.log(np.clip(pr, eps, 1 - eps) / (1 - np.clip(pr, eps, 1 - eps)))
                        pr_med = 1.0 / (1.0 + np.exp(-(logits - np.median(logits))))
                        sc_med = scores(y, pr_med)
                        aucs.append(sc["roc_auc"])
                        baccs.append(sc["balanced_accuracy"])
                        med_baccs.append(sc_med["balanced_accuracy"])
                    ind_rows.append({
                        "model": mname, "contrast_id": cid, "train_universe_size": len(train_universe),
                        "dropout_rate": drop_rate, "n_repeats": len(seeds),
                        "roc_auc_mean": float(np.mean(aucs)), "roc_auc_sd": float(np.std(aucs, ddof=1)) if len(aucs) > 1 else 0.0,
                        "bacc05_mean": float(np.mean(baccs)),
                        "labelfree_medcal_bacc_mean": float(np.mean(med_baccs)),
                    })
    ind_df = pd.DataFrame(ind_rows)
    write_table(OUT_DIR / "inductive_universe_and_dropout.tsv", ind_df)

    # C. Label-Free Within-Study Gene Z-Scoring (LF-GeneZ) comparison on External Soil & Challenges
    z_rows = []
    with threadpool_limits(limits=1):
        # Train on per-study z-scored soil_discovery (each study standardized independently, zero labels!)
        def study_zscore(mat, meta):
            parts = []
            for _, blk in meta.groupby("contrast_id", sort=False):
                sub = mat.loc[blk.index]
                mu = sub.mean(axis=0)
                sd = sub.std(axis=0, ddof=0).replace(0, 1.0)
                parts.append((sub - mu) / sd)
            return pd.concat(parts).loc[meta.index]

        X_tr_z = study_zscore(log_mat.loc[soil_train_df.index], soil_train_df)
        X_ev_z = study_zscore(log_mat.loc[ev.index], ev)
        for mname in (L1, MARKERS):
            est_z, _ = fit_on(mname, X_tr_z, soil_train_df)
            p_z = predict(est_z, X_ev_z, soil_train_df, ev, model=f"LF_GeneZ_{mname}")
            for cid, blk in p_z.groupby("contrast_id", sort=False):
                sc = scores(blk["label"], blk["probability"])
                z_rows.append({
                    "model": f"LF_GeneZ_{mname}", "contrast_id": cid,
                    "roc_auc": sc["roc_auc"], "bacc_05": sc["balanced_accuracy"],
                    "sens_05": sc["sensitivity"], "spec_05": sc["specificity"],
                    "brier": float(brier_score_loss(blk["label"], blk["probability"])),
                })
    z_df = pd.DataFrame(z_rows)
    write_table(OUT_DIR / "labelfree_gene_zscore_calibration.tsv", z_df)
    return dsi_summary, ind_df, z_df


# ---------------------------------------------------------------------------
# 4. 200-Permutation Unconfounded Fixed-k=100 Empirical Null Test
# ---------------------------------------------------------------------------
def run_200_perm_null():
    dev = development_samples(include_bulk=False)
    soil6 = dev.loc[dev["split"].eq(SOIL_SPLIT)]
    soil5 = soil6.loc[soil6["contrast_id"].ne("GSE134945")]
    mat = load_expression(quant_dir() / "unified_log2cpm.tsv", soil6.index)

    def eval_l0_fixed(X, y, groups, k_fixed=100):
        probs = np.full(len(y), np.nan)
        for tr, te in LeaveOneGroupOut().split(X, y, groups):
            pipe = Pipeline([
                ("var", VarianceThreshold()),
                ("sel", SelectKBest(f_classif, k=k_fixed)),
                ("scale", StandardScaler()),
                ("clf", logistic("l1", solver="liblinear", C=0.5)),
            ])
            pipe.fit(X.iloc[tr], y[tr])
            probs[te] = pipe.predict_proba(X.iloc[te])[:, 1]
        by_s = [scores(y[groups == g], probs[groups == g]) for g in sorted(set(groups))]
        return float(np.mean([r["roc_auc"] for r in by_s])), float(np.mean([r["balanced_accuracy"] for r in by_s]))

    rows = []
    with threadpool_limits(limits=1):
        for label, sub in [("Soil6_Full", soil6), ("Soil5_noGSE134945", soil5)]:
            X = mat.loc[sub.index]
            y_obs = sub["label"].to_numpy()
            groups = sub["study_group_id"].to_numpy()
            obs_auc, obs_bacc = eval_l0_fixed(X, y_obs, groups)
            null_aucs, null_baccs = [], []
            for seed in range(2000, 2200):
                rng = np.random.default_rng(seed)
                y_perm = y_obs.copy()
                for g in sorted(set(groups)):
                    m = groups == g
                    y_perm[m] = rng.permutation(y_obs[m])
                a, b = eval_l0_fixed(X, y_perm, groups)
                null_aucs.append(a)
                null_baccs.append(b)
            null_aucs = np.asarray(null_aucs)
            null_baccs = np.asarray(null_baccs)
            p_auc = float((1 + np.sum(null_aucs >= obs_auc)) / (len(null_aucs) + 1))
            p_bacc = float((1 + np.sum(null_baccs >= obs_bacc)) / (len(null_baccs) + 1))
            rows.append({
                "cohort": label, "n_permutations": 200,
                "obs_l0_auc": obs_auc, "null_auc_mean": float(null_aucs.mean()),
                "null_auc_sd": float(null_aucs.std(ddof=1)),
                "null_auc_p95": float(np.percentile(null_aucs, 95)),
                "empirical_p_auc": p_auc,
                "obs_l0_bacc": obs_bacc, "null_bacc_mean": float(null_baccs.mean()),
                "null_bacc_sd": float(null_baccs.std(ddof=1)),
                "null_bacc_p95": float(np.percentile(null_baccs, 95)),
                "empirical_p_bacc": p_bacc,
            })
    df = pd.DataFrame(rows)
    write_table(OUT_DIR / "empirical_null_200perm_fixed_k100.tsv", df)
    return df


def main():
    print("Running Pillar 1: CMPAS Polarity Audit...", flush=True)
    cmpas = run_cmpas()
    print(cmpas[["contrast_id", "split", "n_pos", "n_neg", "median_marker_lfc", "cmpas_stouffer_z", "polarity_flag"]].to_string(index=False))

    print("\nRunning Pillar 2: Empirical Bayes Moderated-KH...", flush=True)
    mod_summary = run_moderated_meta()
    print(json.dumps(mod_summary, indent=2))

    print("\nRunning Pillar 3: Continuous DSI, Strictly Inductive Universe + Dropout, and LF-GeneZ...", flush=True)
    dsi_summary, ind_df, z_df = compute_dsi_and_inductive()
    print("\n--- Continuous DSI across 18 contrasts ---")
    print(dsi_summary[["contrast_id", "split", "dsi_control_mean", "dsi_treated_mean", "dsi_delta", "dsi_roc_auc", "dsi_labelfree_median_bacc"]].to_string(index=False))
    print("\n--- Strictly Inductive Universe + Missing-Gene Dropout ---")
    print(ind_df.to_string(index=False))
    print("\n--- Label-Free Within-Study Gene Z-Scoring ---")
    print(z_df.to_string(index=False))

    print("\nRunning Pillar 4: 200-Permutation Unconfounded Null Test...", flush=True)
    perm_df = run_200_perm_null()
    print(perm_df.to_string(index=False))

    (OUT_DIR / "v2_experiments_summary.json").write_text(
        json.dumps({"moderated_kh": mod_summary}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("\nAll v2.0 innovative experiments completed!", flush=True)


if __name__ == "__main__":
    main()
