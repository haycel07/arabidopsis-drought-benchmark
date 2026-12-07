#!/usr/bin/env python3
"""Fast parallel 200-permutation unconfounded fixed-k=100 null test + summary JSON."""

from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from ml_data import ROOT, SOIL_SPLIT, development_samples, load_expression, quant_dir, scores, write_table
from ml_models import logistic

OUT_DIR = ROOT / "results/v2_experiments"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CANONICAL_10 = {
    "AT5G52310", "AT5G52300", "AT5G66400", "AT5G05410", "AT3G14440",
    "AT2G33380", "AT1G45249", "AT4G34000", "AT2G39800", "AT3G11410",
}


def fast_top_k_indices(X_tr, y_tr, k=100):
    """Exact vectorized 2-class ANOVA F-statistic (identical to f_classif) in pure NumPy."""
    m1 = y_tr == 1
    m0 = ~m1
    n1, n0 = m1.sum(), m0.sum()
    mu1 = X_tr[m1].mean(axis=0)
    mu0 = X_tr[m0].mean(axis=0)
    var1 = X_tr[m1].var(axis=0, ddof=0) * n1
    var0 = X_tr[m0].var(axis=0, ddof=0) * n0
    ss_within = var1 + var0
    diff2 = (mu1 - mu0) ** 2
    valid = ss_within > 1e-12
    f_stat = np.where(valid, diff2 / np.where(valid, ss_within, 1.0), -1.0)
    return np.sort(np.argpartition(f_stat, -k)[-k:])


def eval_one_perm(args):
    X, y_obs, groups, splits, seed, k_fixed = args
    with threadpool_limits(limits=1):
        if seed is None:
            y = y_obs
        else:
            rng = np.random.default_rng(seed)
            y = y_obs.copy()
            for g in sorted(set(groups)):
                m = groups == g
                y[m] = rng.permutation(y_obs[m])
        probs = np.empty(len(y), dtype=float)
        for tr, te in splits:
            idx = fast_top_k_indices(X[tr], y[tr], k=k_fixed)
            scaler = StandardScaler()
            x_tr = scaler.fit_transform(X[tr][:, idx])
            x_te = scaler.transform(X[te][:, idx])
            clf = logistic("l1", solver="liblinear", C=0.5).fit(x_tr, y[tr])
            probs[te] = clf.predict_proba(x_te)[:, 1]
        by_s = [scores(y[groups == g], probs[groups == g]) for g in sorted(set(groups))]
        return float(np.mean([r["roc_auc"] for r in by_s])), float(np.mean([r["balanced_accuracy"] for r in by_s]))


def build_mod_summary():
    deg_dir = ROOT / "results/deg"
    deg_222 = pd.read_csv(deg_dir / "GSE222529_deseq2.tsv", sep="\t", index_col="AGI")
    deg_248 = pd.read_csv(deg_dir / "GSE248433_deseq2.tsv", sep="\t", index_col="AGI")
    summary = {}
    for label in ("Soil6_Full_k4", "Soil5_noGSE134945_k4"):
        res = pd.read_csv(OUT_DIR / f"moderated_kh_{label}.tsv", sep="\t", index_col="AGI")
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
            return {
                "n_genes": int(mask.sum()),
                "canonical_hits_of_10": int(res.index[mask].isin(CANONICAL_10).sum()),
                "gse222529_dir_rate": round(dir222 / len(g222), 4) if g222 else None,
                "gse222529_fdr05_rate": round(sig222 / len(g222), 4) if g222 else None,
                "gse248433_dir_rate": round(dir248 / len(g248), 4) if g248 else None,
            }
        summary[label] = {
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
    (OUT_DIR / "v2_experiments_summary.json").write_text(
        json.dumps({"moderated_kh": summary}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("Wrote v2_experiments_summary.json")


def main():
    build_mod_summary()
    dev = development_samples(include_bulk=False)
    soil6 = dev.loc[dev["split"].eq(SOIL_SPLIT)]
    soil5 = soil6.loc[soil6["contrast_id"].ne("GSE134945")]
    mat = load_expression(quant_dir() / "unified_log2cpm.tsv", soil6.index)

    rows = []
    for label, sub in [("Soil6_Full", soil6), ("Soil5_noGSE134945", soil5)]:
        X = mat.loc[sub.index].to_numpy(dtype=np.float64)
        y_obs = sub["label"].to_numpy()
        groups = sub["study_group_id"].to_numpy()
        splits = list(LeaveOneGroupOut().split(X, y_obs, groups))
        obs_auc, obs_bacc = eval_one_perm((X, y_obs, groups, splits, None, 100))
        jobs = [(X, y_obs, groups, splits, seed, 100) for seed in range(2000, 2200)]
        with ProcessPoolExecutor(max_workers=8) as pool:
            res = list(pool.map(eval_one_perm, jobs, chunksize=10))
        null_aucs = np.array([r[0] for r in res])
        null_baccs = np.array([r[1] for r in res])
        rows.append({
            "cohort": label, "n_permutations": 200,
            "obs_l0_auc": obs_auc, "null_auc_mean": float(null_aucs.mean()),
            "null_auc_sd": float(null_aucs.std(ddof=1)),
            "null_auc_p95": float(np.percentile(null_aucs, 95)),
            "empirical_p_auc": float((1 + np.sum(null_aucs >= obs_auc)) / 201),
            "obs_l0_bacc": obs_bacc, "null_bacc_mean": float(null_baccs.mean()),
            "null_bacc_sd": float(null_baccs.std(ddof=1)),
            "null_bacc_p95": float(np.percentile(null_baccs, 95)),
            "empirical_p_bacc": float((1 + np.sum(null_baccs >= obs_bacc)) / 201),
        })
    df = pd.DataFrame(rows)
    write_table(OUT_DIR / "empirical_null_200perm_fixed_k100.tsv", df)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
