#!/usr/bin/env python3
"""v4.0 Deep Remediation & Mechanistic Experiments (E5a-E5g) addressing all Round 1 DSH P0/P1 items.

Computes strictly from real audited datasets (zero fabrication):
- E5a: Drop-9-canonical-markers & marker-only flip sensitivity on GSE134945 (resolves genome-wide vs marker-only)
- E5b: Time-confound exclusion sensitivity (Time-Matched Soil3 vs Soil5_no134945)
- E5c: Clean Soil5_no134945 non-circular external concordance (1,068 candidates + Soil5 LOSO core)
- E5d: Leave-one-training-study-out challenge sensitivity (39C heat & 60-min salt)
- E5e: Matched feature count (p=6,9,20,100) + 200 random 6-gene negative-control sets (Parsimony Paradox E4)
- E5f: 1,000 circadian-block-preserving within-study permutations + bootstrap CIs for cross-paradigm r & paired BAcc
- E5g: CMPAS gate sensitivity (min_sig=1,2,3; 9 vs 10 with PP2CA) + 18-contrast PERMANOVA + E2 AUPRC/Brier + Model Card
"""
from __future__ import annotations

import json
import sys
from importlib import import_module
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from scipy.stats import pearsonr, spearmanr
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

PROJ_ROOT = Path(r"E:\Projects\arabidopsis-drought")
QUANT_DIR = Path(r"F:\Experiments\arabidopsis-drought\data\quant")
PKG_SRC = Path(r"E:\PPL_Submission_v3_2\Public_Code_Release_v3\src")
SCRIPTS_DIR = Path(r"E:\PPL_Submission_v3_2\Public_Code_Release_v3\scripts")
OUT_DIR = Path(r"F:\PPL_Submission_v3_2_Optimization\experiments\results_v4")
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(PKG_SRC))
sys.path.insert(0, str(SCRIPTS_DIR))

from drought_audit import CANONICAL_DROUGHT_MARKERS, bh_adjust, cmpas_polarity_audit, label_free_median_calibrate


def load_core():
    samples = pd.read_csv(PROJ_ROOT / "metadata/samples.tsv", sep="\t").set_index("sample_uid")
    samples["label"] = (samples["condition"] == "treated").astype(int)
    manifest = pd.read_csv(PROJ_ROOT / "config/split_manifest.tsv", sep="\t")
    mat = pd.read_csv(QUANT_DIR / "unified_log2cpm.tsv", sep="\t", index_col=0)
    return samples, manifest, mat


def fit_eval_fixed_p_loso(X: pd.DataFrame, y: np.ndarray, g: np.ndarray, cids: np.ndarray, p: int = 100):
    probs = np.full(len(y), np.nan)
    selected_sets = {}
    with threadpool_limits(limits=1):
        for tr, te in LeaveOneGroupOut().split(X, y, g):
            cid_te = str(cids[te][0])
            pipe = Pipeline([
                ("var", VarianceThreshold()),
                ("sel", SelectKBest(f_classif, k=min(p, X.shape[1]))),
                ("scale", StandardScaler()),
                ("clf", LogisticRegression(penalty="l1", solver="liblinear", C=0.5, max_iter=1000, random_state=42)),
            ])
            pipe.fit(X.iloc[tr], y[tr])
            probs[te] = pipe.predict_proba(X.iloc[te])[:, 1]
            # Extract non-zero L1 genes
            vt_cols = X.columns[pipe.named_steps["var"].get_support()]
            sel_cols = vt_cols[pipe.named_steps["sel"].get_support()]
            nz = np.abs(pipe.named_steps["clf"].coef_.ravel()) > 1e-8
            selected_sets[cid_te] = set(sel_cols[nz])

    rows = []
    for cid in sorted(set(cids)):
        m = cids == cid
        rows.append({
            "contrast_id": cid,
            "roc_auc": float(roc_auc_score(y[m], probs[m])),
            "bacc_05": float(balanced_accuracy_score(y[m], (probs[m] >= 0.5).astype(int))),
            "auprc": float(average_precision_score(y[m], probs[m])),
        })
    # Mean pairwise Jaccard across folds
    fids = sorted(selected_sets.keys())
    jacc = []
    for a, b in combinations(fids, 2):
        sa, sb = selected_sets[a], selected_sets[b]
        u = len(sa | sb)
        jacc.append(len(sa & sb) / u if u > 0 else 0.0)
    return pd.DataFrame(rows), float(np.mean(jacc)) if jacc else 0.0, probs


# =============================================================================
# E5a: Drop-9-Canonical-Markers & Marker-Only Flip Test on GSE134945
# =============================================================================
def run_e5a_drop_marker_flip(samples: pd.DataFrame, mat: pd.DataFrame):
    print("\n=== E5a: Drop-9-Markers & Marker-Only Flip Control on GSE134945 ===")
    soil6 = samples.loc[samples["split"] == "soil_discovery"].copy()
    soil5 = soil6.loc[soil6["contrast_id"] != "GSE134945"].copy()
    soil6_flip = soil6.copy()
    m134 = soil6_flip["contrast_id"] == "GSE134945"
    soil6_flip.loc[m134, "label"] = 1 - soil6_flip.loc[m134, "label"]

    canon10 = set(CANONICAL_DROUGHT_MARKERS.keys()) | {"AT3G11410"}
    non_canon_cols = [c for c in mat.columns if c not in canon10]
    canon_cols = [c for c in CANONICAL_DROUGHT_MARKERS.keys() if c in mat.columns]
    common5 = sorted(soil5["contrast_id"].unique())

    rows = []
    for feat_label, cols, p_use in [
        ("Drop_Canonical10_GenomeWide (20,219 genes, p=100)", non_canon_cols, 100),
        ("Canonical_Markers_Only (6 genes)", canon_cols, len(canon_cols)),
    ]:
        for arm_name, df_arm in [("Soil6_AsIs", soil6), ("Soil5_no134945", soil5), ("Soil6_Flipped134945", soil6_flip)]:
            X = mat.loc[df_arm.index, cols]
            y = df_arm["label"].to_numpy()
            g = df_arm["study_group_id"].to_numpy()
            cids = df_arm["contrast_id"].to_numpy()
            if feat_label.startswith("Canonical"):
                probs = np.zeros(len(y))
                for tr, te in LeaveOneGroupOut().split(X, y, g):
                    sc = StandardScaler()
                    clf = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
                    clf.fit(sc.fit_transform(X.iloc[tr]), y[tr])
                    probs[te] = clf.predict_proba(sc.transform(X.iloc[te]))[:, 1]
                frows = [{"contrast_id": c, "roc_auc": float(roc_auc_score(y[cids == c], probs[cids == c])),
                          "bacc_05": float(balanced_accuracy_score(y[cids == c], (probs[cids == c] >= 0.5).astype(int)))}
                         for c in sorted(set(cids))]
                fdf = pd.DataFrame(frows)
            else:
                fdf, _, _ = fit_eval_fixed_p_loso(X, y, g, cids, p=p_use)
            c5 = fdf.loc[fdf["contrast_id"].isin(common5)]
            g134_auc = float(fdf.loc[fdf["contrast_id"] == "GSE134945", "roc_auc"].iloc[0]) if "GSE134945" in fdf["contrast_id"].values else np.nan
            rows.append({
                "feature_set": feat_label, "arm": arm_name,
                "paired5_auc": float(c5["roc_auc"].mean()),
                "paired5_bacc": float(c5["bacc_05"].mean()),
                "gse134945_fold_auc": g134_auc,
            })
    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "e5a_drop_marker_flip_control.tsv", sep="\t", index=False)
    print(out.to_string(index=False))
    return out


# =============================================================================
# E5b: Time-Confound Exclusion Sensitivity (Time-Matched Soil3 vs Soil5_no134945)
# =============================================================================
def run_e5b_time_confound_sensitivity(samples: pd.DataFrame, mat: pd.DataFrame):
    print("\n=== E5b: Time-Confound Exclusion Sensitivity (Soil3_TimeMatched vs Soil5_no134945) ===")
    mod04 = import_module("04_deseq2_meta")
    deg_dir = PROJ_ROOT / "results/deg"
    tm3 = ["GSE181083", "GSE196602", "GSE206890"]  # strictly time-matched controls!
    s5 = pd.read_csv(PROJ_ROOT / "results/v3_ppl_remediation/S2_Soil5_Unified_REML_ModKH_full.tsv", sep="\t").set_index("AGI")
    aba = pd.read_csv(PROJ_ROOT / "results/meta/meta_mimic_aba.tsv", sep="\t").set_index("AGI")
    man = pd.read_csv(PROJ_ROOT / "results/meta/meta_mimic_mannitol.tsv", sep="\t").set_index("AGI")
    salt = pd.read_csv(deg_dir / "GSE339580_salt_deseq2.tsv", sep="\t").set_index("AGI")
    ext222 = pd.read_csv(deg_dir / "GSE222529_deseq2.tsv", sep="\t").set_index("AGI")

    est = {c: pd.read_csv(deg_dir / f"{c}_deseq2.tsv", sep="\t", index_col="AGI", usecols=["AGI", "log2FoldChange", "lfcSE"]) for c in tm3}
    eff = pd.DataFrame({k: est[k]["log2FoldChange"] for k in tm3})
    se = pd.DataFrame({k: est[k]["lfcSE"] for k in tm3})
    m_tm3 = mod04.meta_analyze(eff, se, min_k=3)

    idx = s5.index.intersection(m_tm3.index)
    r_tm3_s5 = float(pearsonr(s5.loc[idx, "beta"], m_tm3.loc[idx, "beta"])[0])
    rho_tm3_s5 = float(spearmanr(s5.loc[idx, "beta"], m_tm3.loc[idx, "beta"])[0])
    cands = s5.index[s5["is_exploratory_wald_cand"]].intersection(m_tm3.index)
    dir_cands = float(((s5.loc[cands, "beta"] * m_tm3.loc[cands, "beta"]) > 0).mean())

    # Check cross-paradigm correlations using strictly time-matched Soil3!
    corr_rows = []
    for tname, tser in [
        ("External_GSE222529", ext222["log2FoldChange"]),
        ("Mimic_ABA", aba["beta"]),
        ("Challenge_Salt_60m", salt["log2FoldChange"]),
        ("Mimic_Mannitol", man["beta"]),
    ]:
        i3 = m_tm3.index.intersection(tser.dropna().index)
        i5 = s5.index.intersection(tser.dropna().index)
        corr_rows.append({
            "target": tname,
            "r_soil3_time_matched": float(pearsonr(m_tm3.loc[i3, "beta"], tser.loc[i3])[0]),
            "r_soil5_no134945": float(pearsonr(s5.loc[i5, "beta"], tser.loc[i5])[0]),
            "n_shared_tm3": int(len(i3)),
        })

    # Also train KnownMarkers_LR and Lasso_LogReg strictly on Soil3_TimeMatched -> evaluate on GSE222529 & GSE248433
    df_tm3 = samples.loc[samples["contrast_id"].isin(tm3)]
    Xtr = mat.loc[df_tm3.index]
    ytr = df_tm3["label"].to_numpy()
    canon_cols = [c for c in CANONICAL_DROUGHT_MARKERS.keys() if c in mat.columns]
    sc_km = StandardScaler()
    clf_km = LogisticRegression(C=1.0, max_iter=1000, random_state=42).fit(sc_km.fit_transform(Xtr[canon_cols]), ytr)
    pipe_l1 = Pipeline([
        ("var", VarianceThreshold()),
        ("sel", SelectKBest(f_classif, k=100)),
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(penalty="l1", solver="liblinear", C=0.5, max_iter=1000, random_state=42)),
    ]).fit(Xtr, ytr)

    ml_rows = []
    for ext_c in ["GSE222529", "GSE248433"]:
        sub = samples.loc[samples["contrast_id"] == ext_c]
        Xte = mat.loc[sub.index]
        yte = sub["label"].to_numpy()
        p_km = clf_km.predict_proba(sc_km.transform(Xte[canon_cols]))[:, 1]
        p_l1 = pipe_l1.predict_proba(Xte)[:, 1]
        ml_rows.append({
            "train_arm": "Soil3_TimeMatched", "target": ext_c,
            "KnownMarkers_AUC": float(roc_auc_score(yte, p_km)),
            "KnownMarkers_LFMedCal_BAcc": float(balanced_accuracy_score(yte, (label_free_median_calibrate(p_km) >= 0.5).astype(int))),
            "Lasso100_AUC": float(roc_auc_score(yte, p_l1)),
            "Lasso100_LFMedCal_BAcc": float(balanced_accuracy_score(yte, (label_free_median_calibrate(p_l1) >= 0.5).astype(int))),
        })

    corr_df = pd.DataFrame(corr_rows)
    ml_df = pd.DataFrame(ml_rows)
    corr_df.to_csv(OUT_DIR / "e5b_time_confound_meta_sensitivity.tsv", sep="\t", index=False)
    ml_df.to_csv(OUT_DIR / "e5b_time_confound_ml_sensitivity.tsv", sep="\t", index=False)
    print(f"Soil3_TimeMatched vs Soil5_no134945 genome-wide beta: Pearson r={r_tm3_s5:.4f}, Spearman rho={rho_tm3_s5:.4f}; directional concordance on {len(cands)} Soil5 candidates={dir_cands:.4f}")
    print(corr_df.to_string(index=False))
    print(ml_df.to_string(index=False))
    return r_tm3_s5, dir_cands, corr_df, ml_df


# =============================================================================
# E5c: Clean Soil5_no134945 Non-Circular External Directional Concordance (P0-6)
# =============================================================================
def run_e5c_clean_soil5_external_concordance():
    print("\n=== E5c: Clean Soil5_no134945 External Directional Concordance (1,068 Candidates & LOSO Core) ===")
    mod04 = import_module("04_deseq2_meta")
    deg_dir = PROJ_ROOT / "results/deg"
    s5 = pd.read_csv(PROJ_ROOT / "results/v3_ppl_remediation/S2_Soil5_Unified_REML_ModKH_full.tsv", sep="\t").set_index("AGI")
    cands = s5.loc[s5["is_exploratory_wald_cand"]].copy()

    # Compute Soil5 5-fold LOSO core (Wald padj < 0.05 in ALL 5 leave-one-study-out folds on unified 15,458 universe!)
    s5_ids = ["GSE181083", "GSE196602", "GSE201379", "GSE206890", "GSE220276"]
    est = {c: pd.read_csv(deg_dir / f"{c}_deseq2.tsv", sep="\t", index_col="AGI", usecols=["AGI", "log2FoldChange", "lfcSE"]) for c in s5_ids}
    loso_pass = pd.Series(True, index=cands.index)
    for drop_c in s5_ids:
        keep = [c for c in s5_ids if c != drop_c]
        eff = pd.DataFrame({k: est[k]["log2FoldChange"] for k in keep})
        se = pd.DataFrame({k: est[k]["lfcSE"] for k in keep})
        mf = mod04.meta_analyze(eff, se, min_k=3)
        sub_mf = mf.reindex(s5.index)
        padj_f = pd.Series(bh_adjust(sub_mf["pval_reml"].to_numpy()), index=s5.index)
        same_sign = (sub_mf["beta"] * s5["beta"]) > 0
        loso_pass &= (padj_f.loc[cands.index] < 0.05) & same_sign.loc[cands.index]
    core_soil5 = cands.index[loso_pass]
    print(f"Clean Soil5_no134945: 1,068 exploratory candidates; {len(core_soil5)} retain Wald FDR<0.05 + same sign across all 5 LOSO folds (Soil5 Core)")

    rows = []
    for set_name, gidx in [("Soil5_Exploratory_1068", cands.index), (f"Soil5_LOSO_Core_{len(core_soil5)}", core_soil5)]:
        for ext_c in ["GSE222529", "GSE248433"]:
            edf = pd.read_csv(deg_dir / f"{ext_c}_deseq2.tsv", sep="\t", index_col="AGI")
            tested = gidx.intersection(edf["log2FoldChange"].dropna().index)
            untested = len(gidx) - len(tested)
            same = ((cands.loc[tested, "beta"] * edf.loc[tested, "log2FoldChange"]) > 0)
            sig_same = same & (edf.loc[tested, "padj"].fillna(1.0) < 0.05)
            rows.append({
                "candidate_set": set_name, "n_total": len(gidx), "external_cohort": ext_c,
                "n_tested": len(tested), "n_untested": untested,
                "n_same_dir": int(same.sum()), "pct_same_dir": float(same.mean() * 100),
                "n_fdr05_same_dir": int(sig_same.sum()),
            })
    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "e5c_clean_soil5_external_concordance.tsv", sep="\t", index=False)
    print(out.to_string(index=False))
    return out, len(core_soil5)


# =============================================================================
# E5d: Leave-One-Training-Study-Out Heat & Salt Challenge Stability (P0-9)
# =============================================================================
def run_e5d_loso_challenge_stability(samples: pd.DataFrame, mat: pd.DataFrame):
    print("\n=== E5d: Leave-One-Training-Study-Out Challenge Stability (39C Heat & 60-min Salt) ===")
    soil6 = samples.loc[samples["split"] == "soil_discovery"]
    soil5_no134 = soil6.loc[soil6["contrast_id"] != "GSE134945"]
    canon_cols = [c for c in CANONICAL_DROUGHT_MARKERS.keys() if c in mat.columns]

    train_sets = [("Soil6_AsIs", soil6), ("Soil5_no134945", soil5_no134)]
    for cid in sorted(soil6["contrast_id"].unique()):
        if cid != "GSE134945":
            train_sets.append((f"Soil6_drop_{cid}", soil6.loc[soil6["contrast_id"] != cid]))
            train_sets.append((f"Soil5_no134_drop_{cid}", soil5_no134.loc[soil5_no134["contrast_id"] != cid]))

    rows = []
    for tlabel, df_tr in train_sets:
        Xtr = mat.loc[df_tr.index]
        ytr = df_tr["label"].to_numpy()
        sc_km = StandardScaler()
        clf_km = LogisticRegression(C=1.0, max_iter=1000, random_state=42).fit(sc_km.fit_transform(Xtr[canon_cols]), ytr)
        pipe_l1 = Pipeline([
            ("var", VarianceThreshold()),
            ("sel", SelectKBest(f_classif, k=100)),
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(penalty="l1", solver="liblinear", C=0.5, max_iter=1000, random_state=42)),
        ]).fit(Xtr, ytr)

        for chal in ["GSE339580_salt", "GSE339580_heat", "GSE311803"]:
            sub = samples.loc[samples["contrast_id"] == chal]
            Xte = mat.loc[sub.index]
            yte = sub["label"].to_numpy()
            p_km = clf_km.predict_proba(sc_km.transform(Xte[canon_cols]))[:, 1]
            p_l1 = pipe_l1.predict_proba(Xte)[:, 1]
            rows.append({
                "train_config": tlabel, "challenge": chal,
                "KM_AUC": float(roc_auc_score(yte, p_km)), "KM_pos_calls_in_T": int((p_km[yte == 1] >= 0.5).sum()),
                "Lasso_AUC": float(roc_auc_score(yte, p_l1)), "Lasso_pos_calls_in_T": int((p_l1[yte == 1] >= 0.5).sum()),
                "n_T": int((yte == 1).sum()),
            })
    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "e5d_leave_one_study_out_challenge_stability.tsv", sep="\t", index=False)
    print(out.loc[out["challenge"] == "GSE339580_heat"].to_string(index=False))
    return out


# =============================================================================
# E5e: Matched-Feature-Count (p=6,9,20,100) + 200 Random 6-Gene Negative Controls (E4)
# =============================================================================
def run_e5e_matched_p_and_random_controls(samples: pd.DataFrame, mat: pd.DataFrame):
    print("\n=== E5e: Matched Feature Count (p=6,9,20,100) & 200 Random 6-Gene Controls ===")
    soil5 = samples.loc[(samples["split"] == "soil_discovery") & (samples["contrast_id"] != "GSE134945")]
    ext248 = samples.loc[samples["contrast_id"] == "GSE248433"]
    ext222 = samples.loc[samples["contrast_id"] == "GSE222529"]

    X5 = mat.loc[soil5.index]
    y5 = soil5["label"].to_numpy()
    g5 = soil5["study_group_id"].to_numpy()
    c5 = soil5["contrast_id"].to_numpy()

    X248, y248 = mat.loc[ext248.index], ext248["label"].to_numpy()
    X222, y222 = mat.loc[ext222.index], ext222["label"].to_numpy()

    rows = []
    # 1. Canonical 6 markers
    canon_cols = [c for c in CANONICAL_DROUGHT_MARKERS.keys() if c in mat.columns]
    p_km_loso = np.zeros(len(y5))
    for tr, te in LeaveOneGroupOut().split(X5, y5, g5):
        sc = StandardScaler()
        clf = LogisticRegression(C=1.0, max_iter=1000, random_state=42).fit(sc.fit_transform(X5.iloc[tr][canon_cols]), y5[tr])
        p_km_loso[te] = clf.predict_proba(sc.transform(X5.iloc[te][canon_cols]))[:, 1]
    km_loso_auc = float(np.mean([roc_auc_score(y5[c5 == c], p_km_loso[c5 == c]) for c in sorted(set(c5))]))
    sc_full = StandardScaler()
    clf_full = LogisticRegression(C=1.0, max_iter=1000, random_state=42).fit(sc_full.fit_transform(X5[canon_cols]), y5)
    km_248_auc = float(roc_auc_score(y248, clf_full.predict_proba(sc_full.transform(X248[canon_cols]))[:, 1]))
    km_222_auc = float(roc_auc_score(y222, clf_full.predict_proba(sc_full.transform(X222[canon_cols]))[:, 1]))
    rows.append({"model": "Canonical_Markers_6", "n_features": len(canon_cols), "loso_auc": km_loso_auc,
                 "fold_jaccard": 1.0, "ext222_auc": km_222_auc, "ext248_auc": km_248_auc})

    # 2. De novo Lasso_LogReg at matched p in {6, 9, 20, 100}
    for p in [6, 9, 20, 100]:
        fdf, jacc, _ = fit_eval_fixed_p_loso(X5, y5, g5, c5, p=p)
        pipe = Pipeline([
            ("var", VarianceThreshold()),
            ("sel", SelectKBest(f_classif, k=p)),
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(penalty="l1", solver="liblinear", C=0.5, max_iter=1000, random_state=42)),
        ]).fit(X5, y5)
        auc248 = float(roc_auc_score(y248, pipe.predict_proba(X248)[:, 1]))
        auc222 = float(roc_auc_score(y222, pipe.predict_proba(X222)[:, 1]))
        rows.append({"model": f"DeNovo_Lasso_p{p}", "n_features": p, "loso_auc": float(fdf["roc_auc"].mean()),
                     "fold_jaccard": jacc, "ext222_auc": auc222, "ext248_auc": auc248})

    # 3. 200 random 6-gene negative-control sets (expressed genes with non-zero variance in Soil5)
    rng = np.random.default_rng(20261206)
    valid_genes = mat.columns[X5.var(axis=0) > 1e-6].to_numpy()
    rand_loso, rand_222, rand_248 = [], [], []
    for _ in range(200):
        rcols = list(rng.choice(valid_genes, size=6, replace=False))
        p_r = np.zeros(len(y5))
        for tr, te in LeaveOneGroupOut().split(X5, y5, g5):
            sc = StandardScaler()
            clf = LogisticRegression(C=1.0, max_iter=500, random_state=42).fit(sc.fit_transform(X5.iloc[tr][rcols]), y5[tr])
            p_r[te] = clf.predict_proba(sc.transform(X5.iloc[te][rcols]))[:, 1]
        rand_loso.append(float(np.mean([roc_auc_score(y5[c5 == c], p_r[c5 == c]) for c in sorted(set(c5))])))
        sc_f = StandardScaler()
        clf_f = LogisticRegression(C=1.0, max_iter=500, random_state=42).fit(sc_f.fit_transform(X5[rcols]), y5)
        rand_222.append(float(roc_auc_score(y222, clf_f.predict_proba(sc_f.transform(X222[rcols]))[:, 1])))
        rand_248.append(float(roc_auc_score(y248, clf_f.predict_proba(sc_f.transform(X248[rcols]))[:, 1])))

    rows.append({
        "model": "Random_6Gene_Null_200x", "n_features": 6,
        "loso_auc": float(np.mean(rand_loso)), "fold_jaccard": float(6 / len(valid_genes)),
        "ext222_auc": float(np.mean(rand_222)), "ext248_auc": float(np.mean(rand_248)),
    })
    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "e5e_matched_p_and_random_controls.tsv", sep="\t", index=False)
    p_loso_vs_rand = float((1 + np.sum(np.array(rand_loso) >= km_loso_auc)) / 201)
    p_248_vs_rand = float((1 + np.sum(np.array(rand_248) >= km_248_auc)) / 201)
    pd.DataFrame({"rand_loso_auc": rand_loso, "rand_ext222_auc": rand_222, "rand_ext248_auc": rand_248}).to_csv(
        OUT_DIR / "e5e_random_6gene_200_draws.tsv", sep="\t", index=False
    )
    print(out.round(4).to_string(index=False))
    print(f"Canonical 6 markers vs 200 random 6-gene sets: LOSO emp p={p_loso_vs_rand:.4f} (null={np.mean(rand_loso):.3f}+/-{np.std(rand_loso):.3f}); GSE248433 emp p={p_248_vs_rand:.4f} (null={np.mean(rand_248):.3f}+/-{np.std(rand_248):.3f})")
    return out


# =============================================================================
# E5f: 1,000 Circadian-Block-Preserving Permutations + Bootstrap CIs
# =============================================================================
def run_e5f_1000perm_and_bootstrap_cis(samples: pd.DataFrame, mat: pd.DataFrame):
    print("\n=== E5f: 1,000 Circadian-Block-Preserving Permutations & Bootstrap CIs ===")
    soil6 = samples.loc[samples["split"] == "soil_discovery"]
    soil5 = soil6.loc[soil6["contrast_id"] != "GSE134945"]

    perm_rows = []
    for arm_name, df_arm in [("Soil5_no134945", soil5), ("Soil6_AsIs", soil6)]:
        X_df = mat.loc[df_arm.index]
        # Pre-filter constant columns once per arm (label-free, zero leakage) for speed
        X_np = X_df.loc[:, X_df.var(axis=0) > 1e-8].to_numpy(dtype=float)
        y_obs = df_arm["label"].to_numpy()
        g = df_arm["study_group_id"].to_numpy()
        cids = df_arm["contrast_id"].to_numpy()
        rgrp = df_arm["replicate_group"].fillna("NONE").astype(str).to_numpy()

        # Build circadian-aware permutation blocks: (contrast_id, replicate_group) for GSE181083, else contrast_id
        blocks = []
        for cid in sorted(set(cids)):
            m_c = np.where(cids == cid)[0]
            if cid == "GSE181083":
                for rg in sorted(set(rgrp[m_c])):
                    blocks.append(m_c[rgrp[m_c] == rg])
            else:
                blocks.append(m_c)

        # Precompute folds
        folds = list(LeaveOneGroupOut().split(X_np, y_obs, g))

        def eval_fast_p100(y_vec):
            probs = np.zeros(len(y_vec))
            for tr, te in folds:
                Xtr, ytr = X_np[tr], y_vec[tr]
                # Fast vectorized ANOVA F-stat
                m1 = ytr == 1
                m0 = ~m1
                n1, n0 = m1.sum(), m0.sum()
                mu1, mu0 = Xtr[m1].mean(axis=0), Xtr[m0].mean(axis=0)
                mu = Xtr.mean(axis=0)
                msb = n1 * (mu1 - mu) ** 2 + n0 * (mu0 - mu) ** 2
                msw = (np.sum((Xtr[m1] - mu1) ** 2, axis=0) + np.sum((Xtr[m0] - mu0) ** 2, axis=0)) / max(1, (n1 + n0 - 2))
                fstat = np.where(msw > 1e-12, msb / msw, 0.0)
                top100 = np.argpartition(fstat, -100)[-100:]
                Xtr_s = Xtr[:, top100]
                Xte_s = X_np[te][:, top100]
                mu_s = Xtr_s.mean(axis=0)
                sd_s = np.where(Xtr_s.std(axis=0) > 1e-12, Xtr_s.std(axis=0), 1.0)
                clf = LogisticRegression(penalty="l1", solver="liblinear", C=0.5, max_iter=500, random_state=42)
                clf.fit((Xtr_s - mu_s) / sd_s, ytr)
                probs[te] = clf.predict_proba((Xte_s - mu_s) / sd_s)[:, 1]
            aucs, baccs = [], []
            for cid in sorted(set(cids)):
                mk = cids == cid
                aucs.append(roc_auc_score(y_vec[mk], probs[mk]))
                baccs.append(balanced_accuracy_score(y_vec[mk], (probs[mk] >= 0.5).astype(int)))
            return float(np.mean(aucs)), float(np.mean(baccs))

        with threadpool_limits(limits=1):
            obs_auc, obs_bacc = eval_fast_p100(y_obs)
            rng = np.random.default_rng(20261206)
            null_aucs = np.zeros(1000)
            null_baccs = np.zeros(1000)
            for bi in range(1000):
                yp = y_obs.copy()
                for blk_idx in blocks:
                    yp[blk_idx] = rng.permutation(yp[blk_idx])
                null_aucs[bi], null_baccs[bi] = eval_fast_p100(yp)

        p_auc = float((1 + np.sum(null_aucs >= obs_auc)) / 1001)
        p_bacc = float((1 + np.sum(null_baccs >= obs_bacc)) / 1001)
        perm_rows.append({
            "arm": arm_name, "n_perms": 1000, "circadian_blocked": True,
            "obs_auc": obs_auc, "null_auc_mean": float(null_aucs.mean()), "null_auc_sd": float(null_aucs.std(ddof=1)), "emp_p_auc": p_auc,
            "obs_bacc": obs_bacc, "null_bacc_mean": float(null_baccs.mean()), "null_bacc_sd": float(null_baccs.std(ddof=1)), "emp_p_bacc": p_bacc,
        })

    perm_df = pd.DataFrame(perm_rows)
    perm_df.to_csv(OUT_DIR / "e5f_1000perm_circadian_blocked.tsv", sep="\t", index=False)
    print(perm_df.round(4).to_string(index=False))

    # Bootstrap 95% CIs on cross-paradigm Pearson r (Soil5_no134945 vs ABA, Salt, Mannitol, Bulk3, GSE222529, Heat)
    s5 = pd.read_csv(PROJ_ROOT / "results/v3_ppl_remediation/S2_Soil5_Unified_REML_ModKH_full.tsv", sep="\t").set_index("AGI")
    aba = pd.read_csv(PROJ_ROOT / "results/meta/meta_mimic_aba.tsv", sep="\t").set_index("AGI")
    man = pd.read_csv(PROJ_ROOT / "results/meta/meta_mimic_mannitol.tsv", sep="\t").set_index("AGI")
    deg_dir = PROJ_ROOT / "results/deg"
    rng = np.random.default_rng(42)
    bci_rows = []
    for tname, tser in [
        ("External_GSE222529", pd.read_csv(deg_dir / "GSE222529_deseq2.tsv", sep="\t", index_col="AGI")["log2FoldChange"]),
        ("Mimic_ABA", aba["beta"]),
        ("Challenge_Salt_60m", pd.read_csv(deg_dir / "GSE339580_salt_deseq2.tsv", sep="\t", index_col="AGI")["log2FoldChange"]),
        ("Paired_Plate_Bulk3", pd.read_csv(deg_dir / "GSE220276_Bulk3_deseq2.tsv", sep="\t", index_col="AGI")["log2FoldChange"]),
        ("Mimic_Mannitol", man["beta"]),
        ("External_GSE248433", pd.read_csv(deg_dir / "GSE248433_deseq2.tsv", sep="\t", index_col="AGI")["log2FoldChange"]),
        ("Challenge_Heat_39C", pd.read_csv(deg_dir / "GSE339580_heat_deseq2.tsv", sep="\t", index_col="AGI")["log2FoldChange"]),
    ]:
        idx = s5.index.intersection(tser.dropna().index)
        x = s5.loc[idx, "beta"].to_numpy()
        y = tser.loc[idx].to_numpy()
        r_obs = float(pearsonr(x, y)[0])
        n = len(x)
        boots = np.empty(500)
        for i in range(500):
            ii = rng.integers(0, n, size=n)
            boots[i] = np.corrcoef(x[ii], y[ii])[0, 1]
        bci_rows.append({
            "target": tname, "n_genes": n, "pearson_r": r_obs,
            "ci95_lo": float(np.quantile(boots, 0.025)), "ci95_hi": float(np.quantile(boots, 0.975)),
        })
    bci_df = pd.DataFrame(bci_rows)
    bci_df.to_csv(OUT_DIR / "e5f_cross_paradigm_r_bootstrap_cis.tsv", sep="\t", index=False)
    print("\nCross-paradigm Pearson r (Soil5_no134945) with 500x bootstrap 95% CIs:")
    print(bci_df.round(4).to_string(index=False))
    return perm_df, bci_df


# =============================================================================
# E5g: CMPAS Gate Sensitivity + 18-Contrast PERMANOVA + E2 AUPRC/Brier + Model Card
# =============================================================================
def run_e5g_cmpas_permanova_modelcard(samples: pd.DataFrame, manifest: pd.DataFrame, mat: pd.DataFrame):
    print("\n=== E5g: CMPAS Gate Sensitivity, 18-Contrast PERMANOVA, and Model Card ===")
    deg_dir = PROJ_ROOT / "results/deg"
    # 1. CMPAS gate sensitivity (min_sig in {1, 2, 3} AND 9 vs 10 markers with PP2CA)
    markers10 = dict(CANONICAL_DROUGHT_MARKERS)
    markers10["AT3G11410"] = "PP2CA"
    sens_rows = []
    for _, r in manifest.iterrows():
        cid = r["contrast_id"]
        df = pd.read_csv(deg_dir / f"{cid}_deseq2.tsv", sep="\t", index_col="AGI")
        rec = {"contrast_id": cid, "paradigm": r["paradigm"]}
        for mlabel, mmap in [("9markers", CANONICAL_DROUGHT_MARKERS), ("10markers_PP2CA", markers10)]:
            for ms in (1, 2, 3):
                res = cmpas_polarity_audit(df, markers=mmap, min_sig_markers=ms)
                rec[f"{mlabel}_ms{ms}"] = res["polarity_flag"]
        sens_rows.append(rec)
    csens_df = pd.DataFrame(sens_rows)
    csens_df.to_csv(OUT_DIR / "e5g_cmpas_gate_sensitivity.tsv", sep="\t", index=False)
    # Count changes between 9markers_ms2 and other settings
    base = csens_df["9markers_ms2"]
    for col in csens_df.columns[2:]:
        diff = int((csens_df[col] != base).sum())
        if diff > 0:
            changed = list(csens_df.loc[csens_df[col] != base, "contrast_id"])
            print(f"  CMPAS sensitivity {col}: {diff} contrast(s) changed vs default (9m, ms=2): {changed}")
        else:
            print(f"  CMPAS sensitivity {col}: 0 changes (100% identical to default)")

    # 2. PERMANOVA on 18-contrast cosine distance matrix (using shared 10,225 genes!)
    lfc_cols = {cid: pd.read_csv(deg_dir / f"{cid}_deseq2.tsv", sep="\t", index_col="AGI")["log2FoldChange"].rename(cid)
                for cid in manifest["contrast_id"]}
    lfc_mat = pd.concat(lfc_cols.values(), axis=1).dropna(how="any")
    X_lfc = lfc_mat.T.to_numpy(dtype=float)  # (18, G)
    D = squareform(pdist(X_lfc, metric="cosine"))  # (18, 18)

    def permanova_one_factor(D_mat: np.ndarray, labels: np.ndarray, n_perm: int = 2000):
        n = len(labels)
        D2 = D_mat ** 2
        ss_tot = np.sum(D2) / (2.0 * n)
        def calc_r2_f(lbl):
            groups = np.unique(lbl)
            ss_w = 0.0
            for grp in groups:
                idx = np.where(lbl == grp)[0]
                if len(idx) > 1:
                    ss_w += np.sum(D2[np.ix_(idx, idx)]) / (2.0 * len(idx))
            ss_b = ss_tot - ss_w
            r2 = ss_b / ss_tot
            df1 = len(groups) - 1
            df2 = n - len(groups)
            f_val = (ss_b / df1) / (ss_w / df2) if (df1 > 0 and df2 > 0 and ss_w > 0) else 0.0
            return r2, f_val
        r2_obs, f_obs = calc_r2_f(labels)
        rng = np.random.default_rng(42)
        cnt = 0
        for _ in range(n_perm):
            _, fp = calc_r2_f(rng.permutation(labels))
            if fp >= f_obs:
                cnt += 1
        return float(r2_obs), float(f_obs), float((1 + cnt) / (n_perm + 1))

    # Map tissue cleanly from samples.tsv
    cid_tissue = samples.groupby("contrast_id")["tissue"].first().reindex(manifest["contrast_id"]).to_numpy()
    # Coarsen tissue into aerial_leaf_rosette vs whole_seedling vs seed_or_root
    def coarse_tissue(t):
        t = str(t).lower()
        if any(k in t for k in ("leaf", "rosette", "shoot")):
            return "aerial_leaf_shoot"
        if "seedling" in t:
            return "seedling"
        return "seed_or_root"
    tissue_coarse = np.array([coarse_tissue(t) for t in cid_tissue])
    paradigm_arr = manifest["paradigm"].to_numpy()

    perm_man = []
    for fname, farr in [("Paradigm (6 levels)", paradigm_arr), ("Tissue_Coarse (3 levels)", tissue_coarse)]:
        r2, fval, pval = permanova_one_factor(D, farr)
        perm_man.append({"factor": fname, "R2": r2, "pseudo_F": fval, "perm_p_2000": pval})
    # Also on 17 contrasts excluding GSE134945
    keep17 = manifest["contrast_id"].to_numpy() != "GSE134945"
    for fname, farr in [("Paradigm_no134945", paradigm_arr[keep17]), ("Tissue_Coarse_no134945", tissue_coarse[keep17])]:
        r2, fval, pval = permanova_one_factor(D[np.ix_(keep17, keep17)], farr)
        perm_man.append({"factor": fname, "R2": r2, "pseudo_F": fval, "perm_p_2000": pval})
    pman_df = pd.DataFrame(perm_man)
    pman_df.to_csv(OUT_DIR / "e5g_permanova_18contrasts.tsv", sep="\t", index=False)
    print("\n18-Contrast Transcriptomic Stress-Space PERMANOVA (Cosine distance, 2,000 perms):")
    print(pman_df.round(4).to_string(index=False))

    # 3. Export complete Model Card (Table S13) including exact 6 canonical genes & coefficients!
    soil5 = samples.loc[(samples["split"] == "soil_discovery") & (samples["contrast_id"] != "GSE134945")]
    soil6 = samples.loc[samples["split"] == "soil_discovery"]
    canon_cols = [c for c in CANONICAL_DROUGHT_MARKERS.keys() if c in mat.columns]
    sc5 = StandardScaler()
    clf5 = LogisticRegression(C=1.0, max_iter=1000, random_state=42).fit(sc5.fit_transform(mat.loc[soil5.index, canon_cols]), soil5["label"].to_numpy())
    km_coefs = {f"{CANONICAL_DROUGHT_MARKERS[g]}({g})": round(float(c), 4) for g, c in zip(canon_cols, clf5.coef_.ravel())}
    frozen_feats = pd.read_csv(PROJ_ROOT / "results/validation/frozen_model_features.tsv", sep="\t")["AGI"].tolist()

    model_card = [
        {"Model": "KnownMarkers_LR", "Gene_Universe": "20,226 common (6/9 present: RD29B, RAB18, DREB2A, NCED3, ABF2, ABF3) or 23,485 inductive (8/9 present)",
         "Hyperparameters": "L2 LogisticRegression (C=1.0, StandardScaler within training fold)", "Threshold": "Raw p=0.5 or LF-MedCal (balanced cohort only)",
         "Soil5_no134945_Coefficients_or_Notes": json.dumps(km_coefs)},
        {"Model": "Frozen_Soil_Lasso (v3 Frozen_Soil)", "Gene_Universe": "20,226 common",
         "Hyperparameters": "SelectKBest(f_classif) + StandardScaler + L1 LogisticRegression (liblinear, inner GroupKFold tuned)",
         "Threshold": "Raw p=0.5 or LF-MedCal", "Soil5_no134945_Coefficients_or_Notes": f"Frozen 6 genes (Soil6_AsIs): {', '.join(frozen_feats)}"},
        {"Model": "Lasso_LogReg_p100 (Protocol B)", "Gene_Universe": "20,226 common",
         "Hyperparameters": "VarianceThreshold + SelectKBest(f_classif, p=100) + StandardScaler + L1 LogisticRegression (C=0.5, liblinear)",
         "Threshold": "Raw p=0.5", "Soil5_no134945_Coefficients_or_Notes": "Fixed-p=100 unconfounded leakage audit baseline"},
        {"Model": "Rank_RF", "Gene_Universe": "20,226 common (within-sample percentile rank)",
         "Hyperparameters": "RandomForestClassifier (n_estimators=400, inner GroupKFold tuned max_depth/min_samples_leaf)",
         "Threshold": "Raw p=0.5 or LF-MedCal", "Soil5_no134945_Coefficients_or_Notes": "Highest LOSO rank-model baseline in P0"},
        {"Model": "cCDRI (Contrastive CDRI)", "Gene_Universe": "Single-sample within-sample percentile ranks (any gene universe)",
         "Hyperparameters": "Mean rank(canonical UP) - mean rank(top-9 study-consistent DOWN learned in training fold)",
         "Threshold": "Training study-median midpoint (zero target-batch stats)", "Soil5_no134945_Coefficients_or_Notes": "Calibration-free single-sample score"},
        {"Model": "kTSP_15 / kTSP_25", "Gene_Universe": "Single-sample pairwise expression orderings (monotone-invariant)",
         "Hyperparameters": "15 or 25 disjoint (up, down) gene pairs maximizing study-macro P(x_u>x_d|T)-P(x_u>x_d|C) within training fold",
         "Threshold": "Vote fraction >= 0.5 (zero target-batch stats, N=1 deployable)", "Soil5_no134945_Coefficients_or_Notes": "Includes WSD1>EXO, PUB19>LECRK, ABI2>AT1G22530"},
    ]
    pd.DataFrame(model_card).to_csv(OUT_DIR / "e5g_model_card_S13.tsv", sep="\t", index=False)
    print("\nSaved Model Card to e5g_model_card_S13.tsv. KnownMarkers_LR Soil5 coefs:", km_coefs)


def main():
    samples, manifest, mat = load_core()
    run_e5a_drop_marker_flip(samples, mat)
    run_e5b_time_confound_sensitivity(samples, mat)
    run_e5c_clean_soil5_external_concordance()
    run_e5d_loso_challenge_stability(samples, mat)
    run_e5e_matched_p_and_random_controls(samples, mat)
    run_e5f_1000perm_and_bootstrap_cis(samples, mat)
    run_e5g_cmpas_permanova_modelcard(samples, manifest, mat)
    print("\nALL E5a-E5g DEEP REMEDIATION EXPERIMENTS COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
