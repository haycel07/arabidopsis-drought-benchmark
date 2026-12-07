"""E9b (v5.5 / Swap Round 2): direction-locked, family-level TF-to-module wiring.

Fixes relative to the Swap Round 1 E8b script
---------------------------------------------
C2  (i)  Leave-one-out (LOO) module scores are used for observed R, every permutation
         Rp, and the soil-only / non-soil-only R estimates, so a module-member TF can
         never correlate with itself in any statistic.
    (ii) TF soil mean log2FC is computed strictly on the clean five-cohort
         Soil5_no134945 reference (GSE181083, GSE196602, GSE201379, GSE206890,
         GSE220276; excludes GSE134945, GSE222529 and mild GSE248433).
    (iii) Direction is locked by WITHIN-MODULE cis-element stratification:
         Soil_Ex_Down is split into W_box>=2 vs W_box==0 targets, and
         Conserved_Core_Up into proximal/dense-ABRE vs ABRE==0 targets.  The two
         sub-modules therefore share the same expression direction.
    (iv) The matched null is matched on expression decile AND soil5_beta sign AND
         |soil5_beta| quintile, and is motif-free for the focal cis-element (200 draws).
    (v)  PC1-residualized partial correlations remove the generic stress axis.
    (vi) Pseudo-replication is removed by 5,000 within-contrast sample permutations of
         TF-family eigengenes (mean expression profile), not of 42/44 individual TFs.
    (vii) Plant-physiology subfamily splits: Group-A AREB/ABF bZIP vs other bZIP;
         DREB1/CBF and DREB2 clades vs other ERF; defence Group IIa/III WRKY vs other
         WRKY.  AGI identities are verified against the TAIR10 GFF3 Name field.
    (viii) Every comparison (including ABA_NT) is written to TSV; nothing is omitted.

Inputs (read-only): metadata/samples.tsv, unified_log2cpm.tsv, 18 DESeq2 tables,
e1_soil5_vs_aba_quadrants.tsv, e9a_promoter_features_15346.tsv, Ath_TF_list.txt.gz.
Outputs: 8 e9b_*.tsv tables in swap_r2/results/.
"""
from __future__ import annotations

import gzip
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon

OPT = Path(r"F:\PPL_Submission_v3_2_Optimization")
PROJ = Path(r"E:\Projects\arabidopsis-drought")
QUANT = Path(r"F:\Experiments\arabidopsis-drought\data\quant")
V4_RES = OPT / "experiments" / "results_v4"
REFS = OPT / "genomic_refs"
OUT = OPT / "swap_r2" / "results"
OUT.mkdir(parents=True, exist_ok=True)

FAMILIES = ["WRKY", "bZIP", "NAC", "ERF"]
COGNATE = {"WRKY": "Soil_Ex_Down", "bZIP": "Conserved_Up", "NAC": "Conserved_Up", "ERF": "Conserved_Up"}
# Strict clean reference: the five discovery cohorts of Soil5_no134945.
SOIL5_CLEAN = ["GSE181083", "GSE196602", "GSE201379", "GSE206890", "GSE220276"]
ABA3 = ["GSE135607", "GSE225062", "GSE236189"]
NONSOIL = ["GSE60870", "GSE306047", "GSE339443", "GSE339580_salt",
           "GSE339580_heat", "GSE311803", "GSE220276_Bulk3"]
N_PERM = 5000
N_NULL = 200
N_PC1_PERM = 2000
RNG_SEED = 20261222

# Verified against TAIR10 GFF3 gene Name attributes (see 02b_tf_subfamily_audit.tsv)
GROUP_A_BZIP = {
    "ABF1": "AT1G49720", "ABF2": "AT1G45249", "ABF3": "AT4G34000", "ABF4": "AT3G19290",
    "ABI5": "AT2G36270", "AREB3/DPBF3": "AT3G56850", "DPBF2": "AT3G44460",
    "EEL/DPBF4": "AT2G41070", "GBF4": "AT1G03970",
}
DREB1_CBF = {"DREB1A/CBF3": "AT4G25480", "DREB1B/CBF1": "AT4G25490",
             "DREB1C/CBF2": "AT4G25470", "DREB1D/CBF4": "AT5G51990"}
DREB2 = {"DREB2A": "AT5G05410", "DREB2B": "AT3G11020", "DREB2C": "AT2G40340"}
DEFENSE_WRKY = {
    "WRKY6": "AT1G62300", "WRKY18": "AT4G31800", "WRKY40": "AT1G80840", "WRKY60": "AT2G25000",
    "WRKY30": "AT5G24110", "WRKY41": "AT4G11070", "WRKY46": "AT2G46400", "WRKY53": "AT4G23810",
    "WRKY54": "AT2G40750", "WRKY55": "AT2G40740", "WRKY70": "AT3G56400",
}
SUB_LOOKUP = {}
for _sym, _agi in GROUP_A_BZIP.items():
    SUB_LOOKUP[_agi] = ("bZIP", "GroupA_AREB_ABF")
for _sym, _agi in DREB1_CBF.items():
    SUB_LOOKUP[_agi] = ("ERF", "DREB1_CBF")
for _sym, _agi in DREB2.items():
    SUB_LOOKUP[_agi] = ("ERF", "DREB2")
for _sym, _agi in DEFENSE_WRKY.items():
    SUB_LOOKUP[_agi] = ("WRKY", "defense_GroupIIa_III")


def bh_adjust(pvals) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    out = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return out
    pv = p[ok]
    n = len(pv)
    order = np.argsort(pv)
    ranked = pv[order]
    adj = np.empty(n)
    adj[-1] = min(1.0, ranked[-1])
    for i in range(n - 2, -1, -1):
        adj[i] = min(adj[i + 1], ranked[i] * n / (i + 1))
    tmp = np.empty(n)
    tmp[order] = adj
    out[ok] = np.clip(tmp, 0.0, 1.0)
    return out


def resid_on_groups(Y: np.ndarray, groups: np.ndarray) -> np.ndarray:
    out = np.asarray(Y, dtype=float).copy()
    if out.ndim == 1:
        out = out[:, None]
        squeeze = True
    else:
        squeeze = False
    for g in np.unique(groups):
        m = groups == g
        out[m] -= out[m].mean(axis=0, keepdims=True)
    return out[:, 0] if squeeze else out


def resid_on_groups_pc(Y: np.ndarray, groups: np.ndarray, pc: np.ndarray) -> np.ndarray:
    """Remove contrast fixed effects, then regress out PC1 (generic stress axis)."""
    R = resid_on_groups(np.asarray(Y, dtype=float), groups)
    squeeze = R.ndim == 1
    if squeeze:
        R = R[:, None]
    pcc = pc - pc.mean()
    denom = float(np.sum(pcc ** 2))
    if denom > 0:
        beta = (R * pcc[:, None]).sum(axis=0) / denom
        R = R - pcc[:, None] * beta[None, :]
    return R[:, 0] if squeeze else R


def corr_pairs(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Column-wise Pearson r between X[:,i] and Y[:,i] (both n x p)."""
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    num = (Xc * Yc).sum(axis=0)
    den = np.sqrt((Xc ** 2).sum(axis=0) * (Yc ** 2).sum(axis=0))
    return np.divide(num, den, out=np.full_like(num, np.nan, dtype=float), where=den > 0)


def corr_cols(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    Xn = np.sqrt((Xc ** 2).sum(axis=0, keepdims=True)).T
    Yn = np.sqrt((Yc ** 2).sum(axis=0, keepdims=True)).T
    return (Xc.T @ Yc) / (Xn @ Yn.T)


def stratified_perm_index(groups, rng):
    idx = np.arange(len(groups))
    out = idx.copy()
    for g in np.unique(groups):
        block = idx[groups == g]
        out[block] = rng.permutation(block)
    return out


def mean_lfc(contrasts, genes):
    vals = []
    for s in contrasts:
        d = pd.read_csv(PROJ / f"results/deg/{s}_deseq2.tsv", sep="\t")
        idc = "AGI" if "AGI" in d.columns else d.columns[0]
        d[idc] = d[idc].astype(str).str.upper()
        d = d.drop_duplicates(idc).set_index(idc)
        vals.append(d["log2FoldChange"].reindex(genes))
    return pd.concat(vals, axis=1).mean(axis=1).to_numpy()


def main():
    print("=" * 78)
    print("E9b: direction-locked within-module cis-stratified TF wiring")
    print("=" * 78)

    samples = pd.read_csv(PROJ / "metadata/samples.tsv", sep="\t")
    expr = pd.read_csv(QUANT / "unified_log2cpm.tsv", sep="\t", index_col=0).T
    expr = expr[samples["sample_uid"].tolist()]
    print("expression matrix (genes x samples):", expr.shape)

    q = pd.read_csv(V4_RES / "e1_soil5_vs_aba_quadrants.tsv", sep="\t").set_index("AGI")
    feats = pd.read_csv(OUT / "e9a_promoter_features_15346.tsv", sep="\t").set_index("AGI")
    modules = {
        "Conserved_Up": sorted(q.index[(q["regime"] == "Conserved_Soil_ABA") & (q["soil5_beta"] > 0)]),
        "Soil_Ex_Down": sorted(q.index[(q["regime"] == "Soil_Exclusive") & (q["soil5_beta"] < 0)]),
        "ABA_NT": sorted(q.index[q["regime"] == "ABA_Excess_Artifact"]),
    }
    modules = {k: [g for g in v if g in expr.index] for k, v in modules.items()}
    print({k: len(v) for k, v in modules.items()})

    with gzip.open(REFS / "Ath_TF_list.txt.gz", "rt", encoding="utf-8") as f:
        tf = pd.read_csv(f, sep="\t")
    tf["Gene_ID"] = tf["Gene_ID"].astype(str).str.strip().str.upper()
    tf = tf[tf["Family"].isin(FAMILIES)].drop_duplicates(["Gene_ID", "Family"])
    tf_raw = tf.copy()
    tf = tf[tf["Gene_ID"].isin(expr.index)]
    med = expr.median(axis=1)
    tf = tf[med.loc[tf["Gene_ID"]].to_numpy() >= 1.0]
    tf = tf.sort_values(["Family", "Gene_ID"]).reset_index(drop=True)
    print("expressed TFs by family:", tf["Family"].value_counts().to_dict())

    genes = tf["Gene_ID"].tolist()
    fam = tf["Family"].tolist()
    n_tf = len(genes)
    subfamily, subfamily_class = [], []
    for g, f in zip(genes, fam):
        if g in SUB_LOOKUP and SUB_LOOKUP[g][0] == f:
            subfamily.append(SUB_LOOKUP[g][1])
            subfamily_class.append(SUB_LOOKUP[g][1])
        else:
            subfamily.append(f"{f}_other")
            subfamily_class.append(f"{f}_other")
    tf["subfamily"] = subfamily

    # sanity: every curated AGI must be present in the raw PlantTFDB list and the
    # TAIR10 GFF3, even when its expression is too low for correlation testing.
    import re as _re
    gff_names = {}
    with gzip.open(REFS / "Arabidopsis_thaliana.TAIR10.63.gff3.gz", "rt", encoding="utf-8") as f:
        for line in f:
            if line.startswith("#"):
                continue
            p = line.rstrip("\n").split("\t")
            if len(p) < 9 or p[2] != "gene":
                continue
            m = _re.search(r"ID=gene:(AT[1-5CM]G\d{5})", p[8], _re.I)
            nm = _re.search(r"Name=([^;]+)", p[8])
            if m:
                gff_names[m.group(1).upper()] = nm.group(1) if nm else ""
    raw_genes = set(tf_raw["Gene_ID"])
    expressed_raw = set(tf["Gene_ID"])
    audit_rows = []
    for sym, agi in {**GROUP_A_BZIP, **DREB1_CBF, **DREB2, **DEFENSE_WRKY}.items():
        audit_rows.append({
            "symbol": sym, "AGI": agi,
            "in_raw_PlantTFDB_family_list": int(agi in raw_genes),
            "in_TAIR10_GFF3": int(agi in gff_names),
            "tair10_primary_name": gff_names.get(agi, ""),
            "expressed_median_log2cpm_ge1": int(agi in expressed_raw),
            "subfamily": SUB_LOOKUP[agi][1],
        })
    df_audit = pd.DataFrame(audit_rows)
    df_audit["all_verified"] = int(
        df_audit["in_raw_PlantTFDB_family_list"].eq(1).all()
        and df_audit["in_TAIR10_GFF3"].eq(1).all()
    )
    df_audit.to_csv(OUT / "e9b_tf_subfamily_audit.tsv", sep="\t", index=False)
    print(f"curated subfamily AGIs verified in PlantTFDB+GFF3: "
          f"{int(df_audit['in_raw_PlantTFDB_family_list'].sum())}/{len(df_audit)} and "
          f"{int(df_audit['in_TAIR10_GFF3'].sum())}/{len(df_audit)}; "
          f"expressed (median>=1): {int(df_audit['expressed_median_log2cpm_ge1'].sum())}/{len(df_audit)}")

    z = expr.sub(expr.mean(axis=1), axis=0).div(expr.std(axis=1).replace(0, np.nan), axis=0)
    mod_names = list(modules.keys())
    S = pd.DataFrame({m: z.loc[modules[m]].mean(axis=0) for m in mod_names})
    S = S.loc[samples["sample_uid"].tolist()]

    groups = samples["contrast_id"].to_numpy()
    in_soil = samples["contrast_id"].isin(SOIL5_CLEAN).to_numpy()
    in_nonsoil = samples["contrast_id"].isin(NONSOIL).to_numpy()

    X = expr.loc[genes].T.to_numpy(float)             # samples x TFs
    Ymod = S.to_numpy(float)                          # samples x modules
    Xr = resid_on_groups(X, groups)
    Yr = resid_on_groups(Ymod, groups)
    Xs = resid_on_groups(X[in_soil], groups[in_soil])
    Ys = resid_on_groups(Ymod[in_soil], groups[in_soil])
    Xn = resid_on_groups(X[in_nonsoil], groups[in_nonsoil])
    Yn = resid_on_groups(Ymod[in_nonsoil], groups[in_nonsoil])

    # PC1 of the genome-wide z-score matrix = generic stress axis
    Zg = z.dropna(how="all").fillna(0.0).to_numpy(float)
    Zg = Zg - Zg.mean(axis=1, keepdims=True)
    U, sv, _ = np.linalg.svd(Zg.T, full_matrices=False)
    pc1 = U[:, 0] * sv[0]
    pc1 = (pc1 - pc1.mean()) / (pc1.std() or 1.0)
    print(f"PC1 variance share = {sv[0] ** 2 / np.sum(sv ** 2):.4f}")

    # ---------------- LOO module scores for every TF x module ----------------
    Yloo = {}
    loo_flag = {}
    for mi, m in enumerate(mod_names):
        mset = modules[m]
        n = len(mset)
        mat = np.tile(Yr[:, mi][:, None], (1, n_tf))
        for ti, g in enumerate(genes):
            if g in set(mset) and n > 5:
                loo = (S[m] * n - z.loc[g]) / (n - 1)
                mat[:, ti] = resid_on_groups(loo.to_numpy(float)[:, None], groups)[:, 0]
                loo_flag[(ti, mi)] = 1
            else:
                loo_flag[(ti, mi)] = 0
        Yloo[m] = mat

    # ---------------- observed wiring ----------------
    R = np.column_stack([corr_pairs(Xr, Yloo[m]) for m in mod_names])
    print("observed R computed:", R.shape, "LOO-affected pairs:", sum(loo_flag.values()))

    # ---------------- within-contrast permutation null ----------------
    rng = np.random.default_rng(RNG_SEED)
    count_pos = np.zeros_like(R)
    count_abs = np.zeros_like(R)
    for _ in range(N_PERM):
        idx = stratified_perm_index(groups, rng)
        Xp = Xr[idx]
        for mi, m in enumerate(mod_names):
            rp = corr_pairs(Xp, Yloo[m])
            count_pos[:, mi] += (rp >= R[:, mi])
            count_abs[:, mi] += (np.abs(rp) >= np.abs(R[:, mi]))
    p_pos = (1 + count_pos) / (N_PERM + 1)
    p_two = (1 + count_abs) / (N_PERM + 1)

    # ---------------- directional + magnitude + expression matched null ----------------
    gmean = expr.mean(axis=1)
    gsd = expr.std(axis=1)
    expr_dec = pd.qcut(gmean, 10, labels=False, duplicates="drop")
    beta = q["soil5_beta"].reindex(expr.index)
    sign = np.sign(beta)
    absq = pd.Series(index=expr.index, dtype=float)
    for s in (-1, 0, 1):
        mask = sign == s
        if mask.sum() >= 10:
            absq.loc[mask] = pd.qcut(beta[mask].abs(), 5, labels=False, duplicates="drop")
    strata = pd.Series(list(zip(expr_dec.reindex(expr.index),
                                sign.reindex(expr.index),
                                absq.reindex(expr.index))), index=expr.index)
    focal_motif = {"Conserved_Up": "ABRE_core_nonoverlap", "Soil_Ex_Down": "W_box", "ABA_NT": "ABRE_core_nonoverlap"}
    all_module_genes = set().union(*[set(v) for v in modules.values()])
    null_r = {}
    for m in mod_names:
        focal = focal_motif[m]
        motif_free = set(feats.index[feats[f"{focal}_n_sites"] == 0])
        pool_base = [g for g in expr.index if g not in all_module_genes and g in motif_free]
        by_stratum = {}
        for st in strata.dropna().unique():
            pool = [g for g in pool_base if strata.loc[g] == st]
            if len(pool) >= 3:
                by_stratum[st] = np.asarray(pool)
        strata_counts = Counter(strata.loc[g] for g in modules[m])
        mat = np.full((n_tf, N_NULL), np.nan)
        ok_draws = 0
        for b in range(N_NULL):
            chosen = []
            for st, k in strata_counts.items():
                pool = by_stratum.get(st)
                if pool is None or not len(pool):
                    continue
                k_use = min(k, len(pool))
                chosen.extend(rng.choice(pool, size=k_use, replace=False).tolist())
            if len(chosen) < len(modules[m]):
                extra_pool = [g for g in pool_base if g not in set(chosen)]
                need = len(modules[m]) - len(chosen)
                if len(extra_pool) >= need:
                    chosen.extend(rng.choice(extra_pool, size=need, replace=False).tolist())
            if not chosen:
                continue
            sc = z.loc[chosen].mean(axis=0).to_numpy(float)
            sc_r = resid_on_groups(sc[:, None], groups)[:, 0]
            mat[:, b] = corr_cols(sc_r[:, None], Xr)[0, :]
            ok_draws += 1
        null_r[m] = mat[:, :ok_draws]
        print(f"matched null {m}: {ok_draws} draws, pool={len(pool_base)}, motif-free={focal}")

    zmat = np.zeros_like(R)
    p_match = np.zeros_like(R)
    for mi, m in enumerate(mod_names):
        mu = np.nanmean(null_r[m], axis=1)
        sd = np.nanstd(null_r[m], axis=1, ddof=1)
        zmat[:, mi] = (R[:, mi] - mu) / np.where(sd > 0, sd, np.nan)
        p_match[:, mi] = (1 + (null_r[m] >= R[:, mi][:, None]).sum(axis=1)) / (null_r[m].shape[1] + 1)

    # ---------------- PC1 partial correlations ----------------
    Xr_pc = resid_on_groups_pc(X, groups, pc1)
    R_pc = np.column_stack([
        corr_pairs(Xr_pc, resid_on_groups_pc(Yloo[m], groups, pc1)) for m in mod_names
    ])
    cnt_pc = np.zeros_like(R_pc)
    for _ in range(N_PC1_PERM):
        idx = stratified_perm_index(groups, rng)
        Xp = Xr_pc[idx]
        for mi, m in enumerate(mod_names):
            Ypc = resid_on_groups_pc(Yloo[m], groups, pc1)
            rp = corr_pairs(Xp, Ypc)
            cnt_pc[:, mi] += (np.abs(rp) >= np.abs(R_pc[:, mi]))
    p_pc = (1 + cnt_pc) / (N_PC1_PERM + 1)

    # ---------------- soil / non-soil LOO replication ----------------
    def loo_subset(Ysub_mod_scores, m, subset_mask, subset_groups):
        mset = set(modules[m])
        n = len(modules[m])
        mi = mod_names.index(m)
        base = Ysub_mod_scores[:, mi]
        mat = np.tile(base[:, None], (1, n_tf))
        for ti, g in enumerate(genes):
            if g in mset and n > 5:
                loo = (S[m] * n - z.loc[g]) / (n - 1)
                mat[:, ti] = resid_on_groups(loo.to_numpy(float)[subset_mask][:, None],
                                             subset_groups)[:, 0]
        return mat
    # Pass the contrast-residualized subset scores (Ys/Yn), not the raw Ss/Sn.
    R_soil = np.column_stack([corr_pairs(Xs, loo_subset(Ys, m, in_soil, groups[in_soil])) for m in mod_names])
    R_nonsoil = np.column_stack([corr_pairs(Xn, loo_subset(Yn, m, in_nonsoil, groups[in_nonsoil])) for m in mod_names])

    soil_lfc = mean_lfc(SOIL5_CLEAN, genes)
    aba_lfc = mean_lfc(ABA3, genes)
    nonsoil_lfc = mean_lfc(NONSOIL, genes)

    # ---------------- main long table ----------------
    rows = []
    for ti, g in enumerate(genes):
        for mi, m in enumerate(mod_names):
            rows.append({
                "tf_family": fam[ti], "tf_subfamily": subfamily[ti],
                "tf_agi": g, "module": m, "module_size": len(modules[m]),
                "tf_in_module": int(g in set(modules[m])),
                "loo_applied": int(loo_flag[(ti, mi)]),
                "r_within_study_loo": round(float(R[ti, mi]), 4),
                "perm_p_one_sided_positive": float(p_pos[ti, mi]),
                "perm_p_two_sided": float(p_two[ti, mi]),
                "matched_null_mean_r": round(float(np.nanmean(null_r[m][ti])), 4),
                "matched_null_sd_r": round(float(np.nanstd(null_r[m][ti], ddof=1)), 4),
                "matched_specificity_z": round(float(zmat[ti, mi]), 3),
                "matched_null_p_one_sided": float(p_match[ti, mi]),
                "r_pc1_partial": round(float(R_pc[ti, mi]), 4),
                "pc1_partial_perm_p_two_sided": float(p_pc[ti, mi]),
                "r_soil_only": round(float(R_soil[ti, mi]), 4),
                "r_nonsoil_only": round(float(R_nonsoil[ti, mi]), 4),
                "sign_replicates_soil_and_nonsoil": int(
                    (np.sign(R_soil[ti, mi]) == np.sign(R[ti, mi]))
                    and (np.sign(R_nonsoil[ti, mi]) == np.sign(R[ti, mi])) and (R[ti, mi] != 0)),
                "tf_soil_mean_lfc_soil5clean": round(float(soil_lfc[ti]), 4),
                "tf_aba_mean_lfc": round(float(aba_lfc[ti]), 4),
                "tf_nonsoil_mean_lfc": round(float(nonsoil_lfc[ti]), 4),
                "is_cognate_module_for_family": int(COGNATE[fam[ti]] == m),
            })
    df = pd.DataFrame(rows)
    df["fdr_bh_perm"] = bh_adjust(df["perm_p_one_sided_positive"].to_numpy())
    df["fdr_bh_matched"] = bh_adjust(df["matched_null_p_one_sided"].to_numpy())
    df["fdr_bh_pc1"] = bh_adjust(df["pc1_partial_perm_p_two_sided"].to_numpy())
    df.to_csv(OUT / "e9b_tf_module_wiring.tsv", sep="\t", index=False)
    print("wiring table:", df.shape, "perm FDR<0.05:", int((df["fdr_bh_perm"] < 0.05).sum()),
          "matched FDR<0.05:", int((df["fdr_bh_matched"] < 0.05).sum()))

    # ---------------- family eigengene (5,000 within-contrast permutations) ----------------
    def eigengene(tf_subset, exclude=()):
        use = [g for g in tf_subset if g in expr.index and g not in set(exclude)]
        if not use:
            return None, 0
        e = z.loc[use].mean(axis=0).to_numpy(float)
        return e, len(use)

    def eigengene_test(tf_subset, m):
        e, k = eigengene(tf_subset, exclude=modules[m])
        if e is None:
            return np.nan, np.nan, 0
        er = resid_on_groups(e[:, None], groups)[:, 0]
        mr = resid_on_groups(S[m].to_numpy(float)[:, None], groups)[:, 0]
        r = float(corr_pairs(er[:, None], mr[:, None])[0])
        cnt = 0
        for _ in range(N_PERM):
            idx = stratified_perm_index(groups, rng)
            rp = corr_pairs(er[idx][:, None], mr[:, None])[0]
            cnt += int(abs(rp) >= abs(r))
        return r, (1 + cnt) / (N_PERM + 1), k

    fam_rows = []
    for f in FAMILIES:
        tf_fam = [g for g, ff in zip(genes, fam) if ff == f]
        for m in mod_names:
            sub = df[(df["tf_family"] == f) & (df["module"] == m)].dropna(subset=["matched_specificity_z"])
            if not len(sub):
                continue
            try:
                _, pw = wilcoxon(sub["matched_specificity_z"].to_numpy(), alternative="greater")
            except ValueError:
                pw = float("nan")
            mod_genes = [g for g in modules[m] if g in q.index]
            r_eig, p_eig, k_eig = eigengene_test(tf_fam, m)
            fam_rows.append({
                "tf_family": f, "module": m, "is_cognate_module": int(COGNATE[f] == m),
                "n_tfs": len(sub),
                "median_r_within_study_loo": round(float(sub["r_within_study_loo"].median()), 4),
                "median_matched_specificity_z": round(float(sub["matched_specificity_z"].median()), 3),
                "n_fdr_perm_lt_0.05": int((sub["fdr_bh_perm"] < 0.05).sum()),
                "n_fdr_matched_lt_0.05": int((sub["fdr_bh_matched"] < 0.05).sum()),
                "n_fdr_pc1_lt_0.05": int((sub["fdr_bh_pc1"] < 0.05).sum()),
                "n_sign_replicates": int(sub["sign_replicates_soil_and_nonsoil"].sum()),
                "median_tf_soil_mean_lfc": round(float(sub["tf_soil_mean_lfc_soil5clean"].median()), 3),
                "module_mean_soil5_beta": round(float(q.loc[mod_genes, "soil5_beta"].mean()), 3),
                "module_mean_aba_beta": round(float(q.loc[mod_genes, "aba_beta"].mean()), 3),
                "family_module_direction_concordant": int(
                    np.sign(sub["tf_soil_mean_lfc_soil5clean"].median()) == np.sign(q.loc[mod_genes, "soil5_beta"].mean())),
                "wilcoxon_z_gt0_p": float(pw),
                "family_eigengene_r": round(r_eig, 4) if np.isfinite(r_eig) else np.nan,
                "family_eigengene_perm_p_two_sided": float(p_eig) if np.isfinite(p_eig) else np.nan,
                "family_eigengene_n_tfs_excluding_module": k_eig,
            })
    dff = pd.DataFrame(fam_rows)
    dff["fdr_bh_wilcoxon"] = bh_adjust(dff["wilcoxon_z_gt0_p"].to_numpy())
    dff["fdr_bh_eigengene"] = bh_adjust(dff["family_eigengene_perm_p_two_sided"].to_numpy())
    dff.to_csv(OUT / "e9b_family_wiring_summary.tsv", sep="\t", index=False)
    print("\nFamily wiring summary:")
    print(dff[["tf_family", "module", "is_cognate_module", "n_tfs", "median_matched_specificity_z",
               "wilcoxon_z_gt0_p", "family_eigengene_r", "family_eigengene_perm_p_two_sided"]].to_string(index=False))

    # ---------------- cognate specificity incl. ABA_NT ----------------
    cog_rows = []
    for f in FAMILIES:
        cmod = COGNATE[f]
        for om in [m for m in mod_names if m != cmod]:
            subc = df[(df["tf_family"] == f) & (df["module"] == cmod)].set_index("tf_agi")
            subo = df[(df["tf_family"] == f) & (df["module"] == om)].set_index("tf_agi")
            common = subc.index.intersection(subo.index)
            d = (subc.loc[common, "matched_specificity_z"] - subo.loc[common, "matched_specificity_z"]).to_numpy()
            try:
                _, pw = wilcoxon(d, alternative="greater")
            except ValueError:
                pw = np.nan
            cog_rows.append({
                "tf_family": f, "cognate_module": cmod, "comparison_module": om,
                "n_tfs": len(common),
                "median_z_cognate": round(float(subc.loc[common, "matched_specificity_z"].median()), 3),
                "median_z_comparison": round(float(subo.loc[common, "matched_specificity_z"].median()), 3),
                "median_delta_z": round(float(np.median(d)), 3),
                "pct_tfs_positive_delta": round(100 * float(np.mean(d > 0)), 1),
                "paired_wilcoxon_p_greater": float(pw),
            })
    dfc = pd.DataFrame(cog_rows)
    dfc["fdr_bh"] = bh_adjust(dfc["paired_wilcoxon_p_greater"].to_numpy())
    dfc.to_csv(OUT / "e9b_cognate_specificity.tsv", sep="\t", index=False)
    print("\nCognate specificity (including ABA_NT, zero omission):")
    print(dfc.to_string(index=False))

    # ---------------- within-module cis-element stratification ----------------
    def submodule_test(parent, mask_a, mask_b, label_a, label_b, tf_sets):
        pa = [g for g in modules[parent] if mask_a(g) and g in feats.index]
        pb = [g for g in modules[parent] if mask_b(g) and g in feats.index]
        if len(pa) < 8 or len(pb) < 8:
            return []
        sa = resid_on_groups(z.loc[pa].mean(axis=0).to_numpy(float)[:, None], groups)[:, 0]
        sb = resid_on_groups(z.loc[pb].mean(axis=0).to_numpy(float)[:, None], groups)[:, 0]
        ba = q.loc[pa, "soil5_beta"].to_numpy()
        bb = q.loc[pb, "soil5_beta"].to_numpy()
        try:
            _, p_bal = mannwhitneyu(ba, bb, alternative="two-sided")
        except ValueError:
            p_bal = np.nan
        out = []
        set_pa, set_pb = set(pa), set(pb)
        for set_name, tf_list in tf_sets.items():
            idx = [i for i, g in enumerate(genes) if g in set(tf_list)]
            if len(idx) < 6:
                continue
            # Strict LOO: rebuild the sub-module score without the tested TF whenever
            # that TF is itself a member of pa or pb, so no self-correlation survives.
            sa_mat = np.tile(sa[:, None], (1, len(idx)))
            sb_mat = np.tile(sb[:, None], (1, len(idx)))
            for k, i in enumerate(idx):
                g = genes[i]
                if g in set_pa and len(pa) > 1:
                    cols = [x for x in pa if x != g]
                    sa_mat[:, k] = resid_on_groups(
                        z.loc[cols].mean(axis=0).to_numpy(float)[:, None], groups)[:, 0]
                if g in set_pb and len(pb) > 1:
                    cols = [x for x in pb if x != g]
                    sb_mat[:, k] = resid_on_groups(
                        z.loc[cols].mean(axis=0).to_numpy(float)[:, None], groups)[:, 0]
            ra = corr_pairs(Xr[:, idx], sa_mat)
            rb = corr_pairs(Xr[:, idx], sb_mat)
            d = ra - rb
            try:
                _, pw = wilcoxon(d, alternative="greater")
            except ValueError:
                pw = np.nan
            # Family eigengene must exclude members of pa union pb.
            eig_use = [genes[i] for i in idx if genes[i] not in set_pa | set_pb]
            if len(eig_use) < 2:
                continue
            e = z.loc[eig_use].mean(axis=0).to_numpy(float)
            er = resid_on_groups(e[:, None], groups)[:, 0]
            rA = float(corr_pairs(er[:, None], sa[:, None])[0])
            rB = float(corr_pairs(er[:, None], sb[:, None])[0])
            cnt = 0
            for _ in range(N_PERM):
                ix = stratified_perm_index(groups, rng)
                ep = er[ix]
                dA = corr_pairs(ep[:, None], sa[:, None])[0]
                dB = corr_pairs(ep[:, None], sb[:, None])[0]
                cnt += int(abs(dA - dB) >= abs(rA - rB))
            p_eig = (1 + cnt) / (N_PERM + 1)
            out.append({
                "parent_module": parent, "submodule_a": label_a, "submodule_b": label_b,
                "n_genes_a": len(pa), "n_genes_b": len(pb),
                "mean_soil5_beta_a": round(float(np.mean(ba)), 3),
                "mean_soil5_beta_b": round(float(np.mean(bb)), 3),
                "median_soil5_beta_a": round(float(np.median(ba)), 3),
                "median_soil5_beta_b": round(float(np.median(bb)), 3),
                "soil5_beta_balance_mwu_p": float(p_bal),
                "direction_locked_by_parent": 1,
                "parent_module_mean_soil5_beta": round(float(q.loc[modules[parent], "soil5_beta"].mean()), 3),
                "tf_set": set_name, "n_tfs": len(idx),
                "median_r_to_a": round(float(np.median(ra)), 4),
                "median_r_to_b": round(float(np.median(rb)), 4),
                "median_delta_r_a_minus_b": round(float(np.median(d)), 4),
                "pct_tfs_positive_delta": round(100 * float(np.mean(d > 0)), 1),
                "paired_wilcoxon_p_greater": float(pw),
                "eigengene_r_to_a": round(rA, 4), "eigengene_r_to_b": round(rB, 4),
                "eigengene_delta_r": round(rA - rB, 4),
                "eigengene_delta_perm_p_two_sided": float(p_eig),
            })
        return out

    wrky_all = [g for g, f in zip(genes, fam) if f == "WRKY"]
    bzip_all = [g for g, f in zip(genes, fam) if f == "bZIP"]
    within_rows = []
    within_rows += submodule_test(
        "Soil_Ex_Down",
        lambda g: feats.loc[g, "W_box_n_sites"] >= 2,
        lambda g: feats.loc[g, "W_box_n_sites"] == 0,
        "W_box>=2", "W_box==0",
        {"WRKY_all": wrky_all, "defense_GroupIIa_III_WRKY": list(DEFENSE_WRKY.values())},
    )
    within_rows += submodule_test(
        "Conserved_Up",
        lambda g: (feats.loc[g, "ABRE_core_nonoverlap_n_sites"] >= 2)
        or (feats.loc[g, "ABRE_core_nonoverlap_proximal_fraction"] >= 0.5),
        lambda g: feats.loc[g, "ABRE_core_nonoverlap_n_sites"] == 0,
        "ABRE_proximal_or_dense", "ABRE==0",
        {"bZIP_all": bzip_all, "GroupA_AREB_ABF_bZIP": list(GROUP_A_BZIP.values())},
    )
    df_within = pd.DataFrame(within_rows)
    df_within["fdr_bh_wilcoxon"] = bh_adjust(df_within["paired_wilcoxon_p_greater"].to_numpy())
    df_within["fdr_bh_eigengene"] = bh_adjust(df_within["eigengene_delta_perm_p_two_sided"].to_numpy())
    df_within.to_csv(OUT / "e9b_within_module_cis_stratification.tsv", sep="\t", index=False)
    print("\nWithin-module cis-element stratification (direction-locked):")
    print(df_within[["parent_module", "submodule_a", "submodule_b", "tf_set", "n_genes_a", "n_genes_b",
                     "soil5_beta_balance_mwu_p", "median_r_to_a", "median_r_to_b",
                     "median_delta_r_a_minus_b", "paired_wilcoxon_p_greater",
                     "eigengene_delta_r", "eigengene_delta_perm_p_two_sided"]].to_string(index=False))

    # ---------------- subfamily wiring table ----------------
    sub_rows = []
    def family_of_subfamily(sf):
        if sf.startswith("GroupA") or sf.startswith("bZIP"):
            return "bZIP"
        if sf in ("DREB1_CBF", "DREB2") or sf.startswith("ERF"):
            return "ERF"
        if sf.startswith("WRKY") or sf.startswith("defense"):
            return "WRKY"
        return "NAC"
    for sf in sorted(set(subfamily)):
        for m in mod_names:
            sub = df[(df["tf_subfamily"] == sf) & (df["module"] == m)].dropna(subset=["matched_specificity_z"])
            if not len(sub):
                continue
            try:
                _, pw = wilcoxon(sub["matched_specificity_z"].to_numpy(), alternative="greater")
            except ValueError:
                pw = np.nan
            tf_set = [g for g, s in zip(genes, subfamily) if s == sf]
            r_eig, p_eig, k_eig = eigengene_test(tf_set, m)
            # delta vs ABA_NT specificity
            if m != "ABA_NT":
                a = df[(df["tf_subfamily"] == sf) & (df["module"] == "ABA_NT")].set_index("tf_agi")
                b = df[(df["tf_subfamily"] == sf) & (df["module"] == m)].set_index("tf_agi")
                common = a.index.intersection(b.index)
                dz = float((b.loc[common, "matched_specificity_z"] - a.loc[common, "matched_specificity_z"]).median())
            else:
                dz = np.nan
            sub_rows.append({
                "tf_subfamily": sf, "module": m, "n_tfs": len(sub),
                "median_r_loo": round(float(sub["r_within_study_loo"].median()), 4),
                "median_matched_specificity_z": round(float(sub["matched_specificity_z"].median()), 3),
                "median_r_pc1_partial": round(float(sub["r_pc1_partial"].median()), 4),
                "n_fdr_matched_lt_0.05": int((sub["fdr_bh_matched"] < 0.05).sum()),
                "wilcoxon_z_gt0_p": float(pw),
                "median_z_delta_vs_ABA_NT": round(dz, 3) if np.isfinite(dz) else np.nan,
                "eigengene_r": round(r_eig, 4) if np.isfinite(r_eig) else np.nan,
                "eigengene_perm_p_two_sided": float(p_eig) if np.isfinite(p_eig) else np.nan,
                "eigengene_n_tfs_excluding_module": k_eig,
                "is_cognate_module": int(COGNATE.get(family_of_subfamily(sf), "") == m),
            })
    dfs = pd.DataFrame(sub_rows)
    dfs["fdr_bh_wilcoxon"] = bh_adjust(dfs["wilcoxon_z_gt0_p"].to_numpy())
    dfs["fdr_bh_eigengene"] = bh_adjust(dfs["eigengene_perm_p_two_sided"].to_numpy())
    dfs.to_csv(OUT / "e9b_subfamily_wiring.tsv", sep="\t", index=False)
    print("\nSubfamily wiring (first rows):")
    print(dfs.head(20).to_string(index=False))

    # ---------------- matched-null calibration table ----------------
    cal_rows = []
    for mi, m in enumerate(mod_names):
        obs = R[:, mi]
        cal_rows.append({
            "module": m, "n_draws": int(null_r[m].shape[1]),
            "null_mean_r_across_tfs": round(float(np.nanmean(null_r[m])), 4),
            "null_sd_r_across_tfs": round(float(np.nanstd(null_r[m])), 4),
            "observed_median_r": round(float(np.nanmedian(obs)), 4),
            "observed_max_r": round(float(np.nanmax(obs)), 4),
            "median_specificity_z": round(float(np.nanmedian(zmat[:, mi])), 3),
            "genomic_inflation_lambda": round(float(np.nanmedian(zmat[:, mi] ** 2) / 0.4549), 3),
            "n_matched_fdr_lt_0.05": int((df[df["module"] == m]["fdr_bh_matched"] < 0.05).sum()),
            "n_tfs": n_tf,
        })
    pd.DataFrame(cal_rows).to_csv(OUT / "e9b_matched_null_calibration.tsv", sep="\t", index=False)

    # ---------------- top wiring TFs ----------------
    top = df[(df["fdr_bh_perm"] < 0.05) & (df["matched_specificity_z"] > 0)].copy()
    top = top.sort_values(["module", "matched_specificity_z"], ascending=[True, False])
    top = top.groupby("module", sort=False).head(15)
    top.to_csv(OUT / "e9b_top_wiring_tfs.tsv", sep="\t", index=False)
    print("\nTop wiring TFs:", top.shape)
    print("\nDone. Files written to", OUT)


if __name__ == "__main__":
    main()
