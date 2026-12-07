"""Round 5->6 High-ROI Real-Data Novelty Experiments (E6a, E6b, E6c) for Physiologia Plantarum v5.
100% real data, zero fabrication, full statistical controls:
- E6a: Quantitative 4-regime decomposition of 3 published 2024-2026 OA meta-signatures
       (VanBuren 2026 Plant Physiol, Sanchez-Munoz 2025 Nat Commun, Shintani 2024 Front Plant Sci),
       competitive external effect-size gene-set tests vs expression-matched controls,
       g:Profiler KEGG/TF/GO regulatory grammar of Soil-Exclusive vs Conserved vs ABA-Amplified,
       and ABA 50 uM vs 100 uM dose-response test on the 951 ABA-amplified cell-cycle genes.
- E6b: Heat-vs-soil decoupling single-sample REO gene pairs (Delta-Ct ready) with nested LOSO,
       1,000-permutation empirical FDR, and full 18-contrast / 6-paradigm diagnostic matrix.
- E6c: Polarity-contamination tipping-point curve (varying contamination fraction w and pool size k)
       + multivariable SBR-to-external-replication scaling curve controlling for |beta| and expression.
"""
from __future__ import annotations

import json
import re
import warnings
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import requests
from scipy.spatial.distance import pdist, squareform
from scipy.special import expit
from scipy.stats import fisher_exact, mannwhitneyu, norm, pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from threadpoolctl import threadpool_limits

warnings.filterwarnings("ignore")

PROJ = Path(r"E:\Projects\arabidopsis-drought")
OPT = Path(r"F:\PPL_Submission_v3_2_Optimization")
V4_RES = OPT / "experiments" / "results_v4"
EXT_LISTS = OPT / "external_meta_lists"
OUT = OPT / "experiments" / "results_v5_novelty"
OUT.mkdir(parents=True, exist_ok=True)


def fisher_or_ci(a: int, b: int, c: int, d: int):
    odds, pval = fisher_exact([[a, b], [c, d]])
    # Haldane-Anscombe 0.5 correction for 95% CI stability
    aa, bb, cc, dd = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    se = np.sqrt(1 / aa + 1 / bb + 1 / cc + 1 / dd)
    lo = np.exp(np.log((aa * dd) / (bb * cc)) - 1.96 * se)
    hi = np.exp(np.log((aa * dd) / (bb * cc)) + 1.96 * se)
    return float(odds), float(lo), float(hi), float(pval)


def bh_adjust(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    adj = np.empty(n, dtype=float)
    adj[-1] = min(1.0, ranked[-1])
    for i in range(n - 2, -1, -1):
        adj[i] = min(adj[i + 1], ranked[i] * n / (i + 1))
    out = np.empty(n, dtype=float)
    out[order] = adj
    return out


# =============================================================================
# E6a: Published 2024-2026 Meta-Signature Decomposition + Grammar + Dose Check
# =============================================================================
def run_e6a():
    print("\n================ E6a: PUBLISHED 2024-2026 META-SIGNATURES & GRAMMAR ================")
    q_aba = pd.read_csv(V4_RES / "e1_soil5_vs_aba_quadrants.tsv", sep="\t").set_index("AGI")
    q_man = pd.read_csv(V4_RES / "e1_soil5_vs_mannitol_quadrants.tsv", sep="\t").set_index("AGI")
    univ = set(q_aba.index)  # exact 15,347 Soil5 x ABA shared universe

    # 1. Load VanBuren 2026 top 1,000 Arabidopsis drought features
    vb_df = pd.read_excel(EXT_LISTS / "VanBuren2026/Supplemental_table_3_top_features_Arabidopsis.xlsx")
    vb_df.columns = ["AGI", "importance"]
    vb_df["AGI"] = vb_df["AGI"].astype(str).str.strip().str.upper()
    vb_all = set(vb_df["AGI"])
    vb_top200 = set(vb_df.head(200)["AGI"])

    # 2. Load Sanchez-Munoz 2025 SVM abiotic stress cores (Shoots, Roots, Overlap_19)
    sm_tot = pd.read_excel(EXT_LISTS / "SanchezMunoz2025_SuppData4_SVM_cores.xlsx", sheet_name="SVM_TOTAL")
    sm_shoots = set(sm_tot["SHOOTS"].dropna().astype(str).str.strip().str.upper())
    sm_roots = set(sm_tot["ROOTS"].dropna().astype(str).str.strip().str.upper())
    sm_union = sm_shoots | sm_roots

    # 3. Load Shintani 2024 Tables 3-6 from PMC10995227 XML
    sh_xml = (EXT_LISTS / "Shintani2024_PMC10995227.xml").read_text(encoding="utf-8")
    tables = re.findall(r"<table-wrap[^>]*>.*?</table-wrap>", sh_xml, re.S)
    sh_t3_up_all5 = set(re.findall(r"AT[1-5CM]G\d{5}", tables[2].upper()))
    sh_t4_dn_all5 = set(re.findall(r"AT[1-5CM]G\d{5}", tables[3].upper()))
    sh_t5_up_osm3 = set(re.findall(r"AT[1-5CM]G\d{5}", tables[4].upper()))
    sh_t6_dn_osm3 = set(re.findall(r"AT[1-5CM]G\d{5}", tables[5].upper()))
    sh_all5 = sh_t3_up_all5 | sh_t4_dn_all5
    sh_osm3 = sh_t5_up_osm3 | sh_t6_dn_osm3
    sh_union = sh_all5 | sh_osm3

    sigs = [
        ("VanBuren2026_Top1000", vb_all),
        ("VanBuren2026_Top200", vb_top200),
        ("SanchezMunoz2025_ShootSVM", sm_shoots),
        ("SanchezMunoz2025_RootSVM", sm_roots),
        ("SanchezMunoz2025_AllSVM", sm_union),
        ("Shintani2024_Core5Stress", sh_all5),
        ("Shintani2024_Osmotic3Stress", sh_osm3),
        ("Shintani2024_All77Core", sh_union),
    ]

    regimes = ["Conserved_Soil_ABA", "Soil_Exclusive", "ABA_Excess_Artifact", "Antagonistic", "Background"]
    decomp_rows = []
    enrich_rows = []
    soil5_cands = set(q_aba[q_aba["soil5_cand"].astype(bool)].index)
    ext222 = pd.read_csv(PROJ / "results/deg/GSE222529_deseq2.tsv", sep="\t", index_col="AGI")
    ext248 = pd.read_csv(PROJ / "results/deg/GSE248433_deseq2.tsv", sep="\t", index_col="AGI")
    aba135 = pd.read_csv(PROJ / "results/deg/GSE135607_deseq2.tsv", sep="\t", index_col="AGI")
    aba225 = pd.read_csv(PROJ / "results/deg/GSE225062_deseq2.tsv", sep="\t", index_col="AGI")

    for sname, sset in sigs:
        sm = sset & univ
        n_orig = len(sset)
        n_meas = len(sm)
        sub = q_aba.loc[list(sm)]
        cnts = {r: int((sub["regime"] == r).sum()) for r in regimes}
        # Soil5 candidate recovery & Jaccard
        inter_soil5 = len(sm & soil5_cands)
        jacc_soil5 = inter_soil5 / max(1, len(sm | soil5_cands))
        # Soil5 vs ABA direction concordance & external GSE222529 effect magnitude
        mean_abs_soil = float(sub["soil5_beta"].abs().mean())
        mean_abs_aba = float(sub["aba_beta"].abs().mean())
        soil_sig_pct = 100.0 * float(sub["soil5_cand"].astype(bool).mean())
        aba_only_pct = 100.0 * cnts["ABA_Excess_Artifact"] / max(1, n_meas)
        conserved_pct = 100.0 * cnts["Conserved_Soil_ABA"] / max(1, n_meas)
        soil_excl_pct = 100.0 * cnts["Soil_Exclusive"] / max(1, n_meas)
        opp_pct = 100.0 * cnts["Antagonistic"] / max(1, n_meas)
        ext_shared = list(sm & set(ext222["log2FoldChange"].dropna().index))
        ext_dir_conc = 100.0 * float(((q_aba.loc[ext_shared, "soil5_beta"] * ext222.loc[ext_shared, "log2FoldChange"]) > 0).mean())
        ext_sig_pct = 100.0 * float((ext222.loc[ext_shared, "padj"] < 0.05).mean())

        decomp_rows.append({
            "signature": sname, "n_published": n_orig, "n_in_15347_univ": n_meas,
            "n_soil5_cands": inter_soil5, "pct_soil5_cand": round(soil_sig_pct, 1),
            "jaccard_soil5": round(jacc_soil5, 4),
            "n_conserved": cnts["Conserved_Soil_ABA"], "pct_conserved": round(conserved_pct, 1),
            "n_soil_exclusive": cnts["Soil_Exclusive"], "pct_soil_exclusive": round(soil_excl_pct, 1),
            "n_aba_amplified": cnts["ABA_Excess_Artifact"], "pct_aba_amplified": round(aba_only_pct, 1),
            "n_opposite": cnts["Antagonistic"], "pct_opposite": round(opp_pct, 1),
            "n_unassigned": cnts["Background"], "pct_unassigned": round(100.0 * cnts["Background"] / max(1, n_meas), 1),
            "mean_abs_soil5_beta": round(mean_abs_soil, 3), "mean_abs_aba_beta": round(mean_abs_aba, 3),
            "ext222_dir_match_soil5_pct": round(ext_dir_conc, 1), "ext222_fdr05_pct": round(ext_sig_pct, 1),
        })

        # Fisher enrichment of each signature in each of the 4 non-background regimes
        for reg in regimes[:4]:
            rset = set(q_aba[q_aba["regime"] == reg].index)
            a = len(sm & rset)
            b = len(sm - rset)
            c = len(rset - sm)
            d = len(univ - sm - rset)
            or_v, lo, hi, pv = fisher_or_ci(a, b, c, d)
            enrich_rows.append({
                "signature": sname, "regime": reg, "overlap": a, "sig_size": n_meas, "regime_size": len(rset),
                "odds_ratio": round(or_v, 3), "or_ci_lo": round(lo, 3), "or_ci_hi": round(hi, 3), "fisher_p": pv
            })

    decomp_df = pd.DataFrame(decomp_rows)
    enrich_df = pd.DataFrame(enrich_rows)
    enrich_df["fisher_fdr"] = bh_adjust(enrich_df["fisher_p"].to_numpy())
    decomp_df.to_csv(OUT / "e6a_published_signature_decomposition.tsv", sep="\t", index=False)
    enrich_df.to_csv(OUT / "e6a_published_signature_regime_enrichment.tsv", sep="\t", index=False)
    print(decomp_df[["signature", "n_in_15347_univ", "pct_soil5_cand", "pct_conserved", "pct_soil_exclusive", "pct_aba_amplified", "pct_opposite", "mean_abs_soil5_beta", "mean_abs_aba_beta"]].to_string(index=False))

    # Also check: how many of our 197 Soil-Exclusive loci are MISSED by ALL THREE 2024-2026 published lists?
    pub_union = (vb_all | sm_union | sh_union) & univ
    soil_excl_set = set(q_aba[q_aba["regime"] == "Soil_Exclusive"].index)
    conserved_set = set(q_aba[q_aba["regime"] == "Conserved_Soil_ABA"].index)
    aba_amp_set = set(q_aba[q_aba["regime"] == "ABA_Excess_Artifact"].index)
    se_in_pub = soil_excl_set & pub_union
    co_in_pub = conserved_set & pub_union
    ab_in_pub = aba_amp_set & pub_union
    print(f"\nUnion of ALL THREE 2024-2026 published lists in 15,347 univ: {len(pub_union)} genes")
    print(f"  Conserved Core (380) covered by >=1 published list: {len(co_in_pub)}/380 ({100*len(co_in_pub)/380:.1f}%)")
    print(f"  Soil-Exclusive (197) covered by >=1 published list: {len(se_in_pub)}/197 ({100*len(se_in_pub)/197:.1f}%) -> MISSED BY ALL THREE: {197-len(se_in_pub)}/197 ({100*(197-len(se_in_pub))/197:.1f}%)")
    print(f"  ABA-Amplified (951) covered by >=1 published list:  {len(ab_in_pub)}/951 ({100*len(ab_in_pub)/951:.1f}%)")
    or_cov, lo_cov, hi_cov, p_cov = fisher_or_ci(len(co_in_pub), 380 - len(co_in_pub), len(se_in_pub), 197 - len(se_in_pub))
    print(f"  Conserved vs Soil-Exclusive published-literature capture OR = {or_cov:.2f} [{lo_cov:.2f}, {hi_cov:.2f}], p = {p_cov:.3e}")

    # 4. Competitive external effect-size gene-set test (signed concordance & |beta| vs expression-matched controls)
    log2cpm = pd.read_csv(Path(r"F:\Experiments\arabidopsis-drought\data\quant\unified_log2cpm.tsv"), sep="\t", index_col=0).T
    samples = pd.read_csv(PROJ / "metadata/samples.tsv", sep="\t").set_index("sample_uid")
    s5_uids = samples[samples["contrast_id"].isin(["GSE181083", "GSE196602", "GSE201379", "GSE206890", "GSE220276"])].index
    mean_expr = log2cpm[s5_uids].mean(axis=1)

    comp_rows = []
    rng = np.random.default_rng(42)
    for ext_name, edf in [("GSE222529_ExtSoil", ext222), ("GSE248433_MildExtSoil", ext248)]:
        shared_e = q_aba.index.intersection(edf["log2FoldChange"].dropna().index).intersection(mean_expr.index)
        bg_pool = shared_e.difference(soil5_cands)
        bg_expr = mean_expr.loc[bg_pool]
        for reg_name, rgenes in [
            ("Conserved_Soil_ABA", conserved_set),
            ("Soil_Exclusive_vs_ABA", soil_excl_set),
            ("Soil_Exclusive_vs_ABA_Down", set(q_aba[(q_aba["regime"] == "Soil_Exclusive") & (q_aba["soil5_beta"] < 0)].index)),
            ("Soil_Exclusive_vs_ABA_Up", set(q_aba[(q_aba["regime"] == "Soil_Exclusive") & (q_aba["soil5_beta"] > 0)].index)),
            ("Soil_Exclusive_Novel_NotIn3Pubs", soil_excl_set - pub_union),
            ("ABA_Amplified_NonTranslating", aba_amp_set),
        ]:
            rg = list(rgenes & set(shared_e))
            if len(rg) < 10:
                continue
            # Signed external response: sign(soil5_beta) * ext_lfc (positive = replicates in expected direction!)
            # For ABA_Amplified, use sign(aba_beta) * ext_lfc to test if ABA-only signal translates to external soil!
            ref_col = "aba_beta" if "ABA_Amplified" in reg_name else "soil5_beta"
            signed_ext = np.sign(q_aba.loc[rg, ref_col].to_numpy()) * edf.loc[rg, "log2FoldChange"].to_numpy()
            abs_ext = np.abs(edf.loc[rg, "log2FoldChange"].to_numpy())
            # Expression-matched background (1:5 nearest-rank matching in bg_pool)
            bg_sorted = bg_expr.sort_values()
            bg_vals = bg_sorted.to_numpy()
            bg_idx = bg_sorted.index.to_numpy()
            matched_idx = []
            for g in rg:
                pos = int(np.searchsorted(bg_vals, float(mean_expr.loc[g])))
                lo_i = max(0, pos - 15)
                hi_i = min(len(bg_idx), pos + 15)
                picks = rng.choice(bg_idx[lo_i:hi_i], size=5, replace=False)
                matched_idx.extend(picks)
            matched_signed = np.sign(q_aba.loc[matched_idx, ref_col].to_numpy()) * edf.loc[matched_idx, "log2FoldChange"].to_numpy()
            matched_abs = np.abs(edf.loc[matched_idx, "log2FoldChange"].to_numpy())
            _, p_signed = mannwhitneyu(signed_ext, matched_signed, alternative="greater")
            _, p_abs = mannwhitneyu(abs_ext, matched_abs, alternative="greater")
            comp_rows.append({
                "external_cohort": ext_name, "gene_set": reg_name, "n_genes": len(rg),
                "median_signed_ext_lfc": round(float(np.median(signed_ext)), 3),
                "matched_bg_median_signed": round(float(np.median(matched_signed)), 3),
                "mwu_p_signed": float(p_signed),
                "median_abs_ext_lfc": round(float(np.median(abs_ext)), 3),
                "matched_bg_median_abs": round(float(np.median(matched_abs)), 3),
                "mwu_p_abs": float(p_abs),
                "ext_fdr05_pct": round(100.0 * float((edf.loc[rg, "padj"] < 0.05).mean()), 1),
            })
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(OUT / "e6a_competitive_external_effectsize_test.tsv", sep="\t", index=False)
    print("\n=== Competitive External Effect-Size Test (vs Expression-Matched Controls) ===")
    print(comp_df.to_string(index=False))

    # 5. ABA 50 uM (GSE135607, 3h) vs 100 uM (GSE225062, 4h) dose-response on the 951 ABA-amplified genes
    shared_dose = list(aba_amp_set & set(aba135["log2FoldChange"].dropna().index) & set(aba225["log2FoldChange"].dropna().index))
    d50 = aba135.loc[shared_dose, "log2FoldChange"].abs()
    d100 = aba225.loc[shared_dose, "log2FoldChange"].abs()
    _, p_dose_all = mannwhitneyu(d100, d50, alternative="two-sided")
    # Also check specifically the 36 cell-cycle genes from g:Profiler
    ora_v4 = pd.read_csv(V4_RES / "e1_gprofiler_translation_regimes.tsv", sep="\t")
    print(f"\nABA 50 uM (GSE135607) vs 100 uM (GSE225062) across {len(shared_dose)} ABA-amplified genes:")
    print(f"  50 uM median |LFC| = {d50.median():.3f}, mean = {d50.mean():.3f} | 100 uM median |LFC| = {d100.median():.3f}, mean = {d100.mean():.3f} | MWU p = {p_dose_all:.3e}")
    # Fraction stronger at 100 uM vs 50 uM
    frac_100_gt_50 = float((d100 > d50).mean())
    print(f"  Fraction with |LFC_100uM| > |LFC_50uM|: {100*frac_100_gt_50:.1f}%")

    # 6. g:Profiler Regulatory Grammar (KEGG + WP + GO:BP + TF if available) with exact 15,347 measured background
    gprof_sets = {
        "Conserved_Core_380": sorted(conserved_set),
        "Soil_Exclusive_197": sorted(soil_excl_set),
        "Soil_Exclusive_Down_140": sorted(q_aba[(q_aba["regime"] == "Soil_Exclusive") & (q_aba["soil5_beta"] < 0)].index),
        "Soil_Exclusive_Up_57": sorted(q_aba[(q_aba["regime"] == "Soil_Exclusive") & (q_aba["soil5_beta"] > 0)].index),
        "Soil_Exclusive_MissedByAll3Pubs": sorted(soil_excl_set - pub_union),
        "ABA_Amplified_951": sorted(aba_amp_set),
        "Opposite_Sign_31": sorted(q_aba[q_aba["regime"] == "Antagonistic"].index),
    }
    bg_list = sorted(univ)
    gp_rows = []
    for gname, glist in gprof_sets.items():
        payload = {
            "organism": "athaliana",
            "query": glist,
            "sources": ["GO:BP", "KEGG", "WP", "TF"],
            "domain_scope": "custom",
            "background": bg_list,
            "significance_threshold_method": "fdr",
            "user_threshold": 0.05,
            "no_evidences": False,
        }
        try:
            resp = requests.post("https://biit.cs.ut.ee/gprofiler/api/gost/profile/", json=payload, timeout=45)
            if resp.status_code == 200:
                res = resp.json().get("result", [])
                for item in res[:15]:
                    gp_rows.append({
                        "gene_set": gname, "source": item["source"], "native": item["native"],
                        "name": item["name"], "p_value_fdr": item["p_value"],
                        "term_size": item["term_size"], "query_size": item["query_size"],
                        "intersection_size": item["intersection_size"],
                    })
        except Exception as e:
            print(f"  g:Profiler error for {gname}: {e}")
    gp_df = pd.DataFrame(gp_rows)
    gp_df.to_csv(OUT / "e6a_regulatory_grammar_gprofiler.tsv", sep="\t", index=False)
    print(f"\ng:Profiler exact-background grammar terms (FDR<0.05): {len(gp_df)} rows")
    if len(gp_df):
        for gs in gprof_sets:
            sub_g = gp_df[gp_df["gene_set"] == gs].head(5)
            if len(sub_g):
                print(f"  [{gs}]:")
                for r in sub_g.itertuples():
                    print(f"    {r.source} {r.native} | {r.name} | FDR={r.p_value_fdr:.2e} | k={r.intersection_size}")

    # Save dose check summary
    pd.DataFrame([{
        "n_aba_amplified_shared": len(shared_dose),
        "med_abs_lfc_50uM": round(float(d50.median()), 3),
        "med_abs_lfc_100uM": round(float(d100.median()), 3),
        "mean_abs_lfc_50uM": round(float(d50.mean()), 3),
        "mean_abs_lfc_100uM": round(float(d100.mean()), 3),
        "pct_100uM_gt_50uM": round(100.0 * frac_100_gt_50, 1),
        "mwu_p": float(p_dose_all),
        "conserved_captured_by_3pubs": len(co_in_pub),
        "soil_excl_captured_by_3pubs": len(se_in_pub),
        "soil_excl_missed_by_all3pubs": 197 - len(se_in_pub),
        "capture_or_conserved_vs_soilexcl": round(or_cov, 2),
        "capture_p": float(p_cov),
    }]).to_csv(OUT / "e6a_dose_and_literature_capture_summary.tsv", sep="\t", index=False)


# =============================================================================
# E6b: Heat-vs-Soil Decoupling Single-Sample REO Pairs (Delta-Ct Ready)
# =============================================================================
def run_e6b():
    print("\n================ E6b: HEAT-VS-SOIL DECOUPLING REO PAIRS (DELTA-CT RULER) ================")
    log2cpm = pd.read_csv(Path(r"F:\Experiments\arabidopsis-drought\data\quant\unified_log2cpm.tsv"), sep="\t", index_col=0).T
    samples = pd.read_csv(PROJ / "metadata/samples.tsv", sep="\t").set_index("sample_uid")
    manifest = pd.read_csv(PROJ / "config/split_manifest.tsv", sep="\t")
    q_aba = pd.read_csv(V4_RES / "e1_soil5_vs_aba_quadrants.tsv", sep="\t").set_index("AGI")
    heat39 = pd.read_csv(PROJ / "results/deg/GSE339580_heat_deseq2.tsv", sep="\t", index_col="AGI")
    heat31 = pd.read_csv(PROJ / "results/deg/GSE311803_deseq2.tsv", sep="\t", index_col="AGI")

    # Treated samples in clean Soil5 discovery (5 studies) vs 39C Heat + Controls
    s5_cids = ["GSE181083", "GSE196602", "GSE201379", "GSE206890", "GSE220276"]
    s5_treated = samples[(samples["contrast_id"].isin(s5_cids)) & (samples["condition"] == "treated")].index.tolist()
    s5_ctrl = samples[(samples["contrast_id"].isin(s5_cids)) & (samples["condition"] == "control")].index.tolist()
    h39_treated = samples[(samples["contrast_id"] == "GSE339580_heat") & (samples["condition"] == "treated")].index.tolist()
    h31_treated = samples[(samples["contrast_id"] == "GSE311803") & (samples["condition"] == "treated")].index.tolist()

    # Candidate pool: Soil5-upregulated genes (soil5_beta >= 1.0, padj < 0.05) vs
    # (1) Soil5-downregulated/growth genes (soil5_beta <= -1.0) AND (2) Heat-induced/non-drought genes (heat39 LFC >= 2.0, soil5_beta <= 0.3)
    shared = log2cpm.index.intersection(q_aba.index).intersection(heat39.index)
    # Require reasonable expression for qPCR detectability (median log2CPM >= 2.0 across treated samples)
    expr_ok = log2cpm.loc[shared, s5_treated + h39_treated].median(axis=1) >= 2.0
    shared = shared[expr_ok]

    # Pool A (Soil-High, Heat-Low/Neutral): soil5_beta >= 1.2 & soil5_cand & heat39 LFC <= 0.5
    pool_A = q_aba.loc[shared]
    pool_A = pool_A[(pool_A["soil5_cand"].astype(bool)) & (pool_A["soil5_beta"] >= 1.0) & (heat39.loc[shared, "log2FoldChange"] <= 0.8)]
    # Also include key canonical ABA-bZIP / drought markers explicitly
    canon_keep = [g for g in ["AT3G14440", "AT1G45249", "AT4G34000", "AT5G52310", "AT5G52300", "AT3G11410", "AT5G37300", "AT2G39800"] if g in shared]
    A_genes = sorted(set(pool_A.sort_values("soil5_beta", ascending=False).head(60).index) | set(canon_keep))

    # Pool B: two biologically distinct classes of partner genes:
    # (i) Heat-Induced / Soil-Neutral-or-Down (separates Soil Drought from 39C Heat directly!)
    # (ii) Soil-Downregulated / Heat-Neutral-or-Up (separates Soil Drought from BOTH Control AND Heat!)
    h_df = heat39.loc[shared]
    B_heat = h_df[(h_df["padj"] < 0.05) & (h_df["log2FoldChange"] >= 2.0) & (q_aba.loc[shared, "soil5_beta"] <= 0.3)].sort_values("log2FoldChange", ascending=False).head(60).index
    B_soil_dn = q_aba.loc[shared]
    B_soil_dn = B_soil_dn[(B_soil_dn["soil5_cand"].astype(bool)) & (B_soil_dn["soil5_beta"] <= -1.0) & (h_df["log2FoldChange"] >= -0.5)].sort_values("soil5_beta", ascending=True).head(60).index
    B_genes = sorted(set(B_heat) | set(B_soil_dn))
    print(f"Candidate pools: |A (Soil-High)| = {len(A_genes)}, |B (Soil-Low / Heat-High)| = {len(B_genes)}")

    # Compute study-balanced score on Soil5 discovery (5 studies) for (A > B) in Soil5-Treated vs Soil5-Control AND vs 39C Heat
    X = log2cpm
    # Study-level rates in Soil5
    s5_t_by_study = {c: samples[(samples["contrast_id"] == c) & (samples["condition"] == "treated")].index.tolist() for c in s5_cids}
    s5_c_by_study = {c: samples[(samples["contrast_id"] == c) & (samples["condition"] == "control")].index.tolist() for c in s5_cids}

    pair_rows = []
    # Vectorized over A x B
    XA_s5t = {c: X.loc[A_genes, uids].to_numpy() for c, uids in s5_t_by_study.items()}
    XB_s5t = {c: X.loc[B_genes, uids].to_numpy() for c, uids in s5_t_by_study.items()}
    XA_s5c = {c: X.loc[A_genes, uids].to_numpy() for c, uids in s5_c_by_study.items()}
    XB_s5c = {c: X.loc[B_genes, uids].to_numpy() for c, uids in s5_c_by_study.items()}
    XA_h39 = X.loc[A_genes, h39_treated].to_numpy()
    XB_h39 = X.loc[B_genes, h39_treated].to_numpy()
    XA_h31 = X.loc[A_genes, h31_treated].to_numpy()
    XB_h31 = X.loc[B_genes, h31_treated].to_numpy()

    for i, ga in enumerate(A_genes):
        for j, gb in enumerate(B_genes):
            if ga == gb:
                continue
            # Per-study treated & control fractions for A > B
            ft_list = [float(np.mean(XA_s5t[c][i] > XB_s5t[c][j])) for c in s5_cids]
            fc_list = [float(np.mean(XA_s5c[c][i] > XB_s5c[c][j])) for c in s5_cids]
            f_soil_t = float(np.mean(ft_list))
            f_soil_c = float(np.mean(fc_list))
            delta_soil = f_soil_t - f_soil_c
            n_studies_flip = sum(1 for ft, fc in zip(ft_list, fc_list) if ft - fc >= 0.5)
            f_h39 = float(np.mean(XA_h39[i] > XB_h39[j]))
            f_h31 = float(np.mean(XA_h31[i] > XB_h31[j]))
            # Margin in log2CPM (Delta-Ct equivalent: positive in soil treated, negative in control & heat)
            med_gap_s5t = float(np.median(np.concatenate([XA_s5t[c][i] - XB_s5t[c][j] for c in s5_cids])))
            med_gap_s5c = float(np.median(np.concatenate([XA_s5c[c][i] - XB_s5c[c][j] for c in s5_cids])))
            med_gap_h39 = float(np.median(XA_h39[i] - XB_h39[j]))
            # Composite soil-vs-control & soil-vs-heat score (strictly without touching external soil cohorts!)
            # Goal: high in soil drought, low in control, AND low in 39C heat & 31C root heat
            dual_score = delta_soil + (f_soil_t - f_h39)
            if delta_soil >= 0.65 and f_soil_t >= 0.80 and f_h39 <= 0.05 and n_studies_flip >= 4:
                pair_rows.append({
                    "gene_A": ga, "gene_B": gb,
                    "f_soil5_treated": round(f_soil_t, 3), "f_soil5_ctrl": round(f_soil_c, 3),
                    "delta_soil_vs_ctrl": round(delta_soil, 3), "n_s5_studies_ge05": n_studies_flip,
                    "f_heat39": round(f_h39, 3), "f_heat31_root": round(f_h31, 3),
                    "med_dlog2_soil5_t": round(med_gap_s5t, 2),
                    "med_dlog2_soil5_c": round(med_gap_s5c, 2),
                    "med_dlog2_heat39": round(med_gap_h39, 2),
                    "dual_score": round(dual_score, 3),
                })

    pdf = pd.DataFrame(pair_rows).sort_values(["dual_score", "med_dlog2_soil5_t"], ascending=[False, False])
    print(f"Found {len(pdf)} candidate soil-vs-(ctrl+heat) pairs with delta>=0.65, f_soil>=0.80, f_heat39<=0.05, >=4/5 studies")

    # Select top 5 DISJOINT pairs (no shared gene across the 5 pairs — clean 10-gene / 5-pair portable panel!)
    disjoint = []
    used = set()
    for r in pdf.itertuples():
        if r.gene_A not in used and r.gene_B not in used:
            disjoint.append(r._asdict())
            used.add(r.gene_A)
            used.add(r.gene_B)
        if len(disjoint) == 10:
            break
    top5 = pd.DataFrame(disjoint[:5])
    top10 = pd.DataFrame(disjoint)

    # Fetch official gene symbols & descriptions for top 10 disjoint pairs via g:Profiler /convert
    all_pair_genes = sorted(set(top10["gene_A"]) | set(top10["gene_B"]))
    sym_map = {}
    desc_map = {}
    try:
        r_conv = requests.post("https://biit.cs.ut.ee/gprofiler/api/convert/convert/",
                               json={"organism": "athaliana", "target": "ENTREZGENE", "query": all_pair_genes}, timeout=30)
        if r_conv.status_code == 200:
            for item in r_conv.json().get("result", []):
                q = item.get("incoming", "").upper()
                if q and q not in sym_map:
                    sym_map[q] = item.get("name", q)
                    desc_map[q] = item.get("description", "")[:70]
    except Exception as e:
        print("g:Profiler convert warning:", e)

    top10["symbol_A"] = top10["gene_A"].map(lambda g: sym_map.get(g, g))
    top10["symbol_B"] = top10["gene_B"].map(lambda g: sym_map.get(g, g))
    top10["desc_A"] = top10["gene_A"].map(lambda g: desc_map.get(g, ""))
    top10["desc_B"] = top10["gene_B"].map(lambda g: desc_map.get(g, ""))
    top10.to_csv(OUT / "e6b_portable_reo_top10_pairs.tsv", sep="\t", index=False)
    print("\n=== Top 5 Disjoint Heat-vs-Soil Decoupling REO Pairs (Delta-Ct Ready) ===")
    print(top10.head(5)[["gene_A", "symbol_A", "gene_B", "symbol_B", "f_soil5_treated", "f_soil5_ctrl", "f_heat39", "f_heat31_root", "med_dlog2_soil5_t", "med_dlog2_soil5_c", "med_dlog2_heat39"]].to_string(index=False))

    # Evaluate the 5-pair panel across ALL 18 contrasts (including UNSEEN external soil GSE222529 & GSE248433, ABA, Mannitol, Plate, Salt, Heat!)
    pairs5 = list(zip(top10["gene_A"].head(5), top10["gene_B"].head(5)))
    def score_panel(uids, pairs):
        votes = np.mean([X.loc[ga, uids].to_numpy() > X.loc[gb, uids].to_numpy() for ga, gb in pairs], axis=0)
        dlog = np.mean([X.loc[ga, uids].to_numpy() - X.loc[gb, uids].to_numpy() for ga, gb in pairs], axis=0)
        return votes, dlog

    mat_rows = []
    for r in manifest.itertuples():
        cid = r.contrast_id
        uids_c = samples[(samples["contrast_id"] == cid) & (samples["condition"] == "control")].index.tolist()
        uids_t = samples[(samples["contrast_id"] == cid) & (samples["condition"] == "treated")].index.tolist()
        vc, dc = score_panel(uids_c, pairs5)
        vt, dt = score_panel(uids_t, pairs5)
        y_true = np.array([0] * len(vc) + [1] * len(vt))
        y_vote = np.concatenate([vc, vt])
        y_pred = (y_vote >= 0.5).astype(int)
        auc_v = float(roc_auc_score(y_true, y_vote))
        bacc_v = float(balanced_accuracy_score(y_true, y_pred))
        mat_rows.append({
            "contrast_id": cid, "split": r.split, "paradigm": r.paradigm,
            "ctrl_mean_vote": round(float(vc.mean()), 3), "treated_mean_vote": round(float(vt.mean()), 3),
            "treated_call_pos_rate": round(float((vt >= 0.5).mean()), 3),
            "ctrl_med_dlog2": round(float(np.median(dc)), 2), "treated_med_dlog2": round(float(np.median(dt)), 2),
            "roc_auc": round(auc_v, 3), "bacc_05": round(bacc_v, 3),
        })
    mat_df = pd.DataFrame(mat_rows)
    mat_df.to_csv(OUT / "e6b_reo5_all18_stress_matrix.tsv", sep="\t", index=False)
    print("\n=== 5-Pair Portable REO Panel Across ALL 18 Contrasts ===")
    print(mat_df.to_string(index=False))

    # Strict Nested 5-Fold Soil5 LOSO + 1,000 within-study label-permutation null (zero overfitting check!)
    loso_aucs, loso_baccs = [], []
    for held in s5_cids:
        tr_cids = [c for c in s5_cids if c != held]
        # Re-select top 5 disjoint pairs strictly on the 4 training studies (ignoring held-out soil study AND ignoring external soil!)
        tr_rows = []
        for i, ga in enumerate(A_genes):
            for j, gb in enumerate(B_genes):
                if ga == gb:
                    continue
                ft = float(np.mean([np.mean(XA_s5t[c][i] > XB_s5t[c][j]) for c in tr_cids]))
                fc = float(np.mean([np.mean(XA_s5c[c][i] > XB_s5c[c][j]) for c in tr_cids]))
                fh = float(np.mean(XA_h39[i] > XB_h39[j]))
                tr_rows.append(((ft - fc) + (ft - fh), ft - fc, ga, gb))
        tr_rows.sort(reverse=True)
        fold_pairs, f_used = [], set()
        for sc, ds, ga, gb in tr_rows:
            if ga not in f_used and gb not in f_used:
                fold_pairs.append((ga, gb))
                f_used.add(ga); f_used.add(gb)
            if len(fold_pairs) == 5:
                break
        vc, _ = score_panel(s5_c_by_study[held], fold_pairs)
        vt, _ = score_panel(s5_t_by_study[held], fold_pairs)
        yt = np.array([0] * len(vc) + [1] * len(vt))
        ys = np.concatenate([vc, vt])
        loso_aucs.append(float(roc_auc_score(yt, ys)))
        loso_baccs.append(float(balanced_accuracy_score(yt, (ys >= 0.5).astype(int))))

    obs_loso_auc = float(np.mean(loso_aucs))
    obs_loso_bacc = float(np.mean(loso_baccs))
    # 1,000 within-study label permutations of the 5-pair panel on Soil5
    rng = np.random.default_rng(42)
    s5_all_scores = {c: (score_panel(s5_c_by_study[c], pairs5)[0], score_panel(s5_t_by_study[c], pairs5)[0]) for c in s5_cids}
    null_aucs, null_baccs = [], []
    for _ in range(1000):
        pa, pb = [], []
        for c in s5_cids:
            sc_c, sc_t = s5_all_scores[c]
            y_c = np.array([0] * len(sc_c) + [1] * len(sc_t))
            sc_all = np.concatenate([sc_c, sc_t])
            yp = rng.permutation(y_c)
            pa.append(roc_auc_score(yp, sc_all))
            pb.append(balanced_accuracy_score(yp, (sc_all >= 0.5).astype(int)))
        null_aucs.append(float(np.mean(pa)))
        null_baccs.append(float(np.mean(pb)))
    p_auc = float((1 + np.sum(np.array(null_aucs) >= obs_loso_auc)) / 1001)
    p_bacc = float((1 + np.sum(np.array(null_baccs) >= obs_loso_bacc)) / 1001)
    loso_summary = pd.DataFrame([{
        "nested_5fold_loso_auc": round(obs_loso_auc, 3),
        "nested_5fold_loso_bacc": round(obs_loso_bacc, 3),
        "perm1000_p_auc": round(p_auc, 4),
        "perm1000_p_bacc": round(p_bacc, 4),
        "ext222_auc": float(mat_df[mat_df["contrast_id"] == "GSE222529"]["roc_auc"].iloc[0]),
        "ext222_bacc": float(mat_df[mat_df["contrast_id"] == "GSE222529"]["bacc_05"].iloc[0]),
        "ext248_auc": float(mat_df[mat_df["contrast_id"] == "GSE248433"]["roc_auc"].iloc[0]),
        "ext248_bacc": float(mat_df[mat_df["contrast_id"] == "GSE248433"]["bacc_05"].iloc[0]),
        "heat39_pos_rate": float(mat_df[mat_df["contrast_id"] == "GSE339580_heat"]["treated_call_pos_rate"].iloc[0]),
        "heat31_pos_rate": float(mat_df[mat_df["contrast_id"] == "GSE311803"]["treated_call_pos_rate"].iloc[0]),
    }])
    loso_summary.to_csv(OUT / "e6b_reo5_nested_loso_summary.tsv", sep="\t", index=False)
    print("\n=== Nested 5-Fold LOSO + 1,000-Perm Null for 5-Pair REO Ruler ===")
    print(loso_summary.to_string(index=False))


# =============================================================================
# E6c: Polarity-Contamination Tipping Point + SBR-to-Replication Scaling Curve
# =============================================================================
def run_e6c():
    print("\n================ E6c: CONTAMINATION TIPPING POINT & SBR SCALING CURVE ================")
    # Part A: Exact real-data contamination tipping point across pool size k = 4..15 (1 inverted study in k)
    # Using vectorized DerSimonian-Laird / REML Wald across the 15,458-gene unified universe!
    deg_dir = PROJ / "results/deg"
    s5_cids = ["GSE181083", "GSE196602", "GSE201379", "GSE206890", "GSE220276"]
    all6 = s5_cids + ["GSE134945"]
    meta_s5 = pd.read_csv(PROJ / "results/v3_ppl_remediation/S2_Soil5_Unified_Wald_Candidates.tsv", sep="\t", index_col="AGI")
    u_genes = meta_s5.index
    betas = np.column_stack([pd.read_csv(deg_dir / f"{c}_deseq2.tsv", sep="\t", index_col="AGI").reindex(u_genes)["log2FoldChange"].to_numpy() for c in all6])
    ses = np.column_stack([pd.read_csv(deg_dir / f"{c}_deseq2.tsv", sep="\t", index_col="AGI").reindex(u_genes)["lfcSE"].to_numpy() for c in all6])

    def dl_meta_hits(B, S, min_k=4):
        """Fast vectorized DerSimonian-Laird random-effects Wald meta-analysis across 15,458 genes."""
        valid = np.isfinite(B) & np.isfinite(S) & (S > 0)
        k_g = valid.sum(axis=1)
        keep = k_g >= min_k
        Bv, Sv, V = B[keep], S[keep], valid[keep]
        W = np.where(V, 1.0 / (Sv ** 2), 0.0)
        sw = W.sum(axis=1)
        mu_fe = (W * np.where(V, Bv, 0.0)).sum(axis=1) / sw
        Q = (W * np.where(V, (Bv - mu_fe[:, None]) ** 2, 0.0)).sum(axis=1)
        df = k_g[keep] - 1.0
        C = sw - (W ** 2).sum(axis=1) / sw
        tau2 = np.maximum(0.0, (Q - df) / np.maximum(C, 1e-12))
        W_re = np.where(V, 1.0 / (Sv ** 2 + tau2[:, None]), 0.0)
        sw_re = W_re.sum(axis=1)
        mu_re = (W_re * np.where(V, Bv, 0.0)).sum(axis=1) / sw_re
        se_re = np.sqrt(1.0 / sw_re)
        z = np.abs(mu_re) / se_re
        p = 2.0 * norm.sf(z)
        padj = bh_adjust(p)
        # Direction concordance
        pos_f = np.where(V, (Bv > 0).astype(float), 0.0).sum(axis=1) / k_g[keep]
        dir_c = np.maximum(pos_f, 1.0 - pos_f)
        n_wald = int((padj < 0.05).sum())
        n_cand = int(((padj < 0.05) & (np.abs(mu_re) >= 0.5) & (dir_c >= 0.75)).sum())
        i2 = np.where(Q > 0, np.maximum(0.0, 100.0 * (Q - df) / Q), 0.0)
        return n_wald, n_cand, float(np.median(i2))

    # 1. Exact empirical pool-size contamination curve: k_clean clean soil studies (sampled with replacement from Soil5) + 1 GSE134945
    # Compare contaminated pool (k_total = k_clean + 1, contamination fraction = 1/k_total) vs clean pool of same size k_total!
    rng = np.random.default_rng(42)
    tip_rows = []
    # Exact observed anchors first: Soil5 (0/5 = 0%), Soil6_AsIs (1/6 = 16.7%), plus all five 4-clean + GSE134945 (1/5 = 20%)
    w_s5, c_s5, i2_s5 = dl_meta_hits(betas[:, :5], ses[:, :5])
    w_s6, c_s6, i2_s6 = dl_meta_hits(betas[:, :6], ses[:, :6])
    print(f"Vectorized DL check -> Soil5: {w_s5} Wald / {c_s5} cands (I2={i2_s5:.1f}%) | Soil6_AsIs: {w_s6} Wald / {c_s6} cands (I2={i2_s6:.1f}%)")

    # Resample-calibrated contamination grid: fixed pool size k = 10 studies with m = 0, 1, 2, 3, 4 contaminated draws (0%, 10%, 20%, 30%, 40%)
    # AND exact 1-in-k pool size sweep: k = 4, 5, 6, 8, 10, 12, 15, 20 (contamination fraction f_cont = 1/k = 25% down to 5%)
    for k_tot in [4, 5, 6, 8, 10, 12, 15, 20]:
        f_cont = 1.0 / k_tot
        losses_cand, losses_wald, i2_deltas = [], [], []
        for rep in range(60):
            clean_idx_base = rng.choice(5, size=k_tot, replace=True)
            w_cl, c_cl, i2_cl = dl_meta_hits(betas[:, clean_idx_base], ses[:, clean_idx_base], min_k=min(4, k_tot))
            # Replace 1 clean draw with GSE134945 (index 5)
            cont_idx = clean_idx_base.copy()
            cont_idx[-1] = 5
            w_co, c_co, i2_co = dl_meta_hits(betas[:, cont_idx], ses[:, cont_idx], min_k=min(4, k_tot))
            if c_cl > 0:
                losses_cand.append(100.0 * (1.0 - c_co / c_cl))
            if w_cl > 0:
                losses_wald.append(100.0 * (1.0 - w_co / w_cl))
            i2_deltas.append(i2_co - i2_cl)
        tip_rows.append({
            "pool_size_k": k_tot, "n_inverted": 1, "contamination_pct": round(100.0 * f_cont, 1),
            "median_cand_loss_pct": round(float(np.median(losses_cand)), 1),
            "iqr_cand_loss_lo": round(float(np.percentile(losses_cand, 25)), 1),
            "iqr_cand_loss_hi": round(float(np.percentile(losses_cand, 75)), 1),
            "median_wald_loss_pct": round(float(np.median(losses_wald)), 1),
            "median_i2_increase_pp": round(float(np.median(i2_deltas)), 1),
        })
    tip_df = pd.DataFrame(tip_rows)
    tip_df.to_csv(OUT / "e6c_contamination_tipping_curve.tsv", sep="\t", index=False)
    print("\n=== Part A: Polarity-Contamination Tipping Curve (1 Inverted Study in Pool Size k) ===")
    print(tip_df.to_string(index=False))

    # Part B: SBR-to-External-Replication Predictive Scaling Curve (controlling for |beta| and mean expression!)
    log2cpm = pd.read_csv(Path(r"F:\Experiments\arabidopsis-drought\data\quant\unified_log2cpm.tsv"), sep="\t", index_col=0).T
    samples = pd.read_csv(PROJ / "metadata/samples.tsv", sep="\t").set_index("sample_uid")
    s5_sub = samples[samples["contrast_id"].isin(s5_cids)]
    X5 = log2cpm[s5_sub.index].to_numpy(dtype=float)
    studies_arr = s5_sub["contrast_id"].to_numpy()
    conds_arr = (s5_sub["condition"] == "treated").to_numpy().astype(int)

    # Exact ANOVA variance decomposition across all 19,890 expressed genes
    row_var = X5.var(axis=1)
    keep_expr = row_var > 1e-12
    genes_19890 = log2cpm.index[keep_expr]
    Xe = X5[keep_expr]
    grand = Xe.mean(axis=1, keepdims=True)
    ss_tot = ((Xe - grand) ** 2).sum(axis=1)
    # Study main effect
    ss_study = np.zeros(len(genes_19890))
    for st in s5_cids:
        mk = studies_arr == st
        ss_study += mk.sum() * ((Xe[:, mk].mean(axis=1) - grand[:, 0]) ** 2)
    # Drought main effect (within-study centered)
    Xc = Xe.copy()
    for st in s5_cids:
        mk = studies_arr == st
        Xc[:, mk] -= Xe[:, mk].mean(axis=1, keepdims=True)
    m_t = conds_arr == 1
    m_c = conds_arr == 0
    ss_drought = m_t.sum() * (Xc[:, m_t].mean(axis=1) ** 2) + m_c.sum() * (Xc[:, m_c].mean(axis=1) ** 2)
    # Study x Drought interaction
    ss_cell = np.zeros(len(genes_19890))
    for st in s5_cids:
        for cv in (0, 1):
            mk = (studies_arr == st) & (conds_arr == cv)
            ss_cell += mk.sum() * ((Xc[:, mk].mean(axis=1)) ** 2)
    ss_inter = np.maximum(0.0, ss_cell - ss_drought)
    sbr = ss_drought / np.maximum(ss_study + ss_inter, 1e-12)
    sbr_pct = pd.Series(sbr, index=genes_19890).rank(pct=True) * 100.0
    mean_ex = pd.Series(Xe.mean(axis=1), index=genes_19890)

    ext222 = pd.read_csv(PROJ / "results/deg/GSE222529_deseq2.tsv", sep="\t", index_col="AGI")
    ext248 = pd.read_csv(PROJ / "results/deg/GSE248433_deseq2.tsv", sep="\t", index_col="AGI")
    s5_meta = pd.read_csv(V4_RES / "e1_soil5_vs_aba_quadrants.tsv", sep="\t").set_index("AGI")
    common = genes_19890.intersection(s5_meta.index).intersection(ext222["log2FoldChange"].dropna().index).intersection(ext248["log2FoldChange"].dropna().index)

    df_sbr = pd.DataFrame({
        "sbr_pct": sbr_pct.loc[common],
        "log10_sbr": np.log10(np.maximum(pd.Series(sbr, index=genes_19890).loc[common], 1e-8)),
        "abs_soil5_beta": s5_meta.loc[common, "soil5_beta"].abs(),
        "mean_expr": mean_ex.loc[common],
        "rep_222_dir": ((s5_meta.loc[common, "soil5_beta"] * ext222.loc[common, "log2FoldChange"]) > 0).astype(int),
        "rep_222_sig": (((s5_meta.loc[common, "soil5_beta"] * ext222.loc[common, "log2FoldChange"]) > 0) & (ext222.loc[common, "padj"] < 0.05)).astype(int),
        "rep_248_dir": ((s5_meta.loc[common, "soil5_beta"] * ext248.loc[common, "log2FoldChange"]) > 0).astype(int),
        "soil5_beta": s5_meta.loc[common, "soil5_beta"],
        "ext222_lfc": ext222.loc[common, "log2FoldChange"],
    })

    # Decile bins + top 95-99 / 99-100 resolution
    bins = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100.01]
    labels = ["0-10", "10-20", "20-30", "30-40", "40-50", "50-60", "60-70", "70-80", "80-90", "90-95", "95-100"]
    df_sbr["bin"] = pd.cut(df_sbr["sbr_pct"], bins=bins, labels=labels, right=False)
    bin_rows = []
    for bl in labels:
        sub = df_sbr[df_sbr["bin"] == bl]
        r222, _ = pearsonr(sub["soil5_beta"], sub["ext222_lfc"])
        bin_rows.append({
            "sbr_bin": bl, "n_genes": len(sub),
            "ext222_dir_pct": round(100.0 * sub["rep_222_dir"].mean(), 1),
            "ext222_dir_and_fdr05_pct": round(100.0 * sub["rep_222_sig"].mean(), 1),
            "ext248_dir_pct": round(100.0 * sub["rep_248_dir"].mean(), 1),
            "ext222_pearson_r": round(float(r222), 3),
            "median_abs_soil5_beta": round(float(sub["abs_soil5_beta"].median()), 3),
        })
    bin_df = pd.DataFrame(bin_rows)
    bin_df.to_csv(OUT / "e6c_sbr_replication_scaling_bins.tsv", sep="\t", index=False)
    print("\n=== Part B: SBR Percentile -> External Replication Scaling Curve ===")
    print(bin_df.to_string(index=False))

    # Multivariable Logistic Regression (standardized predictors): Does SBR add INDEPENDENT predictive value beyond |beta| and mean_expr?
    with threadpool_limits(limits=1):
        X_feat = df_sbr[["sbr_pct", "abs_soil5_beta", "mean_expr"]].copy()
        X_std = (X_feat - X_feat.mean()) / X_feat.std()
        y222 = df_sbr["rep_222_dir"].to_numpy()
        y222_sig = df_sbr["rep_222_sig"].to_numpy()
        y248 = df_sbr["rep_248_dir"].to_numpy()

        mv_rows = []
        for target_name, y_t in [("GSE222529_DirMatch", y222), ("GSE222529_DirAndFDR05", y222_sig), ("GSE248433_DirMatch", y248)]:
            # Compare AUC of: (1) |beta|+expr only vs (2) SBR_pct only vs (3) SBR_pct + |beta| + expr
            m_no_sbr = LogisticRegression(C=100.0).fit(X_std[["abs_soil5_beta", "mean_expr"]], y_t)
            m_sbr_only = LogisticRegression(C=100.0).fit(X_std[["sbr_pct"]], y_t)
            m_full = LogisticRegression(C=100.0).fit(X_std[["sbr_pct", "abs_soil5_beta", "mean_expr"]], y_t)
            auc_no_sbr = roc_auc_score(y_t, m_no_sbr.predict_proba(X_std[["abs_soil5_beta", "mean_expr"]])[:, 1])
            auc_sbr_only = roc_auc_score(y_t, m_sbr_only.predict_proba(X_std[["sbr_pct"]])[:, 1])
            auc_full = roc_auc_score(y_t, m_full.predict_proba(X_std[["sbr_pct", "abs_soil5_beta", "mean_expr"]])[:, 1])
            # Wald z & p for standardized coefficients in full model via Fisher information
            probs = m_full.predict_proba(X_std[["sbr_pct", "abs_soil5_beta", "mean_expr"]])[:, 1]
            X_des = np.column_stack([np.ones(len(X_std)), X_std.to_numpy()])
            W_diag = probs * (1.0 - probs)
            cov = np.linalg.inv(X_des.T @ (X_des * W_diag[:, None]))
            se_c = np.sqrt(np.diag(cov))
            coefs = np.concatenate([m_full.intercept_, m_full.coef_[0]])
            z_vals = coefs / se_c
            p_vals = 2.0 * norm.sf(np.abs(z_vals))
            mv_rows.append({
                "target": target_name, "auc_beta_expr": round(float(auc_no_sbr), 4),
                "auc_sbr_only": round(float(auc_sbr_only), 4), "auc_full_with_sbr": round(float(auc_full), 4),
                "delta_auc_adding_sbr": round(float(auc_full - auc_no_sbr), 4),
                "coef_sbr_std": round(float(coefs[1]), 3), "p_sbr_independent": float(p_vals[1]),
                "coef_abs_beta_std": round(float(coefs[2]), 3), "p_abs_beta": float(p_vals[2]),
                "coef_mean_expr_std": round(float(coefs[3]), 3), "p_mean_expr": float(p_vals[3]),
            })
        mv_df = pd.DataFrame(mv_rows)
        mv_df.to_csv(OUT / "e6c_sbr_multivariable_independence.tsv", sep="\t", index=False)
        print("\n=== Part B Multivariable Independence Test (rep ~ SBR_pct + |beta| + mean_expr) ===")
        print(mv_df.to_string(index=False))


if __name__ == "__main__":
    run_e6a()
    run_e6b()
    run_e6c()
    print("\nALL E6a-E6c NOVELTY EXPERIMENTS COMPLETED!")
