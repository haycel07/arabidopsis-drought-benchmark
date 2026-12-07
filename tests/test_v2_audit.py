"""Unit tests for drought_audit v2.5.0 methodological modules."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from drought_audit import (
    CANONICAL_DROUGHT_MARKERS,
    cmpas_polarity_audit,
    continuous_cdri,
    inductive_log2cpm,
    label_free_median_calibrate,
    modified_kh_and_pi95,
)


def test_cmpas_flags_inverted_vs_positive():
    markers = list(CANONICAL_DROUGHT_MARKERS.keys())
    pos_df = pd.DataFrame({"log2FoldChange": [2.0] * len(markers), "lfcSE": [0.4] * len(markers), "padj": [1e-4] * len(markers)}, index=markers)
    inv_df = pd.DataFrame({"log2FoldChange": [-2.0] * len(markers), "lfcSE": [0.4] * len(markers), "padj": [1e-4] * len(markers)}, index=markers)
    inc_df = pd.DataFrame({"log2FoldChange": [-1.5] * len(markers), "lfcSE": [0.4] * len(markers), "padj": [0.40] * len(markers)}, index=markers)
    res_pos = cmpas_polarity_audit(pos_df)
    res_inv = cmpas_polarity_audit(inv_df)
    res_inc = cmpas_polarity_audit(inc_df)
    assert res_pos["polarity_flag"] == "CONCORDANT_POSITIVE"
    assert res_pos["cmpas_descriptive_index"] > 10.0
    assert res_inv["polarity_flag"] == "INVERTED_POLARITY"
    assert res_inv["cmpas_descriptive_index"] < -10.0
    assert res_inc["polarity_flag"] == "INCONCLUSIVE"


def test_modified_kh_floor_pi95_and_reml_diagnostic():
    rng = np.random.default_rng(42)
    n = 300
    se_reml = rng.uniform(0.15, 0.5, size=n)
    q_raw = rng.uniform(0.92, 1.08, size=n)  # REML-like clustering around 1.0
    beta = rng.normal(0, 0.3, size=n)
    beta[:10] = 3.0
    df = pd.DataFrame({
        "k": np.full(n, 5),
        "beta": beta,
        "se_reml": se_reml,
        "se_knha": np.sqrt(q_raw) * se_reml,
        "tau2": np.full(n, 0.05),
    }, index=[f"AT1G{i:05d}" for i in range(n)])
    out, diag = modified_kh_and_pi95(df)
    assert (out["q_mod"] >= 1.0).all()
    assert out["padj_mkh"].between(0.0, 1.0).all()
    assert diag["eb_moderation_assumption_met"] is False  # catches REML underdispersion!
    assert (out["pi95_excludes_zero"].iloc[:10]).all()


def test_label_free_median_calibrate_shift_invariance():
    logits = np.array([-3.0, -2.5, -2.0, -0.8, -0.5, -0.2])
    raw_p = 1.0 / (1.0 + np.exp(-logits))
    cal_p = label_free_median_calibrate(raw_p)
    assert np.all(raw_p < 0.5)
    assert (cal_p[:3] < 0.5).all() and (cal_p[3:] > 0.5).all()
    shifted_p = 1.0 / (1.0 + np.exp(-(logits + 4.0)))
    assert np.allclose(cal_p, label_free_median_calibrate(shifted_p), atol=1e-5)


def test_continuous_cdri_and_inductive_log2cpm():
    markers = list(CANONICAL_DROUGHT_MARKERS.keys())
    bg = [f"AT1G{i:05d}" for i in range(100)]
    cols = markers + bg
    ctrl = np.concatenate([np.full(len(markers), 10.0), np.linspace(1, 500, len(bg))])
    trt = np.concatenate([np.full(len(markers), 490.0), np.linspace(1, 500, len(bg))])
    expr = pd.DataFrame([ctrl, trt], index=["C1", "T1"], columns=cols)
    cdri = continuous_cdri(expr)
    assert 0.0 <= cdri["C1"] < cdri["T1"] <= 1.0

    counts = pd.DataFrame({"S1": [100, 200]}, index=["G1", "G2"])
    mat = inductive_log2cpm(counts, ["G1", "G2", "G3_MISSING"])
    assert list(mat.columns) == ["G1", "G2", "G3_MISSING"]
    assert mat.loc["S1", "G3_MISSING"] == 0.0


def test_non_canonical_polarity_and_ktsp_single_sample():
    from drought_audit import contrastive_cdri, non_canonical_polarity_audit, predict_ktsp, select_study_balanced_ktsp

    # Tier-2 non-canonical check separates global inversion from marker-only divergence
    genes = list(CANONICAL_DROUGHT_MARKERS.keys()) + [f"AT1G{i:05d}" for i in range(100)]
    ref_beta = np.concatenate([np.full(len(CANONICAL_DROUGHT_MARKERS), 2.0), np.linspace(-2.0, 2.0, 100)])
    ref_df = pd.DataFrame({"beta": ref_beta, "is_exploratory_wald_cand": np.abs(ref_beta) > 1.0}, index=genes)
    inv_global = pd.DataFrame({"log2FoldChange": -ref_beta}, index=genes)
    marker_only_div = pd.DataFrame({"log2FoldChange": np.concatenate([np.full(len(CANONICAL_DROUGHT_MARKERS), -2.0), ref_beta[len(CANONICAL_DROUGHT_MARKERS):]])}, index=genes)
    r_inv = non_canonical_polarity_audit(inv_global, ref_df)
    r_div = non_canonical_polarity_audit(marker_only_div, ref_df)
    assert r_inv["pearson_r"] < -0.95 and r_inv["cand_dir_concordance"] == 0.0
    assert r_div["pearson_r"] > 0.95 and r_div["cand_dir_concordance"] == 1.0

    # Single-sample k-TSP monotone invariance & N=1 deployment
    rng = np.random.default_rng(7)
    n_samp = 24
    cols = [f"G{i}" for i in range(60)]
    X = pd.DataFrame(rng.normal(5.0, 0.3, size=(n_samp, 60)), columns=cols)
    y = np.array([0, 0, 0, 1, 1, 1] * 4)
    g = np.repeat(["S1", "S2", "S3", "S4"], 6)
    X.loc[y == 0, cols[:10]] -= 2.0
    X.loc[y == 0, cols[10:20]] += 2.0
    X.loc[y == 1, cols[:10]] += 2.0
    X.loc[y == 1, cols[10:20]] -= 2.0
    pairs = select_study_balanced_ktsp(X, y, g, k_pairs=5, top_pool=15)
    assert len(pairs) == 5
    preds = predict_ktsp(X, pairs)
    # Strictly monotone shift/scaling invariance on a single test sample
    X_shifted = np.exp(X.iloc[[3]] * 1.5 + 10.0)
    assert np.isclose(predict_ktsp(X_shifted, pairs)[0], preds[3])
    assert preds[y == 1].mean() > 0.9 and preds[y == 0].mean() < 0.1

    cc = contrastive_cdri(X, up_markers=cols[:5], down_markers=cols[10:15])
    assert cc.iloc[y == 1].mean() > cc.iloc[y == 0].mean()


def test_portable_reo5_ruler():
    from drought_audit import PORTABLE_REO5_PAIRS, score_portable_reo5

    genes = [g for ga, gb, _, _ in PORTABLE_REO5_PAIRS for g in (ga, gb)]
    # Sample 0: soil drought (A > B by +2.5); Sample 1: control/heat (A < B by -2.5)
    row_soil = [8.0 if i % 2 == 0 else 5.5 for i in range(len(genes))]
    row_heat = [4.0 if i % 2 == 0 else 6.5 for i in range(len(genes))]
    X = pd.DataFrame([row_soil, row_heat], columns=genes, index=["soil_1", "heat_1"])
    res = score_portable_reo5(X)
    assert res.loc["soil_1", "reo5_vote_fraction"] == 1.0
    assert res.loc["soil_1", "reo5_soil_call"] == 1
    assert res.loc["heat_1", "reo5_vote_fraction"] == 0.0
    assert res.loc["heat_1", "reo5_soil_call"] == 0
    # Strict single-sample monotone invariance check (N=1)
    res_single = score_portable_reo5(X.iloc[[0]] * 1.7 + 4.0)
    assert res_single.loc["soil_1", "reo5_vote_fraction"] == 1.0


def test_soil_reo5_and_contrastive_reo_select():
    from drought_audit import SOIL_REO5_PAIRS, contrastive_reo_select, score_soil_reo5

    genes = [g for ga, gb, _, _ in SOIL_REO5_PAIRS for g in (ga, gb)]
    X = pd.DataFrame(
        [[8.0 if i % 2 == 0 else 5.0 for i in range(len(genes))],
         [4.0 if i % 2 == 0 else 7.0 for i in range(len(genes))]],
        columns=genes,
        index=["soil", "aba4h"],
    )
    res = score_soil_reo5(X)
    assert res.loc["soil", "soil_reo5_call"] == 1
    assert res.loc["aba4h", "soil_reo5_call"] == 0

    # Contrastive selector must avoid ABA-confounded pairs in favor of soil-specific pairs
    rng = np.random.default_rng(11)
    cols = [f"G{i}" for i in range(30)]
    X_pos = pd.DataFrame(rng.normal(5.0, 0.2, size=(16, 30)), columns=cols)
    y_pos = np.array([0, 0, 1, 1] * 4)
    g_pos = np.repeat(["S1", "S2", "S3", "S4"], 4)
    # G0..G4 up in both soil & ABA; G5..G9 up ONLY in soil; G10..G19 down in soil (G10..G14 also down in ABA, G15..G19 unchanged in ABA)
    X_pos.loc[y_pos == 1, cols[:10]] += 3.0
    X_pos.loc[y_pos == 1, cols[10:20]] -= 3.0
    X_aba = pd.DataFrame(rng.normal(5.0, 0.2, size=(4, 30)), columns=cols)
    X_aba[cols[:5]] += 3.5
    X_aba[cols[10:15]] -= 3.5
    X_aba[cols[5:10]] -= 2.0
    X_aba[cols[15:20]] += 2.0
    pairs = contrastive_reo_select(X_pos, y_pos, g_pos, X_neg_treated=[X_aba], k_pairs=3, top_pool=15, neg_weight=2.0)
    assert len(pairs) == 3
    for ga, gb, _ in pairs:
        assert (X_aba[ga] > X_aba[gb]).mean() == 0.0


def test_reo_insilico_primers_table():
    from drought_audit import get_reo_insilico_primers

    all_p = get_reo_insilico_primers()
    reo5_p = get_reo_insilico_primers("REO-5")
    assert len(all_p) == 17
    assert len(reo5_p) == 10
    assert int(reo5_p["exon_spanning"].sum()) == 8
    assert all(18 <= len(s) <= 25 for s in all_p["fwd"])
    assert all(18 <= len(s) <= 25 for s in all_p["rev"])


def test_scan_nonoverlapping_promoter_motifs_merges_gbox():
    from drought_audit import scan_nonoverlapping_promoter_motifs

    # One palindromic CACGTG must be a single physical site, not two ACGTG copies.
    sites, feats = scan_nonoverlapping_promoter_motifs(
        {"g1": "TTTT" + "CACGTG" + "GGGGGG" + "ACGTG" + "TTTT"}
    )
    f = feats.set_index("gene").loc["g1"]
    assert int(f["ABRE_Gbox_n_sites"]) == 1
    assert int(f["ABRE_core_nonGbox_n_sites"]) == 1
    assert int(f["ABRE_core_nonoverlap_n_sites"]) == 2
    # Two ACGTG sites 1 bp apart collapse to one physical site.
    _, f2 = scan_nonoverlapping_promoter_motifs({"g2": "AAA" + "ACGTGA" + "ACGTG" + "AAA"})
    assert int(f2.set_index("gene").loc["g2", "ABRE_core_nonoverlap_n_sites"]) == 1
    # Site-level distance is measured from the TSS-adjacent end of the promoter.
    assert sites["distance_to_tss"].between(1, 24).all()


def test_within_module_tf_wiring_test_direction_locked():
    from drought_audit import within_module_tf_wiring_test

    rng = np.random.default_rng(3)
    n_s, n_tf = 48, 8
    groups = np.repeat([f"S{i}" for i in range(6)], 8)
    y = np.tile([0, 0, 0, 0, 1, 1, 1, 1], 6)
    tf = rng.normal(0, 0.2, (n_s, n_tf))
    for j in range(n_tf):
        tf[y == 1, j] += 1.2
    a_genes = rng.normal(0, 0.2, (n_s, 6))
    b_genes = rng.normal(0, 0.2, (n_s, 6))
    for j in range(6):
        a_genes[:, j] += tf[:, j % n_tf] * 1.5
    expr = pd.DataFrame(
        np.column_stack([tf, a_genes, b_genes]),
        index=[f"s{i}" for i in range(n_s)],
        columns=[f"TF{j}" for j in range(n_tf)] + [f"A{j}" for j in range(6)] + [f"B{j}" for j in range(6)],
    )
    res = within_module_tf_wiring_test(
        expr,
        module_genes=[f"A{j}" for j in range(6)] + [f"B{j}" for j in range(6)],
        submodule_a=[f"A{j}" for j in range(6)],
        submodule_b=[f"B{j}" for j in range(6)],
        tf_genes=[f"TF{j}" for j in range(n_tf)],
        groups=groups, n_perm=500, seed=1,
    )
    assert res["median_delta_r_a_minus_b"] > 0.1
    assert res["paired_wilcoxon_p_greater"] < 0.05
    assert res["eigengene_delta_r"] > 0.1
    assert res["n_tfs"] == n_tf


def test_evaluate_cross_design_severity_ratio_conserved():
    from drought_audit import evaluate_cross_design_severity_ratio

    genes = [f"G{i}" for i in range(30)]
    rng = np.random.default_rng(5)
    lfc = pd.DataFrame(rng.normal(0, 0.1, (30, 4)), index=genes, columns=["s1", "s2", "t1", "t2"])
    se = genes[:10]
    cu = genes[10:20]
    lfc.loc[se, ["s1", "s2"]] -= 1.0
    lfc.loc[se, ["t1", "t2"]] -= 2.0
    lfc.loc[cu, ["s1", "s2"]] += 1.0
    lfc.loc[cu, ["t1", "t2"]] += 2.0
    res = evaluate_cross_design_severity_ratio(
        lfc, se, cu,
        {"TM3_time_matched": ["s1", "s2"], "TC2_time_confounded": ["t1", "t2"]},
        n_boot=200,
    ).set_index("design")
    assert np.isclose(res.loc["TM3_time_matched", "severity_normalized_ratio_abs_SE_over_CU"], 1.0, atol=0.05)
    assert np.isclose(res.loc["TC2_time_confounded", "severity_normalized_ratio_abs_SE_over_CU"], 1.0, atol=0.05)
    assert abs(res.loc["TC2_time_confounded", "ratio_difference_vs_reference"]) < 0.05
