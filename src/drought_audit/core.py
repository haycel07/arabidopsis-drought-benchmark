"""Core algorithms for cross-study plant transcriptomic auditing and calibration (v2.5.0)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import digamma, polygamma
from scipy.stats import t as t_dist

CANONICAL_DROUGHT_MARKERS: dict[str, str] = {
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


def bh_adjust(pvals: np.ndarray | list[float]) -> np.ndarray:
    """Benjamini-Hochberg FDR adjustment preserving NaNs."""
    p = np.asarray(pvals, dtype=float)
    out = np.full_like(p, np.nan, dtype=float)
    valid = np.isfinite(p)
    if not valid.any():
        return out
    pv = p[valid]
    n = len(pv)
    order = np.argsort(pv)
    ranked = pv[order]
    adj = np.empty(n, dtype=float)
    adj[order] = np.minimum.accumulate((ranked * n / np.arange(1, n + 1))[::-1])[::-1]
    out[valid] = np.clip(adj, 0.0, 1.0)
    return out


def cmpas_polarity_audit(
    deg_table: pd.DataFrame,
    markers: dict[str, str] | None = None,
    lfc_col: str = "log2FoldChange",
    se_col: str = "lfcSE",
    padj_col: str = "padj",
    alpha: float = 0.05,
    min_sig_markers: int = 2,
) -> dict[str, float | int | str]:
    """Compute significance-gated Canonical-Marker Polarity Audit Score (CMPAS v3).

    Classification rules (aligned with Manuscript Section 2.3 and script 18):
    - INCONCLUSIVE: fewer than ``min_sig_markers`` (default 2) detected markers with ``padj < alpha``
      (or when ``padj_col`` is absent, falls back to ``INSUFFICIENT_SIGNIFICANCE`` if gated).
    - INVERTED_POLARITY: ``frac_positive < 0.35`` and ``n_sig_neg >= min_sig_markers``
    - CONCORDANT_POSITIVE: ``frac_positive >= 0.65`` and ``n_sig_pos >= min_sig_markers``
    - WEAK_OR_MIXED: all remaining contrasts with >= ``min_sig_markers`` significant markers
    """
    marker_map = markers or CANONICAL_DROUGHT_MARKERS
    sub = deg_table.loc[deg_table.index.intersection(marker_map.keys())].dropna(subset=[lfc_col, se_col])
    n_det = int(len(sub))
    if n_det == 0:
        return {
            "n_markers_detected": 0,
            "n_pos": 0,
            "n_neg": 0,
            "n_sig_pos": 0,
            "n_sig_neg": 0,
            "frac_positive": float("nan"),
            "median_marker_lfc": float("nan"),
            "cmpas_descriptive_index": float("nan"),
            "cmpas_stouffer_z": float("nan"),
            "polarity_flag": "INCONCLUSIVE",
        }
    lfcs = sub[lfc_col].to_numpy(dtype=float)
    ses = np.maximum(sub[se_col].to_numpy(dtype=float), 1e-6)
    zs = lfcs / ses
    n_pos = int((lfcs > 0).sum())
    n_neg = int((lfcs < 0).sum())
    frac_pos = n_pos / n_det
    desc_index = float(np.sum(zs) / np.sqrt(n_det))

    if padj_col in sub.columns:
        padj = sub[padj_col].to_numpy(dtype=float)
        sig_mask = np.isfinite(padj) & (padj < alpha)
        n_sig_pos = int(((lfcs > 0) & sig_mask).sum())
        n_sig_neg = int(((lfcs < 0) & sig_mask).sum())
    else:
        n_sig_pos = 0
        n_sig_neg = 0

    n_sig_tot = n_sig_pos + n_sig_neg
    if n_sig_tot < min_sig_markers:
        flag = "INCONCLUSIVE"
    elif frac_pos < 0.35 and n_sig_neg >= min_sig_markers:
        flag = "INVERTED_POLARITY"
    elif frac_pos >= 0.65 and n_sig_pos >= min_sig_markers:
        flag = "CONCORDANT_POSITIVE"
    else:
        flag = "WEAK_OR_MIXED"

    return {
        "n_markers_detected": n_det,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n_sig_pos": n_sig_pos,
        "n_sig_neg": n_sig_neg,
        "frac_positive": float(frac_pos),
        "median_marker_lfc": float(np.median(lfcs)),
        "cmpas_descriptive_index": desc_index,
        "cmpas_stouffer_z": desc_index,
        "polarity_flag": flag,
    }


def modified_kh_and_pi95(meta_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float | bool]]:
    """Compute Sidik-Jonkman Modified Knapp-Hartung (q* = max(1, q), df = k - 1),
    exact 95% Prediction Intervals (df = k - 2), and a Smyth (2004) chi-square
    dispersion diagnostic verifying whether REML q_g violates EB moderation assumptions.
    """
    required = {"k", "beta", "se_reml", "se_knha", "tau2"}
    missing = required - set(meta_df.columns)
    if missing:
        raise ValueError(f"Missing required columns for Modified-KH: {sorted(missing)}")

    df = meta_df.copy()
    k = df["k"].to_numpy(dtype=float)
    df_g = np.maximum(k - 1.0, 1.0)
    se_reml = np.maximum(df["se_reml"].to_numpy(dtype=float), 1e-12)
    q_raw = (df["se_knha"].to_numpy(dtype=float) / se_reml) ** 2
    q_mod = np.maximum(1.0, q_raw)

    beta = df["beta"].to_numpy(dtype=float)
    tau2 = np.maximum(df["tau2"].to_numpy(dtype=float), 0.0)

    se_mkh = np.sqrt(q_mod) * se_reml
    p_mkh = 2.0 * t_dist.sf(np.abs(beta / se_mkh), df=df_g)

    # 95% Prediction Interval (Riley et al. 2011; df = k - 2 for k >= 3)
    t_pi = t_dist.ppf(0.975, df=np.maximum(1.0, k - 2.0))
    pi_half = t_pi * np.sqrt(tau2 + se_reml ** 2)

    # Smyth (2004) chi-square dispersion check on log(q_raw)
    q_pos = np.maximum(q_raw, 1e-4)
    z = np.log(q_pos) - digamma(df_g / 2.0) + np.log(df_g / 2.0)
    var_z = float(np.var(z, ddof=1)) if len(z) > 1 else 0.0
    mean_trigamma = float(np.mean(polygamma(1, df_g / 2.0)))
    excess_var = var_z - mean_trigamma

    df["q_raw"] = q_raw
    df["q_mod"] = q_mod
    df["se_mkh"] = se_mkh
    df["pval_mkh"] = p_mkh
    df["padj_mkh"] = bh_adjust(p_mkh)
    df["pi95_lo"] = beta - pi_half
    df["pi95_hi"] = beta + pi_half
    df["pi95_excludes_zero"] = (df["pi95_lo"] > 0) | (df["pi95_hi"] < 0)
    diagnostics = {
        "var_log_q_centered": var_z,
        "expected_chi2_trigamma": mean_trigamma,
        "excess_variance": float(excess_var),
        "eb_moderation_assumption_met": bool(excess_var > 0.0),
        "frac_tau2_positive": float(np.mean(tau2 > 0)),
    }
    return df, diagnostics


def inductive_log2cpm(count_df: pd.DataFrame, training_universe: list[str]) -> pd.DataFrame:
    """Compute strictly inductive log2(CPM+1) on a frozen training gene universe (zero-fill missing)."""
    aligned = count_df.reindex(training_universe, fill_value=0.0).astype(float)
    lib = aligned.sum(axis=0).replace(0.0, 1.0)
    cpm = aligned.div(lib, axis=1) * 1e6
    return np.log2(cpm + 1.0).T


def continuous_cdri(
    expression_samples_by_genes: pd.DataFrame,
    markers: list[str] | None = None,
) -> pd.Series:
    """Compute single-sample Canonical Drought-Marker Response Index (CDRI) in [0, 1].

    Converts each sample's expression vector to within-sample percentile ranks in [0, 1]
    and averages the rank of canonical drought/ABA markers (zero training required).
    """
    marker_list = [g for g in (markers or list(CANONICAL_DROUGHT_MARKERS.keys())) if g in expression_samples_by_genes.columns]
    if not marker_list:
        raise ValueError("None of the requested canonical markers are present in expression columns")
    ranks = expression_samples_by_genes.rank(axis=1, pct=True, method="average")
    return ranks[marker_list].mean(axis=1).rename("cdri_rank_score")


def label_free_median_calibrate(probabilities: np.ndarray | list[float], eps: float = 1e-6) -> np.ndarray:
    """Label-free cohort-median logit centering to correct cross-study intercept shift.

    Note: Assumes an approximately 1:1 balanced control/treated cohort; for imbalanced
    or single-class deployments, use control-anchored centering or single-sample k-TSP / CDRI.
    """
    p = np.clip(np.asarray(probabilities, dtype=float), eps, 1.0 - eps)
    logits = np.log(p / (1.0 - p))
    centered = logits - float(np.median(logits))
    return 1.0 / (1.0 + np.exp(-centered))


def non_canonical_polarity_audit(
    target_deg: pd.DataFrame,
    reference_meta: pd.DataFrame,
    exclude_markers: dict[str, str] | None = None,
    lfc_col: str = "log2FoldChange",
    ref_beta_col: str = "beta",
    cand_col: str | None = "is_exploratory_wald_cand",
) -> dict[str, float | int]:
    """Tier-2 falsifiability control: genome-wide Pearson r and candidate directional
    concordance after excluding all canonical drought markers (plus PP2CA).
    Separates global polarity inversion from marker-specific / paradigm divergence.
    """
    excl = set((exclude_markers or CANONICAL_DROUGHT_MARKERS).keys()) | {"AT3G11410"}
    common = target_deg[lfc_col].dropna().index.intersection(reference_meta[ref_beta_col].dropna().index)
    non_canon = common.difference(excl)
    if len(non_canon) < 10:
        return {"n_non_canonical": int(len(non_canon)), "pearson_r": float("nan"), "cand_dir_concordance": float("nan")}
    x = reference_meta.loc[non_canon, ref_beta_col].to_numpy(dtype=float)
    y = target_deg.loc[non_canon, lfc_col].to_numpy(dtype=float)
    r_val = float(np.corrcoef(x, y)[0, 1])
    cand_conc = float("nan")
    if cand_col and cand_col in reference_meta.columns:
        cidx = reference_meta.index[reference_meta[cand_col].astype(bool)].intersection(non_canon)
        if len(cidx) > 0:
            cand_conc = float(((reference_meta.loc[cidx, ref_beta_col] * target_deg.loc[cidx, lfc_col]) > 0).mean())
    return {
        "n_non_canonical": int(len(non_canon)),
        "pearson_r": r_val,
        "cand_dir_concordance": cand_conc,
    }


def select_study_balanced_ktsp(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    study_groups: np.ndarray,
    k_pairs: int = 15,
    top_pool: int = 80,
) -> list[tuple[str, str, float]]:
    """Select k disjoint (up, down) gene pairs maximizing study-macro pairwise
    ordering separation P(x_u > x_d | Treated) - P(x_u > x_d | Control) strictly
    within training studies (monotone-invariant, N=1 single-sample deployable).
    """
    y_arr = np.asarray(y_train, dtype=int)
    g_arr = np.asarray(study_groups)
    studies = np.unique(g_arr)
    genes = X_train.columns.to_numpy()
    R = X_train.rank(axis=1, pct=True, method="average").to_numpy(dtype=float)

    diffs = np.zeros((len(studies), len(genes)), dtype=float)
    for si, st in enumerate(studies):
        m = g_arr == st
        diffs[si] = R[m & (y_arr == 1)].mean(axis=0) - R[m & (y_arr == 0)].mean(axis=0)
    mean_diff = diffs.mean(axis=0)
    pos_cons = (diffs > 0).mean(axis=0)
    neg_cons = (diffs < 0).mean(axis=0)

    up_idx = np.argsort(np.where(pos_cons >= 0.75, mean_diff, -999.0))[::-1][:top_pool]
    dn_idx = np.argsort(np.where(neg_cons >= 0.75, -mean_diff, -999.0))[::-1][:top_pool]
    Ru, Rd = R[:, up_idx], R[:, dn_idx]

    pair_scores = np.zeros((len(up_idx), len(dn_idx)), dtype=float)
    pair_margin = np.zeros((len(up_idx), len(dn_idx)), dtype=float)
    for st in studies:
        m_t = (g_arr == st) & (y_arr == 1)
        m_c = (g_arr == st) & (y_arr == 0)
        pair_scores += ((Ru[m_t, :, None] > Rd[m_t, None, :]).mean(axis=0) - (Ru[m_c, :, None] > Rd[m_c, None, :]).mean(axis=0)) / len(studies)
        pair_margin += ((Ru[m_t, :, None] - Rd[m_t, None, :]).mean(axis=0) - (Ru[m_c, :, None] - Rd[m_c, None, :]).mean(axis=0)) / len(studies)

    flat_order = np.argsort(-(pair_scores + 0.05 * pair_margin).ravel())
    used: set[str] = set()
    pairs: list[tuple[str, str, float]] = []
    n_d = len(dn_idx)
    for fidx in flat_order:
        ui, di = int(fidx // n_d), int(fidx % n_d)
        gu, gd = str(genes[up_idx[ui]]), str(genes[dn_idx[di]])
        if gu == gd or gu in used or gd in used:
            continue
        used.add(gu)
        used.add(gd)
        pairs.append((gu, gd, float(pair_scores[ui, di])))
        if len(pairs) >= k_pairs:
            break
    return pairs


def predict_ktsp(X: pd.DataFrame, pairs: list[tuple[str, str, float]]) -> np.ndarray:
    """Strictly single-sample (N=1) k-TSP vote fraction in [0, 1] (zero batch stats)."""
    votes = np.zeros(len(X), dtype=float)
    valid = 0
    for gu, gd, _ in pairs:
        if gu in X.columns and gd in X.columns:
            votes += (X[gu].to_numpy(dtype=float) > X[gd].to_numpy(dtype=float)).astype(float)
            valid += 1
    return np.full(len(X), 0.5) if valid == 0 else (votes / valid)


def contrastive_cdri(
    expression_samples_by_genes: pd.DataFrame,
    up_markers: list[str] | None = None,
    down_markers: list[str] | None = None,
) -> pd.Series:
    """Single-sample Contrastive CDRI = mean percentile rank(UP) - mean percentile rank(DOWN)."""
    R = expression_samples_by_genes.rank(axis=1, pct=True, method="average")
    u = [g for g in (up_markers or list(CANONICAL_DROUGHT_MARKERS.keys())) if g in R.columns]
    if not u:
        raise ValueError("No UP markers present in expression columns")
    if not down_markers:
        return R[u].mean(axis=1).rename("ccdri_score")
    d = [g for g in down_markers if g in R.columns]
    if not d:
        return R[u].mean(axis=1).rename("ccdri_score")
    return (R[u].mean(axis=1) - R[d].mean(axis=1)).rename("ccdri_score")


PORTABLE_REO5_PAIRS: list[tuple[str, str, str, str]] = [
    ("AT2G21590", "AT3G16530", "APL4", "AT3G16530"),
    ("AT4G34000", "AT4G23570", "ABF3", "SGT1A"),
    ("AT5G59320", "AT1G55450", "LTP3", "AT1G55450"),
    ("AT1G22160", "AT2G38310", "AT1G22160", "PYL4"),
    ("AT2G16990", "AT1G22400", "AT2G16990", "UGT85A1"),
]


def score_portable_reo5(
    expression_samples_by_genes: pd.DataFrame,
    pairs: list[tuple[str, str, str, str]] | None = None,
) -> pd.DataFrame:
    """Evaluate the portable 5-pair heat/salt/mannitol-decoupling REO ruler on single samples
    (N=1; zero batch statistics or reference genes required). Returns vote_fraction in [0, 1],
    median_dlog2 (approx. -Delta-Ct), and binary soil_drought_call (vote_fraction >= 0.5).
    """
    use_pairs = pairs or PORTABLE_REO5_PAIRS
    votes = []
    diffs = []
    for ga, gb, *_ in use_pairs:
        if ga in expression_samples_by_genes.columns and gb in expression_samples_by_genes.columns:
            va = expression_samples_by_genes[ga].to_numpy(dtype=float)
            vb = expression_samples_by_genes[gb].to_numpy(dtype=float)
            votes.append((va > vb).astype(float))
            diffs.append(va - vb)
    if not votes:
        raise ValueError("None of the portable REO-5 gene pairs were found in expression columns")
    vote_arr = np.mean(votes, axis=0)
    dlog_arr = np.median(diffs, axis=0)
    return pd.DataFrame(
        {
            "reo5_vote_fraction": vote_arr,
            "reo5_median_dlog2": dlog_arr,
            "reo5_soil_call": (vote_arr >= 0.5).astype(int),
            "n_pairs_used": len(votes),
        },
        index=expression_samples_by_genes.index,
    )


SOIL_REO5_PAIRS: list[tuple[str, str, str, str]] = [
    ("AT5G37300", "AT4G08950", "WSD1", "EXO"),
    ("AT1G01250", "AT3G16530", "ERF023", "AT3G16530"),
    ("AT2G16990", "AT1G22400", "AT2G16990", "UGT85A1"),
    ("AT3G22550", "AT4G13340", "AT3G22550", "LRX3"),
    ("AT2G45600", "AT1G76090", "CXE8", "SMT3"),
]


REO_INSILICO_PRIMERS: list[dict[str, object]] = [
    {"panel": "REO-5", "role": "P1_A", "agi": "AT2G21590", "symbol": "APL4", "fwd": "AGCTCTTGTTGAGGAGCGACCA", "rev": "ATTGAACGTTGGACGCTGCATTCT", "amp_bp": 165, "exon_spanning": True, "intron_bp": 89},
    {"panel": "REO-5", "role": "P1_B", "agi": "AT3G16530", "symbol": "AT3G16530", "fwd": "ATTACGGTTACACTCGCGCCTGA", "rev": "CATGGAACCAGCAAAACCGGCGTA", "amp_bp": 120, "exon_spanning": False, "intron_bp": 0},
    {"panel": "REO-5", "role": "P2_A", "agi": "AT4G34000", "symbol": "ABF3", "fwd": "GCCGCAACAACTGATACAGACGCA", "rev": "ACTGCTGCAACCGTTACTCCTGT", "amp_bp": 210, "exon_spanning": True, "intron_bp": 152},
    {"panel": "REO-5", "role": "P2_B", "agi": "AT4G23570", "symbol": "SGT1A", "fwd": "TCACTGAGGCCGTGGCAGAT", "rev": "AGAGGCACCCTTTTCAAGAGCTGT", "amp_bp": 140, "exon_spanning": True, "intron_bp": 187},
    {"panel": "REO-5", "role": "P3_A", "agi": "AT5G59320", "symbol": "LTP3", "fwd": "GCTAAAACCACACCAGACCGCCAA", "rev": "AACGCCAAAACGACGACGTAAGC", "amp_bp": 195, "exon_spanning": True, "intron_bp": 94},
    {"panel": "REO-5", "role": "P3_B", "agi": "AT1G55450", "symbol": "AT1G55450", "fwd": "GGCAACGGTCAAGCAGCTATTGGT", "rev": "GTAGTGAACGGCTTGTGCTGCCA", "amp_bp": 210, "exon_spanning": True, "intron_bp": 441},
    {"panel": "REO-5", "role": "P4_A", "agi": "AT1G22160", "symbol": "AT1G22160", "fwd": "TCTTGTTCATGGCCGTGACATCT", "rev": "TTCTTCTCCTTCCTCTCGTCCACT", "amp_bp": 105, "exon_spanning": True, "intron_bp": 93},
    {"panel": "REO-5", "role": "P4_B", "agi": "AT2G38310", "symbol": "PYL4", "fwd": "TTTCACACACACGAGGTTGGTCCT", "rev": "ACTTGACGGAGGCTACCAACGT", "amp_bp": 185, "exon_spanning": False, "intron_bp": 0},
    {"panel": "REO-5", "role": "P5_A", "agi": "AT2G16990", "symbol": "AT2G16990", "fwd": "TTTGGCAAAGTGGTGGCACCAT", "rev": "ACGAGGACAAGGAGATGCAAAGGA", "amp_bp": 115, "exon_spanning": True, "intron_bp": 90},
    {"panel": "REO-5", "role": "P5_B", "agi": "AT1G22400", "symbol": "UGT85A1", "fwd": "TCGAGAAGGGCTTATGTCCGCTA", "rev": "GTCTCGCGGAGGGCGAAACTA", "amp_bp": 175, "exon_spanning": True, "intron_bp": 1287},
    {"panel": "Soil-REO-5", "role": "S1_A", "agi": "AT5G37300", "symbol": "WSD1", "fwd": "TCGATGCAACCGATCGGCCTT", "rev": "ACAGGAATCCAGACCGGTTCTCCT", "amp_bp": 120, "exon_spanning": True, "intron_bp": 297},
    {"panel": "Soil-REO-5", "role": "S1_B", "agi": "AT4G08950", "symbol": "EXO", "fwd": "TTGGTATGAGTCGTTGCGGGACT", "rev": "TTGTTTGGTGCCACTAGTGGTGGA", "amp_bp": 175, "exon_spanning": False, "intron_bp": 0},
    {"panel": "Soil-REO-5", "role": "S2_A", "agi": "AT1G01250", "symbol": "ERF023", "fwd": "TGATGACGTGGCAGGAATAGACGA", "rev": "ATACAAGTCTCCGTCGACAAGCCA", "amp_bp": 145, "exon_spanning": False, "intron_bp": 0},
    {"panel": "Soil-REO-5", "role": "S4_A", "agi": "AT3G22550", "symbol": "AT3G22550", "fwd": "TAAGAAGAGTCTTGGGCCTCGTGA", "rev": "TGGACCTGCATTCACTGCTACA", "amp_bp": 80, "exon_spanning": True, "intron_bp": 175},
    {"panel": "Soil-REO-5", "role": "S4_B", "agi": "AT4G13340", "symbol": "LRX3", "fwd": "TTGTGTACCATCGAGCTTGGTGGA", "rev": "CCGGTAACGGCCCAACAAGTTCA", "amp_bp": 155, "exon_spanning": False, "intron_bp": 0},
    {"panel": "Soil-REO-5", "role": "S5_A", "agi": "AT2G45600", "symbol": "CXE8", "fwd": "TCCAATTAAGAGCAGTGGGCCTCA", "rev": "AGGGCCTTAGCTTTGTTCCCATCA", "amp_bp": 210, "exon_spanning": False, "intron_bp": 0},
    {"panel": "Soil-REO-5", "role": "S5_B", "agi": "AT1G76090", "symbol": "SMT3", "fwd": "TGCAACGAGCCAAGCTTCACA", "rev": "AGCTTCGATCGAGTAAGCTCCGT", "amp_bp": 125, "exon_spanning": False, "intron_bp": 0},
]


def score_soil_reo5(expression_samples_by_genes: pd.DataFrame) -> pd.DataFrame:
    """Evaluate the contrastive Heat+ABA-excluding Soil-REO-5 ruler (WSD1 > EXO, etc.)."""
    df = score_portable_reo5(expression_samples_by_genes, pairs=SOIL_REO5_PAIRS)
    return df.rename(
        columns={
            "reo5_vote_fraction": "soil_reo5_vote_fraction",
            "reo5_median_dlog2": "soil_reo5_median_dlog2",
            "reo5_soil_call": "soil_reo5_call",
        }
    )


def contrastive_reo_select(
    X_pos: pd.DataFrame,
    y_pos: np.ndarray,
    study_groups: np.ndarray,
    X_neg_treated: list[pd.DataFrame] | None = None,
    k_pairs: int = 5,
    top_pool: int = 60,
    neg_weight: float = 2.0,
) -> list[tuple[str, str, float]]:
    """Contrastive multi-regime ordinal pair selection.

    Selects k disjoint pairs (A > B) maximizing study-balanced soil-vs-control separation
    across positive studies while explicitly penalizing false-positive pair flips on
    confounder treated cohorts `X_neg_treated` (e.g., thermal shock and/or exogenous ABA).
    """
    y_arr = np.asarray(y_pos, dtype=int)
    g_arr = np.asarray(study_groups)
    studies = np.unique(g_arr)
    genes = X_pos.columns.to_numpy()
    X_np = X_pos.to_numpy(dtype=float)

    diffs = np.zeros((len(studies), len(genes)), dtype=float)
    for si, st in enumerate(studies):
        m = g_arr == st
        diffs[si] = X_np[m & (y_arr == 1)].mean(axis=0) - X_np[m & (y_arr == 0)].mean(axis=0)
    mean_diff = diffs.mean(axis=0)
    pos_cons = (diffs > 0).mean(axis=0)
    neg_cons = (diffs < 0).mean(axis=0)
    up_idx = np.argsort(np.where(pos_cons >= 0.75, mean_diff, -999.0))[::-1][:top_pool]
    dn_idx = np.argsort(np.where(neg_cons >= 0.75, -mean_diff, -999.0))[::-1][:top_pool]

    bacc_sum = np.zeros((len(up_idx), len(dn_idx)), dtype=float)
    min_bacc = np.ones((len(up_idx), len(dn_idx)), dtype=float)
    margin_sum = np.zeros((len(up_idx), len(dn_idx)), dtype=float)
    for st in studies:
        mt = (g_arr == st) & (y_arr == 1)
        mc = (g_arr == st) & (y_arr == 0)
        dt = X_np[mt][:, up_idx, None] - X_np[mt][:, None, dn_idx]
        dc = X_np[mc][:, up_idx, None] - X_np[mc][:, None, dn_idx]
        b_s = 0.5 * ((dt > 0).mean(axis=0) + (dc <= 0).mean(axis=0))
        bacc_sum += b_s / len(studies)
        min_bacc = np.minimum(min_bacc, b_s)
        margin_sum += (np.median(dt, axis=0) - np.median(dc, axis=0)) / len(studies)

    neg_flip = np.zeros((len(up_idx), len(dn_idx)), dtype=float)
    if X_neg_treated:
        for Xn in X_neg_treated:
            Xn_np = Xn[X_pos.columns].to_numpy(dtype=float)
            dn = Xn_np[:, up_idx, None] - Xn_np[:, None, dn_idx]
            neg_flip += (dn > 0).mean(axis=0) / len(X_neg_treated)

    score = bacc_sum + 0.35 * min_bacc - neg_weight * neg_flip + 0.03 * np.clip(margin_sum, 0.0, 5.0)
    order = np.argsort(-score.ravel())
    used: set[str] = set()
    pairs: list[tuple[str, str, float]] = []
    n_d = len(dn_idx)
    for fidx in order:
        ui, di = int(fidx // n_d), int(fidx % n_d)
        gu, gd = str(genes[up_idx[ui]]), str(genes[dn_idx[di]])
        if gu == gd or gu in used or gd in used:
            continue
        used.add(gu)
        used.add(gd)
        pairs.append((gu, gd, float(score[ui, di])))
        if len(pairs) >= k_pairs:
            break
    return pairs


def get_reo_insilico_primers(panel: str | None = None) -> pd.DataFrame:
    """Return TAIR10 sequence-verified in silico RT-qPCR primers (wet-lab validation pending)."""
    df = pd.DataFrame(REO_INSILICO_PRIMERS)
    if panel is not None:
        return df[df["panel"] == panel].reset_index(drop=True)
    return df

# =============================================================================
# v2.5.0 additions: overlap-merged promoter scanning, within-module wiring,
# and severity-normalized cross-design ratios
# =============================================================================

import re as _re

_DEFAULT_MOTIFS = {
    "ABRE_Gbox": r"CACGTG",
    "ABRE_core": r"ACGTG",
    "W_box": r"TTGAC[CT]",
    "DRE_CRT": r"[AG]CCGAC",
}
_COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def _revcomp(seq: str) -> str:
    return seq.translate(_COMP)[::-1]


def _merge_intervals(intervals, min_gap: int = 5):
    """Merge overlapping intervals and intervals closer than ``min_gap`` bp."""
    if not intervals:
        return []
    intervals = sorted(intervals)
    out = [list(intervals[0])]
    for s, e in intervals[1:]:
        if s - out[-1][1] < min_gap:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(int(s), int(e)) for s, e in out]


def _raw_hits(seq: str, pattern: str, both_strands: bool = True):
    rx = _re.compile(pattern)
    hits = [(m.start(), m.end()) for m in rx.finditer(seq)]
    if both_strands:
        n = len(seq)
        rc = _revcomp(seq)
        for m in rx.finditer(rc):
            ml = m.end() - m.start()
            hits.append((n - (m.start() + ml), n - m.start()))
    return sorted(hits)


def scan_nonoverlapping_promoter_motifs(
    promoters: dict[str, str] | pd.Series,
    motifs: dict[str, str] | None = None,
    min_gap: int = 5,
    proximal_bp: int = 300,
):
    """Overlap-merged physical motif scanning with explicit ABRE sub-classes.

    Every motif is scanned on both strands and all overlapping (or < ``min_gap``
    bp separated) intervals are merged into one physical binding site.  This
    removes the palindromic double-count that splits each CACGTG G-box into two
    ACGTG sites one base apart.

    Returns
    -------
    sites : pd.DataFrame
        One row per physical site: gene, motif, start, end, centre,
        distance_to_tss, strand-agnostic.
    features : pd.DataFrame
        One row per gene with ``{motif}_n_sites``, ``{motif}_nearest_bp`` and
        ``{motif}_proximal_fraction`` for ABRE_Gbox, ABRE_core_nonGbox,
        ABRE_core_nonoverlap, W_box and DRE_CRT.
    """
    pats = dict(_DEFAULT_MOTIFS)
    if motifs:
        pats.update(motifs)
    sites_rows, feat_rows = [], []
    items = promoters.items() if hasattr(promoters, "items") else promoters
    for gene, seq in items:
        seq = str(seq).upper()
        L = len(seq)
        if L == 0:
            continue
        gbox = _merge_intervals(_raw_hits(seq, pats["ABRE_Gbox"]), min_gap)
        core_all = _merge_intervals(_raw_hits(seq, pats["ABRE_core"]), min_gap)
        raw_core = _raw_hits(seq, pats["ABRE_core"])
        nong = [(s, e) for (s, e) in raw_core
                if not any(s < gb[1] and gb[0] < e for gb in gbox)]
        nong = _merge_intervals(nong, min_gap)
        wbox = _merge_intervals(_raw_hits(seq, pats["W_box"]), min_gap)
        dre = _merge_intervals(_raw_hits(seq, pats["DRE_CRT"]), min_gap)
        classes = {
            "ABRE_Gbox": gbox,
            "ABRE_core_nonGbox": nong,
            "ABRE_core_nonoverlap": core_all,
            "W_box": wbox,
            "DRE_CRT": dre,
        }
        row = {"gene": gene, "promoter_length_bp": L,
               "promoter_gc": (seq.count("G") + seq.count("C")) / max(1, len(seq) - seq.count("N"))}
        for motif, iv in classes.items():
            dists = sorted(L - (s + e) / 2.0 for s, e in iv)
            for s, e in iv:
                sites_rows.append({
                    "gene": gene, "motif": motif, "start": s, "end": e,
                    "centre": (s + e) / 2.0, "distance_to_tss": L - (s + e) / 2.0,
                })
            row[f"{motif}_n_sites"] = len(dists)
            row[f"{motif}_nearest_bp"] = dists[0] if dists else np.nan
            row[f"{motif}_proximal_fraction"] = (
                float(np.mean(np.asarray(dists) <= proximal_bp)) if dists else np.nan)
        feat_rows.append(row)
    sites = pd.DataFrame(sites_rows)
    features = pd.DataFrame(feat_rows)
    return sites, features


def _residualize_groups(Y: np.ndarray, groups: np.ndarray) -> np.ndarray:
    Y = np.asarray(Y, dtype=float)
    out = Y.copy()
    if out.ndim == 1:
        out = out[:, None]
    for g in np.unique(groups):
        m = groups == g
        out[m] -= out[m].mean(axis=0, keepdims=True)
    return out


def _corr_pairs(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    num = (Xc * Yc).sum(axis=0)
    den = np.sqrt((Xc ** 2).sum(axis=0) * (Yc ** 2).sum(axis=0))
    return np.divide(num, den, out=np.full_like(num, np.nan, dtype=float), where=den > 0)


def within_module_tf_wiring_test(
    expression: pd.DataFrame,
    module_genes: list[str],
    submodule_a: list[str],
    submodule_b: list[str],
    tf_genes: list[str],
    groups: np.ndarray,
    n_perm: int = 5000,
    seed: int = 0,
):
    """Direction-locked within-module cis-element-stratified TF wiring test.

    Compares TF correlations with two sub-modules that live inside the SAME
    expression-direction-locked parent module (e.g. W-box>=2 vs W-box==0 targets
    inside an all-down module), then tests the paired difference across TFs and
    the TF-family eigengene with within-contrast sample permutations.

    Parameters
    ----------
    expression : samples x genes DataFrame
    module_genes, submodule_a, submodule_b : gene lists (A and B disjoint subsets)
    tf_genes : TF genes to test
    groups : per-sample contrast labels
    n_perm : within-contrast permutations for the eigengene test

    Returns
    -------
    dict with n_genes_a/b, n_tfs, median r to A/B, median delta, paired
    Wilcoxon p, eigengene r to A/B, eigengene delta, eigengene permutation p.
    """
    from scipy.stats import wilcoxon

    groups = np.asarray(groups)
    genes = list(expression.columns)
    module_genes = [g for g in module_genes if g in genes]
    submodule_a = [g for g in submodule_a if g in genes]
    submodule_b = [g for g in submodule_b if g in genes]
    tf_genes = [g for g in tf_genes if g in genes]
    if len(submodule_a) < 3 or len(submodule_b) < 3 or len(tf_genes) < 3:
        raise ValueError("Need >=3 genes in each sub-module and >=3 TFs")
    X = expression.to_numpy(float)
    mu = np.nanmean(X, axis=0)
    sd = np.nanstd(X, axis=0, ddof=1)
    z = (X - mu) / np.where(sd > 0, sd, np.nan)
    zdf = pd.DataFrame(z, index=expression.index, columns=genes)
    sa = _residualize_groups(zdf[submodule_a].mean(axis=1).to_numpy(float), groups)[:, 0]
    sb = _residualize_groups(zdf[submodule_b].mean(axis=1).to_numpy(float), groups)[:, 0]
    Xtf = _residualize_groups(zdf[tf_genes].to_numpy(float), groups)
    # Strict leave-one-out: when a tested TF is itself a member of submodule A or B,
    # rebuild that sub-module score without the TF so it cannot correlate with itself.
    set_a, set_b = set(submodule_a), set(submodule_b)
    sa_mat = np.tile(sa[:, None], (1, len(tf_genes)))
    sb_mat = np.tile(sb[:, None], (1, len(tf_genes)))
    for j, g in enumerate(tf_genes):
        if g in set_a and len(submodule_a) > 1:
            cols = [x for x in submodule_a if x != g]
            sa_mat[:, j] = _residualize_groups(
                zdf[cols].mean(axis=1).to_numpy(float), groups)[:, 0]
        if g in set_b and len(submodule_b) > 1:
            cols = [x for x in submodule_b if x != g]
            sb_mat[:, j] = _residualize_groups(
                zdf[cols].mean(axis=1).to_numpy(float), groups)[:, 0]
    ra = _corr_pairs(Xtf, sa_mat)
    rb = _corr_pairs(Xtf, sb_mat)
    d = ra - rb
    try:
        _, p_paired = wilcoxon(d, alternative="greater")
    except ValueError:
        p_paired = float("nan")
    # The family eigengene must also exclude every tested sub-module member.
    eig_use = [g for g in tf_genes if g not in set_a | set_b]
    if len(eig_use) < 2:
        eig_use = list(tf_genes)
    e = _residualize_groups(zdf[eig_use].mean(axis=1).to_numpy(float), groups)[:, 0]
    r_eig_a = float(_corr_pairs(e[:, None], sa[:, None])[0])
    r_eig_b = float(_corr_pairs(e[:, None], sb[:, None])[0])
    rng = np.random.default_rng(seed)
    cnt = 0
    for _ in range(n_perm):
        idx = np.arange(len(groups))
        perm = idx.copy()
        for g in np.unique(groups):
            block = idx[groups == g]
            perm[block] = rng.permutation(block)
        ep = e[perm]
        dA = float(_corr_pairs(ep[:, None], sa[:, None])[0])
        dB = float(_corr_pairs(ep[:, None], sb[:, None])[0])
        cnt += int(abs(dA - dB) >= abs(r_eig_a - r_eig_b))
    return {
        "n_genes_a": len(submodule_a), "n_genes_b": len(submodule_b),
        "n_tfs": len(tf_genes),
        "median_r_to_a": float(np.nanmedian(ra)),
        "median_r_to_b": float(np.nanmedian(rb)),
        "median_delta_r_a_minus_b": float(np.nanmedian(d)),
        "pct_tfs_positive_delta": float(np.mean(d > 0)),
        "paired_wilcoxon_p_greater": float(p_paired),
        "eigengene_r_to_a": r_eig_a, "eigengene_r_to_b": r_eig_b,
        "eigengene_delta_r": r_eig_a - r_eig_b,
        "eigengene_delta_perm_p_two_sided": (1 + cnt) / (n_perm + 1),
        "n_permutations": n_perm,
    }


def evaluate_cross_design_severity_ratio(
    lfc: pd.DataFrame,
    soil_exclusive_genes: list[str],
    conserved_core_genes: list[str],
    designs: dict[str, list[str]],
    background_genes: list[str] | None = None,
    n_boot: int = 2000,
    seed: int = 0,
):
    """Severity-normalized defence-to-core ratio across study designs.

    For each design (e.g. ``TM3_time_matched``, ``TC2_time_confounded``) the
    function computes mean soil-exclusive log2FC, mean conserved-core log2FC,
    and the severity-normalized ratio ``|beta_SE| / |beta_CU|``.  Gene-bootstrap
    CIs for the ratio difference of every design versus the first (reference)
    design are appended.  A ratio that is stable while absolute magnitudes grow
    identifies severity/time scaling rather than a change in the relative
    defence-suppression-to-core programme.
    """
    se = [g for g in soil_exclusive_genes if g in lfc.index]
    cu = [g for g in conserved_core_genes if g in lfc.index]
    bg = [g for g in (background_genes or []) if g in lfc.index]
    designs = {k: [s for s in v if s in lfc.columns] for k, v in designs.items()}
    rows = []
    ratios = {}
    for dname, studies in designs.items():
        if not studies or not se or not cu:
            continue
        bse = float(lfc.loc[se, studies].mean().mean())
        bcu = float(lfc.loc[cu, studies].mean().mean())
        bbg = float(lfc.loc[bg, studies].mean().mean()) if bg else np.nan
        ratio = abs(bse) / abs(bcu) if bcu != 0 else np.nan
        ratios[dname] = ratio
        rows.append({
            "design": dname, "studies": ";".join(studies),
            "n_se_genes": len(se), "n_cu_genes": len(cu),
            "mean_beta_soil_exclusive": bse, "mean_beta_conserved_up": bcu,
            "mean_beta_background": bbg,
            "severity_normalized_ratio_abs_SE_over_CU": ratio,
            "abs_difference_SE_minus_CU": abs(bse) - abs(bcu),
        })
    out = pd.DataFrame(rows)
    if len(out) >= 2:
        ref = out["design"].iloc[0]
        rng = np.random.default_rng(seed)
        n_se, n_cu = len(se), len(cu)
        ref_row = out.iloc[0]
        for i in range(1, len(out)):
            row = out.iloc[i]
            diffs = []
            for _ in range(n_boot):
                # Independent resampling of the two gene sets: a shared index would
                # couple the bootstrap noise of |beta_SE| and |beta_CU|.
                idx_se = rng.integers(0, n_se, n_se)
                idx_cu = rng.integers(0, n_cu, n_cu)
                se_ref = lfc.loc[se, designs[ref]].to_numpy(float)[idx_se]
                cu_ref = lfc.loc[cu, designs[ref]].to_numpy(float)[idx_cu]
                se_alt = lfc.loc[se, designs[row["design"]]].to_numpy(float)[idx_se]
                cu_alt = lfc.loc[cu, designs[row["design"]]].to_numpy(float)[idx_cu]
                r_ref = abs(np.nanmean(se_ref)) / abs(np.nanmean(cu_ref))
                r_alt = abs(np.nanmean(se_alt)) / abs(np.nanmean(cu_alt))
                diffs.append(r_alt - r_ref)
            out.loc[i, "ratio_difference_vs_reference"] = row["severity_normalized_ratio_abs_SE_over_CU"] - ref_row["severity_normalized_ratio_abs_SE_over_CU"]
            out.loc[i, "ratio_difference_bootstrap_ci95_lo"] = float(np.nanpercentile(diffs, 2.5))
            out.loc[i, "ratio_difference_bootstrap_ci95_hi"] = float(np.nanpercentile(diffs, 97.5))
        out.loc[0, "ratio_difference_vs_reference"] = 0.0
    return out
