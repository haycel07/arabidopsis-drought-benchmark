"""E9a (v5.5 / Swap Round 2): overlap-merged, GC- and copy-number-controlled promoter
cis-architecture on the frozen 15,347-gene Soil-ABA universe.

Fixes relative to the Swap Round 1 E8a script
---------------------------------------------
C1  Every motif is scanned on both strands and all overlapping (or <5 bp separated)
    intervals of the same motif are merged into ONE physical binding site (merged
    midpoint).  This removes the palindromic double-count that split every CACGTG
    G-box into two ACGTG sites 1 bp apart.
    ABRE classes are explicitly separated:
      * ABRE_Gbox               CACGTG (palindromic, forward scan)
      * ABRE_core_nonGbox       ACGTG physical sites not overlapping any CACGTG
      * ABRE_core_nonoverlap    overlap-merged union of all ACGTG/CACGTG sites
    ABRE_core_ge2 / ge3 are recomputed on ABRE_core_nonoverlap and propagated to E9c.
M1  Local (region-specific) GC and log1p(copy number) controls are fitted for
    100-bp bin presence, proximal fraction, nearest-site distance and
    utr5 / CDS-exon1 density.  True five_prime_UTR and first CDS exon are parsed
    and analysed separately (never mislabelled).
    Spatial partitioning now includes a Background reference and tests whether the
    within-gene (ABRE_prox - Wbox_prox) difference exceeds Background by two-sample
    Mann-Whitney and by covariate-adjusted regression.

Inputs (read-only)
------------------
  genomic_refs/TAIR10.dna.toplevel.fa.gz
  genomic_refs/Arabidopsis_thaliana.TAIR10.63.gff3.gz
  experiments/results_v4/e1_soil5_vs_aba_quadrants.tsv

Outputs (swap_r2/results/)
--------------------------
  e9a_promoter_positional_bins.tsv
  e9a_promoter_proximal_vs_distal.tsv
  e9a_promoter_intermotif_spacing.tsv
  e9a_promoter_utr5_cds_exon1_vs_upstream.tsv
  e9a_promoter_spatial_partitioning.tsv
  e9a_promoter_features_15346.tsv
  e9a_gc_copynumber_adjusted_models.tsv
"""
from __future__ import annotations

import gzip
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import fisher_exact, ks_2samp, mannwhitneyu, wilcoxon

OPT = Path(r"F:\PPL_Submission_v3_2_Optimization")
REFS = OPT / "genomic_refs"
V4_RES = OPT / "experiments" / "results_v4"
OUT = OPT / "swap_r2" / "results"
OUT.mkdir(parents=True, exist_ok=True)

MIN_GAP = 5          # minimum physical inter-site gap (bp)
N_SIM = 500
RNG_SEED = 20261221

COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def revcomp(seq: str) -> str:
    return seq.translate(COMP)[::-1]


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


# ---------------------------------------------------------------------------
# Reference parsers (fully self-contained; no mutation of read-only sources)
# ---------------------------------------------------------------------------
def load_genome(fa_gz: Path) -> dict[str, str]:
    seqs, cur, buf = {}, None, []
    with gzip.open(fa_gz, "rt", encoding="utf-8") as f:
        for line in f:
            if line.startswith(">"):
                if cur is not None:
                    seqs[cur] = "".join(buf).upper()
                cur = line[1:].split()[0]
                buf = []
            else:
                buf.append(line.strip())
    if cur is not None:
        seqs[cur] = "".join(buf).upper()
    return seqs


def parse_gff3_full(gff_gz: Path):
    """Return genes, transcript->gene, exons, CDS, five_prime_UTR intervals."""
    genes, tx_to_gene = {}, {}
    exons, cds, utr5 = (defaultdict(list) for _ in range(3))
    with gzip.open(gff_gz, "rt", encoding="utf-8") as f:
        for line in f:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9:
                continue
            chrom, _, ftype, s, e, _, strand, _, attrs = parts
            s_i, e_i = int(s), int(e)
            if ftype == "gene":
                m = re.search(r"ID=gene:(AT[1-5CM]G\d{5})", attrs, re.I)
                if m:
                    genes[m.group(1).upper()] = (chrom, s_i, e_i, strand)
            elif ftype in ("mRNA", "lnc_RNA", "ncRNA"):
                m_id = re.search(r"ID=transcript:([^;]+)", attrs)
                m_par = re.search(r"Parent=gene:(AT[1-5CM]G\d{5})", attrs, re.I)
                if m_id and m_par:
                    tx_to_gene[m_id.group(1).upper()] = m_par.group(1).upper()
            elif ftype in ("exon", "CDS", "five_prime_UTR"):
                m_par = re.search(r"Parent=transcript:([^;]+)", attrs)
                if not m_par:
                    continue
                tgt = {"exon": exons, "CDS": cds, "five_prime_UTR": utr5}[ftype]
                tgt[m_par.group(1).upper()].append((s_i, e_i, chrom, strand))
    return genes, tx_to_gene, exons, cds, utr5


def primary_tx(agi: str, tx_to_gene: dict, *feature_dicts) -> str | None:
    candidates = [t for t, g in tx_to_gene.items() if g == agi]
    if not candidates:
        return None
    if f"{agi}.1" in candidates:
        return f"{agi}.1"
    for d in feature_dicts:
        for t in candidates:
            if t in d:
                return t
    return sorted(candidates)[0]


def first_segment(segments, strand):
    if not segments:
        return None
    return min(segments, key=lambda x: x[0]) if strand == "+" else max(segments, key=lambda x: x[1])


# ---------------------------------------------------------------------------
# Overlap-merged physical motif scanning
# ---------------------------------------------------------------------------
MOTIF_RX = {
    "ABRE_Gbox": re.compile(r"CACGTG"),
    "ABRE_core_all": re.compile(r"ACGTG"),
    "W_box": re.compile(r"TTGAC[CT]"),
    "DRE_CRT": re.compile(r"[AG]CCGAC"),
}


def raw_hits(seq: str, rx: re.Pattern, both_strands: bool = True):
    """Return [(start, end)] 0-based half-open intervals in forward coordinates."""
    hits = [(m.start(), m.end()) for m in rx.finditer(seq)]
    if both_strands:
        n = len(seq)
        rc = revcomp(seq)
        for m in rx.finditer(rc):
            ml = m.end() - m.start()
            hits.append((n - (m.start() + ml), n - m.start()))
    return sorted(hits)


def merge_intervals(iv, min_gap: int = MIN_GAP):
    """Merge overlapping intervals and intervals separated by < min_gap bp."""
    if not iv:
        return []
    iv = sorted(iv)
    out = [list(iv[0])]
    for s, e in iv[1:]:
        if s - out[-1][1] < min_gap:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(int(s), int(e)) for s, e in out]


def overlaps(a, b) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def scan_physical(seq: str):
    """Physical, overlap-merged sites for each motif class, with centres."""
    gbox = merge_intervals(raw_hits(seq, MOTIF_RX["ABRE_Gbox"], both_strands=True))
    core_all = merge_intervals(raw_hits(seq, MOTIF_RX["ABRE_core_all"], both_strands=True))
    # non-G-box asymmetric ACGTG: raw ACGTG hits not overlapping any CACGTG
    raw_core = raw_hits(seq, MOTIF_RX["ABRE_core_all"], both_strands=True)
    nong = [(s, e) for (s, e) in raw_core if not any(overlaps((s, e), g) for g in gbox)]
    nong = merge_intervals(nong)
    wbox = merge_intervals(raw_hits(seq, MOTIF_RX["W_box"], both_strands=True))
    dre = merge_intervals(raw_hits(seq, MOTIF_RX["DRE_CRT"], both_strands=True))
    return {
        "ABRE_Gbox": gbox,
        "ABRE_core_nonGbox": nong,
        "ABRE_core_nonoverlap": core_all,
        "W_box": wbox,
        "DRE_CRT": dre,
    }


def centres_to_dists(sites, L: int):
    """Distance of each physical site midpoint from the TSS (1 = TSS-adjacent)."""
    return np.array([L - (s + e) / 2.0 for s, e in sites], dtype=float)


def gc_frac(seq: str) -> float:
    if not seq:
        return np.nan
    n = len(seq) - seq.count("N")
    return (seq.count("G") + seq.count("C")) / n if n > 0 else np.nan


# ---------------------------------------------------------------------------
# Covariate-adjusted models
# ---------------------------------------------------------------------------
def fit_logit(y, X, names):
    try:
        Xc = sm.add_constant(np.asarray(X, dtype=float), has_constant="add")
        mod = sm.GLM(np.asarray(y, dtype=float), Xc, family=sm.families.Binomial()).fit()
        out = {}
        for nm in names:
            out[f"{nm}_coef"] = float(mod.params[names.index(nm) + 1])
            out[f"{nm}_or"] = float(np.exp(mod.params[names.index(nm) + 1]))
            out[f"{nm}_p"] = float(mod.pvalues[names.index(nm) + 1])
        return out
    except Exception as exc:  # noqa: BLE001
        print(f"  [logit skipped] {exc}")
        return {f"{nm}_{k}": np.nan for nm in names for k in ("coef", "or", "p")}


def fit_ols(y, X, names):
    try:
        Xc = sm.add_constant(np.asarray(X, dtype=float), has_constant="add")
        mod = sm.OLS(np.asarray(y, dtype=float), Xc).fit()
        out = {}
        for nm in names:
            out[f"{nm}_beta"] = float(mod.params[names.index(nm) + 1])
            out[f"{nm}_p"] = float(mod.pvalues[names.index(nm) + 1])
        return out
    except Exception as exc:  # noqa: BLE001
        print(f"  [ols skipped] {exc}")
        return {f"{nm}_{k}": np.nan for nm in names for k in ("beta", "p")}


def simulate_min_gap_positions(n: int, L: float, rng):
    """Ordered uniform positions in [0,L] with pairwise gap >= MIN_GAP."""
    span = L - (n - 1) * MIN_GAP
    if n < 2 or span <= 0:
        return None
    y = np.sort(rng.random(n) * span)
    return y + np.arange(n) * MIN_GAP


def main():
    print("=" * 78)
    print("E9a: overlap-merged, GC/copy-number-controlled promoter cis-architecture")
    print("=" * 78)

    genome = load_genome(REFS / "TAIR10.dna.toplevel.fa.gz")
    genes, tx_to_gene, exons, cds, utr5 = parse_gff3_full(
        REFS / "Arabidopsis_thaliana.TAIR10.63.gff3.gz"
    )
    print(f"genome chromosomes={len(genome)} genes={len(genes)} "
          f"transcripts={len(exons)} cds_tx={len(cds)} utr5_tx={len(utr5)}")

    q = pd.read_csv(V4_RES / "e1_soil5_vs_aba_quadrants.tsv", sep="\t").set_index("AGI")
    universe = list(q.index)

    prom, prom_gc, utr5_seq, cds1_seq = {}, {}, {}, {}
    for agi in universe:
        if agi not in genes:
            continue
        chrom, s, e, strand = genes[agi]
        if chrom not in genome:
            continue
        cseq = genome[chrom]
        Lc = len(cseq)
        if strand == "+":
            p_start, p_end = max(0, s - 1001), s - 1
            pseq = cseq[p_start:p_end]
        else:
            p_start, p_end = e, min(Lc, e + 1000)
            pseq = revcomp(cseq[p_start:p_end])
        if len(pseq) < 500:
            continue
        prom[agi] = pseq
        prom_gc[agi] = gc_frac(pseq)

        tx = primary_tx(agi, tx_to_gene, exons, cds, utr5)
        if tx is None:
            continue

        # true 5' UTR (five_prime_UTR), gene orientation, 5'-most segment
        seg = first_segment(utr5.get(tx, []), strand)
        if seg is not None:
            fs, fe, _, _ = seg
            frag = cseq[fs - 1:fe] if strand == "+" else revcomp(cseq[fs - 1:fe])
            if len(frag) >= 30:
                utr5_seq[agi] = frag

        # first CDS exon (5'-most CDS segment), gene orientation
        seg = first_segment(cds.get(tx, []), strand)
        if seg is not None:
            fs, fe, _, _ = seg
            frag = cseq[fs - 1:fe] if strand == "+" else revcomp(cseq[fs - 1:fe])
            if len(frag) >= 100:
                cds1_seq[agi] = frag

    mapped = sorted(prom.keys())
    N = len(mapped)
    print(f"mapped promoters={N}/{len(universe)}  true_utr5>=30bp={len(utr5_seq)}  "
          f"CDS_exon1>=100bp={len(cds1_seq)}")

    regimes = {
        "Conserved_Core_Up": set(q.index[(q["regime"] == "Conserved_Soil_ABA") & (q["soil5_beta"] > 0)]),
        "Soil_Exclusive_Down_Defense": set(q.index[(q["regime"] == "Soil_Exclusive") & (q["soil5_beta"] < 0)]),
        "ABA_Amplified_NonTranslating": set(q.index[q["regime"] == "ABA_Excess_Artifact"]),
        "Background": set(q.index[~q["regime"].isin(
            ["Conserved_Soil_ABA", "Soil_Exclusive", "ABA_Excess_Artifact", "Antagonistic"])]),
    }
    regimes = {k: v & set(mapped) for k, v in regimes.items()}
    bg = regimes["Background"]
    print({k: len(v) for k, v in regimes.items()})

    # --------------------------------------------------------------
    # Physical motif sites per gene
    # --------------------------------------------------------------
    hits: dict[str, dict[str, np.ndarray]] = {g: {} for g in mapped}
    for g in mapped:
        L = len(prom[g])
        for mid, sites in scan_physical(prom[g]).items():
            hits[g][mid] = centres_to_dists(sites, L)

    # Sanity check on the palindromic bug: no adjacent ABRE site may be <5 bp apart
    bad = 0
    for g in mapped:
        d = np.sort(hits[g]["ABRE_core_nonoverlap"])
        if len(d) > 1 and np.min(np.diff(d)) < MIN_GAP - 1e-9:
            bad += 1
    print(f"genes with sub-{MIN_GAP}bp adjacent ABRE physical sites: {bad} (must be 0)")

    motif_list = ["ABRE_core_nonoverlap", "ABRE_Gbox", "ABRE_core_nonGbox", "W_box", "DRE_CRT"]
    model_rows = []

    # --------------------------------------------------------------
    # 1) 10 x 100-bp positional bins with local GC + copy-number control
    # --------------------------------------------------------------
    bin_rows = []
    for rname in ["Conserved_Core_Up", "Soil_Exclusive_Down_Defense", "ABA_Amplified_NonTranslating"]:
        rset = sorted(regimes[rname])
        bset = sorted(bg)
        for mid in motif_list:
            n_total = {g: len(hits[g][mid]) for g in rset + bset}
            for b in range(1, 11):
                lo, hi = (b - 1) * 100, b * 100
                def has_bin(g):
                    return bool(np.any((hits[g][mid] > lo) & (hits[g][mid] <= hi)))
                a = sum(has_bin(g) for g in rset)
                c = sum(has_bin(g) for g in bset)
                orv, p = fisher_exact([[a, len(rset) - a], [c, len(bset) - c]])

                def local_gc(g):
                    L = len(prom[g])
                    sl = prom[g][max(0, L - hi):max(0, L - lo)]
                    v = gc_frac(sl)
                    return prom_gc[g] if not np.isfinite(v) else v

                yv, Xv = [], []
                for g in rset + bset:
                    L = len(prom[g])
                    yv.append(int(has_bin(g)))
                    Xv.append([1.0 if g in regimes[rname] else 0.0, local_gc(g),
                               np.log1p(n_total[g])])
                adj = fit_logit(yv, Xv, ["is_regime", "local_gc", "log1p_n_sites"])
                bin_rows.append({
                    "regime": rname, "n_regime": len(rset), "motif": mid,
                    "distance_bin_from_tss": b,
                    "distance_window_bp": f"[-{hi},-{lo + 1}]",
                    "regime_k": a, "regime_pct": round(100 * a / len(rset), 2),
                    "background_k": c, "background_pct": round(100 * c / len(bset), 2),
                    "fisher_odds_ratio": round(float(orv), 3), "fisher_p": float(p),
                    **adj,
                })
                model_rows.append({
                    "analysis": "positional_bin_presence", "regime": rname, "motif": mid,
                    "stratum": f"bin_{b}_[-{hi},-{lo + 1}]", "n": len(rset) + len(bset),
                    "adjustment": "local_GC+log1p(copy_number)",
                    "effect_type": "OR", "effect": adj["is_regime_or"],
                    "p": adj["is_regime_p"], "covariate_local_gc_p": adj["local_gc_p"],
                    "covariate_log1p_n_sites_p": adj["log1p_n_sites_p"],
                })
    df_bin = pd.DataFrame(bin_rows)
    df_bin["fdr_bh"] = bh_adjust(df_bin["fisher_p"].to_numpy())
    df_bin["fdr_bh_gc_adj"] = bh_adjust(df_bin["is_regime_p"].to_numpy())
    df_bin.to_csv(OUT / "e9a_promoter_positional_bins.tsv", sep="\t", index=False)
    print(f"\npositional bins: {len(df_bin)} tests, Fisher FDR<0.05={int((df_bin['fdr_bh'] < 0.05).sum())}, "
          f"GC/CN-adjusted FDR<0.05={int((df_bin['fdr_bh_gc_adj'] < 0.05).sum())}")

    # --------------------------------------------------------------
    # 2) Proximal fraction + nearest-site distance, covariate-adjusted
    # --------------------------------------------------------------
    prox_rows = []
    for rname in ["Conserved_Core_Up", "Soil_Exclusive_Down_Defense", "ABA_Amplified_NonTranslating"]:
        rset = sorted(regimes[rname])
        bset = sorted(bg)
        for mid in motif_list:
            r_genes = [g for g in rset if len(hits[g][mid])]
            b_genes = [g for g in bset if len(hits[g][mid])]
            if len(r_genes) < 10 or len(b_genes) < 10:
                continue
            def prox_frac(g):
                ds = hits[g][mid]
                return float(np.mean(ds <= 300))
            rf = np.array([prox_frac(g) for g in r_genes])
            bf = np.array([prox_frac(g) for g in b_genes])
            rn = np.array([np.min(hits[g][mid]) for g in r_genes])
            bn = np.array([np.min(hits[g][mid]) for g in b_genes])
            _, p_frac = mannwhitneyu(rf, bf, alternative="two-sided")
            _, p_near = mannwhitneyu(rn, bn, alternative="two-sided")
            _, p_ks = ks_2samp(rf, bf)
            _, p_ks_near = ks_2samp(rn, bn)

            yv = np.r_[rf, bf]
            Xv = [[1.0 if i < len(r_genes) else 0.0, prom_gc[g], np.log1p(len(hits[g][mid]))]
                  for i, g in enumerate(r_genes + b_genes)]
            adj_frac = fit_ols(yv, Xv, ["is_regime", "promoter_gc", "log1p_n_sites"])
            yv = np.log(np.r_[rn, bn])
            Xv = [[1.0 if i < len(r_genes) else 0.0, prom_gc[g], np.log1p(len(hits[g][mid]))]
                  for i, g in enumerate(r_genes + b_genes)]
            adj_near = fit_ols(yv, Xv, ["is_regime", "promoter_gc", "log1p_n_sites"])

            prox_rows.append({
                "regime": rname, "n_regime": len(rset), "motif": mid,
                "n_regime_with_motif": len(r_genes), "n_background_with_motif": len(b_genes),
                "regime_median_proximal_fraction": round(float(np.median(rf)), 4),
                "background_median_proximal_fraction": round(float(np.median(bf)), 4),
                "regime_median_nearest_site_bp": round(float(np.median(rn)), 1),
                "background_median_nearest_site_bp": round(float(np.median(bn)), 1),
                "mwu_p_proximal_fraction": float(p_frac),
                "ks_p_proximal_fraction": float(p_ks),
                "mwu_p_nearest_site": float(p_near),
                "ks_p_nearest_site": float(p_ks_near),
                "adj_proximal_fraction_beta": adj_frac["is_regime_beta"],
                "adj_proximal_fraction_p": adj_frac["is_regime_p"],
                "adj_log_nearest_beta": adj_near["is_regime_beta"],
                "adj_log_nearest_p": adj_near["is_regime_p"],
            })
            model_rows.append({
                "analysis": "proximal_fraction", "regime": rname, "motif": mid,
                "stratum": "ABRE_prox_frac" if mid.startswith("ABRE") else "motif_prox_frac",
                "n": len(r_genes) + len(b_genes), "adjustment": "promoter_GC+log1p(copy_number)",
                "effect_type": "beta", "effect": adj_frac["is_regime_beta"],
                "p": adj_frac["is_regime_p"],
                "covariate_local_gc_p": adj_frac["promoter_gc_p"],
                "covariate_log1p_n_sites_p": adj_frac["log1p_n_sites_p"],
            })
            model_rows.append({
                "analysis": "log_nearest_site_distance", "regime": rname, "motif": mid,
                "stratum": "distance_bp", "n": len(r_genes) + len(b_genes),
                "adjustment": "promoter_GC+log1p(copy_number)",
                "effect_type": "beta", "effect": adj_near["is_regime_beta"],
                "p": adj_near["is_regime_p"],
                "covariate_local_gc_p": adj_near["promoter_gc_p"],
                "covariate_log1p_n_sites_p": adj_near["log1p_n_sites_p"],
            })
    df_prox = pd.DataFrame(prox_rows)
    df_prox["fdr_bh_proximal_fraction"] = bh_adjust(df_prox["mwu_p_proximal_fraction"].to_numpy())
    df_prox["fdr_bh_nearest_site"] = bh_adjust(df_prox["mwu_p_nearest_site"].to_numpy())
    df_prox["fdr_bh_adj_proximal_fraction"] = bh_adjust(df_prox["adj_proximal_fraction_p"].to_numpy())
    df_prox["fdr_bh_adj_nearest"] = bh_adjust(df_prox["adj_log_nearest_p"].to_numpy())
    df_prox.to_csv(OUT / "e9a_promoter_proximal_vs_distal.tsv", sep="\t", index=False)
    print("proximal-vs-distal rows:", len(df_prox))

    # --------------------------------------------------------------
    # 3) Homotypic spacing with a >=5 bp physical-gap null
    # --------------------------------------------------------------
    rng = np.random.default_rng(RNG_SEED)

    def spacing_stats(gap_arrays):
        allg = np.concatenate(gap_arrays) if gap_arrays else np.array([])
        if not len(allg):
            return 0, np.nan, np.nan, np.nan
        return len(allg), float(np.median(allg)), float(np.mean(allg <= 50)), float(np.mean(allg <= 100))

    def simulate_pooled(gene_ns, gene_Ls, n_sim=N_SIM):
        out_med = np.full(n_sim, np.nan)
        out_le50 = np.full(n_sim, np.nan)
        for b in range(n_sim):
            gaps = []
            for n, L in zip(gene_ns, gene_Ls):
                if n < 2:
                    continue
                pos = simulate_min_gap_positions(int(n), float(L), rng)
                if pos is not None:
                    gaps.append(np.diff(pos))
            if gaps:
                g = np.concatenate(gaps)
                out_med[b] = np.median(g)
                out_le50[b] = np.mean(g <= 50)
        ok = np.isfinite(out_med)
        return out_med[ok], out_le50[ok]

    spacing_rows = []
    for rname in ["Conserved_Core_Up", "Soil_Exclusive_Down_Defense", "ABA_Amplified_NonTranslating"]:
        rset = sorted(regimes[rname])
        bset = sorted(bg)
        for mid in ["ABRE_core_nonoverlap", "ABRE_Gbox", "ABRE_core_nonGbox", "W_box"]:
            def gaps(g):
                ds = np.sort(hits[g][mid])
                return np.diff(ds) if len(ds) >= 2 else np.array([])
            rg = [gaps(g) for g in rset if len(hits[g][mid]) >= 2]
            bgg = [gaps(g) for g in bset if len(hits[g][mid]) >= 2]
            n_r, med_r, le50_r, le100_r = spacing_stats(rg)
            n_b, med_b, le50_b, le100_b = spacing_stats(bgg)
            if n_r < 5 or n_b < 5:
                continue
            rall = np.concatenate(rg)
            ball = np.concatenate(bgg)
            _, p_ks = ks_2samp(rall, ball)
            _, p_mwu = mannwhitneyu(rall, ball, alternative="two-sided")

            r_sorted = sorted(g for g in rset if len(hits[g][mid]) >= 2)
            b_sorted = sorted(g for g in bset if len(hits[g][mid]) >= 2)
            r_ns = [len(hits[g][mid]) for g in r_sorted]
            r_Ls = [len(prom[g]) for g in r_sorted]
            b_ns = [len(hits[g][mid]) for g in b_sorted]
            b_Ls = [len(prom[g]) for g in b_sorted]
            r_med_null, r_le50_null = simulate_pooled(r_ns, r_Ls)
            b_med_null, b_le50_null = simulate_pooled(b_ns, b_Ls)
            p_r_med = (1 + int(np.sum(r_med_null <= med_r))) / (len(r_med_null) + 1)
            p_b_med = (1 + int(np.sum(b_med_null <= med_b))) / (len(b_med_null) + 1)
            p_r_le50 = (1 + int(np.sum(r_le50_null >= le50_r))) / (len(r_le50_null) + 1)
            p_b_le50 = (1 + int(np.sum(b_le50_null >= le50_b))) / (len(b_le50_null) + 1)
            spacing_rows.append({
                "regime": rname, "n_regime": len(rset), "motif": mid,
                "n_regime_genes_ge2_sites": len(rg), "n_background_genes_ge2_sites": len(bgg),
                "regime_n_gaps": n_r, "background_n_gaps": n_b,
                "regime_median_gap_bp": round(med_r, 1), "background_median_gap_bp": round(med_b, 1),
                "regime_pct_gap_le50bp": round(100 * le50_r, 2),
                "background_pct_gap_le50bp": round(100 * le50_b, 2),
                "regime_pct_gap_le100bp": round(100 * le100_r, 2),
                "background_pct_gap_le100bp": round(100 * le100_b, 2),
                "min_physical_gap_bp": MIN_GAP, "n_simulations": int(len(r_med_null)),
                "sim_null_median_gap_bp": round(float(np.median(r_med_null)), 1),
                "sim_p_regime_median_gap_shorter_than_uniform": float(p_r_med),
                "sim_p_background_median_gap_shorter_than_uniform": float(p_b_med),
                "sim_p_regime_le50_enrichment_vs_uniform": float(p_r_le50),
                "sim_p_background_le50_enrichment_vs_uniform": float(p_b_le50),
                "ks_p_gap_regime_vs_background": float(p_ks),
                "mwu_p_gap_regime_vs_background": float(p_mwu),
            })
    df_sp = pd.DataFrame(spacing_rows)
    if len(df_sp):
        df_sp["fdr_bh_ks"] = bh_adjust(df_sp["ks_p_gap_regime_vs_background"].to_numpy())
    df_sp.to_csv(OUT / "e9a_promoter_intermotif_spacing.tsv", sep="\t", index=False)
    print("spacing rows:", len(df_sp))

    # --------------------------------------------------------------
    # 4) True 5' UTR and CDS exon-1 density vs upstream promoter
    # --------------------------------------------------------------
    utr_rows = []
    for rname in ["Conserved_Core_Up", "Soil_Exclusive_Down_Defense", "ABA_Amplified_NonTranslating"]:
        for region, seqs, minlen in [("utr5", utr5_seq, 30), ("CDS_exon1", cds1_seq, 100)]:
            rset = [g for g in sorted(regimes[rname]) if g in seqs]
            bset = [g for g in sorted(bg) if g in seqs]
            if len(rset) < 10 or len(bset) < 10:
                continue
            for mid in motif_list:
                def dens(g):
                    return len(scan_physical(seqs[g])[mid]) / len(seqs[g]) * 1000.0
                rd = np.array([dens(g) for g in rset])
                bd = np.array([dens(g) for g in bset])
                up = np.array([len(hits[g][mid]) / len(prom[g]) * 1000.0 for g in rset])
                _, p_mwu = mannwhitneyu(rd, bd, alternative="two-sided")
                try:
                    _, p_paired = wilcoxon(up, rd, alternative="two-sided")
                except ValueError:
                    p_paired = np.nan

                yv = np.r_[rd, bd]
                Xv = [[1.0 if i < len(rset) else 0.0, gc_frac(seqs[g]),
                       np.log1p(len(hits[g][mid]))]
                      for i, g in enumerate(rset + bset)]
                adj = fit_ols(yv, Xv, ["is_regime", "region_gc", "log1p_promoter_n_sites"])
                utr_rows.append({
                    "regime": rname, "region": region, "n_regime_with_region": len(rset),
                    "n_background_with_region": len(bset), "motif": mid,
                    "regime_sites_per_kb": round(float(np.mean(rd)), 3),
                    "background_sites_per_kb": round(float(np.mean(bd)), 3),
                    "regime_upstream_sites_per_kb": round(float(np.mean(up)), 3),
                    "mwu_p_region_regime_vs_background": float(p_mwu),
                    "paired_wilcoxon_upstream_vs_region_p": float(p_paired),
                    "adj_region_density_beta": adj["is_regime_beta"],
                    "adj_region_density_p": adj["is_regime_p"],
                })
                model_rows.append({
                    "analysis": f"{region}_density", "regime": rname, "motif": mid,
                    "stratum": region, "n": len(rset) + len(bset),
                    "adjustment": "region_GC+log1p(promoter_copy_number)",
                    "effect_type": "beta", "effect": adj["is_regime_beta"],
                    "p": adj["is_regime_p"], "covariate_local_gc_p": adj["region_gc_p"],
                    "covariate_log1p_n_sites_p": adj["log1p_promoter_n_sites_p"],
                })
    df_utr = pd.DataFrame(utr_rows)
    df_utr["fdr_bh_region"] = bh_adjust(df_utr["mwu_p_region_regime_vs_background"].to_numpy())
    df_utr["fdr_bh_adj_region"] = bh_adjust(df_utr["adj_region_density_p"].to_numpy())
    df_utr.to_csv(OUT / "e9a_promoter_utr5_cds_exon1_vs_upstream.tsv", sep="\t", index=False)
    print("utr5/CDS-exon1 rows:", len(df_utr))

    # --------------------------------------------------------------
    # 5) Background-referenced within-gene spatial partitioning
    # --------------------------------------------------------------
    def both_genes(geneset, mid_a="ABRE_core_nonoverlap", mid_b="W_box"):
        return [g for g in geneset if len(hits[g][mid_a]) and len(hits[g][mid_b])]

    def pf(g, mid):
        ds = hits[g][mid]
        return float(np.mean(ds <= 300))

    bg_genes = both_genes(sorted(bg))
    bg_diff = np.array([pf(g, "ABRE_core_nonoverlap") - pf(g, "W_box") for g in bg_genes])
    part_rows = []
    for rname in ["Conserved_Core_Up", "Soil_Exclusive_Down_Defense", "ABA_Amplified_NonTranslating", "Background"]:
        genes_both = both_genes(sorted(regimes[rname]))
        if len(genes_both) < 10:
            continue
        a = np.array([pf(g, "ABRE_core_nonoverlap") for g in genes_both])
        w = np.array([pf(g, "W_box") for g in genes_both])
        diff = a - w
        try:
            _, p_zero = wilcoxon(diff, alternative="two-sided")
        except ValueError:
            p_zero = np.nan
        if rname == "Background":
            p_bg, beta_bg, p_reg = np.nan, np.nan, np.nan
        else:
            _, p_bg = mannwhitneyu(diff, bg_diff, alternative="two-sided")
            yv = np.r_[diff, bg_diff]
            Xv = [[1.0 if i < len(diff) else 0.0, prom_gc[g],
                   np.log1p(len(hits[g]["ABRE_core_nonoverlap"])),
                   np.log1p(len(hits[g]["W_box"]))]
                  for i, g in enumerate(genes_both + bg_genes)]
            adj = fit_ols(yv, Xv, ["is_regime", "promoter_gc", "log1p_abre_n", "log1p_wbox_n"])
            beta_bg, p_reg = adj["is_regime_beta"], adj["is_regime_p"]
            model_rows.append({
                "analysis": "spatial_partitioning_diff", "regime": rname,
                "motif": "ABRE_core_nonoverlap_minus_W_box", "stratum": "proximal_fraction_difference",
                "n": len(genes_both) + len(bg_genes),
                "adjustment": "promoter_GC+log1p(ABRE_n)+log1p(Wbox_n)",
                "effect_type": "beta", "effect": beta_bg, "p": p_reg,
                "covariate_local_gc_p": adj["promoter_gc_p"],
                "covariate_log1p_n_sites_p": adj["log1p_abre_n_p"],
            })
        part_rows.append({
            "regime": rname, "n_genes_with_both_motifs": len(genes_both),
            "abre_median_proximal_fraction": round(float(np.median(a)), 4),
            "wbox_median_proximal_fraction": round(float(np.median(w)), 4),
            "median_within_gene_difference_abre_minus_wbox": round(float(np.median(diff)), 4),
            "paired_wilcoxon_p_vs_zero": float(p_zero),
            "background_median_difference": round(float(np.median(bg_diff)), 4),
            "mwu_p_regime_vs_background": float(p_bg),
            "adj_regression_beta_vs_background": beta_bg,
            "adj_regression_p_vs_background": p_reg,
        })
    df_part = pd.DataFrame(part_rows)
    if len(df_part):
        df_part["fdr_bh_vs_zero"] = bh_adjust(df_part["paired_wilcoxon_p_vs_zero"].to_numpy())
        df_part["fdr_bh_vs_background"] = bh_adjust(df_part["mwu_p_regime_vs_background"].to_numpy())
    df_part.to_csv(OUT / "e9a_promoter_spatial_partitioning.tsv", sep="\t", index=False)
    print("\nspatial partitioning (Background-referenced):")
    print(df_part.to_string(index=False) if len(df_part) else "none")

    # --------------------------------------------------------------
    # 6) Gene-level feature matrix used by E9c
    # --------------------------------------------------------------
    feat_rows = []
    for g in mapped:
        row = {"AGI": g, "promoter_gc": round(prom_gc[g], 5),
               "regime": q.loc[g, "regime"], "soil5_beta": float(q.loc[g, "soil5_beta"]),
               "aba_beta": float(q.loc[g, "aba_beta"])}
        for mid in motif_list:
            ds = np.sort(hits[g][mid])
            row[f"{mid}_n_sites"] = int(len(ds))
            row[f"{mid}_nearest_bp"] = round(float(ds[0]), 1) if len(ds) else np.nan
            row[f"{mid}_proximal_fraction"] = round(float(np.mean(ds <= 300)), 4) if len(ds) else np.nan
        row["utr5_length_bp"] = len(utr5_seq[g]) if g in utr5_seq else 0
        row["CDS_exon1_length_bp"] = len(cds1_seq[g]) if g in cds1_seq else 0
        feat_rows.append(row)
    df_feat = pd.DataFrame(feat_rows)
    for mid in motif_list:
        df_feat[f"{mid}_ge1"] = (df_feat[f"{mid}_n_sites"] >= 1).astype(int)
    df_feat["ABRE_core_ge2"] = (df_feat["ABRE_core_nonoverlap_n_sites"] >= 2).astype(int)
    df_feat["ABRE_core_ge3"] = (df_feat["ABRE_core_nonoverlap_n_sites"] >= 3).astype(int)
    df_feat["W_box_ge2"] = (df_feat["W_box_n_sites"] >= 2).astype(int)
    df_feat.to_csv(OUT / "e9a_promoter_features_15346.tsv", sep="\t", index=False)
    print("feature matrix:", df_feat.shape)

    # --------------------------------------------------------------
    # 7) Tidy GC/copy-number-adjusted model table
    # --------------------------------------------------------------
    df_models = pd.DataFrame(model_rows)
    df_models["fdr_bh"] = bh_adjust(df_models["p"].to_numpy())
    df_models.to_csv(OUT / "e9a_gc_copynumber_adjusted_models.tsv", sep="\t", index=False)
    print("adjusted model rows:", df_models.shape)

    print("\n--- headline proximal-fraction rows (ABRE_core_nonoverlap) ---")
    hp = df_prox[df_prox["motif"] == "ABRE_core_nonoverlap"]
    print(hp[["regime", "regime_median_proximal_fraction", "background_median_proximal_fraction",
              "mwu_p_proximal_fraction", "fdr_bh_proximal_fraction",
              "adj_proximal_fraction_beta", "adj_proximal_fraction_p",
              "regime_median_nearest_site_bp", "background_median_nearest_site_bp",
              "adj_log_nearest_beta", "adj_log_nearest_p"]].to_string(index=False))
    print("\n--- headline spacing rows ---")
    print(df_sp[["regime", "motif", "regime_median_gap_bp", "background_median_gap_bp",
                 "sim_null_median_gap_bp", "sim_p_regime_median_gap_shorter_than_uniform",
                 "ks_p_gap_regime_vs_background"]].to_string(index=False) if len(df_sp) else "none")
    print("\nDone. Files written to", OUT)


if __name__ == "__main__":
    main()
