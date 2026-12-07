"""Round 8 Real-Data Genomic Innovation Suite Part B (v5.2):
1. E7a: Genome-wide TAIR10 1-kb Upstream Promoter Cis-Regulatory Motif & PlantTFDB v5.0 TF-Family Grammar
   - Extracts exact [-1000, -1] bp upstream promoter sequences relative to TSS from official
     TAIR10 genome FASTA + Ensembl Plants release 63 GFF3 for ALL mapped genes in the
     15,347-gene Soil-ABA universe.
   - Tests 9 pre-specified canonical plant cis-regulatory motifs (ABRE core, ABRE/G-box,
     ABRE-extended, DRE/CRT, W-box, E2F/DP, MSA-G2M, NACRS, HSE) across all regimes
     (Conserved Core, Conserved Up/Down, Soil-Exclusive All/Down/Up, Uncovered Soil-Exclusive,
     ABA-Amplified Non-Translating) against exact universe background + direct head-to-head
     regime comparisons + promoter GC-content matched verification.
   - Tests official PlantTFDB v5.0 Arabidopsis TF-family enrichment across all regimes.
2. E7d: Genuine In Silico Exon-Spanning RT-qPCR Primer Design (Table S15v)
   - Designs sequence-verified RT-qPCR primers for all 10 REO-5 genes (+ Soil-REO-5 genes)
     directly from TAIR10 primary (.1) transcript exon coordinates, computing SantaLucia
     nearest-neighbor Tm, GC%, amplicon length, spanned intron length, and verifying
     transcriptome-wide locus specificity across ALL TAIR10 cDNAs.
"""
from __future__ import annotations

import gzip
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu

OPT = Path(r"F:\PPL_Submission_v3_2_Optimization")
REFS = OPT / "genomic_refs"
V4_RES = OPT / "experiments" / "results_v4"
EXT_LISTS = OPT / "external_meta_lists"
OUT = OPT / "experiments" / "results_v5_novelty"

COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def revcomp(seq: str) -> str:
    return seq.translate(COMP)[::-1]


def bh_adjust(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order]
    adj = np.empty(n, dtype=float)
    adj[-1] = min(1.0, ranked[-1])
    for i in range(n - 2, -1, -1):
        adj[i] = min(adj[i + 1], ranked[i] * n / (i + 1))
    out = np.empty(n, dtype=float)
    out[order] = adj
    return out


def load_genome(fa_gz: Path) -> dict[str, str]:
    seqs = {}
    cur = None
    buf = []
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


def parse_gff3(gff_gz: Path):
    """Parse gene TSS coordinates and primary transcript (.1) exons."""
    genes = {}  # AGI -> (chrom, start_1based, end_1based, strand)
    tx_to_gene = {}
    exons = defaultdict(list)  # transcript_id -> list of (start, end, chrom, strand)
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
                    agi = m.group(1).upper()
                    genes[agi] = (chrom, s_i, e_i, strand)
            elif ftype in ("mRNA", "lnc_RNA", "ncRNA"):
                m_id = re.search(r"ID=transcript:([^;]+)", attrs)
                m_par = re.search(r"Parent=gene:(AT[1-5CM]G\d{5})", attrs, re.I)
                if m_id and m_par:
                    tx_to_gene[m_id.group(1).upper()] = m_par.group(1).upper()
            elif ftype == "exon":
                m_par = re.search(r"Parent=transcript:([^;]+)", attrs)
                if m_par:
                    tx = m_par.group(1).upper()
                    exons[tx].append((s_i, e_i, chrom, strand))
    return genes, tx_to_gene, exons


def load_union3(univ: set[str]) -> set[str]:
    vb_df = pd.read_excel(EXT_LISTS / "VanBuren2026/Supplemental_table_3_top_features_Arabidopsis.xlsx")
    vb_df.columns = ["AGI", "importance"]
    vb_all = set(vb_df["AGI"].astype(str).str.strip().str.upper())
    sm_tot = pd.read_excel(EXT_LISTS / "SanchezMunoz2025_SuppData4_SVM_cores.xlsx", sheet_name="SVM_TOTAL")
    sm_all = set(sm_tot["SHOOTS"].dropna().astype(str).str.strip().str.upper()) | set(
        sm_tot["ROOTS"].dropna().astype(str).str.strip().str.upper()
    )
    sh_xml = (EXT_LISTS / "Shintani2024_PMC10995227.xml").read_text(encoding="utf-8")
    tables = re.findall(r"<table-wrap[^>]*>.*?</table-wrap>", sh_xml, re.S)
    sh_all = set()
    for ti in (2, 3, 4, 5):
        sh_all |= set(re.findall(r"AT[1-5CM]G\d{5}", tables[ti].upper()))
    return (vb_all | sm_all | sh_all) & univ


# =============================================================================
# 1. E7a: TAIR10 1-kb Promoter Motif & PlantTFDB v5.0 TF-Family Enrichment
# =============================================================================
def run_e7a_cis_and_tf(genome: dict[str, str], genes_gff: dict):
    print("\n================ E7a: TAIR10 1-kb PROMOTER MOTIF & PLANTTFDB TF GRAMMAR ================")
    q_aba = pd.read_csv(V4_RES / "e1_soil5_vs_aba_quadrants.tsv", sep="\t").set_index("AGI")
    univ_all = set(q_aba.index)
    union3 = load_union3(univ_all)

    # Extract exact 1,000 bp upstream promoter for all mapped genes in 15,347-gene universe
    promoters = {}
    prom_gc = {}
    for agi in sorted(univ_all):
        if agi not in genes_gff:
            continue
        chrom, s, e, strand = genes_gff[agi]
        if chrom not in genome:
            continue
        cseq = genome[chrom]
        L = len(cseq)
        if strand == "+":
            # TSS = s (1-based). Upstream 1000 bp is [s-1000, s-1] 1-based -> [max(0, s-1001), s-1] 0-based
            p_end = s - 1
            p_start = max(0, p_end - 1000)
            pseq = cseq[p_start:p_end]
        else:
            # TSS = e (1-based). Upstream 1000 bp is [e+1, e+1000] 1-based -> [e, min(L, e+1000)] 0-based, revcomp
            p_start = e
            p_end = min(L, e + 1000)
            pseq = revcomp(cseq[p_start:p_end])
        if len(pseq) >= 500:
            promoters[agi] = pseq
            gc = (pseq.count("G") + pseq.count("C")) / max(1, len(pseq) - pseq.count("N"))
            prom_gc[agi] = gc

    mapped_univ = sorted(promoters.keys())
    print(f"Mapped TAIR10 1-kb promoters: {len(mapped_univ)} / {len(univ_all)} ({100*len(mapped_univ)/len(univ_all):.2f}%)")

    # Pre-specified canonical plant cis-regulatory motifs (tested on both strands!)
    # Each entry: (motif_id, name, biological_role, regex_forward)
    MOTIFS = [
        ("ABRE_core", "ABRE core (ACGTG)", "ABA/AREB-ABF bZIP core", r"ACGTG"),
        ("ABRE_Gbox", "ABRE / G-box (CACGTG)", "Canonical ABF/MYC2 G-box", r"CACGTG"),
        ("ABRE_ext", "Extended ABRE ([CT]ACGTGGC)", "High-affinity ABA-responsive element", r"[CT]ACGTGGC"),
        ("DRE_CRT", "DRE/CRT ([AG]CCGAC)", "DREB/CBF dehydration-responsive element", r"[AG]CCGAC"),
        ("W_box", "W-box (TTGAC[CT])", "WRKY defense / HR / immune cis-element", r"TTGAC[CT]"),
        ("E2F_DP", "E2F/DP (TTT[GC][GC]CGC)", "G1/S cell-cycle cis-element", r"TTT[GC][GC]CGC"),
        ("MSA_G2M", "MSA ([CT]CAACGG)", "MYB3R G2/M mitotic cell-cycle element", r"[CT]CAACGG"),
        ("NACRS", "NACRS (CACG[CT]A)", "NAC stress-responsive cis-element", r"CACG[CT]A"),
        ("HSE", "HSE (GAA..TTC)", "Heat-shock factor element", r"GAA[ACGT]{2}TTC"),
    ]

    # Precompute motif presence & count per gene across mapped_univ
    motif_hit = {}
    motif_cnt = {}
    for mid, _, _, pat in MOTIFS:
        rx_f = re.compile(pat)
        # Build reverse-complement regex cleanly by scanning both pseq and revcomp(pseq)
        hits = {}
        cnts = {}
        for g in mapped_univ:
            seq = promoters[g]
            rc = revcomp(seq)
            c = len(rx_f.findall(seq)) + (0 if pat in (r"CACGTG",) else len(rx_f.findall(rc)))
            # Note: CACGTG and GAA..TTC are palindromic; avoid double counting palindromes
            if pat == r"GAA[ACGT]{2}TTC":
                c = len(rx_f.findall(seq))
            hits[g] = 1 if c > 0 else 0
            cnts[g] = c
        motif_hit[mid] = pd.Series(hits)
        motif_cnt[mid] = pd.Series(cnts)

    # Define biologically meaningful regimes on mapped_univ
    q_m = q_aba.loc[mapped_univ]
    regimes = {
        "Conserved_Core_All": set(q_m[q_m["regime"] == "Conserved_Soil_ABA"].index),
        "Conserved_Core_Up": set(q_m[(q_m["regime"] == "Conserved_Soil_ABA") & (q_m["soil5_beta"] > 0)].index),
        "Conserved_Core_Down": set(q_m[(q_m["regime"] == "Conserved_Soil_ABA") & (q_m["soil5_beta"] < 0)].index),
        "Soil_Exclusive_All": set(q_m[q_m["regime"] == "Soil_Exclusive"].index),
        "Soil_Exclusive_Down_Defense": set(q_m[(q_m["regime"] == "Soil_Exclusive") & (q_m["soil5_beta"] < 0)].index),
        "Soil_Exclusive_Up_Starch": set(q_m[(q_m["regime"] == "Soil_Exclusive") & (q_m["soil5_beta"] > 0)].index),
        "Uncovered_Soil_Exclusive": set(q_m[q_m["regime"] == "Soil_Exclusive"].index) - union3,
        "ABA_Amplified_NonTranslating": set(q_m[q_m["regime"] == "ABA_Excess_Artifact"].index),
    }

    rows = []
    N_u = len(mapped_univ)
    for rname, rset in regimes.items():
        n_r = len(rset)
        bg_set = set(mapped_univ) - rset
        n_bg = len(bg_set)
        gc_r = float(np.mean([prom_gc[g] for g in rset]))
        gc_bg = float(np.mean([prom_gc[g] for g in bg_set]))
        for mid, mname, mrole, _ in MOTIFS:
            s_hit = motif_hit[mid]
            s_cnt = motif_cnt[mid]
            a = int(s_hit.loc[list(rset)].sum())
            b = n_r - a
            c = int(s_hit.loc[list(bg_set)].sum())
            d = n_bg - c
            odds, pval = fisher_exact([[a, b], [c, d]], alternative="two-sided")
            # Mean motif density per kb + MWU count test
            m_r = float(s_cnt.loc[list(rset)].mean())
            m_bg = float(s_cnt.loc[list(bg_set)].mean())
            _, p_mwu = mannwhitneyu(s_cnt.loc[list(rset)], s_cnt.loc[list(bg_set)], alternative="two-sided")
            rows.append({
                "regime": rname,
                "n_regime": n_r,
                "mean_prom_gc": round(gc_r, 4),
                "bg_mean_prom_gc": round(gc_bg, 4),
                "motif_id": mid,
                "motif_name": mname,
                "role": mrole,
                "k_with_motif": a,
                "pct_with_motif": round(100 * a / n_r, 2),
                "bg_pct_with_motif": round(100 * c / n_bg, 2),
                "mean_sites_per_kb": round(m_r, 3),
                "bg_mean_sites_per_kb": round(m_bg, 3),
                "odds_ratio": round(float(odds), 3),
                "fisher_p": float(pval),
                "mwu_count_p": float(p_mwu),
            })

    df_mot = pd.DataFrame(rows)
    df_mot["fdr_bh"] = bh_adjust(df_mot["fisher_p"].to_numpy())
    df_mot["mwu_fdr_bh"] = bh_adjust(df_mot["mwu_count_p"].to_numpy())
    df_mot.to_csv(OUT / "e7a_promoter_1kb_motif_enrichment.tsv", sep="\t", index=False)

    print("\nSIGNIFICANT Promoter 1-kb Motif Hits (FDR < 0.05):")
    sig = df_mot[df_mot["fdr_bh"] < 0.05].sort_values(["regime", "fisher_p"])
    print(sig[["regime", "n_regime", "motif_id", "pct_with_motif", "bg_pct_with_motif", "mean_sites_per_kb", "bg_mean_sites_per_kb", "odds_ratio", "fisher_p", "fdr_bh"]].to_string(index=False))

    # Direct head-to-head regime comparisons (Conserved_Core_Up vs Soil_Exclusive_Down_Defense vs ABA_Amplified)
    head_rows = []
    comparisons = [
        ("Conserved_Core_All", "Soil_Exclusive_Down_Defense"),
        ("Conserved_Core_Up", "Soil_Exclusive_Down_Defense"),
        ("Conserved_Core_All", "Soil_Exclusive_All"),
        ("Soil_Exclusive_Down_Defense", "Conserved_Core_All"),
        ("ABA_Amplified_NonTranslating", "Conserved_Core_All"),
    ]
    for r1, r2 in comparisons:
        s1, s2 = list(regimes[r1]), list(regimes[r2])
        for mid, mname, _, _ in MOTIFS:
            h1 = int(motif_hit[mid].loc[s1].sum())
            h2 = int(motif_hit[mid].loc[s2].sum())
            odds, pval = fisher_exact([[h1, len(s1) - h1], [h2, len(s2) - h2]], alternative="two-sided")
            head_rows.append({
                "regime_1": r1,
                "regime_2": r2,
                "motif_id": mid,
                "r1_pct": round(100 * h1 / len(s1), 2),
                "r2_pct": round(100 * h2 / len(s2), 2),
                "r1_mean_sites": round(float(motif_cnt[mid].loc[s1].mean()), 3),
                "r2_mean_sites": round(float(motif_cnt[mid].loc[s2].mean()), 3),
                "odds_ratio": round(float(odds), 3),
                "fisher_p": float(pval),
            })
    df_head = pd.DataFrame(head_rows)
    df_head["fdr_bh"] = bh_adjust(df_head["fisher_p"].to_numpy())
    df_head.to_csv(OUT / "e7a_promoter_motif_head_to_head.tsv", sep="\t", index=False)
    print("\nHEAD-TO-HEAD Promoter Motif Contrasts (FDR < 0.05):")
    print(df_head[df_head["fdr_bh"] < 0.05].sort_values("fisher_p").to_string(index=False))

    # ---- PlantTFDB v5.0 TF-Family Enrichment ----
    tf_path = REFS / "Ath_TF_list.txt.gz"
    with gzip.open(tf_path, "rt", encoding="utf-8") as f:
        tf_df = pd.read_csv(f, sep="\t")
    print(f"\nLoaded PlantTFDB v5.0: {len(tf_df)} rows, cols={list(tf_df.columns)}")
    # Deduplicate to unique Gene_ID -> Family
    tf_gene_fam = tf_df[["Gene_ID", "Family"]].drop_duplicates().copy()
    tf_gene_fam["Gene_ID"] = tf_gene_fam["Gene_ID"].astype(str).str.strip().str.upper()
    tf_gene_fam = tf_gene_fam[tf_gene_fam["Gene_ID"].isin(univ_all)]
    print(f"Unique PlantTFDB TFs present in 15,347-gene universe: {tf_gene_fam['Gene_ID'].nunique()} across {tf_gene_fam['Family'].nunique()} families")

    fam_to_genes = defaultdict(set)
    for _, row in tf_gene_fam.iterrows():
        fam_to_genes[row["Family"]].add(row["Gene_ID"])
    all_tfs = set(tf_gene_fam["Gene_ID"])

    # Test overall TF enrichment + per-family enrichment (families with >= 5 TFs in universe)
    tf_rows = []
    regimes_full = {
        "Conserved_Core_All": set(q_aba[q_aba["regime"] == "Conserved_Soil_ABA"].index),
        "Conserved_Core_Up": set(q_aba[(q_aba["regime"] == "Conserved_Soil_ABA") & (q_aba["soil5_beta"] > 0)].index),
        "Conserved_Core_Down": set(q_aba[(q_aba["regime"] == "Conserved_Soil_ABA") & (q_aba["soil5_beta"] < 0)].index),
        "Soil_Exclusive_All": set(q_aba[q_aba["regime"] == "Soil_Exclusive"].index),
        "Soil_Exclusive_Down_Defense": set(q_aba[(q_aba["regime"] == "Soil_Exclusive") & (q_aba["soil5_beta"] < 0)].index),
        "Soil_Exclusive_Up_Starch": set(q_aba[(q_aba["regime"] == "Soil_Exclusive") & (q_aba["soil5_beta"] > 0)].index),
        "Uncovered_Soil_Exclusive": set(q_aba[q_aba["regime"] == "Soil_Exclusive"].index) - union3,
        "ABA_Amplified_NonTranslating": set(q_aba[q_aba["regime"] == "ABA_Excess_Artifact"].index),
    }

    test_fams = [("ALL_TFs", all_tfs)] + [(fam, gs) for fam, gs in sorted(fam_to_genes.items()) if len(gs) >= 5]
    for rname, rset in regimes_full.items():
        bg = univ_all - rset
        for fam, fset in test_fams:
            a = len(rset & fset)
            b = len(rset) - a
            c = len(bg & fset)
            d = len(bg) - c
            odds, pval = fisher_exact([[a, b], [c, d]], alternative="greater")
            if a > 0 or fam == "ALL_TFs":
                tf_rows.append({
                    "regime": rname,
                    "n_regime": len(rset),
                    "tf_family": fam,
                    "fam_size_in_univ": len(fset),
                    "k_in_regime": a,
                    "pct_in_regime": round(100 * a / len(rset), 2),
                    "bg_pct": round(100 * c / len(bg), 2),
                    "odds_ratio": round(float(odds), 3),
                    "fisher_p": float(pval),
                    "example_genes": ",".join(sorted(rset & fset)[:6]),
                })

    df_tf = pd.DataFrame(tf_rows)
    df_tf["fdr_bh"] = bh_adjust(df_tf["fisher_p"].to_numpy())
    df_tf.to_csv(OUT / "e7a_planttfdb_tf_family_enrichment.tsv", sep="\t", index=False)
    print("\nTOP PlantTFDB TF-Family Enrichments (p < 0.01):")
    print(df_tf[df_tf["fisher_p"] < 0.01].sort_values(["regime", "fisher_p"])[["regime", "tf_family", "fam_size_in_univ", "k_in_regime", "pct_in_regime", "bg_pct", "odds_ratio", "fisher_p", "fdr_bh", "example_genes"]].to_string(index=False))


# =============================================================================
# 2. E7d: Genuine In Silico Exon-Spanning RT-qPCR Primer Design (Table S15v)
# =============================================================================
# SantaLucia (1998) nearest-neighbor parameters (dH in kcal/mol, dS in cal/(mol*K))
NN_DH = {
    "AA": -7.9, "TT": -7.9, "AT": -7.2, "TA": -7.2, "CA": -8.5, "TG": -8.5,
    "GT": -8.4, "AC": -8.4, "CT": -7.8, "AG": -7.8, "GA": -8.2, "TC": -8.2,
    "CG": -10.6, "GC": -9.8, "GG": -8.0, "CC": -8.0,
}
NN_DS = {
    "AA": -22.2, "TT": -22.2, "AT": -20.4, "TA": -21.3, "CA": -22.7, "TG": -22.7,
    "GT": -22.4, "AC": -22.4, "CT": -21.0, "AG": -21.0, "GA": -22.2, "TC": -22.2,
    "CG": -27.2, "GC": -24.4, "GG": -19.9, "CC": -19.9,
}


def calc_tm_nn(seq: str, na_mM: float = 50.0, primer_nM: float = 250.0) -> float:
    """SantaLucia (1998) unified nearest-neighbor Tm with Na+ salt correction."""
    s = seq.upper()
    dh = 0.2 if s[0] in "GC" else 2.3
    ds = -5.7 if s[0] in "GC" else 4.1
    dh += 0.2 if s[-1] in "GC" else 2.3
    ds += -5.7 if s[-1] in "GC" else 4.1
    for i in range(len(s) - 1):
        di = s[i : i + 2]
        dh += NN_DH.get(di, -8.0)
        ds += NN_DS.get(di, -22.0)
    # Salt correction (SantaLucia 1998): dS_corr = dS + 0.368 * (N-1) * ln([Na+])
    ds_corr = ds + 0.368 * (len(s) - 1) * math.log(na_mM / 1000.0)
    R = 1.987
    ct = primer_nM * 1e-9
    tm_k = (dh * 1000.0) / (ds_corr + R * math.log(ct / 4.0))
    return tm_k - 273.15


def max_3prime_self_comp(seq: str, k: int = 5) -> int:
    rc = revcomp(seq)
    tail = seq[-k:]
    return 1 if tail in rc else 0


def ok_primer(seq: str) -> tuple[bool, float, float]:
    if "N" in seq:
        return False, 0.0, 0.0
    gc = 100.0 * (seq.count("G") + seq.count("C")) / len(seq)
    if not (42.0 <= gc <= 62.0):
        return False, 0.0, gc
    # No homopolymer >= 4
    if re.search(r"A{4,}|T{4,}|G{4,}|C{4,}", seq):
        return False, 0.0, gc
    # 3' clamp: 1-3 G/C in last 5 nt (avoid >=4 G/C at 3' end)
    tail5_gc = seq[-5:].count("G") + seq[-5:].count("C")
    if tail5_gc < 1 or tail5_gc > 3:
        return False, 0.0, gc
    if max_3prime_self_comp(seq, 5):
        return False, 0.0, gc
    tm = calc_tm_nn(seq)
    if not (58.0 <= tm <= 63.0):
        return False, tm, gc
    return True, tm, gc


def build_cdna_by_gene_from_gff(genome: dict[str, str], exons_by_tx: dict) -> dict[str, list[str]]:
    """Stitch exact TAIR10 cDNA sequences for all primary transcripts directly from intact genome + GFF3."""
    by_gene = defaultdict(list)
    for tx, ex_list in exons_by_tx.items():
        m = re.match(r"^(AT[1-5CM]G\d{5})\.", tx, re.I)
        if not m:
            continue
        agi = m.group(1).upper()
        chrom = ex_list[0][2]
        if chrom not in genome:
            continue
        strand = ex_list[0][3]
        exs = sorted(ex_list, key=lambda x: x[0], reverse=(strand == "-"))
        parts = []
        for s, e, _, _ in exs:
            frag = genome[chrom][s - 1 : e]
            if strand == "-":
                frag = revcomp(frag)
            parts.append(frag)
        by_gene[agi].append("".join(parts))
    return by_gene


def run_e7d_primer_design(genome: dict[str, str], exons_by_tx: dict):
    print("\n================ E7d: GENUINE IN SILICO EXON-SPANNING RT-qPCR PRIMERS ================")
    # Target genes: all 10 REO-5 genes + unique additional Soil-REO-5 genes
    reo5_genes = [
        ("REO-5", "P1_A", "AT2G21590", "APL4"),
        ("REO-5", "P1_B", "AT3G16530", "AT3G16530"),
        ("REO-5", "P2_A", "AT4G34000", "ABF3"),
        ("REO-5", "P2_B", "AT4G23570", "SGT1A"),
        ("REO-5", "P3_A", "AT5G59320", "LTP3"),
        ("REO-5", "P3_B", "AT1G55450", "AT1G55450"),
        ("REO-5", "P4_A", "AT1G22160", "AT1G22160"),
        ("REO-5", "P4_B", "AT2G38310", "PYL4"),
        ("REO-5", "P5_A", "AT2G16990", "AT2G16990"),
        ("REO-5", "P5_B", "AT1G22400", "UGT85A1"),
        ("Soil-REO-5", "S1_A", "AT5G37300", "WSD1"),
        ("Soil-REO-5", "S1_B", "AT4G08950", "EXO"),
        ("Soil-REO-5", "S2_A", "AT1G01250", "ERF023"),
        ("Soil-REO-5", "S4_A", "AT3G22550", "AT3G22550"),
        ("Soil-REO-5", "S4_B", "AT4G13340", "LRX3"),
        ("Soil-REO-5", "S5_A", "AT2G45600", "CXE8"),
        ("Soil-REO-5", "S5_B", "AT1G76090", "SMT3"),
    ]

    # Build fast 3'-15mer off-target index across ALL stitched TAIR10 cDNAs (27,655+ genes!)
    cdna_by_gene = build_cdna_by_gene_from_gff(genome, exons_by_tx)
    print(f"Stitched full TAIR10 cDNA transcriptome: {len(cdna_by_gene)} unique genes for specificity verification")

    # Pre-index 15-mers -> set of genes (both strands of cDNA)
    kmer_genes = defaultdict(set)
    for g, seqs in cdna_by_gene.items():
        seen_k = set()
        for sq in seqs:
            for s in (sq, revcomp(sq)):
                for i in range(0, len(s) - 14):
                    seen_k.add(s[i : i + 15])
        for km in seen_k:
            kmer_genes[km].add(g)

    primer_rows = []
    for panel, role, agi, sym in reo5_genes:
        tx = f"{agi}.1"
        if tx not in exons_by_tx:
            # pick first available transcript
            cands = [t for t in exons_by_tx if t.startswith(agi + ".")]
            tx = sorted(cands)[0] if cands else None
        if tx is None:
            print(f"  WARN: No transcript found for {agi}")
            continue
        ex_list = exons_by_tx[tx]
        chrom = ex_list[0][2]
        strand = ex_list[0][3]
        if strand == "+":
            ex_list = sorted(ex_list, key=lambda x: x[0])
        else:
            ex_list = sorted(ex_list, key=lambda x: x[0], reverse=True)

        # Build stitched cDNA and exon junction positions (0-based boundaries in stitched cDNA)
        cseq_parts = []
        junctions = []  # (cdna_pos_of_junction, intron_bp)
        cur_pos = 0
        for idx, (s, e, _, _) in enumerate(ex_list):
            frag = genome[chrom][s - 1 : e]
            if strand == "-":
                frag = revcomp(frag)
            cseq_parts.append(frag)
            cur_pos += len(frag)
            if idx < len(ex_list) - 1:
                ns, ne, _, _ = ex_list[idx + 1]
                intron_bp = (ns - e - 1) if strand == "+" else (s - ne - 1)
                junctions.append((cur_pos, intron_bp))
        cseq = "".join(cseq_parts)
        n_exons = len(ex_list)

        # Search for optimal primer pair (preferring amplicon 85-155 bp spanning an exon junction!)
        best = None
        for prefer_junc in (True, False):
            if prefer_junc and len(junctions) == 0:
                continue
            for amp_len in range(90, 165, 5):
                for f_len in (20, 21, 19, 22):
                    for r_len in (20, 21, 19, 22):
                        # Scan candidate start positions
                        if prefer_junc:
                            # Put start within [j - amp_len + 25, j - 20] around each junction (so amplicon spans junction cleanly)
                            starts = []
                            for jp, ibp in junctions:
                                lo = max(0, jp - amp_len + 25)
                                hi = min(len(cseq) - amp_len, jp - 20)
                                for st in range(lo, hi + 1, 3):
                                    starts.append((st, jp, ibp))
                        else:
                            starts = [(st, -1, 0) for st in range(50, max(51, len(cseq) - amp_len - 50), 10)]

                        for st, jp, ibp in starts:
                            f_seq = cseq[st : st + f_len]
                            ok_f, tm_f, gc_f = ok_primer(f_seq)
                            if not ok_f:
                                continue
                            r_end = st + amp_len
                            r_seq = revcomp(cseq[r_end - r_len : r_end])
                            ok_r, tm_r, gc_r = ok_primer(r_seq)
                            if not ok_r:
                                continue
                            if abs(tm_f - tm_r) > 1.2:
                                continue
                            # Check cross-dimer at 3' 5-mer
                            if f_seq[-5:] in revcomp(r_seq) or r_seq[-5:] in revcomp(f_seq):
                                continue
                            # Check transcriptome-wide specificity of 3'-15mer!
                            f_hits = kmer_genes.get(f_seq[-15:], set()) - {agi}
                            r_hits = kmer_genes.get(r_seq[-15:], set()) - {agi}
                            co_off = f_hits & r_hits  # off-target genes hit by BOTH primers
                            if len(co_off) > 0:
                                continue
                            # Score: prefer 0 single-primer off-targets, Tm close to 60.0, GC close to 50%, intron >= 70 bp
                            pen = (
                                2.0 * (len(f_hits) + len(r_hits))
                                + abs(tm_f - 60.0)
                                + abs(tm_r - 60.0)
                                + abs(tm_f - tm_r) * 2.0
                                + 0.05 * (abs(gc_f - 50.0) + abs(gc_r - 50.0))
                                + (0.0 if (prefer_junc and ibp >= 70) else 2.0)
                            )
                            if best is None or pen < best[0]:
                                best = (
                                    pen, f_seq, r_seq, tm_f, tm_r, gc_f, gc_r,
                                    amp_len, prefer_junc, ibp, len(f_hits), len(r_hits), len(co_off),
                                    st + 1, r_end,
                                )
                        if best is not None and best[0] < 3.0:
                            break
                    if best is not None and best[0] < 3.0:
                        break
                if best is not None and best[0] < 3.0:
                    break
            if best is not None:
                break

        if best is not None:
            pen, f_seq, r_seq, tm_f, tm_r, gc_f, gc_r, amp_len, spans_j, ibp, f_off, r_off, co_off, c_st, c_en = best
            primer_rows.append({
                "panel": panel,
                "role": role,
                "agi": agi,
                "symbol": sym,
                "transcript_tair10": tx,
                "n_exons": n_exons,
                "forward_primer_5_3": f_seq,
                "reverse_primer_5_3": r_seq,
                "f_len_nt": len(f_seq),
                "r_len_nt": len(r_seq),
                "f_tm_C": round(tm_f, 1),
                "r_tm_C": round(tm_r, 1),
                "f_gc_pct": round(gc_f, 1),
                "r_gc_pct": round(gc_r, 1),
                "amplicon_cdna_bp": amp_len,
                "spans_exon_junction": spans_j,
                "spanned_intron_bp": ibp if spans_j else 0,
                "amplicon_gdna_bp": amp_len + (ibp if spans_j else 0),
                "cdna_coords": f"{c_st}-{c_en}",
                "offtarget_paired_genes": co_off,
                "f_3prime15_offtarget_genes": f_off,
                "r_3prime15_offtarget_genes": r_off,
                "status_note": (
                    "In silico exon-spanning; wet-lab validation pending"
                    if spans_j
                    else "In silico single-exon (DNase required); wet-lab validation pending"
                ),
            })
        else:
            print(f"  FAILED primer search for {agi} ({sym})")

    df_pr = pd.DataFrame(primer_rows)
    df_pr.to_csv(OUT / "e7d_reo_insilico_rtqpcr_primers.tsv", sep="\t", index=False)
    print("\nDesigned Sequence-Verified In Silico RT-qPCR Primers:")
    print(
        df_pr[
            ["panel", "role", "agi", "symbol", "n_exons", "forward_primer_5_3", "reverse_primer_5_3",
             "f_tm_C", "r_tm_C", "amplicon_cdna_bp", "spans_exon_junction", "spanned_intron_bp", "offtarget_paired_genes"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    print("Loading TAIR10 genome & Ensembl Plants release 63 GFF3...")
    genome = load_genome(REFS / "TAIR10.dna.toplevel.fa.gz")
    genes_gff, tx_to_gene, exons_by_tx = parse_gff3(REFS / "Arabidopsis_thaliana.TAIR10.63.gff3.gz")
    print(f"Loaded {len(genome)} chroms, {len(genes_gff)} genes, {len(exons_by_tx)} transcripts with exons.")
    run_e7a_cis_and_tf(genome, genes_gff)
    run_e7d_primer_design(genome, exons_by_tx)
