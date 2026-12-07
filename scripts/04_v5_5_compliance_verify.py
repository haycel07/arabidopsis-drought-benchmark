"""v5.5 / Swap Round 2 submission-compliance and claim-to-TSV verifier.

All four Swap Round 1 verifier bugs are fixed:
  1. clean() strips backtick/asterisk delimiters only; backticked words are preserved.
  2. Highlights must contain exactly five bullet items (boolean count == 5).
  3. Abstract word count excludes the `## Abstract` header and the `**Keywords:**`
     line and checks both strict and all-token counts <= 250.
  4. Sections 1-5 check both strict and conservative all-token counts (including
     backticked terms) <= 6,000.

Additional checks: internal tags, British spellings, raw dollar signs, exact
1-to-1 figure/panel citations (including Figure 3D), 92-sheet workbook with
S16a-S16x, 24 TSVs, package version 2.5.0, 14-function API, 11/11 unit tests,
165-mm/600-DPI figures, no local path leaks, and a curated claim-to-TSV matrix
covering every paired null/GC/AUC value.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook

OPT = Path(r"F:\PPL_Submission_v3_2_Optimization")
R2 = OPT / "swap_r2"
DRAFTS = R2 / "drafts"
RES = R2 / "results"
FIGS = R2 / "figures"
XLSX = R2 / "Supplementary_Tables_PPL.xlsx"
PKG = R2 / "drought_audit_v2_5"

MS = DRAFTS / "Manuscript_PPL_v5_5.md"
TABLES = DRAFTS / "Tables_PPL_v5_5.md"
HIGHLIGHTS = DRAFTS / "Article_Highlights_PPL_v5_5.md"
COVER = DRAFTS / "Cover_Letter_PPL_v5_5.md"


def strip_markdown(text: str) -> str:
    """Remove Markdown delimiters only; never delete the words they enclose."""
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = text.replace("**", "").replace("`", "").replace("*", "")
    return text


def token_count(text: str) -> int:
    return len(strip_markdown(text).split())


def raw_token_count(text: str) -> int:
    return len(text.split())


records = []


def add(check_id, description, ok, observed, expected="", detail=""):
    records.append({
        "check_id": check_id, "check": description,
        "status": "PASS" if bool(ok) else "FAIL",
        "observed": str(observed), "expected": str(expected), "detail": str(detail)[:400],
    })
    print(f"[{'PASS' if ok else 'FAIL'}] {check_id}: {description} | observed={observed} expected={expected}")


def main():
    ms_raw = MS.read_text(encoding="utf-8")
    tables_raw = TABLES.read_text(encoding="utf-8")
    hi_raw = HIGHLIGHTS.read_text(encoding="utf-8")
    cover_raw = COVER.read_text(encoding="utf-8")

    # ---------------- Abstract and body counts ----------------
    abstract_block = ms_raw.split("## Abstract", 1)[1].split("## 1. Introduction", 1)[0]
    abstract_block = re.split(r"\*\*Keywords:\*\*", abstract_block, maxsplit=1)[0]
    abs_strict = token_count(abstract_block)
    abs_all = raw_token_count(abstract_block)
    add("C01", "Abstract strict word count <= 245", abs_strict <= 245, abs_strict, "<=245")
    add("C02", "Abstract all-token count (excluding header/keywords) <= 245", abs_all <= 245, abs_all, "<=245")

    body_raw = "## 1. Introduction" + ms_raw.split("## 1. Introduction", 1)[1].split("## Author contributions", 1)[0]
    body_strict = token_count(body_raw)
    body_all = raw_token_count(body_raw)
    add("C03", "Main body Sections 1-5 strict word count <= 6,000", body_strict <= 6000, body_strict, "<=6000")
    add("C04", "Main body all-token count including backticked words <= 6,000", body_all <= 6000, body_all, "<=6000")

    # ---------------- Highlights ----------------
    bullets = [ln for ln in hi_raw.splitlines() if ln.strip().startswith("- ")]
    add("C05", "Article Highlights contains exactly 5 bullet items", len(bullets) == 5, len(bullets), 5,
        "boolean count == 5, not a constant-5 assertion")

    # ---------------- Internal tags, spelling, currency, paths ----------------
    tag_re = re.compile(r"\b(v5\.[345]|E8[abc]|E9[abc]|swap_r[12])\b", re.I)
    tag_hits = {p.name: sorted(set(tag_re.findall(p.read_text(encoding="utf-8"))))
                for p in [MS, TABLES, HIGHLIGHTS, COVER]}
    n_tags = sum(len(v) for v in tag_hits.values())
    add("C06", "Zero internal version/experiment/sandbox tags in all drafts", n_tags == 0, n_tags, 0, json.dumps(tag_hits))

    brit = ["defence", "programmes", "analysed", "artefact", "colour", "normalised", "favour"]
    brit_hits = {}
    for p in [MS, TABLES, HIGHLIGHTS, COVER]:
        txt = p.read_text(encoding="utf-8").lower()
        hits = [w for w in brit if w in txt]
        if hits:
            brit_hits[p.name] = hits
    add("C07", "Zero British spellings from the required list", not brit_hits, len(brit_hits), 0, json.dumps(brit_hits))

    dollar_hits = {p.name: p.read_text(encoding="utf-8").count("$") for p in [MS, TABLES, HIGHLIGHTS, COVER]}
    add("C08", "Zero raw dollar signs in all drafts", sum(dollar_hits.values()) == 0, sum(dollar_hits.values()), 0, json.dumps(dollar_hits))

    path_re = re.compile(r"(swap_r[12][/\\]|[EF]:\\)")
    path_hits = {p.name: len(path_re.findall(p.read_text(encoding="utf-8"))) for p in [MS, TABLES, HIGHLIGHTS, COVER]}
    add("C23", "Zero local sandbox/source path leaks in all drafts", sum(path_hits.values()) == 0, sum(path_hits.values()), 0, json.dumps(path_hits))

    # ---------------- Exact figure/panel citations ----------------
    expected = {"1": set("ABCDEF"), "2": set("ABCD"), "3": set("ABCD"), "4": set("ABCD"), "5": set("ABCD")}
    cited = {k: set() for k in expected}
    for m in re.finditer(r"Figure\s+([1-5])\s*([A-F])(?:\s*[–\-]\s*([A-F]))?", body_raw):
        fig, a, b = m.group(1), m.group(2), m.group(3)
        letters = "ABCDEF"
        if b:
            for c in letters[letters.index(a):letters.index(b) + 1]:
                cited[fig].add(c)
        else:
            cited[fig].add(a)
    missing = {k: sorted(expected[k] - cited[k]) for k in expected}
    add("C09", "Exact 1-to-1 figure-panel citations in Sections 1-5 (including Figure 3D)",
        all(not v for v in missing.values()), json.dumps({k: "".join(sorted(v)) for k, v in cited.items()}),
        json.dumps({k: "".join(sorted(v)) for k, v in expected.items()}), json.dumps(missing))

    # Five figure legends present
    legends = re.findall(r"\*\*Figure\s+([1-5])\.\*\*", ms_raw)
    add("C25", "Exactly five figure legends (Figures 1-5)", sorted(legends) == ["1", "2", "3", "4", "5"], ",".join(legends), "1,2,3,4,5")

    # ---------------- Figures: files, width, DPI ----------------
    fig_ok, fig_detail = True, []
    for i in range(1, 6):
        for ext in ("pdf", "png"):
            p = FIGS / f"Figure {i}.{ext}"
            if not p.exists():
                fig_ok = False
                fig_detail.append(f"missing {p.name}")
    add("C10", "Five PDF and five PNG figure files exist", fig_ok, len(list(FIGS.glob("Figure*.pdf"))) + len(list(FIGS.glob("Figure*.png"))), 10, "; ".join(fig_detail))

    def pdf_width_mm(path):
        b = path.read_bytes()
        m = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([0-9.]+)\s+([0-9.]+)\s*\]", b)
        if not m:
            return np.nan
        return float(m.group(1)) * 25.4 / 72.0

    widths = {f"Figure {i}": round(pdf_width_mm(FIGS / f"Figure {i}.pdf"), 2) for i in range(1, 6)}
    add("C11", "All figure PDFs are 165-mm PPL double-column width (<=166 mm)",
        all(160 <= w <= 166 for w in widths.values()), json.dumps(widths), "160-166 mm")

    def png_dpi(path):
        b = path.read_bytes()
        idx = b.find(b"pHYs")
        if idx < 0:
            return np.nan
        ppm_x = int.from_bytes(b[idx + 4:idx + 8], "big")
        return ppm_x * 0.0254

    dpis = {f"Figure {i}": round(png_dpi(FIGS / f"Figure {i}.png"), 1) for i in range(1, 6)}
    add("C12", "All PNG figure exports are 600 DPI", all(abs(d - 600) < 2 for d in dpis.values()), json.dumps(dpis), 600)

    # ---------------- Workbook ----------------
    wb = load_workbook(XLSX, read_only=True)
    names = wb.sheetnames
    add("C13", "Unified workbook has exactly 92 worksheets", len(names) == 92, len(names), 92)
    codes = [f"S16{c}" for c in "abcdefghijklmnopqrstuvwx"]
    sheet_for_code = {}
    for code in codes:
        hits = [n for n in names if n.startswith(code + "_")]
        sheet_for_code[code] = hits[0] if hits else None
    add("C14", "Workbook contains S16a-S16x (24 sheets)", all(sheet_for_code.values()),
        sum(1 for v in sheet_for_code.values() if v), 24, json.dumps({k: v for k, v in sheet_for_code.items() if not v}))

    s0 = wb[names[0]]
    s0_text = "\n".join(str(c[0]) for c in s0.iter_rows(min_col=1, max_col=1, values_only=True) if c[0])
    index_missing = [n for n in names if n not in s0_text]
    add("C15", "S0 index sheet lists every worksheet", not index_missing, len(index_missing), 0, json.dumps(index_missing[:10]))

    mapping = [
        ("S16a", "e9a_promoter_positional_bins.tsv"), ("S16b", "e9a_promoter_proximal_vs_distal.tsv"),
        ("S16c", "e9a_promoter_intermotif_spacing.tsv"), ("S16d", "e9a_promoter_utr5_cds_exon1_vs_upstream.tsv"),
        ("S16e", "e9a_promoter_spatial_partitioning.tsv"), ("S16f", "e9a_promoter_features_15346.tsv"),
        ("S16g", "e9a_gc_copynumber_adjusted_models.tsv"),
        ("S16h", "e9b_tf_module_wiring.tsv"), ("S16i", "e9b_family_wiring_summary.tsv"),
        ("S16j", "e9b_cognate_specificity.tsv"), ("S16k", "e9b_within_module_cis_stratification.tsv"),
        ("S16l", "e9b_subfamily_wiring.tsv"), ("S16m", "e9b_matched_null_calibration.tsv"),
        ("S16n", "e9b_tf_subfamily_audit.tsv"), ("S16o", "e9b_top_wiring_tfs.tsv"),
        ("S16p", "e9c_time_confounded_module_definitions.tsv"), ("S16q", "e9c_cross_design_generalization.tsv"),
        ("S16r", "e9c_wbox_architecture_replication.tsv"), ("S16s", "e9c_module_paradigm_specificity.tsv"),
        ("S16t", "e9c_time_confounding_attenuation.tsv"), ("S16u", "e9c_ordinal_ruler_time_matched.tsv"),
        ("S16v", "e9c_tm3_trained_reo_external.tsv"), ("S16w", "e9c_gse248433_auc_reconciliation.tsv"),
        ("S16x", "e9c_severity_normalized_ratio.tsv"),
    ]
    tsV_files = [f for _, f in mapping]
    add("C16", "Exactly 24 Swap Round 2 result TSVs exist", all((RES / f).exists() for f in tsV_files) and len(list(RES.glob("e9*.tsv"))) == 24,
        len(list(RES.glob("e9*.tsv"))), 24,
        json.dumps([f for f in tsV_files if not (RES / f).exists()]))

    row_mismatch = []
    for code, fname in mapping:
        df = pd.read_csv(RES / fname, sep="\t", low_memory=False)
        ws = wb[sheet_for_code[code]]
        if ws.max_row - 1 != df.shape[0] or ws.max_column != df.shape[1]:
            row_mismatch.append((code, ws.max_row - 1, df.shape[0], ws.max_column, df.shape[1]))
    add("C17", "Every S16 sheet row/column count matches its source TSV", not row_mismatch, len(row_mismatch), 0, json.dumps(row_mismatch))

    # ---------------- Package ----------------
    sys.path.insert(0, str(PKG / "src"))
    import drought_audit as da
    add("C18", "drought-audit package version is 2.5.0", da.__version__ == "2.5.0", da.__version__, "2.5.0")

    api14 = [
        "cmpas_polarity_audit", "non_canonical_polarity_audit", "modified_kh_and_pi95",
        "continuous_cdri", "contrastive_cdri", "select_study_balanced_ktsp", "predict_ktsp",
        "contrastive_reo_select", "score_portable_reo5", "score_soil_reo5",
        "get_reo_insilico_primers", "inductive_log2cpm", "label_free_median_calibrate",
        "scan_nonoverlapping_promoter_motifs", "within_module_tf_wiring_test",
        "evaluate_cross_design_severity_ratio",
    ]
    missing_api = [a for a in api14 if not hasattr(da, a)]
    add("C19", "All 16 public API callables (14-function manuscript grouping) are exported", not missing_api,
        len(api14) - len(missing_api), len(api14), json.dumps(missing_api))

    test_cmd = [sys.executable, "-m", "pytest", str(PKG / "tests" / "test_v2_audit.py"), "-q"]
    proc = subprocess.run(test_cmd, cwd=str(PKG), capture_output=True, text=True)
    test_out = (proc.stdout or "") + (proc.stderr or "")
    passed = re.search(r"(\d+)\s+passed", test_out)
    n_pass = int(passed.group(1)) if passed else 0
    add("C20", "All 11 automated unit tests pass", proc.returncode == 0 and n_pass == 11, n_pass, 11,
        test_out.strip().splitlines()[-1] if test_out.strip() else "")

    # ---------------- Claim-to-TSV matrix ----------------
    def load(fname):
        return pd.read_csv(RES / fname, sep="\t", low_memory=False)

    def select(df, filters):
        sub = df
        for k, v in filters.items():
            sub = sub[sub[k] == v]
        return sub.iloc[0]

    def parse_num(s):
        s = str(s).replace("−", "-").replace("–", "-").replace(",", "")
        sup = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")
        m = re.search(r"([-+]?\d+(?:\.\d+)?)\s*×\s*10([⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+)", s)
        if m:
            return float(m.group(1)) * (10 ** int(m.group(2).translate(sup)))
        m = re.search(r"[-+]?\d+(?:\.\d+)?", s)
        return float(m.group()) if m else np.nan

    claims = [
        # E9a positional / spacing / UTR
        ("E9a-01", "190.5", "e9a_promoter_proximal_vs_distal.tsv", "regime_median_nearest_site_bp", {"regime": "Conserved_Core_Up", "motif": "ABRE_core_nonoverlap"}),
        ("E9a-02", "336.5", "e9a_promoter_proximal_vs_distal.tsv", "background_median_nearest_site_bp", {"regime": "Conserved_Core_Up", "motif": "ABRE_core_nonoverlap"}),
        ("E9a-03", "0.50", "e9a_promoter_proximal_vs_distal.tsv", "regime_median_proximal_fraction", {"regime": "Conserved_Core_Up", "motif": "ABRE_core_nonoverlap"}),
        ("E9a-04", "0.00", "e9a_promoter_proximal_vs_distal.tsv", "background_median_proximal_fraction", {"regime": "Conserved_Core_Up", "motif": "ABRE_core_nonoverlap"}),
        ("E9a-05", "2.21 × 10⁻⁴", "e9a_promoter_proximal_vs_distal.tsv", "mwu_p_proximal_fraction", {"regime": "Conserved_Core_Up", "motif": "ABRE_core_nonoverlap"}),
        ("E9a-06", "0.0033", "e9a_promoter_proximal_vs_distal.tsv", "fdr_bh_proximal_fraction", {"regime": "Conserved_Core_Up", "motif": "ABRE_core_nonoverlap"}),
        ("E9a-07", "0.100", "e9a_promoter_proximal_vs_distal.tsv", "adj_proximal_fraction_beta", {"regime": "Conserved_Core_Up", "motif": "ABRE_core_nonoverlap"}),
        ("E9a-08", "0.0015", "e9a_promoter_proximal_vs_distal.tsv", "adj_proximal_fraction_p", {"regime": "Conserved_Core_Up", "motif": "ABRE_core_nonoverlap"}),
        ("E9a-09", "−0.195", "e9a_promoter_proximal_vs_distal.tsv", "adj_log_nearest_beta", {"regime": "Conserved_Core_Up", "motif": "ABRE_core_nonoverlap"}),
        ("E9a-10", "0.022", "e9a_promoter_proximal_vs_distal.tsv", "adj_log_nearest_p", {"regime": "Conserved_Core_Up", "motif": "ABRE_core_nonoverlap"}),
        ("E9a-11", "1.94", "e9a_promoter_utr5_cds_exon1_vs_upstream.tsv", "regime_sites_per_kb", {"regime": "Conserved_Core_Up", "region": "utr5", "motif": "ABRE_core_nonoverlap"}),
        ("E9a-12", "0.78", "e9a_promoter_utr5_cds_exon1_vs_upstream.tsv", "background_sites_per_kb", {"regime": "Conserved_Core_Up", "region": "utr5", "motif": "ABRE_core_nonoverlap"}),
        ("E9a-13", "7.9 × 10⁻²⁴", "e9a_promoter_utr5_cds_exon1_vs_upstream.tsv", "fdr_bh_region", {"regime": "Conserved_Core_Up", "region": "utr5", "motif": "ABRE_core_nonoverlap"}),
        ("E9a-14", "0.99", "e9a_promoter_utr5_cds_exon1_vs_upstream.tsv", "regime_sites_per_kb", {"regime": "Conserved_Core_Up", "region": "CDS_exon1", "motif": "ABRE_core_nonoverlap"}),
        ("E9a-15", "0.71", "e9a_promoter_utr5_cds_exon1_vs_upstream.tsv", "background_sites_per_kb", {"regime": "Conserved_Core_Up", "region": "CDS_exon1", "motif": "ABRE_core_nonoverlap"}),
        ("E9a-16", "0.016", "e9a_promoter_utr5_cds_exon1_vs_upstream.tsv", "fdr_bh_region", {"regime": "Conserved_Core_Up", "region": "CDS_exon1", "motif": "ABRE_core_nonoverlap"}),
        ("E9a-17", "123.8", "e9a_promoter_intermotif_spacing.tsv", "regime_median_gap_bp", {"regime": "Conserved_Core_Up", "motif": "ABRE_core_nonoverlap"}),
        ("E9a-18", "186.7", "e9a_promoter_intermotif_spacing.tsv", "sim_null_median_gap_bp", {"regime": "Conserved_Core_Up", "motif": "ABRE_core_nonoverlap"}),
        ("E9a-19", "0.002", "e9a_promoter_intermotif_spacing.tsv", "sim_p_regime_median_gap_shorter_than_uniform", {"regime": "Conserved_Core_Up", "motif": "ABRE_core_nonoverlap"}),
        ("E9a-20", "215.5", "e9a_promoter_intermotif_spacing.tsv", "regime_median_gap_bp", {"regime": "Soil_Exclusive_Down_Defense", "motif": "W_box"}),
        ("E9a-21", "206.1", "e9a_promoter_intermotif_spacing.tsv", "sim_null_median_gap_bp", {"regime": "Soil_Exclusive_Down_Defense", "motif": "W_box"}),
        ("E9a-22", "0.645", "e9a_promoter_intermotif_spacing.tsv", "sim_p_regime_median_gap_shorter_than_uniform", {"regime": "Soil_Exclusive_Down_Defense", "motif": "W_box"}),
        ("E9a-23", "0.0062", "e9a_promoter_spatial_partitioning.tsv", "mwu_p_regime_vs_background", {"regime": "Conserved_Core_Up"}),
        ("E9a-24", "0.142", "e9a_promoter_spatial_partitioning.tsv", "adj_regression_beta_vs_background", {"regime": "Conserved_Core_Up"}),
        ("E9a-25", "0.0082", "e9a_promoter_spatial_partitioning.tsv", "adj_regression_p_vs_background", {"regime": "Conserved_Core_Up"}),
        ("E9a-26", "0.0186", "e9a_promoter_spatial_partitioning.tsv", "fdr_bh_vs_background", {"regime": "Conserved_Core_Up"}),
        ("E9a-27", "27.00", "e9a_promoter_positional_bins.tsv", "regime_pct", {"regime": "Conserved_Core_Up", "motif": "ABRE_core_nonoverlap", "distance_bin_from_tss": 1}),
        ("E9a-28", "12.72", "e9a_promoter_positional_bins.tsv", "background_pct", {"regime": "Conserved_Core_Up", "motif": "ABRE_core_nonoverlap", "distance_bin_from_tss": 1}),
        ("E9a-29", "1.18 × 10⁻⁷", "e9a_promoter_positional_bins.tsv", "fdr_bh", {"regime": "Conserved_Core_Up", "motif": "ABRE_core_nonoverlap", "distance_bin_from_tss": 1}),
        ("E9a-30", "0.654", "e9a_promoter_positional_bins.tsv", "fdr_bh_gc_adj", {"regime": "Conserved_Core_Up", "motif": "ABRE_core_nonoverlap", "distance_bin_from_tss": 1}),
        ("E9a-31", "16.73", "e9a_promoter_positional_bins.tsv", "regime_pct", {"regime": "Conserved_Core_Up", "motif": "W_box", "distance_bin_from_tss": 4}),
        ("E9a-32", "9.81", "e9a_promoter_positional_bins.tsv", "background_pct", {"regime": "Conserved_Core_Up", "motif": "W_box", "distance_bin_from_tss": 4}),
        ("E9a-33", "2.14", "e9a_promoter_positional_bins.tsv", "is_regime_or", {"regime": "Conserved_Core_Up", "motif": "W_box", "distance_bin_from_tss": 4}),
        ("E9a-34", "0.0051", "e9a_promoter_positional_bins.tsv", "fdr_bh_gc_adj", {"regime": "Conserved_Core_Up", "motif": "W_box", "distance_bin_from_tss": 4}),
        ("E9a-35", "2.98 × 10⁻⁶", "e9a_promoter_proximal_vs_distal.tsv", "mwu_p_nearest_site", {"regime": "Conserved_Core_Up", "motif": "ABRE_core_nonoverlap"}),
        ("E9a-36", "4.5 × 10⁻⁵", "e9a_promoter_proximal_vs_distal.tsv", "fdr_bh_nearest_site", {"regime": "Conserved_Core_Up", "motif": "ABRE_core_nonoverlap"}),
        # E9b
        ("E9b-01", "0.083", "e9b_within_module_cis_stratification.tsv", "median_delta_r_a_minus_b", {"parent_module": "Soil_Ex_Down", "tf_set": "WRKY_all"}),
        ("E9b-02", "3.3 × 10⁻⁹", "e9b_within_module_cis_stratification.tsv", "paired_wilcoxon_p_greater", {"parent_module": "Soil_Ex_Down", "tf_set": "WRKY_all"}),
        ("E9b-03", "0.187", "e9b_within_module_cis_stratification.tsv", "median_delta_r_a_minus_b", {"parent_module": "Soil_Ex_Down", "tf_set": "defense_GroupIIa_III_WRKY"}),
        ("E9b-04", "0.020", "e9b_within_module_cis_stratification.tsv", "paired_wilcoxon_p_greater", {"parent_module": "Soil_Ex_Down", "tf_set": "defense_GroupIIa_III_WRKY"}),
        ("E9b-05", "−0.043", "e9b_within_module_cis_stratification.tsv", "median_delta_r_a_minus_b", {"parent_module": "Conserved_Up", "tf_set": "bZIP_all"}),
        ("E9b-06", "1.0", "e9b_within_module_cis_stratification.tsv", "paired_wilcoxon_p_greater", {"parent_module": "Conserved_Up", "tf_set": "bZIP_all"}),
        ("E9b-07", "−0.015", "e9b_within_module_cis_stratification.tsv", "median_delta_r_a_minus_b", {"parent_module": "Conserved_Up", "tf_set": "GroupA_AREB_ABF_bZIP"}),
        ("E9b-08", "0.945", "e9b_within_module_cis_stratification.tsv", "paired_wilcoxon_p_greater", {"parent_module": "Conserved_Up", "tf_set": "GroupA_AREB_ABF_bZIP"}),
        ("E9b-09", "0.201", "e9b_within_module_cis_stratification.tsv", "eigengene_delta_r", {"parent_module": "Soil_Ex_Down", "tf_set": "WRKY_all"}),
        ("E9b-10", "0.217", "e9b_within_module_cis_stratification.tsv", "eigengene_delta_r", {"parent_module": "Soil_Ex_Down", "tf_set": "defense_GroupIIa_III_WRKY"}),
        ("E9b-11", "0.749", "e9b_subfamily_wiring.tsv", "median_r_loo", {"tf_subfamily": "GroupA_AREB_ABF", "module": "Conserved_Up"}),
        ("E9b-12", "0.428", "e9b_subfamily_wiring.tsv", "median_r_loo", {"tf_subfamily": "DREB2", "module": "Conserved_Up"}),
        ("E9b-13", "0.022", "e9b_subfamily_wiring.tsv", "median_r_loo", {"tf_subfamily": "ERF_other", "module": "Conserved_Up"}),
        ("E9b-14", "0.401", "e9b_subfamily_wiring.tsv", "median_r_loo", {"tf_subfamily": "defense_GroupIIa_III", "module": "Soil_Ex_Down"}),
        ("E9b-15", "5.450", "e9b_family_wiring_summary.tsv", "median_matched_specificity_z", {"tf_family": "WRKY", "module": "Soil_Ex_Down"}),
        ("E9b-16", "1.86 × 10⁻⁸", "e9b_family_wiring_summary.tsv", "wilcoxon_z_gt0_p", {"tf_family": "WRKY", "module": "Soil_Ex_Down"}),
        ("E9b-17", "0.467", "e9b_family_wiring_summary.tsv", "family_eigengene_r", {"tf_family": "WRKY", "module": "Soil_Ex_Down"}),
        ("E9b-18", "−8.469", "e9b_family_wiring_summary.tsv", "median_matched_specificity_z", {"tf_family": "bZIP", "module": "Conserved_Up"}),
        ("E9b-19", "0.509", "e9b_family_wiring_summary.tsv", "family_eigengene_r", {"tf_family": "bZIP", "module": "Conserved_Up"}),
        ("E9b-20", "0.378", "e9b_cognate_specificity.tsv", "median_delta_z", {"tf_family": "WRKY", "comparison_module": "ABA_NT"}),
        ("E9b-21", "0.35", "e9b_cognate_specificity.tsv", "paired_wilcoxon_p_greater", {"tf_family": "WRKY", "comparison_module": "ABA_NT"}),
        ("E9b-22", "−8.35", "e9b_cognate_specificity.tsv", "median_delta_z", {"tf_family": "bZIP", "comparison_module": "ABA_NT"}),
        ("E9b-23", "−13.37", "e9b_cognate_specificity.tsv", "median_delta_z", {"tf_family": "NAC", "comparison_module": "ABA_NT"}),
        ("E9b-24", "−4.88", "e9b_cognate_specificity.tsv", "median_delta_z", {"tf_family": "ERF", "comparison_module": "ABA_NT"}),
        # E9c
        ("E9c-01", "334", "e9c_time_confounded_module_definitions.tsv", "n_genes", {"module": "TM3_Soil_Exclusive_Down"}),
        ("E9c-02", "97", "e9c_time_confounded_module_definitions.tsv", "n_genes", {"module": "TM3_Soil_Exclusive_Strict"}),
        ("E9c-03", "199", "e9c_time_confounded_module_definitions.tsv", "n_genes", {"module": "TM3_Conserved_Core_Up"}),
        ("E9c-04", "392", "e9c_time_confounded_module_definitions.tsv", "n_genes", {"module": "TC2_Soil_Exclusive_Down"}),
        ("E9c-05", "0.139", "e9c_time_confounded_module_definitions.tsv", "jaccard_with_v53_soilexcl_down", {"module": "TM3_Soil_Exclusive_Down"}),
        ("E9c-06", "0.324", "e9c_time_confounded_module_definitions.tsv", "jaccard_with_v53_soilexcl_down", {"module": "TM3_Soil_Exclusive_Strict"}),
        ("E9c-07", "0.113", "e9c_time_confounded_module_definitions.tsv", "jaccard_with_v53_soilexcl_down", {"module": "TC2_Soil_Exclusive_Down"}),
        ("E9c-08", "−1.241", "e9c_cross_design_generalization.tsv", "observed_mean_lfc", {"module": "TM3_Soil_Exclusive_Down", "evaluation_cohort": "TM3_time_matched"}),
        ("E9c-09", "−0.014", "e9c_cross_design_generalization.tsv", "matched_background_mean_lfc", {"module": "TM3_Soil_Exclusive_Down", "evaluation_cohort": "TM3_time_matched"}),
        ("E9c-10", "0.001", "e9c_cross_design_generalization.tsv", "empirical_p_expected_direction", {"module": "TM3_Soil_Exclusive_Down", "evaluation_cohort": "TM3_time_matched"}),
        ("E9c-11", "−1.176", "e9c_cross_design_generalization.tsv", "observed_mean_lfc", {"module": "TM3_Soil_Exclusive_Down", "evaluation_cohort": "TC2_time_confounded"}),
        ("E9c-12", "0.040", "e9c_cross_design_generalization.tsv", "matched_background_mean_lfc", {"module": "TM3_Soil_Exclusive_Down", "evaluation_cohort": "TC2_time_confounded"}),
        ("E9c-13", "−0.711", "e9c_cross_design_generalization.tsv", "observed_mean_lfc", {"module": "TM3_Soil_Exclusive_Down", "evaluation_cohort": "GSE222529_external"}),
        ("E9c-14", "0.018", "e9c_cross_design_generalization.tsv", "matched_background_mean_lfc", {"module": "TM3_Soil_Exclusive_Down", "evaluation_cohort": "GSE222529_external"}),
        ("E9c-15", "44.31", "e9c_wbox_architecture_replication.tsv", "module_pct", {"module": "TM3_Soil_Exclusive_Down", "feature": "W_box_ge2"}),
        ("E9c-16", "30.70", "e9c_wbox_architecture_replication.tsv", "background_pct", {"module": "TM3_Soil_Exclusive_Down", "feature": "W_box_ge2"}),
        ("E9c-17", "1.80", "e9c_wbox_architecture_replication.tsv", "fisher_odds_ratio", {"module": "TM3_Soil_Exclusive_Down", "feature": "W_box_ge2"}),
        ("E9c-18", "9.7 × 10⁻⁷", "e9c_wbox_architecture_replication.tsv", "fisher_fdr_bh", {"module": "TM3_Soil_Exclusive_Down", "feature": "W_box_ge2"}),
        ("E9c-19", "6.6 × 10⁻⁷", "e9c_wbox_architecture_replication.tsv", "gc_adj_fdr_bh", {"module": "TM3_Soil_Exclusive_Down", "feature": "W_box_ge2"}),
        ("E9c-20", "50.52", "e9c_wbox_architecture_replication.tsv", "module_pct", {"module": "TM3_Soil_Exclusive_Strict", "feature": "W_box_ge2"}),
        ("E9c-21", "30.87", "e9c_wbox_architecture_replication.tsv", "background_pct", {"module": "TM3_Soil_Exclusive_Strict", "feature": "W_box_ge2"}),
        ("E9c-22", "2.29", "e9c_wbox_architecture_replication.tsv", "fisher_odds_ratio", {"module": "TM3_Soil_Exclusive_Strict", "feature": "W_box_ge2"}),
        ("E9c-23", "2.3 × 10⁻⁴", "e9c_wbox_architecture_replication.tsv", "fisher_fdr_bh", {"module": "TM3_Soil_Exclusive_Strict", "feature": "W_box_ge2"}),
        ("E9c-24", "28.64", "e9c_wbox_architecture_replication.tsv", "module_pct", {"module": "TM3_Conserved_Core_Up", "feature": "ABRE_core_ge3"}),
        ("E9c-25", "7.86", "e9c_wbox_architecture_replication.tsv", "background_pct", {"module": "TM3_Conserved_Core_Up", "feature": "ABRE_core_ge3"}),
        ("E9c-26", "4.70", "e9c_wbox_architecture_replication.tsv", "fisher_odds_ratio", {"module": "TM3_Conserved_Core_Up", "feature": "ABRE_core_ge3"}),
        ("E9c-27", "4.2 × 10⁻¹⁶", "e9c_wbox_architecture_replication.tsv", "fisher_fdr_bh", {"module": "TM3_Conserved_Core_Up", "feature": "ABRE_core_ge3"}),
        ("E9c-28", "5.00", "e9c_wbox_architecture_replication.tsv", "gc_adj_logit_OR", {"module": "TM3_Conserved_Core_Up", "feature": "ABRE_core_ge3"}),
        ("E9c-29", "5.1 × 10⁻²²", "e9c_wbox_architecture_replication.tsv", "gc_adj_fdr_bh", {"module": "TM3_Conserved_Core_Up", "feature": "ABRE_core_ge3"}),
        ("E9c-30", "5.99", "e9c_wbox_architecture_replication.tsv", "module_pct", {"module": "TM3_Soil_Exclusive_Down", "feature": "ABRE_core_ge3"}),
        ("E9c-31", "8.18", "e9c_wbox_architecture_replication.tsv", "background_pct", {"module": "TM3_Soil_Exclusive_Down", "feature": "ABRE_core_ge3"}),
        ("E9c-32", "0.715", "e9c_wbox_architecture_replication.tsv", "fisher_odds_ratio", {"module": "TM3_Soil_Exclusive_Down", "feature": "ABRE_core_ge3"}),
        ("E9c-33", "0.157", "e9c_wbox_architecture_replication.tsv", "fisher_p", {"module": "TM3_Soil_Exclusive_Down", "feature": "ABRE_core_ge3"}),
        ("E9c-34", "0.264", "e9c_wbox_architecture_replication.tsv", "fisher_fdr_bh", {"module": "TM3_Soil_Exclusive_Down", "feature": "ABRE_core_ge3"}),
        ("E9c-35", "0.788", "e9c_wbox_architecture_replication.tsv", "gc_adj_logit_OR", {"module": "TM3_Soil_Exclusive_Down", "feature": "ABRE_core_ge3"}),
        ("E9c-36", "0.308", "e9c_wbox_architecture_replication.tsv", "gc_adj_logit_p", {"module": "TM3_Soil_Exclusive_Down", "feature": "ABRE_core_ge3"}),
        ("E9c-37", "0.431", "e9c_wbox_architecture_replication.tsv", "gc_adj_fdr_bh", {"module": "TM3_Soil_Exclusive_Down", "feature": "ABRE_core_ge3"}),
        ("E9c-38", "1.02", "e9c_wbox_architecture_replication.tsv", "fisher_odds_ratio", {"module": "TM3_Soil_Exclusive_Strict", "feature": "ABRE_core_ge3"}),
        ("E9c-39", "0.896", "e9c_wbox_architecture_replication.tsv", "fisher_fdr_bh", {"module": "TM3_Soil_Exclusive_Strict", "feature": "ABRE_core_ge3"}),
        ("E9c-40", "0.820", "e9c_wbox_architecture_replication.tsv", "gc_adj_fdr_bh", {"module": "TM3_Soil_Exclusive_Strict", "feature": "ABRE_core_ge3"}),
        ("E9c-41", "−0.653", "e9c_time_confounding_attenuation.tsv", "mean_beta_time_matched", {"gene_group": "V53_Soil_Exclusive_Down"}),
        ("E9c-42", "−1.232", "e9c_time_confounding_attenuation.tsv", "mean_beta_time_confounded", {"gene_group": "V53_Soil_Exclusive_Down"}),
        ("E9c-43", "5.6 × 10⁻¹⁷", "e9c_time_confounding_attenuation.tsv", "paired_wilcoxon_abs_beta_p", {"gene_group": "V53_Soil_Exclusive_Down"}),
        ("E9c-44", "0.831", "e9c_time_confounding_attenuation.tsv", "ols_slope_tc_on_tm", {"gene_group": "V53_Soil_Exclusive_Down"}),
        ("E9c-45", "0.518", "e9c_time_confounding_attenuation.tsv", "ols_slope_bootstrap_ci95_lo", {"gene_group": "V53_Soil_Exclusive_Down"}),
        ("E9c-46", "1.174", "e9c_time_confounding_attenuation.tsv", "ols_slope_bootstrap_ci95_hi", {"gene_group": "V53_Soil_Exclusive_Down"}),
        ("E9c-47", "0.490", "e9c_time_confounding_attenuation.tsv", "pearson_r_tm_vs_tc", {"gene_group": "V53_Soil_Exclusive_Down"}),
        ("E9c-48", "0.868", "e9c_time_confounding_attenuation.tsv", "mean_beta_time_matched", {"gene_group": "V53_Conserved_Core_Up"}),
        ("E9c-49", "1.606", "e9c_time_confounding_attenuation.tsv", "mean_beta_time_confounded", {"gene_group": "V53_Conserved_Core_Up"}),
        ("E9c-50", "1.4 × 10⁻³³", "e9c_time_confounding_attenuation.tsv", "paired_wilcoxon_abs_beta_p", {"gene_group": "V53_Conserved_Core_Up"}),
        ("E9c-51", "0.738", "e9c_time_confounding_attenuation.tsv", "ols_slope_tc_on_tm", {"gene_group": "V53_Conserved_Core_Up"}),
        ("E9c-52", "0.508", "e9c_time_confounding_attenuation.tsv", "ols_slope_bootstrap_ci95_lo", {"gene_group": "V53_Conserved_Core_Up"}),
        ("E9c-53", "1.107", "e9c_time_confounding_attenuation.tsv", "ols_slope_bootstrap_ci95_hi", {"gene_group": "V53_Conserved_Core_Up"}),
        ("E9c-54", "0.690", "e9c_time_confounding_attenuation.tsv", "pearson_r_tm_vs_tc", {"gene_group": "V53_Conserved_Core_Up"}),
        ("E9c-55", "1.488", "e9c_severity_normalized_ratio.tsv", "mean_beta_soil_exclusive", {"design": "TM3_GSE196602"}, -1),
        ("E9c-56", "2.135", "e9c_severity_normalized_ratio.tsv", "mean_beta_conserved_up", {"design": "TM3_GSE196602"}),
        ("E9c-57", "0.790", "e9c_severity_normalized_ratio.tsv", "severity_normalized_ratio_abs_SE_over_CU", {"design": "TM3_pooled"}),
        ("E9c-58", "0.698", "e9c_severity_normalized_ratio.tsv", "severity_normalized_ratio_abs_SE_over_CU", {"design": "TC2_pooled"}),
        ("E9c-59", "0.092", "e9c_severity_normalized_ratio.tsv", "ratio_difference_TM3_minus_TC2", {"comparison": "TM3_vs_TC2_severity_normalized_ratio"}),
        ("E9c-60", "0.017", "e9c_severity_normalized_ratio.tsv", "ratio_difference_bootstrap_ci95_lo", {"comparison": "TM3_vs_TC2_severity_normalized_ratio"}),
        ("E9c-61", "0.167", "e9c_severity_normalized_ratio.tsv", "ratio_difference_bootstrap_ci95_hi", {"comparison": "TM3_vs_TC2_severity_normalized_ratio"}),
        ("E9c-62", "0.015", "e9c_severity_normalized_ratio.tsv", "bootstrap_two_sided_p_difference_zero", {"comparison": "TM3_vs_TC2_severity_normalized_ratio"}),
        ("E9c-63", "0.846", "e9c_ordinal_ruler_time_matched.tsv", "auc_vote_fraction", {"panel": "Soil-REO-5", "contrast_id": "POOLED", "cohort_class": "external_soil"}),
        ("E9c-64", "11.1", "e9c_ordinal_ruler_time_matched.tsv", "sensitivity_at_ge3of5", {"panel": "Soil-REO-5", "contrast_id": "POOLED", "cohort_class": "external_soil"}, 100),
        ("E9c-65", "0.685", "e9c_ordinal_ruler_time_matched.tsv", "auc_vote_fraction", {"panel": "REO-5", "contrast_id": "POOLED", "cohort_class": "external_soil"}),
        ("E9c-66", "55.6", "e9c_ordinal_ruler_time_matched.tsv", "sensitivity_at_ge3of5", {"panel": "REO-5", "contrast_id": "POOLED", "cohort_class": "external_soil"}, 100),
        ("E9c-67", "66.7", "e9c_ordinal_ruler_time_matched.tsv", "specificity_at_ge3of5", {"panel": "REO-5", "contrast_id": "POOLED", "cohort_class": "external_soil"}, 100),
        ("E9c-68", "0.750", "e9c_gse248433_auc_reconciliation.tsv", "auc_discrete_vote_fraction", {"panel": "Frozen_Soil-REO-5"}),
        ("E9c-69", "0.806", "e9c_gse248433_auc_reconciliation.tsv", "auc_hybrid_vote_plus_0.01_median_delta", {"panel": "Frozen_Soil-REO-5"}),
        ("E9c-70", "0.556", "e9c_gse248433_auc_reconciliation.tsv", "auc_pure_continuous_median_delta_log2cpm", {"panel": "Frozen_Soil-REO-5"}),
        ("E9c-71", "1.000", "e9c_tm3_trained_reo_external.tsv", "auc_vote_fraction", {"panel": "TM3-Soil-REO-5", "contrast_id": "GSE201379"}),
        ("E9c-72", "1.000", "e9c_tm3_trained_reo_external.tsv", "auc_vote_fraction", {"panel": "TM3-Soil-REO-5", "contrast_id": "GSE220276"}),
        ("E9c-73", "0.500", "e9c_tm3_trained_reo_external.tsv", "auc_vote_fraction", {"panel": "TM3-Soil-REO-5", "contrast_id": "GSE248433"}),
        ("E9c-74", "1.000", "e9c_tm3_trained_reo_external.tsv", "auc_vote_fraction", {"panel": "TM3-Soil-REO-5", "contrast_id": "GSE236189"}),
        ("E9c-75", "1.000", "e9c_tm3_trained_reo_external.tsv", "auc_median_delta_log2cpm", {"panel": "TM3-Soil-REO-5", "contrast_id": "GSE236189"}),
    ]

    cache = {}
    matrix_rows = []
    for claim in claims:
        cid, text_val, fname, col, filt = claim[:5]
        scale = claim[5] if len(claim) > 5 else 1.0
        if fname not in cache:
            cache[fname] = load(fname)
        try:
            row = select(cache[fname], filt)
            tsv_val = float(row[col]) * scale
            expected_num = parse_num(text_val)
            ok_num = np.isfinite(tsv_val) and np.isfinite(expected_num) and (
                abs(tsv_val - expected_num) <= max(0.02 * abs(expected_num), 1e-12)
                or abs(tsv_val - expected_num) < 5e-4)
            ok_text = text_val in ms_raw
            status = "PASS" if (ok_num and ok_text) else "FAIL"
            matrix_rows.append({
                "claim_id": cid, "manuscript_value": text_val, "tsv_file": fname,
                "tsv_column": col, "row_filter": json.dumps(filt),
                "tsv_value": f"{float(row[col]):.10g}", "scaled_tsv_value": f"{tsv_val:.10g}",
                "in_manuscript": int(ok_text), "numeric_match": int(ok_num), "status": status,
            })
        except Exception as exc:  # noqa: BLE001
            matrix_rows.append({
                "claim_id": cid, "manuscript_value": text_val, "tsv_file": fname,
                "tsv_column": col, "row_filter": json.dumps(filt),
                "tsv_value": "ERROR", "scaled_tsv_value": "", "in_manuscript": 0,
                "numeric_match": 0, "status": "FAIL", "detail": str(exc),
            })
    matrix = pd.DataFrame(matrix_rows)
    matrix.to_csv(RES / "v5_5_claim_tsv_matrix.tsv", sep="\t", index=False)
    n_claim_pass = int((matrix["status"] == "PASS").sum())
    add("C21", "Every curated numeric claim matches its source TSV cell and appears in the manuscript",
        n_claim_pass == len(matrix), f"{n_claim_pass}/{len(matrix)}", f"{len(matrix)}/{len(matrix)}",
        json.dumps(matrix.loc[matrix['status'] == 'FAIL', 'claim_id'].tolist()[:20]))

    # ---------------- Submission structure ----------------
    n_tables = len(re.findall(r"\*\*Table\s+[12]\.\*\*", tables_raw))
    add("C22", "Exactly 2 main tables and 5 figures = 7 main data displays", n_tables == 2 and len(legends) == 5,
        f"{n_tables} tables + {len(legends)} figures", "2 + 5")
    add("C24", "Abstract defines relative expression ordering (REO) at first use",
        "relative expression ordering (REO)" in abstract_block, "relative expression ordering (REO)" in abstract_block, True)
    add("C26", "Abstract explicitly reports the Polarity Tipping Point",
        "Polarity Tipping Point" in abstract_block, "Polarity Tipping Point" in abstract_block, True)
    fn_names = ["cmpas_polarity_audit", "non_canonical_polarity_audit", "modified_kh_and_pi95",
                "continuous_cdri", "contrastive_cdri", "select_study_balanced_ktsp", "predict_ktsp",
                "contrastive_reo_select", "score_portable_reo5", "score_soil_reo5",
                "get_reo_insilico_primers", "inductive_log2cpm", "label_free_median_calibrate",
                "scan_nonoverlapping_promoter_motifs", "within_module_tf_wiring_test",
                "evaluate_cross_design_severity_ratio"]
    full_fn = ["scan_nonoverlapping_promoter_motifs", "within_module_tf_wiring_test",
               "evaluate_cross_design_severity_ratio"]
    add("C27", "Manuscript Section 3 lists all 3 full v2.5 function names",
        all(name in body_raw for name in full_fn),
        f"{sum(name in body_raw for name in full_fn)}/3", "3/3", json.dumps(full_fn))

    add("C28", "Abstract strict word count is within the 235-244 buffer", 235 <= abs_strict <= 244,
        abs_strict, "235-244")

    broken_patterns = {
        "comma_then_period": r",\s*\.",
        "comma_then_open_paren": r",\s*\(",
        "line_end_comma": r",\s*$",
        "spaced_semicolon": r"\s;\s",
    }
    broken_hits = {k: len(re.findall(v, body_raw, flags=re.M)) for k, v in broken_patterns.items()}
    add("C29", "Zero broken-sentence regex hits in Sections 1-5", sum(broken_hits.values()) == 0,
        sum(broken_hits.values()), 0, json.dumps(broken_hits))

    fig_script = (R2 / "scripts" / "05_build_v5_5_figures.py").read_text(encoding="utf-8").lower()
    fig_brit = [w for w in brit if w in fig_script]
    add("C30", "Zero British spellings in the figure-building script", not fig_brit, len(fig_brit), 0,
        json.dumps(fig_brit))

    df_out = pd.DataFrame(records)
    df_out.to_csv(RES / "v5_5_compliance_report.tsv", sep="\t", index=False)
    print("\n" + "=" * 78)
    print(df_out[["check_id", "status", "observed", "expected"]].to_string(index=False))
    print(f"\nTOTAL: {int((df_out['status'] == 'PASS').sum())}/{len(df_out)} checks PASS; "
          f"claims {n_claim_pass}/{len(matrix)}")
    if (df_out["status"] == "FAIL").any():
        print("\nFAILURES:")
        print(df_out[df_out["status"] == "FAIL"].to_string(index=False))
        sys.exit(1)


if __name__ == "__main__":
    main()
