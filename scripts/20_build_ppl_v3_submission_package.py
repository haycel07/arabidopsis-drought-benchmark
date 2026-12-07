#!/usr/bin/env python3
"""Build Physiologia Plantarum Resource Article v3 complete submission package:
- Manuscript_Physiologia_Plantarum_v3_Resource.docx (ZERO unrendered markup, NO embedded figures)
- Article_Highlights_PPL_v3.docx (separate mandatory Word file)
- Cover_Letter_PPL_v3.docx & .md (explicit Resource Article declaration + 4 suggested reviewers)
- Supplementary_Tables_v3.xlsx (Table S0 + clean S1-S12)
"""

from pathlib import Path
import re
import pandas as pd
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "submission_physiol_plant_v3"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MD_PATH = ROOT / "manuscript/manuscript_en_physiol_plant_v3.md"


def add_clean_runs(p, text):
    """Render **bold** and *italic* spans cleanly with ZERO stray markdown/LaTeX characters."""
    tokens = re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*)", text)
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**"):
            r = p.add_run(tok[2:-2])
            r.bold = True
        elif tok.startswith("*") and tok.endswith("*"):
            r = p.add_run(tok[1:-1])
            r.italic = True
        else:
            p.add_run(tok)


def init_doc():
    doc = Document()
    for section in doc.sections:
        section.top_margin = Inches(1.0)
        section.bottom_margin = Inches(1.0)
        section.left_margin = Inches(1.0)
        section.right_margin = Inches(1.0)
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(11)
    style.paragraph_format.line_spacing = 1.5
    style.paragraph_format.space_after = Pt(5)
    return doc


def build_manuscript_docx():
    doc = init_doc()
    lines = MD_PATH.read_text(encoding="utf-8").splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        if not line or line == "---":
            i += 1
            continue
        if line.startswith("# "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            add_clean_runs(p, line[2:])
            for r in p.runs:
                r.bold = True
                r.font.size = Pt(15)
                r.font.color.rgb = RGBColor(0x11, 0x22, 0x44)
            i += 1
        elif line.startswith("## "):
            h = doc.add_heading(line[3:], level=1)
            for r in h.runs:
                r.font.name = "Times New Roman"
                r.font.color.rgb = RGBColor(0x11, 0x22, 0x44)
            i += 1
        elif line.startswith("### "):
            h = doc.add_heading(line[4:], level=2)
            for r in h.runs:
                r.font.name = "Times New Roman"
                r.font.size = Pt(12)
            i += 1
        elif line.startswith("|"):
            tbl_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i].strip())
                i += 1
            rows = []
            for tl in tbl_lines:
                cells = [c.strip() for c in tl.strip("|").split("|")]
                if all(set(c) <= {"-", ":", " "} for c in cells):
                    continue
                rows.append(cells)
            if rows:
                t = doc.add_table(rows=len(rows), cols=len(rows[0]))
                t.style = "Table Grid"
                for r_idx, r_cells in enumerate(rows):
                    for c_idx, val in enumerate(r_cells):
                        cell_p = t.cell(r_idx, c_idx).paragraphs[0]
                        cell_p.paragraph_format.space_after = Pt(2)
                        cell_p.paragraph_format.line_spacing = 1.15
                        add_clean_runs(cell_p, val)
                        for run in cell_p.runs:
                            run.font.size = Pt(8.5)
                            if r_idx == 0:
                                run.bold = True
                doc.add_paragraph()
        elif line.startswith("- ") or re.match(r"^\d+\.\s+", line):
            p = doc.add_paragraph(style="List Bullet" if line.startswith("- ") else "List Number")
            content = re.sub(r"^(-\s+|\d+\.\s+)", "", line)
            add_clean_runs(p, content)
            i += 1
        else:
            p = doc.add_paragraph()
            add_clean_runs(p, line)
            i += 1

    out_docx = OUT_DIR / "Manuscript_Physiologia_Plantarum_v3_Resource.docx"
    doc.save(out_docx)
    print(f"Wrote {out_docx}")
    return out_docx


def build_highlights_docx():
    doc = init_doc()
    h = doc.add_heading("Article Highlights", level=1)
    for r in h.runs:
        r.font.name = "Times New Roman"
    bullets = [
        "An open, study-grouped benchmark of 18 Arabidopsis thaliana Col-0 drought and drought-mimic RNA-seq contrasts (16 study groups, 134 samples) paired with the reusable drought-audit v2.1.0 Python package.",
        "Primary-file verification and significance-gated polarity auditing (CMPAS) identified an inverted public GEO cohort (GSE134945); flipping its labels restored leave-one-study-out ROC-AUC to 1.000 across all six discovery studies.",
        "Unconfounded 2×2 leakage decomposition showed sample-level random partitioning (+0.10 to +0.18 ROC-AUC) is the dominant source of optimism, whereas pre-screening inflation is strongly model-dependent.",
        "Genome-wide cross-paradigm comparisons quantitatively show exogenous ABA explains substantial but incomplete soil-drought variance (r = 0.578), whereas commonly pooled mannitol assays diverge sharply (r = 0.338) and acute 60-min NaCl acts as an osmotic-phase mimic (r = 0.513).",
        "On held-out soil cohorts, untuned canonical markers showed no external ranking deficit relative to de novo sparse ML and recovered from fixed-threshold miscalibration via label-free median logit centering.",
    ]
    for b in bullets:
        doc.add_paragraph(b, style="List Bullet")
    out = OUT_DIR / "Article_Highlights_PPL_v3.docx"
    doc.save(out)
    print(f"Wrote {out}")


def build_cover_letter():
    text = """Date: December 2, 2026
To: Editors-in-Chief and Section Editors (Computational biology and data-driven resources), Physiologia Plantarum
From: Qichen Tang, School of Life Sciences, Jiangsu Normal University, Xuzhou 221116, Jiangsu, China (ORCID: 0009-0001-3478-518X; tangqichen2007@gmail.com)

Dear Editors,

I am pleased to submit our Resource Article, "Cross-Study Auditing, Polarity Diagnostics, and Leakage Benchmarking in Arabidopsis Drought Transcriptomics," for consideration in the Computational biology and data-driven resources section of Physiologia Plantarum (traditional subscription publishing track).

This manuscript is formatted specifically as a Resource Article (four 178-mm Arial vector figures submitted separately, three main tables, structured Resource abstract, FAIR compliance statement, and open Python package). Building on recent community calls for standardization in plant drought transcriptomics (Juenger and Verslues, 2023; VanBuren et al., 2026), we deliver an end-to-end, study-grouped benchmark of 18 count-table-audited wild-type Col-0 contrasts (16 study groups, 134 samples, including two held-out 2025-2026 soil cohorts) together with drought-audit v2.1.0 and a Minimum Reporting Checklist:

1. Repository Polarity Diagnostics and Remediation (CMPAS): Primary-file inspection of NCBI GEO GSE134945_readcount.xlsx and significance-gated CMPAS identified an inverted public soil-drought deposition (7/8 canonical drought markers downregulated in drought vs. control columns). Flipping its labels restored fixed-k=100 LOSO ROC-AUC to 1.000 across all six discovery studies (paired 5-study AUC rising from 0.932 to 1.000), illustrating that polarity auditing triggers verification and remediation rather than mere data exclusion.
2. Small-k Meta-Analysis Power Ceiling: On a unified 15,458-gene universe at k <= 6, we show that zero Knapp-Hartung BH hits reflect an algebraic minimum detectable effect ceiling (|t| >= 36.9 at df = 4) and that REML underdispersion violates Smyth (2004) empirical Bayes moderation assumptions, motivating transparent hypothesis-generating candidate reporting.
3. Component-Wise Leakage Audit and Calibration Diagnostics: An unconfounded 2x2 factorial audit (with an unsupervised variance control and 200 permutations, exact p = 0.005 on five concordant studies) shows that sample-level random partitioning (+0.10 to +0.18 ROC-AUC) drives most apparent optimism, whereas pre-screening is model-dependent. On held-out soil cohorts, untuned canonical markers showed no external ranking deficit relative to sparse ML, tolerated 20% missing-gene dropout in a strictly inductive 23,485-gene universe, and recovered from p = 0.5 miscalibration via label-free median logit centering.
4. Physiological Takeaways: Cross-arm effect-size synthesis quantifies how exogenous ABA captures substantial but incomplete soil-drought variance (r = 0.578, slope = 1.090), why heterogeneous public mannitol cohorts diverge from soil drying (r = 0.338, slope = 0.300), and why acute 60-min 200 mM NaCl acts as an osmotic-phase mimic (r = 0.513).

Suggested Reviewers (4 independent experts with no conflicts of interest):
1. Prof. Paul E. Verslues (Institute of Plant and Microbial Biology, Academia Sinica) - expert in Arabidopsis drought water status and osmotic/soil paradigm physiology.
2. Prof. Robert VanBuren (Michigan State University) - expert in Arabidopsis drought transcriptomics meta-analysis and community standardization.
3. Prof. Dirk Inzé (VIB-UGent Center for Plant Systems Biology) - expert in Arabidopsis mild/severe osmotic and drought dose-response transcriptomics.
4. Prof. Thomas E. Juenger (University of Texas at Austin) - expert in plant drought physiology and water-status standardization.

This manuscript is original, has not been published elsewhere, and is not under consideration by any other journal. The author declares no competing financial or non-financial interests.

Sincerely,
Qichen Tang
School of Life Sciences, Jiangsu Normal University
Xuzhou 221116, Jiangsu, China
Email: tangqichen2007@gmail.com | ORCID: 0009-0001-3478-518X
"""
    (OUT_DIR / "Cover_Letter_PPL_v3.md").write_text(text, encoding="utf-8")
    doc = init_doc()
    for para in text.strip().split("\n\n"):
        doc.add_paragraph(para)
    doc.save(OUT_DIR / "Cover_Letter_PPL_v3.docx")
    print(f"Wrote Cover_Letter_PPL_v3.docx & .md")


def build_supp_xlsx():
    out_xlsx = OUT_DIR / "Supplementary_Tables_v3.xlsx"
    # Table S0: Reconciliation of the 4 gene universes & 2 L0 audit protocols
    s0 = pd.DataFrame([
        {"Universe / Protocol": "15,458 AGIs (Unified Soil Meta)", "Construction": "Intersection of k>=4 eligible genes across Soil6_AsIs, Soil5_Excluded, and Soil6_Flipped134945", "Used In": "Table 2A, Table S2, unified meta comparison & KH MDES"},
        {"Universe / Protocol": "16,765 AGIs (Original Soil6 Meta)", "Construction": "Genes present in k>=4 of the 6 soil_discovery PyDESeq2 tables", "Used In": "Original 110 exploratory Wald candidates, g:Profiler ORA, Table S10"},
        {"Universe / Protocol": "20,226 AGIs (18-Contrast Common)", "Construction": "Label-free intersection of all 18 audited count tables", "Used In": "Primary L0-L3 leakage audit, cross-paradigm transfer, Table 2B, Table 3"},
        {"Universe / Protocol": "23,485 AGIs (Strictly Inductive Soil6)", "Construction": "Intersection of ONLY the 6 soil_discovery count tables (zero-fill absent genes at test time)", "Used In": "Inductive external test & 5/10/20% missing-gene dropout (Fig 4B, Table S8)"},
        {"Universe / Protocol": "Protocol A (Primary 2x2 Factorial)", "Construction": "Inner GroupKFold tuned k in {50,200,500}, C in {0.1,0.5,2,10} on 20,226 genes; L1_LogReg L0 = 0.774 / 0.667", "Used In": "Table S3 (L1_LogReg, RandomForest, XGBoost)"},
        {"Universe / Protocol": "Protocol B (Unconfounded Fixed-k=100)", "Construction": "Fixed k=100, C=0.5 identical across L0, L1_Unsup_Var100, L1_Sup, L2, L3, 200-perm; L1_LogReg L0 = 0.777 / 0.611", "Used In": "Table 2B, Figure 3, Tables S4-S5"},
    ])
    v3_dir = ROOT / "results/v3_ppl_remediation"
    v2_dir = ROOT / "results/v2_experiments"
    rev_dir = ROOT / "results/revision_audit"
    sheets = [
        ("S0_Universes_Protocols", s0),
        ("S1_CMPAS_v3_SigGated", v3_dir / "cmpas_v3_sig_gated.tsv"),
        ("S2_Soil5_Unified_Cands", v3_dir / "S2_Soil5_Unified_Wald_Candidates.tsv"),
        ("S3_Factorial_Leakage", rev_dir / "factorial_leakage_decomposition.tsv"),
        ("S4_FixedK100_Leakage", rev_dir / "unconfounded_fixed_k100_leakage.tsv"),
        ("S5_200Perm_Null", v2_dir / "empirical_null_200perm_fixed_k100.tsv"),
        ("S6_Continuous_CDRI", v2_dir / "continuous_dsi_all18_contrasts.tsv"),
        ("S7_Provenance_Calib", rev_dir / "provenance_tissue_calibration_sensitivity.tsv"),
        ("S8_Inductive_Dropout", v2_dir / "inductive_universe_and_dropout.tsv"),
        ("S9_LF_GeneZ_Calib", v2_dir / "labelfree_gene_zscore_calibration.tsv"),
        ("S10_NonCirc_Rep", rev_dir / "non_circular_candidate_replication.tsv"),
        ("S11_LOMO_Transfer", rev_dir / "leave_one_mimic_out_transfer.tsv"),
        ("S12_ExactCI_PairedLOSO", v3_dir / "a6_nondegenerate_auc_cis.tsv"),
    ]
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        for name, src in sheets:
            df = src if isinstance(src, pd.DataFrame) else pd.read_csv(src, sep="\t")
            df.to_excel(writer, sheet_name=name[:31], index=False)
    print(f"Wrote {out_xlsx}")


def main():
    docx_path = build_manuscript_docx()
    build_highlights_docx()
    build_cover_letter()
    build_supp_xlsx()

    # Automated Markup & Word Count QA on the built DOCX!
    doc = Document(docx_path)
    all_text = "\n".join([p.text for p in doc.paragraphs] +
                         [c.text for t in doc.tables for r in t.rows for c in r.cells])
    print("\n=== AUTOMATED DOCX MARKUP QA ===")
    print("Backticks (`):", all_text.count("`"))
    print("Backslashes (\\):", all_text.count("\\"))
    print("Dollar signs ($):", all_text.count("$"))
    print("Stray asterisks (*):", all_text.count("*"))
    print("Embedded pictures in DOCX:", len(doc.inline_shapes))
    print("Main tables in DOCX:", len(doc.tables))

    # Abstract word count
    md = MD_PATH.read_text(encoding="utf-8")
    m = re.search(r"## Abstract\s+(.*?)\s+\*\*Keywords\*\*", md, re.S)
    abs_clean = re.sub(r"\*\*[^*]+\*\*:", "", m.group(1))
    print("Abstract word count (incl. subheaders):", len(m.group(1).split()))
    print("Abstract word count (body only):", len(abs_clean.split()))


if __name__ == "__main__":
    main()
