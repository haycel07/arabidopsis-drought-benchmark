"""Build the v5.5 unified supplementary workbook.

Copies the frozen 68-sheet v5.3 workbook and appends the 24 Swap Round 2 result
tables as S16a-S16x (exact 1:1 with manuscript citations), then appends a complete
workbook index to the existing S0 sheet.  No local result paths are embedded.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

OPT = Path(r"F:\PPL_Submission_v3_2_Optimization")
R2 = OPT / "swap_r2"
RES = R2 / "results"
XLSX = R2 / "Supplementary_Tables_PPL.xlsx"

MAPPING = [
    ("S16a", "e9a_promoter_positional_bins.tsv",
     "E9a 100-bp positional bins with local-GC and log1p(copy-number) adjusted ORs"),
    ("S16b", "e9a_promoter_proximal_vs_distal.tsv",
     "E9a proximal fraction and nearest-site distance, raw and covariate-adjusted"),
    ("S16c", "e9a_promoter_intermotif_spacing.tsv",
     "E9a overlap-merged homotypic spacing with >=5 bp physical-gap simulation null"),
    ("S16d", "e9a_promoter_utr5_cds_exon1_vs_upstream.tsv",
     "E9a true five_prime_UTR and CDS-exon1 density versus upstream promoter"),
    ("S16e", "e9a_promoter_spatial_partitioning.tsv",
     "E9a Background-referenced within-gene ABRE-minus-W-box proximal partitioning"),
    ("S16f", "e9a_promoter_features_15346.tsv",
     "E9a gene-level overlap-merged promoter feature matrix (15,346 genes)"),
    ("S16g", "e9a_gc_copynumber_adjusted_models.tsv",
     "E9a tidy local-GC and copy-number adjusted model coefficients"),
    ("S16h", "e9b_tf_module_wiring.tsv",
     "E9b all TF x module wiring with LOO, permutation, matched-null and PC1 statistics"),
    ("S16i", "e9b_family_wiring_summary.tsv",
     "E9b family wiring summary including ABA_NT and family-eigengene permutations"),
    ("S16j", "e9b_cognate_specificity.tsv",
     "E9b cognate-versus-non-cognate paired specificity (ABA_NT explicitly included)"),
    ("S16k", "e9b_within_module_cis_stratification.tsv",
     "E9b direction-locked within-module cis-element-stratified wiring tests"),
    ("S16l", "e9b_subfamily_wiring.tsv",
     "E9b plant-physiology TF-subfamily wiring (Group-A bZIP, DREB1/CBF, DREB2, defense WRKY)"),
    ("S16m", "e9b_matched_null_calibration.tsv",
     "E9b matched-null calibration and genomic inflation by module"),
    ("S16n", "e9b_tf_subfamily_audit.tsv",
     "E9b curated TF-subfamily AGI verification against the TAIR10 GFF3 Name field"),
    ("S16o", "e9b_top_wiring_tfs.tsv",
     "E9b top module-wiring TFs (permutation FDR < 0.05 and positive specificity z)"),
    ("S16p", "e9c_time_confounded_module_definitions.tsv",
     "E9c TM3/TC2/V53 module definitions including the strict |ABA|<0.25 module"),
    ("S16q", "e9c_cross_design_generalization.tsv",
     "E9c cross-design module generalization against 1:5 expression-matched background"),
    ("S16r", "e9c_wbox_architecture_replication.tsv",
     "E9c architecture replication with BOTH Fisher and GC-adjusted FDR"),
    ("S16s", "e9c_module_paradigm_specificity.tsv",
     "E9c module paradigm specificity across all 18 contrasts and cohort classes"),
    ("S16t", "e9c_time_confounding_attenuation.tsv",
     "E9c time-confounding attenuation of inverse-variance-weighted effects"),
    ("S16u", "e9c_ordinal_ruler_time_matched.tsv",
     "E9c frozen REO-5 / Soil-REO-5 ruler evaluation labelled by design (in-sample)"),
    ("S16v", "e9c_tm3_trained_reo_external.tsv",
     "E9c TRUE out-of-sample TM3-Soil-REO-5 panel evaluation (pairs embedded)"),
    ("S16w", "e9c_gse248433_auc_reconciliation.tsv",
     "E9c GSE248433 discrete, hybrid and pure-continuous AUC reconciliation"),
    ("S16x", "e9c_severity_normalized_ratio.tsv",
     "E9c severity-normalized defense-to-core ratio with gene-bootstrap CIs"),
]


def main():
    print("=" * 78)
    print("Building v5.5 unified supplementary workbook")
    print("=" * 78)
    wb = load_workbook(XLSX)
    print("loaded sheets:", len(wb.sheetnames))

    # Drop any prior S16 sheets so reruns are deterministic.
    for name in list(wb.sheetnames):
        if name.startswith("S16"):
            del wb[name]

    header_font = Font(bold=True, color="FFFFFF")
    header_fill = PatternFill("solid", fgColor="1F4E79")
    for code, fname, desc in MAPPING:
        path = RES / fname
        if not path.exists():
            raise FileNotFoundError(path)
        df = pd.read_csv(path, sep="\t", low_memory=False)
        sheet_title = f"{code}_{fname.replace('.tsv', '')[:24]}"
        ws = wb.create_sheet(title=sheet_title)
        ws.append(list(df.columns))
        for c in range(1, len(df.columns) + 1):
            cell = ws.cell(row=1, column=c)
            cell.font = header_font
            cell.fill = header_fill
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        for row in df.itertuples(index=False, name=None):
            ws.append([None if (isinstance(v, float) and pd.isna(v)) else v for v in row])
        ws.freeze_panes = "A2"
        # sensible column widths (capped)
        for i, col in enumerate(df.columns, start=1):
            width = max(10, min(34, int(max(len(str(col)) + 2,
                                             df[col].astype(str).str.len().quantile(0.95) + 2))))
            ws.column_dimensions[get_column_letter(i)].width = width
        print(f"  {sheet_title}: {df.shape[0]} rows x {df.shape[1]} cols")

    # Append a complete workbook index to the existing S0 sheet.  Remove any
    # previous index block first so reruns stay deterministic (no duplicates).
    s0 = wb["S0_Universes_Protocols"]
    for row in range(1, s0.max_row + 1):
        if s0.cell(row=row, column=1).value == "Workbook Sheet Index":
            s0.delete_rows(row, s0.max_row - row + 1)
            break
    last = s0.max_row
    r = last + 2
    s0.cell(row=r, column=1, value="Workbook Sheet Index").font = Font(bold=True, size=12)
    r += 1
    s0.cell(row=r, column=1, value="This sheet lists every worksheet in the v5.5 workbook (S0-S16x).").font = Font(italic=True)
    r += 2
    headers = ["Sheet", "Title", "Rows", "Columns"]
    for j, h in enumerate(headers, start=1):
        cell = s0.cell(row=r, column=j, value=h)
        cell.font = header_font
        cell.fill = header_fill
    r += 1
    desc_map = {f"{code}_{fname.replace('.tsv', '')[:24]}": (code, fname, desc) for code, fname, desc in MAPPING}
    for name in wb.sheetnames:
        ws = wb[name]
        if name in desc_map:
            code, fname, desc = desc_map[name]
            title = f"{code} {desc}"
        elif name == "S0_Universes_Protocols":
            title = "Gene universes and analysis protocols"
        else:
            title = name.split("_", 1)[1].replace("_", " ") if "_" in name else name
        s0.cell(row=r, column=1, value=name)
        s0.cell(row=r, column=2, value=title)
        s0.cell(row=r, column=3, value=ws.max_row)
        s0.cell(row=r, column=4, value=ws.max_column)
        r += 1
    s0.column_dimensions["A"].width = 34
    s0.column_dimensions["B"].width = 86

    wb.save(XLSX)
    print(f"saved {XLSX} with {len(wb.sheetnames)} worksheets")
    assert len(wb.sheetnames) == 92, len(wb.sheetnames)
    assert all(any(n.startswith(code + "_") for n in wb.sheetnames) for code, _, _ in MAPPING)
    print("verified: 92 worksheets, S16a-S16x all present")


if __name__ == "__main__":
    main()
