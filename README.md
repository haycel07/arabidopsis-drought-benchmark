# ABA Is Not Soil Drought: Promoter Motif Divergence of Soil-Exclusive Defense Suppression, Polarity Tipping Points, and Contrastive Ordinal Rulers in *Arabidopsis thaliana* (`drought-audit` v2.5.0)

**Author:** Qichen Tang (ORCID: 0009-0001-3478-518X)  
**Target Journal:** *Physiologia Plantarum* — Resource Article (*Computational biology and data-driven resources*, traditional subscription zero-APC route)  
**Code License:** MIT (`LICENSE`) | **Data / Tables License:** CC BY 4.0 (`LICENSE_DATA.md`)  
**Repository:** `https://github.com/haycel07/arabidopsis-drought-benchmark` (release tag `v2.5.0`; Zenodo persistent DOI to be minted upon GitHub release upload and inserted into `CITATION.cff`)

## Requirements & Pinned Environment
- **Python >= 3.11** (verified on Python 3.14; pinned dependencies in `requirements.txt`).
- Install dependencies and the reusable `drought-audit` v2.5.0 package:
```bash
pip install -r requirements.txt
pip install -e .
```

## 1. Unit Tests & CLI Verification (`drought-audit` v2.5.0)
Run all **11 automated unit tests** covering the full 14-function API grouping (significance-gated `CMPAS`, Tier-2 non-canonical polarity audit, Modified Knapp–Hartung / PI95, `CDRI`/`cCDRI`, study-balanced `k-TSP`, `contrastive_reo_select`, `score_portable_reo5`, `score_soil_reo5`, `get_reo_insilico_primers`, `inductive_log2cpm`, `LF-MedCal`, plus v2.5.0 `scan_nonoverlapping_promoter_motifs`, `within_module_tf_wiring_test`, and `evaluate_cross_design_severity_ratio`):
```bash
python -m pytest tests/test_v2_audit.py -q
```

CLI commands:
```bash
drought-audit polarity-check results/deg/GSE134945_deseq2.tsv   # -> INVERTED_POLARITY
drought-audit polarity-check results/deg/GSE248433_deseq2.tsv   # -> INCONCLUSIVE
drought-audit polarity-check results/deg/GSE60870_deseq2.tsv    # -> INCONCLUSIVE
drought-audit modified-kh results/meta/meta_soil_discovery.tsv --out modified_kh.tsv
drought-audit cdri unified_log2cpm.tsv --out cdri_scores.tsv
drought-audit calibrate predictions.tsv --prob-col probability --out calibrated.tsv
drought-audit reo5 unified_log2cpm.tsv --out reo5_scores.tsv
```

## 2. Reproducing All Five 165-mm 600-DPI Figures & 92-Sheet Workbook
All frozen intermediate outputs (`results/v5_5_swap_r2/` [24 TSVs], `results/v5_novelty/` [34 TSVs], `results/v4_novelty_audit/`, `results/v3_ppl_remediation/`, `results/v2_experiments/`, `results/revision_audit/`, `results/validation/`, `results/ml/`, and verification DEG tables) plus `tables/Supplementary_Tables_PPL.xlsx` (**92 worksheets, `S0`–`S16x`**) are bundled in this release.
- Regenerate all five 165.1-mm (≤ 166 mm *Physiologia Plantarum* double-column standard) 600-DPI vector figures (`Figure 1`–`Figure 5` PDF + PNG):
  ```bash
  python scripts/05_build_v5_5_figures.py
  ```
- Re-run the overlap-merged promoter architecture, direction-locked within-module TF/subfamily wiring, and cross-design time-matched disentanglement analyses:
  ```bash
  python scripts/01_e9a_promoter_cis_architecture_fixed.py
  python scripts/02_e9b_tf_subfamily_within_module_wiring.py
  python scripts/03_e9c_cross_design_tm3_disentanglement.py
  python scripts/06_build_v5_5_workbook.py
  ```

## 3. Directory Layout
- `config/` — `project_config.yaml.example` & frozen `split_manifest.tsv`
- `metadata/` — curated GEO sample (`samples.tsv`, 134 records), contrast (`contrasts.tsv`, 18 contrasts / 16 study groups), and series (`studies.tsv`) metadata
- `artifacts/` — frozen soil classifier (`frozen_model.joblib`, features, SHA-256 manifest)
- `results/` — frozen intermediate TSVs (`v5_5_swap_r2/` [24 TSVs], `v5_novelty/` [34 TSVs], `v4_novelty_audit/`, `v3_ppl_remediation/`, `v2_experiments/`, `revision_audit/`, `validation/`, `ml/`, `deg/`)
- `tables/` — `Supplementary_Tables_PPL.xlsx` (**92 worksheets, `S0`–`S16x`**)
- `src/drought_audit/` — installable `drought-audit` **v2.5.0** Python package & CLI
- `scripts/` — full pipeline (`01`–`34` + `01_e9a`–`06_build_v5_5_workbook`) + `ml_data.py` & `ml_models.py`
- `tests/` — automated unit test suite (`test_v2_audit.py`, **11/11 tests PASS**)
- `CITATION.cff`, `LICENSE`, `LICENSE_DATA.md`, `protocol.md`, `pyproject.toml`, `requirements.txt`
