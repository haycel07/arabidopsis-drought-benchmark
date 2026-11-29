# Cross-Study Transferability and Data Leakage in *Arabidopsis thaliana* Drought Transcriptomics

Reproducible Python pipeline accompanying the manuscript:

> **Cross-Study Transferability and Data Leakage in *Arabidopsis thaliana* Drought Transcriptomics: Soil Water Deficit Versus Osmotic and ABA Mimics**  
> Qichen Tang (School of Life Sciences, Jiangsu Normal University, Xuzhou 221116, Jiangsu, China; ORCID: https://orcid.org/0009-0001-3478-518X)

## Repository Structure

- `scripts/01_search_metadata.py` – `02b_freeze_cohort.py`: NCBI GEO/ENA metadata retrieval, union-find study grouping (`study_group_id`), and cohort freezing (18 contrasts, 16 independent study groups, 134 wild-type Col-0 samples).
- `scripts/03_build_counts_and_qc.py`: Integer raw-count verification, TAIR10 AGI harmonization (20,226 common genes), and within-sample `log2(CPM+1)` / percentile `rank` matrix generation.
- `scripts/04_deseq2_meta.py`: Within-study unshrunk `PyDESeq2` modeling, exact Helmert REML random-effects meta-analysis (reporting both Wald `z` and unmodified Knapp–Hartung `t_{k-1}`), 6-fold LOSO sensitivity, and cross-paradigm concordance.
- `scripts/05_ml_audit_and_transfer.py` & `06_external_and_challenge.py`: Nested study-level LOSO (`L0`) vs leakage protocols (`L1`–`L3`), 20× within-study label permutations, bidirectional cross-paradigm transfer, held-out 2025–2026 external soil validation (`GSE222529`, `GSE248433`), and non-drought salt/heat specificity challenges (`GSE339580`, `GSE311803`).
- `scripts/07_enrichment_and_candidates.py` & `08_figures_and_tables.py`: Custom-background `g:Profiler` ORA (16,765 soil AGIs), 115-gene evidence tiering (`Tier A/B/C`), and programmatic generation of Figures 1–6 and Tables 1–3.
- `metadata/`: Curated study, sample, and contrast tables for all 16 included NCBI GEO series.
- `tables/`: Frozen main summary TSV tables corresponding to Tables 1–3.

## Installation & Usage

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Run stages sequentially from the repository root (`python scripts/01_search_metadata.py` through `python scripts/08_figures_and_tables.py`). All 16 raw RNA-seq series are publicly hosted at NCBI GEO/SRA (`GSE134945`, `GSE181083`, `GSE196602`, `GSE201379`, `GSE206890`, `GSE220276`, `GSE222529`, `GSE248433`, `GSE135607`, `GSE225062`, `GSE236189`, `GSE60870`, `GSE306047`, `GSE339443`, `GSE339580`, `GSE311803`).

## License

MIT License.
