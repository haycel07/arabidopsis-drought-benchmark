#!/usr/bin/env python3
"""
T01b: Curate studies.tsv from raw GEO hits, deduplicate SuperSeries/SubSeries,
apply explicit T01 screening rules (before T02 sample-level GSM/SRR verification),
and inspect VanBuren et al. (2026) ML notebook preprocessing for accurate review.
"""

from __future__ import annotations

import json
import pathlib
import pandas as pd

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW_PATH = PROJECT_ROOT / "metadata" / "studies_candidates_raw.tsv"
OUT_STUDIES = PROJECT_ROOT / "metadata" / "studies.tsv"
OUT_EXCLUSIONS = PROJECT_ROOT / "metadata" / "t01_exclusion_log.tsv"
VB_NB_PATH = pathlib.Path(
    "cache/cache/vanburen_2026/Arabidopsis_machine_learning.ipynb"
)

# Explicit, auditable T01 curation decisions grounded in verified GEO titles/summaries.
# NOTE: "advance_to_T02" means eligible for T02 sample-level GSM/SRR audit — NOT yet included in analysis.
EXPLICIT_DECISIONS: dict[str, tuple[str, str, str]] = {
    # (t01_decision, assigned_arm_provisional, rationale)
    # --- Authentic Soil Drought candidates (bulk RNA-seq) ---
    "GSE273926": ("advance_to_T02", "soil_drought", "Companion bulk RNA-seq of young leaf mild drought (PMID 40033544; shares study with scRNA GSE273033, keep bulk only for main analysis; post-2023 not in VanBuren)"),
    "GSE222529": ("advance_to_T02", "soil_drought", "Leaf drought x eCO2 RNA-seq (2025/12; extract ambient CO2 drought vs control only; not in VanBuren)"),
    "GSE289042": ("advance_to_T02", "soil_drought", "Drought & recovery bulk RNA-seq (2025/07; check overlap with GSE220276/SuperSeries GSE220278 in T02; pre-recovery samples only)"),
    "GSE220276": ("advance_to_T02", "soil_drought", "Drought recovery bulk RNA-seq time-course (2025/07, n=114; verify relationship with GSE289042/GSE220278 in T02)"),
    "GSE248433": ("advance_to_T02", "soil_drought", "Drought +/- 1-butanol RNA-seq (2026/11, n=84; extract untreated control vs drought; not in VanBuren)"),
    "GSE269025": ("advance_to_T02", "soil_drought", "Drought resilience RNA-seq (2026/11, n=42; extract non-pathogen WT control vs drought; verify overlap with GSE269234)"),
    "GSE230876": ("advance_to_T02", "soil_drought", "WT Col-0 vs atg5 water deprivation RNA-seq (2025/04, PMID 42249963, n=12; extract WT only; not in VanBuren)"),
    "GSE292373": ("advance_to_T02", "soil_drought", "Guard cell & whole plant drought RNA-seq (2025/03, PMID 40374165, n=27; check whole-leaf WT control vs drought)"),
    "GSE286232": ("advance_to_T02", "soil_drought", "Shoots drought expansins RNA-seq (2025/01, PMID 39996115, n=24; extract WT control vs drought)"),
    "GSE270544": ("advance_to_T02", "soil_drought", "WT + PLC-OE drought RNA-seq (2024/07, n=46; extract WT control vs drought)"),
    "GSE206890": ("advance_to_T02", "soil_drought", "Mild drought & N deficit in 5 accessions (2024/05, PMID 38916908, n=119; extract Col-0 N-sufficient control vs mild drought)"),
    "GSE243365": ("advance_to_T02", "soil_drought", "m6A drought tolerance RNA-seq (2024/10, PMID 39462792, n=48; verify WT bulk RNA-seq vs m6A-seq samples)"),
    "GSE202931": ("advance_to_T02", "soil_drought", "Drought kinetics nuclear/organellar RNA-seq (2023/08, PMID 37528975, n=29; in VanBuren 2026)"),
    "GSE201379": ("advance_to_T02", "soil_drought", "Progressive drought +/- ethanol RNA-seq (2022/10, PMID 36003026, n=30; extract non-ethanol control vs drought; in VanBuren)"),
    "GSE196602": ("advance_to_T02", "soil_drought", "JAR1 rosette water withholding RNA-seq (2022/07, PMID 35864601, n=18; extract Col-0 WT only; in VanBuren)"),
    "GSE209584": ("advance_to_T02", "soil_drought", "GTL1 water-deficit leaf RNA-seq (2022/07, n=24; extract Col-0 WT only; in VanBuren)"),
    "GSE184355": ("advance_to_T02", "soil_drought", "SA190 hydropriming drought RNA-seq (2022/01, n=23; extract mock/non-inoculated control vs drought; in VanBuren)"),
    "GSE134945": ("advance_to_T02", "soil_drought", "MtPHD6 drought RNA-seq (2020/01, PMID 31842738, n=12; extract WT only; verify soil vs plate; in VanBuren)"),
    "GSE119382": ("advance_to_T02", "soil_drought", "BRL3 severe drought root RNA-seq (2018/09, PMID 30409967, n=11; root tissue sensitivity arm; extract WT)"),
    "GSE93979": ("advance_to_T02", "soil_drought", "ZAT18 drought leaf RNA-seq (2017/06, PMID 28586434, n=8; check WT replicate count >=3 vs 2; in VanBuren)"),
    "GSE48235": ("advance_to_T02", "soil_drought", "Dehydration/water withdrawal memory RNA-seq (2014/01, PMID 24377444, n=6; check replicates & stress method; in VanBuren)"),
    "GSE287933": ("advance_to_T02", "soil_drought", "Drought & thermomorphogenesis RNA-seq (2025/07, n=12; verify soil drought vs PEG in T02)"),
    "GSE221658": ("advance_to_T02", "soil_drought", "WRKY-PHD stress RNA-seq (2023/07, PMID 37565504, n=15; verify WT drought contrast in T02)"),

    # --- In Vitro Osmotic / ABA Mimic candidates (bulk RNA-seq) ---
    "GSE339443": ("advance_to_T02", "osmotic_mimic_mannitol", "WT seedlings 250 mM D-mannitol 7d (2026/08, n=6, 3 vs 3; clean mimic study)"),
    "GSE60870": ("advance_to_T02", "osmotic_mimic_mannitol", "Proliferating leaf 25 mM mannitol in vitro (n=12; leaf tissue mimic!)"),
    "GSE306047": ("advance_to_T02", "osmotic_mimic_mannitol", "Imbibed vs 12h mannitol seeds Col-0 (2025/09, PMID 41204113, n=12; seed tissue note)"),
    "GSE326317": ("advance_to_T02", "aba_mimic", "GPL/HOS15/HDA6 ABA signaling & drought RNA-seq (2026/05, PMID 41935950, n=12; check WT ABA vs soil)"),
    "GSE236189": ("advance_to_T02", "aba_mimic", "HDA9 ABA signaling RNA-seq (2026/08, n=12; extract WT mock vs ABA)"),
    "GSE181083": ("advance_to_T02", "aba_mimic", "GI ABA transcriptional response RNA-seq (2022/07, PMID 35859344, n=48; extract WT mock vs ABA)"),
    "GSE135607": ("advance_to_T02", "aba_mimic", "CDK8 ABA signaling & drought RNA-seq (2021/10, PMID 32619295, n=12; check WT ABA/drought)"),
    "GSE157435": ("advance_to_T02", "osmotic_and_aba_mimic", "bon123 ABA and osmotic stress RNA-seq (2020/09, PMID 33035480, n=18; extract WT ABA & osmotic)"),
    "GSE114379": ("advance_to_T02", "osmotic_and_aba_mimic", "pyl mutant ABA and osmotic stress RNA-seq (2018/05, PMID 29898403, n=18; extract WT ABA & osmotic)"),
    "GSE80565": ("advance_to_T02", "aba_mimic", "ABA-responsive transcription factor RNA-seq time course (2017/02, PMID 27811239, n=28; classic ABA dataset)"),
    "GSE75933": ("advance_to_T02", "osmotic_mimic_peg", "Low water potential (PEG-infused agar) WT & mutants (2016/08, PMID 27512016, n=9; classic PEG mimic)"),
    "GSE213934": ("advance_to_T02", "osmotic_mimic", "SEUSS hyperosmotic stress RNA-seq (2022/10, PMID 36376475, n=16; extract WT control vs hyperosmotic)"),
    "GSE225062": ("advance_to_T02", "aba_mimic", "AtBRO1 ABA/abiotic stress RNA-seq (2023/04, PMID 37251780, n=18; extract WT control vs ABA/stress)"),
    "GSE152456": ("advance_to_T02", "osmotic_mimic_peg", "PEG osmotic shock shoots & roots (2021/05, PMID 33793947, n=36; part of SuperSeries GSE152462; check MARSeq 3'-end bias)"),
    "GSE229217": ("advance_to_T02", "osmotic_and_salt_challenge", "Root osmotic/salt stress RNA-seq (2023/12, PMID 37834024, n=12; osmotic & salt challenge)"),
    "GSE328143": ("advance_to_T02", "osmotic_mimic", "DELLA Arabidopsis & rice roots under water limitation (2026/10, n=24; extract Arabidopsis WT subset)"),
    "GSE128946": ("advance_to_T02", "mixed_check_T02", "TINY BR/drought RNA-seq (2019/03, PMID 31126980, n=9; verify WT soil vs dehydration/ABA)"),
    "GSE74864": ("advance_to_T02", "dehydration_mimic", "Dehydration stress 3'UTR APA RNA-seq (2017/04, PMID 28522613, n=15; rapid air dehydration mimic)"),

    # --- Non-Drought Stress Challenge candidates ---
    "GSE146206": ("advance_to_T02", "multi_stress_challenge", "Same-study drought + heat + salinity RNA-seq (2020/05, PMID 32442250, n=24; gold-standard specificity challenge!)"),
    "GSE127819": ("advance_to_T02", "non_drought_cold_challenge", "Cold stress RNA-seq (2019/03, PMID 31354770, n=18; extract WT control vs cold)"),

    # --- Auxiliary (Non-primary platform or scRNA) ---
    "GSE273033": ("auxiliary_only", "scrna_auxiliary", "scRNA-seq companion to GSE273926 (PMID 40033544); cellular localization auxiliary only, NOT independent validation"),
    "GSE290214": ("auxiliary_only", "scrna_auxiliary", "snRNA-seq leaf aging & drought atlas (2025/02); auxiliary only"),
    "GSE198394": ("auxiliary_only", "scrna_auxiliary", "Root scRNA-seq (2022/03); auxiliary only"),
    "GSE65046": ("auxiliary_only", "microarray_auxiliary", "Microarray temporal drought + physiology (PMID 26842464, n=108); platform-separated directional validation only"),
    "GSE24177": ("auxiliary_only", "microarray_auxiliary", "ATH1 microarray moderate drought (PMID 20807999, n=12); auxiliary only"),

    # --- Explicit Exclusions in T01 (Duplicates, SuperSeries, Off-topic, Insufficient N) ---
    "GSE220278": ("exclude_T01", "excluded_superseries", "SuperSeries container for GSE220276/GSE289042; exclude container to prevent duplication"),
    "GSE152462": ("exclude_T01", "excluded_superseries", "SuperSeries container for GSE152456-GSE152459 (PMID 33793947); exclude container to prevent duplication"),
    "GSE152457": ("exclude_T01", "excluded_duplicate_study", "SubSeries of GSE152462 (same study PMID 33793947 as GSE152456); keep single study_id grouping"),
    "GSE152458": ("exclude_T01", "excluded_duplicate_study", "SubSeries of GSE152462 (same study PMID 33793947 as GSE152456); keep single study_id grouping"),
    "GSE152459": ("exclude_T01", "excluded_duplicate_study", "SubSeries of GSE152462 (same study PMID 33793947 as GSE152456); keep single study_id grouping"),
    "GSE269234": ("exclude_T01", "excluded_duplicate_or_pathogen", "Companion Verticillium pathogen infection series to GSE269025; exclude biotic-confounded series"),
    "GSE80567": ("exclude_T01", "excluded_duplicate_study", "Companion DIG series from same publication PMID 27811239 as GSE80565; avoid duplicate study counting"),
    "GSE152163": ("exclude_T01", "excluded_low_replicates", "Only n=4 total samples across WT/OX/KO (insufficient biological replicates per group)"),
    "GSE108610": ("exclude_T01", "excluded_low_replicates", "Summary explicitly states only 2 biological replicates for WT (below >=3 primary threshold; note for sensitivity only)"),
    "GSE34984": ("exclude_T01", "excluded_off_topic_low_n", "n=2 samples, PIP1;2 mutant vs WT without drought treatment"),
    "GSE234377": ("exclude_T01", "excluded_off_topic", "Nitrogen starvation only, no drought treatment"),
    "GSE139595": ("exclude_T01", "excluded_off_topic", "Melatonin root growth study, no drought treatment"),
    "GSE152813": ("exclude_T01", "excluded_off_topic", "Melatonin/IAA 72h root growth study, no drought treatment"),
    "GSE167524": ("exclude_T01", "excluded_off_topic", "Melatonin/IAA 7d root growth study, no drought treatment"),
    "GSE161366": ("exclude_T01", "excluded_off_topic", "Sperm histone H2B.8 chromatin phase separation, not drought"),
    "GSE180839": ("exclude_T01", "excluded_off_topic", "Aluminum toxicity study, not drought"),
    "GSE87329": ("exclude_T01", "excluded_off_topic", "Photorespiration/CO2 study, not drought"),
    "GSE196667": ("exclude_T01", "excluded_off_topic", "Endosperm cellularization failure (developmental), not drought treatment"),
    "GSE222562": ("exclude_T01", "excluded_off_topic", "ERDL6 fructose signaling study, not drought"),
    "GSE152166": ("exclude_T01", "excluded_off_topic", "Quant-Seq HRE1/AtRH17 overexpression without confirmed WT drought contrast"),
    "GSE275988": ("exclude_T01", "excluded_off_topic", "HDA19 complex subunit study (n=6), check if mutant-only without drought contrast"),
    "GSE319128": ("exclude_T01", "excluded_low_n_check", "n=6 total samples (mutant study, likely insufficient WT drought replicates)"),
    "GSE266158": ("exclude_T01", "excluded_mutant_background", "T-DNA screen in atrzf1 mutant background (non-WT)"),
    "GSE208223": ("exclude_T01", "excluded_off_topic", "Titanium nanoparticle treatment study"),
    "GSE182929": ("exclude_T01", "excluded_off_topic_check", "Chaperone DJC31/DJC62 mutant study; verify only if needed"),
    "GSE120709": ("exclude_T01", "excluded_noncoding_mixed", "lncRNA/NAT profiling across mixed stresses (cold/MAF4 focus)"),
    "GSE70491": ("exclude_T01", "excluded_low_replicates", "Only n=6 total samples across LSM1-7 mutant and stresses"),
    "GSE124340": ("exclude_T01", "excluded_circrna_protocol", "Ribo-depleted circRNA library protocol (non-standard mRNA-seq)"),
    "GSE69510": ("exclude_T01", "excluded_3prime_mace", "MACE 3'-cDNA ends protocol (non-standard full-length RNA-seq)"),
    "GSE43560": ("exclude_T01", "excluded_non_col0_hybrid", "F1 Col-0 x Cvi-0 hybrids (violates Col-0 wild-type primary scope)"),
    "GSE62602": ("exclude_T01", "excluded_transgenic_only", "Coffee CAHB12 transgenic Arabidopsis, n=8 total samples"),
}


def inspect_vanburen_notebook() -> dict:
    nb = json.loads(VB_NB_PATH.read_text(encoding="utf-8"))
    summary = {
        "n_cells": len(nb.get("cells", [])),
        "mentions_combat": False,
        "mentions_random_train_test_split": False,
        "mentions_leave_one_experiment_out": False,
        "mentions_standard_scaler": False,
        "cell_previews": [],
    }
    for i, cell in enumerate(nb.get("cells", [])):
        src = "".join(cell.get("source", []))
        low = src.lower()
        if "combat" in low:
            summary["mentions_combat"] = True
        if "train_test_split" in src:
            summary["mentions_random_train_test_split"] = True
        if "for exp_id in experiment_ids" in src or "unique_experiment_types" in src:
            summary["mentions_leave_one_experiment_out"] = True
        if "StandardScaler" in src:
            summary["mentions_standard_scaler"] = True
        if i < 16 and src.strip():
            summary["cell_previews"].append({"cell": i, "type": cell.get("cell_type"), "head": src[:260]})
    return summary


def main() -> None:
    df = pd.read_csv(RAW_PATH, sep="\t", dtype=str)
    curated_rows = []
    excl_rows = []

    for _, r in df.iterrows():
        gse = r["gse"]
        dec, arm, rationale = EXPLICIT_DECISIONS.get(
            gse, ("exclude_T01", "excluded_unclassified", "Not prioritized in T01; retain in raw log")
        )
        rec = r.to_dict()
        rec["t01_decision"] = dec
        rec["assigned_arm_provisional"] = arm
        rec["t01_rationale"] = rationale
        if dec in ("advance_to_T02", "auxiliary_only"):
            curated_rows.append(rec)
        else:
            excl_rows.append(
                {
                    "gse": gse,
                    "bioproject": r["bioproject"],
                    "pdat": r["pdat"],
                    "n_samples_total": r["n_samples_total"],
                    "stage": "T01",
                    "exclude_category": arm,
                    "exclude_reason": rationale,
                    "title": r["title"],
                }
            )

    cur_df = pd.DataFrame(curated_rows).sort_values(
        by=["t01_decision", "assigned_arm_provisional", "pdat", "gse"],
        ascending=[True, True, False, True],
    )
    excl_df = pd.DataFrame(excl_rows).sort_values(by=["exclude_category", "gse"])

    cur_df.to_csv(OUT_STUDIES, sep="\t", index=False)
    excl_df.to_csv(OUT_EXCLUSIONS, sep="\t", index=False)

    vb_info = inspect_vanburen_notebook()
    print("=== T01 CURATION COUNTS ===")
    print("Total raw GSEs:", len(df))
    print("Retained in studies.tsv (advance_to_T02 + auxiliary_only):", len(cur_df))
    print(cur_df.groupby(["t01_decision", "assigned_arm_provisional"]).size().to_string())
    print("\nExcluded in T01:", len(excl_df))
    print(excl_df["exclude_category"].value_counts().to_string())
    print("\n=== VANBUREN ML NOTEBOOK AUDIT ===")
    for k, v in vb_info.items():
        if k != "cell_previews":
            print(f"  {k}: {v}")
    print("\nFirst 8 code/md cells of VanBuren ML notebook:")
    for cp in vb_info["cell_previews"][:8]:
        print(f"--- Cell {cp['cell']} ({cp['type']}) ---")
        print(cp["head"])


if __name__ == "__main__":
    main()
