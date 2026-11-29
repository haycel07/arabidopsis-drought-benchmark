#!/usr/bin/env python3
"""Freeze the protocol v1.2.1 cohort against the local GEO files and T02 audit."""

from datetime import datetime, timedelta, timezone
from hashlib import file_digest
from importlib import import_module
from pathlib import Path
import re
import tarfile
from typing import NamedTuple
from urllib.parse import urlsplit

import pandas as pd
import yaml


t03 = import_module("03_build_counts_and_qc")
ROOT = Path(__file__).resolve().parents[1]
FROZEN = "2026-11-27"
TIMEPOINTS = {"4": "ZT1", "5": "ZT8", "6": "ZT12", "7": "ZT16"}


class Contrast(NamedTuple):
    gse: str
    split: str
    paradigm: str
    tissue: str
    detail: str
    suffix: str
    control: str
    treated: str
    replicates: int = 3
    contrast_id: str | None = None


# Full-match selectors refer to literal source headers or archive sample labels.
# The expected group size is checked on both selectors before writing any tables.
COHORT = (
    Contrast("GSE134945", "soil_discovery", "soil_drought", "leaf",
             "WT drought vs control", "readcount.xlsx", r"CK_WT_[123]_count", r"Dr_WT_[123]_count"),
    Contrast("GSE181083", "soil_discovery", "soil_drought", "seedlings",
             "Drought vs normal watering blocked by ZT", "extended_countsUnique.csv.gz", r"COL[4-7]c[01]", r"COL[4-7]t[01]", 8),
    Contrast("GSE196602", "soil_discovery", "soil_drought", "rosette leaf",
             "14 days of water withholding", "RAW.tar", r"Col_C[123]", r"Col_D[456]"),
    Contrast("GSE201379", "soil_discovery", "soil_drought", "shoot",
             "5-day progressive drought vs day 0 without ethanol pretreatment", "raw_gene_counts_matrix.txt.gz", r"C_0D_[123]", r"C_5D_[123]"),
    Contrast("GSE206890", "soil_discovery", "soil_drought", "rosette",
             "Water deficit at sufficient nitrogen", "RNA_counts_raw.tsv.gz", r"Col-0_W\+N\+_P3ID3[34]_[a-f]", r"Col-0_W-N\+_P3ID3[34]_[a-f]", 6),
    Contrast("GSE220276", "soil_discovery", "soil_drought", "whole rosette",
             "Bulk1 vermiculite 30% SWC vs well-watered at time 0", "Bulk1_Raw_Counts.txt.gz", r"Bulk1_ww-0-[123]", r"Bulk1_D30-[123]"),
    Contrast("GSE222529", "soil_external", "soil_drought", "leaf",
             "40% SWC drought vs control at ambient CO2", "RAW.tar", r"Ambient_CO2_replicate[123]", r"Ambient_CO2_\+_Drought_stress_replicate[123]"),
    Contrast("GSE248433", "soil_external", "soil_drought", "shoot",
             "W3D6 shoot drought vs W3 shoot control", "lasy-seq_map_result_rawCounts_1-butanol.txt.gz", r"g(?:30[789]|31[012])", r"g(?:319|32[0-4])", 6),
    Contrast("GSE135607", "mimic_aba", "aba", "seedlings",
             "50 uM ABA for 3 h vs mock", "JKZ218_featureCounts_output.txt.gz", r"JKZ218_366[456]_WT_0h_r[123]\.bam", r"JKZ218_367[012]_WT_ABA_r[123]\.bam"),
    Contrast("GSE225062", "mimic_aba", "aba", "seedlings",
             "100 uM ABA for 4 h vs mock. RSEM expected_count rounded half up for integer counts.", "RAW.tar", r"WT-Mock-[123]", r"WT-ABA-04H-[123]"),
    Contrast("GSE236189", "mimic_aba", "aba", "seedlings",
             "ABA at 4 h vs untreated at 0 h", "Col0-hda9-RNA-seq.csv.gz", r"Col0-0h-[123]", r"Col0-4h-[123]"),
    Contrast("GSE60870", "mimic_mannitol", "mannitol", "first leaf pair",
             "25 mM mannitol vs control medium at 10 DAS", "non_normalized.txt.gz", r"SAMPLE [123]", r"SAMPLE [456]"),
    Contrast("GSE306047", "mimic_mannitol", "mannitol", "seeds",
             "300 mM mannitol for 12 h vs water imbibition", "allSample.count.xlsx", r"Col-ck_[123]", r"Col-M_[123]"),
    Contrast("GSE339443", "mimic_mannitol", "mannitol", "whole seedlings",
             "250 mM D-mannitol for 7 days vs basal medium", "Arabidopsis_WT_mannitol_raw_counts.tsv.gz", r"WT_Control_rep[123]", r"WT_Mannitol_rep[123]"),
    Contrast("GSE220276", "paired_plate_sensitivity", "plate_low_water", "leaf",
             "Bulk3 plate stress 25% vs well-watered at time 0", "Bulk3_RAW_Counts.txt.gz",
             r"Bulk3_W_0-[123]", r"Bulk3_D_25%-[123]", contrast_id="GSE220276_Bulk3"),
    Contrast("GSE339580", "challenge_non_drought", "salt", "NA",
             "200 mM NaCl vs MS control", "gene_count.txt.gz", r"WT-[123]-MS", r"WT-[123]-Na"),
    Contrast("GSE339580", "challenge_non_drought", "heat", "NA",
             "39 C vs 23 C", "gene_count.txt.gz", r"WT-[123]-23", r"WT-[123]-39"),
    Contrast("GSE311803", "challenge_non_drought", "heat", "root tip",
             "31 C vs 22 C at 1 day", "raw_counts.txt.gz", r"Sample_LGL25-CJ0[1-5]", r"Sample_LGL25-CJ(?:0[6-9]|10)", 5),
)

ARCHIVES = {
    "GSE196602": r"(GSM\d+)_(Col_[CD]\d)trimmedmapping-.*\.csv\.gz",
    "GSE222529": r"(GSM\d+)_(.*)\.txt\.gz",
    "GSE225062": r"(GSM\d+)_(.*)\.genes\.results\.txt\.gz",
}


def match_gsm(study: pd.DataFrame, gse: str, label: str, condition: str) -> str:
    """Find uniquely supported GSM mappings using the source's sample naming convention."""
    if study.empty or gse == "GSE60870":
        # The generic SAMPLE numbers contain no per-column link to a GSM.
        return "NA"
    treated = condition == "treated"
    names = study["sample_title"]
    if gse == "GSE134945":
        target = f"At WT {'drought' if treated else 'control'} rep{label.split('_')[2]}"
    elif gse == "GSE181083":
        names = names.str.replace(r"\s+", "", regex=True).str.lower()
        target = f"wt,{'drought' if treated else 'normalwatering'},timepoint{TIMEPOINTS[label[3]].lower()}rep{int(label[-1]) + 1}"
    elif gse == "GSE220276" and label.startswith("Bulk3_"):
        treatment = "Stress_25%" if treated else "well-watered time 0"
        target = f"Bulk3_{treatment}, rep{label[-1]}"
    elif gse == "GSE220276":
        treatment = "Drought 30% SWC" if treated else "Well-watered"
        target = f"Bulk1_{treatment} time 0, rep{label[-1]}"
    elif gse == "GSE248433":
        names, target = names.str.extract(r"\[(g\d+)\]$", expand=False), label
    elif gse == "GSE135607":
        names = names.str.extract(r"(JKZ218_\d+)_", expand=False)
        target = label.rsplit("_WT_", 1)[0]
    elif gse == "GSE236189":
        target = f"Bio Rep{label[-1]}_Wildtype1_{'' if treated else 'No '}ABA treat"
    elif gse == "GSE306047":
        treatment = "300mM mannitol" if treated else "water"
        target = f"Arabidopsis thaliana, Col-0, seeds imbibed in {treatment} for 12 h, rep{label[-1]}"
    elif gse == "GSE339443":
        treatment = "wild type under 250 mM D-mannitol" if treated else "wild-type control"
        target = f"Arabidopsis {treatment}, biological replicate {label[-1]}"
    else:
        target = label
    matches = study.loc[names.eq(target).fillna(False), "gsm"].unique()
    return matches[0] if len(matches) == 1 else "NA"


def source_selectors(path: Path, contrast: Contrast) -> dict:
    """Return sample label -> (source reference, exact count column, archive GSM)."""
    gse = contrast.gse
    pattern = re.compile(f"(?:{contrast.control}|{contrast.treated})")
    if path.suffix != ".tar":
        header = t03.input_table(path, gse)
        selected = [name for name in header if isinstance(name, str) and pattern.fullmatch(name)]
        if len(selected) != len(set(selected)):
            raise ValueError(f"{path.name} contains duplicate frozen headers")
        return {name: (path.name, name, "NA") for name in selected}

    selected = {}
    with tarfile.open(path) as archive:
        for member in archive.getmembers():
            match = re.fullmatch(ARCHIVES[gse], member.name)
            if not match or not pattern.fullmatch(match[2]):
                continue
            gsm, label = match.groups()
            with t03.archive_member(archive, member.name) as data:
                field = t03.archive_count_field(gse, t03.input_table(data, gse))
            if label in selected:
                raise ValueError(f"{member.name}: ambiguous sample label")
            selected[label] = (f"{path.name}::{member.name}", field, gsm)
    return selected


def supplement_url(gse: str, filename: str, study: dict) -> str:
    recorded = [url for url in study.get("suppl_files", "").split(";") if urlsplit(url.strip()).path.endswith(f"/{filename}")]
    if len(recorded) == 1:
        return recorded[0].strip().replace("ftp://", "https://", 1)
    return f"https://ftp.ncbi.nlm.nih.gov/geo/series/{gse[:-3]}nnn/{gse}/suppl/{filename}"


def freeze(cache: Path, raw: pd.DataFrame, studies: pd.DataFrame, genotype: str):
    sample_rows, contrast_rows, manifest_rows, checksums = [], [], [], {}
    indexed = studies.set_index("gse").to_dict(orient="index")
    for contrast in COHORT:
        gse = contrast.gse
        cid = contrast.contrast_id or (f"{gse}_{contrast.paradigm}" if gse == "GSE339580" else gse)
        study = indexed.get(gse, {})
        samples = raw[raw["gse"].eq(gse)]
        group = study.get("study_group_id", f"SG_{gse}")
        if not samples["study_group_id"].eq(group).all():
            raise ValueError(f"{gse}: sample and study audit group identifiers differ")
        filename = f"{gse}_{contrast.suffix}"
        path = cache / filename
        selectors = source_selectors(path, contrast)
        if filename not in checksums:
            with path.open("rb") as source:
                checksums[filename] = file_digest(source, "sha256").hexdigest()
        sample_keys = {
            "contrast_id": cid, "gse": gse, "study_group_id": group,
            "split": contrast.split, "paradigm": contrast.paradigm,
        }
        all_labels = set()
        for condition, regex in (("control", contrast.control), ("treated", contrast.treated)):
            labels = sorted(label for label in selectors if re.fullmatch(regex, label))
            if len(labels) != contrast.replicates or all_labels.intersection(labels):
                raise ValueError(f"{cid} {condition}: expected {contrast.replicates} distinct samples, got {labels}")
            all_labels.update(labels)
            for label in labels:
                source, column, archive_gsm = selectors[label]
                if archive_gsm != "NA":
                    gsm = archive_gsm if samples["gsm"].eq(archive_gsm).sum() == 1 else "NA"
                else:
                    gsm = match_gsm(samples, gse, label, condition)
                sample_rows.append({
                    "sample_uid": f"{cid}__{label}", **sample_keys,
                    "tissue": contrast.tissue, "genotype": genotype, "condition": condition,
                    "replicate_group": TIMEPOINTS[label[3]] if gse == "GSE181083" else "NA",
                    "raw_count_file": source, "count_column": column, "gsm": gsm,
                })
        contrast_rows.append({
            **sample_keys, "tissue": contrast.tissue, "stress_detail": contrast.detail,
            "n_control": contrast.replicates, "n_treated": contrast.replicates,
            "design_formula": "~ replicate_group + condition" if gse == "GSE181083" else "~ condition",
            "raw_count_url": supplement_url(gse, filename, study), "local_filename": filename,
        })
        manifest_rows.append({
            **sample_keys, "pdat": study.get("pdat") or "NA",
            "in_vanburen_2026": study.get("in_vanburen_2026") or "NA", "frozen_on_date": FROZEN,
        })

    samples, contrasts, manifest = map(pd.DataFrame, (sample_rows, contrast_rows, manifest_rows))
    primary = manifest[manifest["split"].ne("paired_plate_sensitivity")]
    mapped = samples.loc[samples["gsm"].ne("NA"), "gsm"]
    paired = manifest[manifest["gse"].eq("GSE220276")]
    if not (len(primary) == 17 and len(contrasts) == 18 and contrasts["contrast_id"].is_unique
            and contrasts["gse"].nunique() == 16 and contrasts["study_group_id"].nunique() == 16
            and len(samples) == 134 and samples["sample_uid"].is_unique and mapped.is_unique
            and primary.groupby("study_group_id")["split"].nunique().le(1).all()
            and set(paired["split"]) == {"soil_discovery", "paired_plate_sensitivity"}
            and paired["study_group_id"].eq("SG_GSE220276").all()):
        raise ValueError("Frozen cohort failed cardinality, identity or split isolation checks")
    return samples, contrasts, manifest, checksums


def main() -> None:
    config_path = ROOT / "config/project_config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    protocol = ROOT / "protocol.md"
    if config["project"]["frozen_date"] != FROZEN or f"**v1.2.1 ({FROZEN}" not in protocol.read_text(encoding="utf-8"):
        raise ValueError("Expected protocol v1.2.1 with the configured 2026-11-27 freeze date")
    cache = Path(config["paths"]["cache_dir"]) / "suppl_probe"
    raw_path = ROOT / "metadata/samples_raw.tsv"
    audit_path = ROOT / "metadata/studies_t02_audit.tsv"
    samples, contrasts, manifest, checksums = freeze(
        cache, t03.read_tsv(raw_path), t03.read_tsv(audit_path), config["organism"]["primary_genotype"],
    )
    exclusions = ROOT / "results/qc/qc_exclusions.tsv"
    if not set(contrasts["gse"]).isdisjoint(t03.read_tsv(exclusions)["gse"]):
        raise ValueError("Frozen contrasts include a GEO accession excluded by T03 QC")
    outputs = ["metadata/samples.tsv", "metadata/contrasts.tsv", "config/split_manifest.tsv", "logs/handoff_T02.yaml"]
    for output, frame in zip(outputs[:3], (samples, contrasts, manifest)):
        t03.atomic_write(ROOT / output, lambda path: frame.to_csv(path, sep="\t", index=False, lineterminator="\n"))
    missing_gsm = samples.loc[samples["gsm"].eq("NA"), "gse"].value_counts().to_dict()
    missing_audit = manifest.loc[manifest["pdat"].eq("NA"), "gse"].drop_duplicates().tolist()
    handoff = {
        "stage": "T02", "status": "passed", "next_stage": "T03", "protocol_version": "v1.2.1",
        "completed_at_cst": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        "inputs": [str(path.relative_to(ROOT)) for path in (protocol, config_path, raw_path, audit_path, exclusions)] + [str(cache)],
        "outputs": outputs,
        "commands": ["python scripts/02b_freeze_cohort.py"],
        "observed_results": {
            "n_samples": len(samples), "n_contrasts": len(contrasts),
            "n_geo_series": int(contrasts["gse"].nunique()),
            "n_study_groups": int(contrasts["study_group_id"].nunique()),
            "n_contrasts_outside_paired_sensitivity": int(contrasts["split"].ne("paired_plate_sensitivity").sum()),
        },
        "source_sha256": checksums,
        "metadata_gaps": {"unresolved_gsm_by_gse": missing_gsm, "missing_study_audit": missing_audit},
        "metadata_notes": [
            "Protocol v1.2.1 replaces GSE289042 with GSE220276_Bulk3. Bulk1 and Bulk3 share SG_GSE220276 and have distinct assay splits.",
            "GSE60870 uses the supplied SAMPLE 1-3 and SAMPLE 4-6 condition mapping. The supplement has no per-column GSM identifier.",
            "GSE339580 and GSE311803 lack local sample/study audit rows. Sample conditions use the user-supplied column assignments and group identifiers follow the protocol. Unverified publication dates and VanBuren membership are NA.",
            f"project_config.yaml reports {config['project']['protocol_version']}. The v1.2.1 protocol changelog defines the frozen cohort.",
            "Archive selectors use archive.tar::member, the literal count field, and a sample label from the member name in sample_uid.",
        ],
    }
    t03.atomic_write(ROOT / outputs[-1], lambda path: path.write_text(
        yaml.safe_dump(handoff, sort_keys=False, allow_unicode=True), encoding="utf-8",
    ))
    print(f"Frozen {len(contrasts)} contrasts and {len(samples)} samples using {len(checksums)} cached supplements.")


if __name__ == "__main__":
    main()
