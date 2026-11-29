#!/usr/bin/env python3
"""Build T02 sample and study audit tables from GEO SOFT and ENA read runs."""

import argparse
import csv
import gzip
import logging
import re
import zlib
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep
from urllib.parse import unquote, urlsplit

import requests
import yaml


ROOT = Path(__file__).resolve().parents[1]
GEO_URL = "https://ftp.ncbi.nlm.nih.gov/geo/series"
ENA_URL = "https://www.ebi.ac.uk/ena/portal/api/filereport"
ENA_FIELDS = (
    "run_accession", "experiment_accession", "sample_accession", "secondary_sample_accession",
    "sample_alias", "sample_title", "library_layout", "library_strategy", "read_count",
    "fastq_bytes", "fastq_ftp",
)
COMMON_FIELDS = ("gse", "study_group_id", "superseries_ids", "bioproject", "assigned_arm_provisional")
SAMPLE_FIELDS = COMMON_FIELDS + (
    "gsm", "biosample", "srx", "srr_list", "n_technical_runs", "library_layout",
    "total_read_count", "total_fastq_bytes", "sample_title", "source_name", "characteristics",
    "organism", "library_strategy", "instrument_model",
)
AUDIT_FIELDS = (
    "gse", "study_group_id", "superseries_ids", "linked_gses_in_group", "bioproject",
    "assigned_arm_provisional", "pdat", "in_vanburen_2026", "fetch_status", "n_gsm",
    "n_gsm_mapped_srr", "total_srr", "total_fastq_gb", "has_geo_suppl_counts", "suppl_files",
    "overall_design_snippet",
)
SOFT_SAMPLE_FIELDS = {
    "title": "sample_title",
    "source_name_ch1": "source_name",
    "organism_ch1": "organism",
    "library_strategy": "library_strategy",
    "instrument_model": "instrument_model",
    "characteristics_ch1": "characteristics",
    "relation": "relation",
}
GSE = re.compile(r"\bGSE\d+\b")
GSM = re.compile(r"\bGSM\d+\b")
BIOPROJECT = re.compile(r"\bPRJ(?:NA|EB|DB)\d+\b")
BIOSAMPLE = re.compile(r"\bSAM(?:N|EA|D)\d+\b")
EXPERIMENT = re.compile(r"\b[SED]RX\d+\b")
RUN = re.compile(r"[SED]RR\d+")
SUPPL_MATRIX = re.compile(
    r"(?<![a-z])(?:(?:raw|read|gene|feature|umi)[._ -]*)?counts?(?![a-z])"
    r"|(?<![a-z])(?:(?:count|expression|expr|gene|data|tpm)[._ -]*)?matrix(?![a-z])"
    r"|(?<![a-z])(?:tpm|mtx)(?![a-z])",
    re.IGNORECASE,
)
# Verified against GEO GSE220278 and documented in literature/literature_review.md.
KNOWN_SUPERSERIES = {"GSE220276": "GSE220278", "GSE289042": "GSE220278"}
CACHE_ERRORS = (OSError, EOFError, ValueError, csv.Error, zlib.error)


def join_ids(values: Iterable[str]) -> str:
    return ";".join(sorted(set(values) - {""}))


def geo_soft_url(gse: str) -> str:
    prefix = gse[:-3] if len(gse) > 6 else "GSE"
    return f"{GEO_URL}/{prefix}nnn/{gse}/soft/{gse}_family.soft.gz"


@dataclass
class GeoSeries:
    projects: set[str] = field(default_factory=set)
    superseries: set[str] = field(default_factory=set)
    subseries: set[str] = field(default_factory=set)
    supplementary: list[str] = field(default_factory=list)
    design: list[str] = field(default_factory=list)
    samples: dict[str, dict[str, list[str]]] = field(default_factory=dict)


def parse_soft(path: Path, gse: str) -> GeoSeries:
    series = GeoSeries()
    found = False
    family_series = set()
    declared = set()
    repeated_samples = set()
    section = accession = ""
    with gzip.open(path, "rt", encoding="utf-8-sig", errors="replace") as soft:
        for line in soft:
            if not line.startswith(("^", "!")):
                continue
            key, sep, value = line.strip().partition(" = ")
            if not sep:
                continue
            if key.startswith("^"):
                section, accession = key, value
                if section == "^SERIES":
                    family_series.add(accession)
                    found |= accession == gse
                elif section == "^SAMPLE" and GSM.fullmatch(accession):
                    if accession in series.samples:
                        repeated_samples.add(accession)
                    else:
                        series.samples[accession] = defaultdict(list)
            elif section == "^SERIES" and accession == gse:
                if key == "!Series_relation":
                    relation = value.partition(":")[0].casefold()
                    if relation == "subseries of":
                        series.superseries.update(GSE.findall(value))
                    elif relation == "superseries of":
                        series.subseries.update(GSE.findall(value))
                    elif relation == "bioproject":
                        series.projects.update(BIOPROJECT.findall(value))
                elif key.startswith("!Series_supplementary_file") and value.casefold() not in {"", "none"}:
                    series.supplementary.append(value)
                elif key == "!Series_overall_design":
                    series.design.append(value)
                elif key == "!Series_sample_id":
                    declared.update(GSM.findall(value))
            elif section == "^SAMPLE" and GSM.fullmatch(accession):
                attribute = SOFT_SAMPLE_FIELDS.get(key.removeprefix("!Sample_"))
                if attribute:
                    series.samples[accession][attribute].append(value)

    if not found:
        raise ValueError(f"SOFT has no Series record for {gse}")
    if not declared and len(family_series) > 1:
        raise ValueError(f"SOFT has multiple Series but no GSM membership for {gse}")
    if declared:
        missing = declared - series.samples.keys()
        if missing:
            raise ValueError(f"SOFT is missing {gse} Sample records: {join_ids(missing)}")
        series.samples = {gsm: sample for gsm, sample in series.samples.items() if gsm in declared}
    if duplicates := repeated_samples & series.samples.keys():
        raise ValueError(f"SOFT has duplicate GSM records for {gse}: {join_ids(duplicates)}")
    return series


def parse_ena(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if not set(ENA_FIELDS).issubset(reader.fieldnames or []):
            raise ValueError("ENA response is missing read_run columns")
        runs = list(reader)
    for run in runs:
        if None in run or None in run.values() or not RUN.fullmatch(run["run_accession"]):
            raise ValueError("ENA response contains an invalid run row")
    return runs


@contextmanager
def atomic_path(path: Path) -> Iterator[Path]:
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        yield temporary
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_cached[T](
    session: requests.Session, path: Path, url: str, parse: Callable[[Path], T],
    delay: float, params: dict[str, str] | None = None,
) -> T | None:
    """Validate a cached or downloaded file before returning its metadata."""
    if path.is_file():
        try:
            return parse(path)
        except CACHE_ERRORS as exc:
            logging.warning("Invalid cache %s: %s", path, exc)

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        sleep(delay)
        with atomic_path(path) as temporary:
            with session.get(url, params=params, timeout=(10, 60), stream=True) as response:
                response.raise_for_status()
                with temporary.open("wb") as handle:
                    for chunk in response.iter_content(chunk_size=128 * 1024):
                        handle.write(chunk)
            data = parse(temporary)
        return data
    except CACHE_ERRORS as exc:
        logging.warning("Could not fetch %s: %s", path.name, exc)
        return None


class RunIndex:
    def __init__(self, runs: Iterable[dict[str, str]]):
        self.runs = {run["run_accession"]: run for run in runs}
        self.by_experiment = defaultdict(set)
        self.by_sample = defaultdict(set)
        for accession, run in self.runs.items():
            self.by_experiment[run["experiment_accession"]].add(accession)
            for key in ("sample_accession", "secondary_sample_accession"):
                self.by_sample[run[key]].add(accession)

    def match(self, experiments: list[str], biosamples: list[str]) -> set[str]:
        # Multiple experiments can reuse a BioSample. A declared experiment takes precedence.
        if experiments:
            return {run for accession in experiments for run in self.by_experiment.get(accession, ())}
        return {run for accession in biosamples for run in self.by_sample.get(accession, ())}


def sum_run_values(runs: Iterable[dict[str, str]], field_name: str) -> int | None:
    total = None
    for run in runs:
        values = run[field_name].split(";")
        if not all(value.isdecimal() for value in values):
            return None
        total = (total or 0) + sum(map(int, values))
    return total


def sample_row(gsm: str, sample: dict[str, list[str]], index: RunIndex) -> tuple[dict, set[str]]:
    relations = " ".join(sample.get("relation", []))
    experiments = EXPERIMENT.findall(relations)
    biosamples = BIOSAMPLE.findall(relations)
    run_ids = index.match(experiments, biosamples)
    runs = [index.runs[run_id] for run_id in sorted(run_ids)]
    for run in runs:
        biosamples.extend(BIOSAMPLE.findall(run["sample_accession"]))
        biosamples.extend(BIOSAMPLE.findall(run["secondary_sample_accession"]))
    row = {key: "; ".join(values) for key, values in sample.items() if key != "relation"}
    row.update(
        gsm=gsm,
        biosample=join_ids(biosamples),
        srx=join_ids(experiments or [run["experiment_accession"] for run in runs]),
        srr_list=join_ids(run_ids),
        n_technical_runs=len(run_ids),
        library_layout=join_ids(run["library_layout"] for run in runs),
        total_read_count=sum_run_values(runs, "read_count"),
        total_fastq_bytes=sum_run_values(runs, "fastq_bytes"),
    )
    return row, run_ids


def group_studies(studies: list[dict], samples: list[dict]) -> dict[str, list[str]]:
    parents = {study["gse"]: study["gse"] for study in studies}
    owners = {}

    def find(gse: str) -> str:
        while parents[gse] != gse:
            parents[gse] = parents[parents[gse]]
            gse = parents[gse]
        return gse

    for rows, key in (
        (studies, "superseries_ids"), (studies, "bioproject"),
        (samples, "biosample"), (samples, "srr_list"),
    ):
        for row in rows:
            gse = row["gse"]
            for accession in filter(None, row[key].split(";")):
                first = owners.setdefault((key, accession), gse)
                left, right = sorted((find(first), find(gse)))
                parents[right] = left

    groups = defaultdict(list)
    for gse in parents:
        groups[f"SG_{find(gse)}"].append(gse)
    return groups


def extract_study(study: dict[str, str], series: GeoSeries | None, project_runs: dict) -> tuple[dict, list[dict]]:
    gse = study["gse"]
    projects = set(project_runs)
    # Deduplicate runs if GEO associates a Series with multiple ENA projects.
    index = RunIndex(run for runs in project_runs.values() if runs for run in runs)
    geo_available = series is not None
    series = series if geo_available else GeoSeries()
    rows = []
    all_runs = set()
    for gsm, sample in series.samples.items():
        row, runs = sample_row(gsm, sample, index)
        row["gse"] = gse
        rows.append(row)
        all_runs.update(runs)

    mapped = sum(row["n_technical_runs"] > 0 for row in rows)
    if not geo_available:
        status = "geo_error"
    elif not rows:
        status = "geo_no_samples"
    elif not projects:
        status = "no_bioproject"
    elif any(runs is None for runs in project_runs.values()):
        status = "ena_error"
    elif not index.runs:
        status = "ena_no_runs"
    elif not mapped:
        status = "no_mapped_srr"
    elif mapped < len(rows):
        status = "partial_srr_mapping"
    else:
        status = "ok"
    total_bytes = sum_run_values((index.runs[run_id] for run_id in all_runs), "fastq_bytes")
    supplement = series.supplementary
    audit = {key: study[key] for key in ("gse", "assigned_arm_provisional", "pdat", "in_vanburen_2026")}
    audit.update(
        bioproject=join_ids(projects),
        fetch_status=status,
        n_gsm=len(rows),
        n_gsm_mapped_srr=mapped,
        total_srr=len(all_runs),
        total_fastq_gb=None if total_bytes is None else total_bytes / 10**9,
        has_geo_suppl_counts=None if not geo_available else any(
            SUPPL_MATRIX.search(unquote(urlsplit(url).path.rsplit("/", 1)[-1])) for url in supplement
        ),
        suppl_files=";".join(dict.fromkeys(supplement)),
        overall_design_snippet=" ".join(" ".join(series.design).split())[:500],
    )
    return audit, rows


def build_tables(studies: list[dict[str, str]], cache: Path, delay: float) -> tuple[list[dict], list[dict]]:
    audits, samples = [], []
    parent_links = defaultdict(set)
    for child, parent in KNOWN_SUPERSERIES.items():
        parent_links[child].add(parent)

    ena_cache = {}
    with requests.Session() as session:
        for study in studies:
            gse = study["gse"]
            series = load_cached(
                session, cache / "geo_soft" / f"{gse}_family.soft.gz", geo_soft_url(gse),
                lambda path: parse_soft(path, gse), delay,
            )
            projects = set(BIOPROJECT.findall(study["bioproject"]))
            if series is not None:
                projects.update(series.projects)
                parent_links[gse].update(series.superseries)
                if series.subseries:
                    parent_links[gse].add(gse)
                for child in series.subseries:
                    parent_links[child].add(gse)
            for project in sorted(projects - ena_cache.keys()):
                ena_cache[project] = load_cached(
                    session, cache / "ena" / f"{project}.tsv", ENA_URL, parse_ena, delay,
                    {"accession": project, "result": "read_run", "fields": ",".join(ENA_FIELDS), "format": "tsv"},
                )
            audit, rows = extract_study(study, series, {project: ena_cache[project] for project in sorted(projects)})
            audits.append(audit)
            samples.extend(rows)
            logging.info("%s: %s, GSMs=%d, mapped GSMs=%d, runs=%d", gse, audit["fetch_status"],
                         len(rows), audit["n_gsm_mapped_srr"], audit["total_srr"])

    by_gse = {audit["gse"]: audit for audit in audits}
    # A child relation can identify a parent whose own SOFT could not be fetched.
    referenced_parents = {parent for parents in parent_links.values() for parent in parents}
    for parent in referenced_parents & by_gse.keys():
        parent_links[parent].add(parent)
    for audit in audits:
        audit["superseries_ids"] = join_ids(parent_links[audit["gse"]])
    for group_id, members in group_studies(audits, samples).items():
        for gse in members:
            by_gse[gse].update(study_group_id=group_id, linked_gses_in_group=join_ids(set(members) - {gse}))

    runs_to_samples = defaultdict(set)
    for sample in samples:
        audit = by_gse[sample["gse"]]
        sample.update({field: audit[field] for field in COMMON_FIELDS})
        for run in filter(None, sample["srr_list"].split(";")):
            runs_to_samples[run].add(f"{sample['gse']}/{sample['gsm']}")
    for run, owners in sorted(runs_to_samples.items()):
        if len(owners) > 1:
            logging.warning("Shared run %s across GSM rows: %s", run, join_ids(owners))
    return samples, audits


def write_table(path: Path, fields: tuple[str, ...], rows: list[dict]) -> None:
    with atomic_path(path) as temporary, temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=0, help="Maximum GSEs to process (0 means all)")
    parser.add_argument("--gse", help="Comma-separated GSEs among the T02 candidates")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be nonnegative")

    metadata = ROOT / "metadata"
    with (metadata / "studies.tsv").open(encoding="utf-8-sig", newline="") as handle:
        studies = [row for row in csv.DictReader(handle, delimiter="\t") if row["t01_decision"] == "advance_to_T02"]
    if args.gse is not None:
        selected = {value.strip().upper() for value in args.gse.split(",")}
        if unknown := selected - {row["gse"] for row in studies}:
            parser.error(f"--gse includes unknown or ineligible accessions: {', '.join(sorted(unknown))}")
        studies = [row for row in studies if row["gse"] in selected]
    if args.limit:
        studies = studies[:args.limit]

    config = yaml.safe_load((ROOT / "config" / "project_config.yaml").read_text(encoding="utf-8"))
    cache = Path(config["paths"]["cache_dir"])
    delay = float(config.get("ncbi", {}).get("rate_limit_sec", 0))
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    samples, audits = build_tables(studies, cache, delay)
    write_table(metadata / "samples_raw.tsv", SAMPLE_FIELDS, samples)
    write_table(metadata / "studies_t02_audit.tsv", AUDIT_FIELDS, audits)
    logging.info("Wrote %d GSM rows and %d GSE audit rows", len(samples), len(audits))


if __name__ == "__main__":
    main()
