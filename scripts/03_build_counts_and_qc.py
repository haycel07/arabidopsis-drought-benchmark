#!/usr/bin/env python3
"""Build T03 counts from the frozen GEO sample selectors and audit each source."""

import argparse
import csv
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import gzip
from hashlib import file_digest
import io
import json
from pathlib import Path
import tarfile
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit
import warnings
from zipfile import BadZipFile

import numpy as np
from openpyxl import load_workbook
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
AGI = r"AT[1-5MC]G\d{5}"
MIN_COMMON_GENES = 15_000
INT64_MAX = np.iinfo(np.int64).max
SYMBOL_REFERENCE = "GSE196602"
# Source gene field, delimiter, worksheet. Empty gene headers are literal.
SOURCES = {
    "GSE134945": ("gene_id", None, "readcount"),
    "GSE181083": ("", "\t", None),
    "GSE196602": ("Gene ID", ";", None),
    "GSE201379": ("ID", "\t", None),
    "GSE206890": ("", "\t", None),
    "GSE220276": ("", "\t", None),
    "GSE222529": ("Feature ID", None, None),
    "GSE248433": ("Geneid", "\t", None),
    "GSE135607": ("Geneid", "\t", None),
    "GSE225062": ("gene_id", "\t", None),
    "GSE236189": ("gene_id", ",", None),
    "GSE60870": ("ID_REF", "\t", None),
    "GSE306047": ("Gene", None, "allSample.count"),
    "GSE339443": ("gene_id", "\t", None),
    "GSE339580": ("name", "\t", None),
    "GSE311803": ("", "\t", None),
}
RSEM_PROVENANCE = {
    "GSE181083": (
        "Cached GSE181083 family SOFT documents RSEM estimation and describes this "
        "supplement as assigned reads per gene. The sample columns are treated as RSEM expected counts."
    ),
    "GSE225062": "RSEM genes.results expected_count column. TPM and FPKM are excluded.",
}
ARCHIVE_COUNT_FIELDS = {"GSE196602": "Unique gene reads", "GSE225062": "expected_count"}


def read_tsv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)


def input_table(source, gse: str, columns: list[str] | None = None):
    """Read exact fields from a gzip/Excel source or a decompressed archive member."""
    gene_field, delimiter, sheet = SOURCES[gse]
    archive_gse = gse if isinstance(source, io.BytesIO) else None
    if delimiter is None:
        workbook = load_workbook(source, read_only=True, data_only=True)
        try:
            worksheet = workbook[sheet] if sheet else workbook.active
            with warnings.catch_warnings():
                # The cached GSE222529 workbooks contain Excel-only extensions.
                warnings.filterwarnings("ignore", message="Unknown extension is not supported and will be removed",
                                        category=UserWarning, module=r"openpyxl\.worksheet\._reader")
                return select_fields(worksheet.values, gene_field, columns, archive_gse)
        finally:
            workbook.close()

    stream = gzip.open(source, "rt", encoding="utf-8-sig", newline="") if isinstance(source, Path) else (
        io.TextIOWrapper(source, encoding="utf-8-sig", newline="")
    )
    with stream:
        lines = (line for line in stream if line.strip() and not line.startswith("#"))
        return select_fields(csv.reader(lines, delimiter=delimiter, strict=True), gene_field, columns, archive_gse)


def select_fields(rows, gene_field: str, columns: list[str] | None, archive_gse: str | None):
    header = list(next(rows, ()))
    if not header or header.count(gene_field) != 1:
        raise ValueError(f"Missing or ambiguous gene field {gene_field!r}")
    if columns is None:
        return header
    if archive_gse and columns != [archive_count_field(archive_gse, header)]:
        raise ValueError(f"{archive_gse}: {columns!r} is not the raw archive count field")
    fields = [gene_field, *columns]
    if len(set(fields)) != len(fields) or any(header.count(name) != 1 for name in fields):
        raise ValueError(f"Missing or ambiguous exact fields: {fields!r}")
    indices = [header.index(name) for name in fields]

    def selected_rows():
        for number, row in enumerate(rows, start=2):
            # GSE181083 appends one empty tab field to every data record.
            if len(row) < len(header) or any(value not in ("", None) for value in row[len(header):]):
                raise ValueError(f"Record {number} does not match the source header width")
            yield [row[index] for index in indices]

    return pd.DataFrame.from_records(selected_rows(), columns=fields)


def archive_member(archive: tarfile.TarFile, name: str) -> io.BytesIO:
    members = [member for member in archive.getmembers() if member.name == name and member.isfile()]
    if len(members) != 1:
        raise ValueError(f"Missing or ambiguous archive member: {name}")
    with archive.extractfile(members[0]) as stream:
        return io.BytesIO(gzip.decompress(stream.read()))


def archive_count_field(gse: str, header: list) -> str:
    if gse == "GSE222529":
        fields = [field for field in header if isinstance(field, str) and field.endswith(" - Expression values")]
    else:
        fields = [field for field in header if field == ARCHIVE_COUNT_FIELDS[gse]]
    if len(fields) != 1:
        raise ValueError(f"{gse}: missing or ambiguous raw count field in archive member")
    return fields[0]


def read_gene_symbols(path: Path, source: str) -> dict[str, str]:
    filename, _, member = source.partition("::")
    if filename != path.name or not member:
        raise ValueError(f"Invalid symbol reference: {source}")
    with tarfile.open(path) as archive, archive_member(archive, member) as payload:
        annotation = pd.read_csv(payload, sep=";", usecols=["Name", "Gene ID"], dtype=str, keep_default_na=False)
    symbols = annotation[annotation["Gene ID"].str.fullmatch(AGI)].copy()
    symbols["Name"] = symbols["Name"].str.strip().str.upper()
    symbols = symbols[symbols["Name"].ne("")].drop_duplicates()
    return symbols[~symbols["Name"].duplicated(keep=False)].set_index("Name")["Gene ID"].to_dict()


def clean_counts(frame: pd.DataFrame, gene_field: str, origin: str, *, rsem_expected: bool = False,
                 aliases: dict[str, str] | None = None):
    ids = frame[gene_field].astype("string").str.strip().str.upper()
    agi = ids.str.extract(rf"^({AGI})(?:\.\d+)?$", expand=False)
    mapped = 0
    stripped_suffixes = int((agi.notna() & ids.ne(agi)).sum())
    if aliases:
        # Recover names only when there is one known AGI and one source row for it.
        candidates = ids.map(aliases).where(agi.isna())
        unique = candidates.notna() & ~candidates.isin(agi.dropna()) & ~candidates.duplicated(keep=False)
        agi = agi.mask(unique, candidates)
        mapped = int(unique.sum())
    valid_agi = agi.notna()
    counts = {}
    rounded = 0
    rounded_retained = 0
    fractional = 0
    first_fractional = None
    for column in frame.columns.drop(gene_field):
        values = []
        for row, value in enumerate(frame[column]):
            try:
                if type(value) is int or (isinstance(value, str) and value.isascii() and value.isdecimal()):
                    number = int(value)
                else:
                    decimal = Decimal(str(value))
                    if not decimal.is_finite() or decimal < 0 or decimal > INT64_MAX:
                        raise InvalidOperation
                    integer = decimal.to_integral_value(rounding=ROUND_HALF_UP)
                    if integer != decimal:
                        fractional += 1
                        if rsem_expected and valid_agi.iat[row]:
                            rounded_retained += 1
                        if first_fractional is None:
                            first_fractional = (ids.iloc[row], column, value)
                    number = int(integer) if rsem_expected else int(decimal)
                if not 0 <= number <= INT64_MAX:
                    raise InvalidOperation
            except (InvalidOperation, ValueError, OverflowError) as error:
                raise ValueError(
                    f"{origin}: invalid nonnegative count at {ids.iloc[row]!r}, "
                    f"column {column!r}: {value!r}"
                ) from error
            values.append(number)
        counts[column] = np.asarray(values, dtype=np.int64)
    if fractional:
        if not rsem_expected:
            gene, column, value = first_fractional
            raise ValueError(
                f"{origin}: {fractional} non-integer count cells in non-RSEM input. "
                f"First: gene {gene!r}, column {column!r}, value {value!r}"
            )
        rounded = fractional

    matrix = pd.DataFrame(counts).loc[valid_agi].set_index(agi[valid_agi].rename("AGI"))
    if matrix.empty or not len(matrix.columns):
        raise ValueError(f"{origin}: no valid AGI rows or count columns")
    if int(matrix.to_numpy().max()) * int(matrix.index.value_counts().max()) > INT64_MAX:
        raise ValueError(f"{origin}: AGI aggregation exceeds the supported int64 range")
    aggregated = matrix.groupby(level=0, sort=True).sum()
    return aggregated, {
        "input_rows": len(frame),
        "dropped_non_agi_rows": int((~valid_agi).sum()),
        "stripped_transcript_suffix_rows": stripped_suffixes,
        "mapped_gene_symbol_rows": mapped,
        "aggregated_rows": len(matrix) - len(aggregated),
        "output_genes": len(aggregated),
        "rounded_expected_count_cells": rounded,
        "rounded_expected_count_cells_in_agi_rows": rounded_retained,
    }


def atomic_write(path: Path, write) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        write(temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def cached_source(cache: Path, filename: str, url: str, offline: bool) -> Path:
    if Path(filename).name != filename:
        raise ValueError(f"Invalid cache filename: {filename}")
    path = cache / filename
    if path.is_file():
        return path
    if offline:
        raise FileNotFoundError(f"Required offline cache file is missing: {path}")
    parts = urlsplit(url)
    if parts.scheme != "https" or parts.hostname != "ftp.ncbi.nlm.nih.gov" or Path(parts.path).name != filename:
        raise ValueError(f"Invalid GEO supplement URL for {filename}: {url}")
    import requests

    def download(temp: Path) -> None:
        with requests.get(url, stream=True, timeout=(15, 120)) as response:
            response.raise_for_status()
            with temp.open("wb") as target:
                for chunk in response.iter_content(chunk_size=1 << 20):
                    target.write(chunk)

    atomic_write(path, download)
    return path


def build_contrast(path: Path, gse: str, samples: pd.DataFrame, *, aliases: dict[str, str] | None = None):
    gene_field = SOURCES[gse][0]
    expected = gse in RSEM_PROVENANCE
    sources = []
    if path.suffix != ".tar":
        if not samples["raw_count_file"].eq(path.name).all():
            raise ValueError(f"{gse}: sample selectors disagree with {path.name}")
        frame = input_table(path, gse, samples["count_column"].tolist())
        matrix, audit = clean_counts(frame, gene_field, path.name, rsem_expected=expected, aliases=aliases)
        matrix.columns = samples["sample_uid"]
        return matrix, [{"source": path.name, **audit}]

    columns = []
    with tarfile.open(path) as archive:
        for row in samples.itertuples(index=False):
            filename, _, member = row.raw_count_file.partition("::")
            if filename != path.name or not member:
                raise ValueError(f"{row.sample_uid}: expected an exact archive member selector")
            with archive_member(archive, member) as payload:
                frame = input_table(payload, gse, [row.count_column])
            counts, audit = clean_counts(frame, gene_field, row.raw_count_file, rsem_expected=expected)
            if columns and not counts.index.equals(columns[0].index):
                raise ValueError(f"{row.raw_count_file}: AGI rows differ between members of {path.name}")
            columns.append(counts.iloc[:, 0].rename(row.sample_uid))
            sources.append({"source": row.raw_count_file, **audit})
    return pd.concat(columns, axis=1), sources


def sample_log2cpm(counts: pd.DataFrame) -> pd.DataFrame:
    totals = counts.astype(float).sum(axis=1)
    if totals.le(0).any():
        raise ValueError(f"Zero library size for {totals.index[totals.le(0)].tolist()}")
    return np.log2(counts.div(totals, axis=0) * 1_000_000 + 1)


def common_agi(matrices: dict) -> list[str]:
    return sorted(set.intersection(*(set(matrix.index) for matrix in matrices.values()))) if matrices else []


def build_features_and_qc(matrices: dict, samples: pd.DataFrame):
    common = common_agi(matrices)
    if len(common) < MIN_COMMON_GENES:
        raise ValueError(f"Only {len(common)} common AGI genes, expected at least {MIN_COMMON_GENES}")
    order = samples["sample_uid"].tolist()
    aligned = pd.concat([matrix.loc[common].T for matrix in matrices.values()]).loc[order]
    logcpm = sample_log2cpm(aligned)
    ranks = (aligned.rank(axis=1, method="average") - 1) / (len(common) - 1)

    metrics = []
    for _, group in samples.groupby(["gse", "split"], sort=False):
        contrast_ids = group["contrast_id"].unique()
        counts = pd.concat([matrices[cid] for cid in contrast_ids], axis=1, join="inner")
        profiles = sample_log2cpm(counts.T).to_numpy()
        corr = np.corrcoef(profiles)
        np.fill_diagonal(corr, np.inf)
        min_corr = corr.min(axis=1).clip(-1, 1)
        centered = profiles - profiles.mean(axis=0)
        variances = np.linalg.eigvalsh(centered @ centered.T)
        if not np.isfinite(min_corr).all() or variances.sum() <= 0:
            raise ValueError(f"Undefined within-study QC for {group['gse'].iloc[0]}")
        library = counts.sum()
        metrics.append(pd.DataFrame({
            "library_size": library,
            "n_detected_genes_ge1": counts.ge(1).sum(),
            "n_detected_genes_ge10": counts.ge(10).sum(),
            "top10_gene_fraction": np.sort(counts.to_numpy(), axis=0)[-10:].sum(axis=0) / library,
            "within_study_min_corr": min_corr,
            "within_study_pc1_var": variances[-1] / variances.sum(),
        }))
    qc = pd.concat(metrics).loc[order].rename_axis("sample_uid")
    return common, logcpm.rename_axis("sample_uid"), ranks.rename_axis("sample_uid"), qc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Require all input files in the local cache.")
    args = parser.parse_args()
    config = yaml.safe_load((ROOT / "config/project_config.yaml").read_text(encoding="utf-8"))
    cache = Path(config["paths"]["cache_dir"]) / "suppl_probe"
    quant = Path(config["paths"]["quant_dir"])
    qc_dir = ROOT / "results/qc"

    def write_summary(summary):
        atomic_write(qc_dir / "qc_summary.json", lambda path: path.write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        ))

    write_summary({"status": "running", "published_cohort_outputs": False})
    samples = read_tsv(ROOT / "metadata/samples.tsv")
    contrasts = read_tsv(ROOT / "metadata/contrasts.tsv")
    receipt = yaml.safe_load((ROOT / "logs/handoff_T02.yaml").read_text(encoding="utf-8"))
    frozen_digests = receipt["source_sha256"]
    groups = samples.groupby("contrast_id", sort=False)
    exclusions_path = qc_dir / "qc_exclusions.tsv"
    exclusions = read_tsv(exclusions_path)
    if receipt["protocol_version"] != "v1.2.1" or not set(contrasts["gse"]).isdisjoint(exclusions["gse"]):
        raise ValueError("T03 requires the v1.2.1 frozen cohort with the recorded QC exclusions applied")
    if (len(samples) != 134 or not samples["sample_uid"].is_unique or len(contrasts) != 18
            or contrasts["split"].ne("paired_plate_sensitivity").sum() != 17
            or not contrasts["contrast_id"].is_unique or set(groups.groups) != set(contrasts["contrast_id"])):
        raise ValueError("T03 requires the 17 frozen contrasts plus paired sensitivity, totaling 134 samples")

    verified_paths = {}

    def verified_source(filename, url):
        if filename not in verified_paths:
            path = cached_source(cache, filename, url, args.offline)
            with path.open("rb") as source:
                digest = file_digest(source, "sha256").hexdigest()
            if digest != frozen_digests.get(filename):
                raise ValueError(f"{filename}: SHA-256 does not match the T02 handoff")
            verified_paths[filename] = path
        return verified_paths[filename]

    matrices, audits, errors = {}, {}, {}
    for contrast in contrasts.itertuples(index=False):
        cid = contrast.contrast_id
        selected = groups.get_group(cid)
        expected = {"control": int(contrast.n_control), "treated": int(contrast.n_treated)}
        fields = ("gse", "split", "study_group_id", "paradigm", "tissue")
        if selected["condition"].value_counts().to_dict() != expected or any(
            not selected[field].eq(getattr(contrast, field)).all() for field in fields
        ):
            raise ValueError(f"{cid}: sample rows contradict the frozen contrast")
        audit = {}
        try:
            path = verified_source(contrast.local_filename, contrast.raw_count_url)
            aliases = None
            if contrast.gse == "GSE181083":
                reference = contrasts.loc[contrasts["gse"].eq(SYMBOL_REFERENCE)].iloc[0]
                annotation_path = verified_source(reference.local_filename, reference.raw_count_url)
                annotation = groups.get_group(reference.contrast_id).iloc[0].raw_count_file
                aliases = read_gene_symbols(annotation_path, annotation)
                audit["gene_symbol_mapping"] = {
                    "source": annotation, "fields": ["Name", "Gene ID"],
                    "rule": "Exact case-insensitive name match to a single AGI with no other matching GSE181083 row",
                }
            matrix, source_audit = build_contrast(path, contrast.gse, selected, aliases=aliases)
        except (ValueError, OSError, EOFError, csv.Error, tarfile.TarError, BadZipFile) as error:
            errors[cid] = str(error)
            continue
        matrices[cid] = matrix
        audits[cid] = {**audit, "sources": source_audit}
        if contrast.gse in RSEM_PROVENANCE:
            audits[cid]["count_policy"] = RSEM_PROVENANCE[contrast.gse] + " Rounded half up to integers."
        if contrast.gse == "GSE222529":
            audits[cid]["count_policy"] = (
                "Selected workbook Expression values have totals matching the six corresponding raw metadata read totals. "
                "The distinct Normalized expression values column is excluded despite the SOFT description mentioning RPKM."
            )
        if contrast.gse == "GSE236189":
            audits[cid]["count_policy"] = (
                "GEO SOFT describes the supplement as read counts and separately lists lengthScaledTPM for analysis. "
                "The cached CSV contains integers; the SOFT does not state the export step relative to tximport."
            )

    summary = {
        "n_samples": len(samples), "n_contrasts": len(contrasts),
        "n_validated_contrasts": len(matrices),
        "n_validated_samples": sum(len(matrix.columns) for matrix in matrices.values()),
        "n_common_genes_among_validated_contrasts": len(common_agi(matrices)),
        "source_audit": audits,
    }
    if not errors:
        try:
            common, logcpm, ranks, qc = build_features_and_qc(matrices, samples)
        except ValueError as error:
            errors["features_or_qc"] = str(error)

    # Individual contrasts are independent deliverables. Cohort-wide files
    # require every frozen contrast to pass counts validation.
    for cid, matrix in matrices.items():
        atomic_write(quant / f"{cid}_counts.tsv", lambda path: matrix.to_csv(path, sep="\t"))
    if errors:
        summary.update(status="blocked", published_cohort_outputs=False, validation_errors=errors)
        write_summary(summary)
        raise ValueError("T03 validation failed:\n" + "\n".join(f"{cid}: {msg}" for cid, msg in errors.items()))

    for path, frame in (
        (quant / "unified_log2cpm.tsv", logcpm), (quant / "unified_rank.tsv", ranks),
        (qc_dir / "qc_metrics.tsv", qc),
    ):
        atomic_write(path, lambda dest: frame.to_csv(dest, sep="\t", float_format="%.12g"))
    summary.update(
        status="passed", published_cohort_outputs=True, n_common_genes=len(common),
        cpm_denominator="Sum of counts over the common AGI set for each sample",
        percentile_rank="(average tied rank - 1) / (number of common genes - 1)",
        within_study_qc="Pearson correlation and gene-centered PCA on full-gene log2(CPM + 1) within each GSE and split",
        qc_statistics=qc.describe().to_dict(),
    )
    write_summary(summary)
    handoff = {
        "stage": "T03", "status": "passed", "next_stage": "T04", "protocol_version": "v1.2.1",
        "completed_at_cst": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        "inputs": ["metadata/contrasts.tsv", "metadata/samples.tsv", "logs/handoff_T02.yaml",
                   "results/qc/qc_exclusions.tsv", str(cache)],
        "outputs": [str(quant / f"{cid}_counts.tsv") for cid in matrices] + [
            str(quant / "unified_log2cpm.tsv"), str(quant / "unified_rank.tsv"),
            "results/qc/qc_metrics.tsv", "results/qc/qc_summary.json", "logs/handoff_T03.yaml",
        ],
        "command": "python scripts/03_build_counts_and_qc.py" + (" --offline" if args.offline else ""),
        "verification_command": "python tests/test_t03_counts_qc.py",
        "observed_results": {
            "n_contrasts": len(matrices), "n_samples": len(samples), "n_common_genes": len(common),
            "n_validated_contrasts": len(matrices),
            "rounded_rsem_cells": {
                cid: sum(source["rounded_expected_count_cells"] for source in audit["sources"])
                for cid, audit in audits.items() if cid in RSEM_PROVENANCE
            },
        },
        "exclusions": exclusions.to_dict(orient="records"),
    }
    atomic_write(ROOT / "logs/handoff_T03.yaml", lambda path: path.write_text(
        yaml.safe_dump(handoff, sort_keys=False, allow_unicode=True), encoding="utf-8",
    ))
    print(f"Built {len(matrices)} matrices for {len(samples)} samples and {len(common)} shared AGIs.")


if __name__ == "__main__":
    main()
