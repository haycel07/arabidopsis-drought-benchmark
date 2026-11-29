#!/usr/bin/env python3
"""
T01: Systematic database & literature search and metadata verification.
Queries:
  1. VanBuren et al. (2026, Plant Physiology) open GitHub metadata for deduplication & audit.
  2. NCBI GEO (gds) for:
     - Seed GSEs from original research guide
     - Authentic soil drought bulk RNA-seq studies in Arabidopsis thaliana
     - In vitro osmotic / ABA mimic bulk RNA-seq studies (PEG, mannitol, ABA)
     - Multi-stress / non-drought challenge bulk RNA-seq studies (salt, heat, cold)
  3. NCBI PubMed for closely related meta-analysis / ML drought transcriptomics literature.

All retrieved metadata are saved with timestamps, exact queries, BioProject IDs,
PubMed IDs, and overlap flags. No sample-level inclusion is finalized in T01.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import pathlib
import re
import sys
import time
import urllib.parse
import urllib.request
from typing import Any

import pandas as pd
import yaml


PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config" / "project_config.yaml"

EUTILS_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
VANBUREN_RAW_BASE = (
    "https://raw.githubusercontent.com/bobvanburen/"
    "Drought_meta_analysis_VanBuren_etal_2024/main"
)
VANBUREN_FILES = [
    "README.md",
    "Arabidopsis_meta_data.txt",
    "Arabidopsis_drought_labels.txt",
    "Arabidopsis_combat_list.txt",
    "read_mapping.txt",
]

SEED_GSES = [
    "GSE273926",
    "GSE196602",
    "GSE222529",
    "GSE93979",
    "GSE289042",
    "GSE273033",
    "GSE65046",
    "GSE24177",
]


def load_config() -> dict[str, Any]:
    with CONFIG_PATH.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def http_get_bytes(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "ArabidopsisDroughtAudit/1.1 (Python urllib)",
            "Accept": "*/*",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def eutils_json(endpoint: str, params: dict[str, Any], rate_sec: float) -> dict[str, Any]:
    time.sleep(rate_sec)
    query = urllib.parse.urlencode(params)
    url = f"{EUTILS_BASE}/{endpoint}?{query}"
    raw = http_get_bytes(url, timeout=30)
    return json.loads(raw.decode("utf-8"))


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def download_vanburen_metadata(cache_dir: pathlib.Path) -> tuple[dict[str, pathlib.Path], list[dict[str, Any]]]:
    vb_dir = cache_dir / "vanburen_2026"
    vb_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, pathlib.Path] = {}
    logs: list[dict[str, Any]] = []
    now = dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(timespec="seconds")

    for fname in VANBUREN_FILES:
        url = f"{VANBUREN_RAW_BASE}/{fname}"
        dest = vb_dir / fname
        try:
            data = http_get_bytes(url, timeout=30)
            dest.write_bytes(data)
            paths[fname] = dest
            logs.append(
                {
                    "timestamp_cst": now,
                    "source": "GitHub_VanBuren_2026",
                    "query_or_url": url,
                    "total_hits": len(data.splitlines()),
                    "retrieved_records": len(data.splitlines()),
                    "status": "ok",
                    "notes": f"sha256={sha256_bytes(data)[:12]}; bytes={len(data)}",
                }
            )
        except Exception as exc:
            logs.append(
                {
                    "timestamp_cst": now,
                    "source": "GitHub_VanBuren_2026",
                    "query_or_url": url,
                    "total_hits": 0,
                    "retrieved_records": 0,
                    "status": f"error: {exc}",
                    "notes": "",
                }
            )
    return paths, logs


def parse_vanburen_arabidopsis(vb_paths: dict[str, pathlib.Path]) -> tuple[pd.DataFrame, set[str], set[str]]:
    """Inspect VanBuren Arabidopsis metadata & extract BioProjects / SRPs / GSEs."""
    bioprojects: set[str] = set()
    all_accessions: set[str] = set()
    rows: list[dict[str, Any]] = []

    meta_path = vb_paths.get("Arabidopsis_meta_data.txt")
    labels_path = vb_paths.get("Arabidopsis_drought_labels.txt")
    combat_path = vb_paths.get("Arabidopsis_combat_list.txt")

    for p in [meta_path, labels_path, combat_path]:
        if p and p.exists():
            txt = p.read_text(encoding="utf-8", errors="replace")
            bioprojects.update(re.findall(r"PRJ[A-Z]{2}\d+", txt))
            all_accessions.update(re.findall(r"(?:PRJ[A-Z]{2}\d+|SRP\d+|ERP\d+|DRP\d+|GSE\d+)", txt))

    if meta_path and meta_path.exists():
        # Try tab-separated first, fallback to whitespace
        try:
            df = pd.read_csv(meta_path, sep="\t", dtype=str)
            if df.shape[1] == 1:
                df = pd.read_csv(meta_path, sep=r"\s+", dtype=str)
        except Exception:
            df = pd.DataFrame()

        if not df.empty:
            cols = list(df.columns)
            # Identify likely BioProject / Study column
            proj_col = next(
                (c for c in cols if any(k in c.lower() for k in ["bioproject", "project", "study", "srp"])),
                None,
            )
            if proj_col:
                for proj_id, grp in df.groupby(proj_col, dropna=False):
                    sample_preview = {}
                    for c in cols:
                        if c == proj_col:
                            continue
                        uniq = [str(v) for v in grp[c].dropna().unique()[:5]]
                        sample_preview[c] = "; ".join(uniq)
                    rows.append(
                        {
                            "vanburen_study_key": str(proj_id),
                            "n_rows": len(grp),
                            "columns_detected": "|".join(cols),
                            "field_summary": json.dumps(sample_preview, ensure_ascii=False)[:500],
                        }
                    )
            else:
                rows.append(
                    {
                        "vanburen_study_key": "UNGROUPED_PREVIEW",
                        "n_rows": len(df),
                        "columns_detected": "|".join(cols),
                        "field_summary": df.head(3).to_json(orient="records", force_ascii=False)[:500],
                    }
                )

    return pd.DataFrame(rows), bioprojects, all_accessions


def fetch_gds_summaries(uids: list[str], email: str, tool: str, rate_sec: float) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    batch_size = 50
    for i in range(0, len(uids), batch_size):
        batch = uids[i : i + batch_size]
        data = eutils_json(
            "esummary.fcgi",
            {
                "db": "gds",
                "id": ",".join(batch),
                "retmode": "json",
                "email": email,
                "tool": tool,
            },
            rate_sec,
        )
        res = data.get("result", {})
        for uid in batch:
            item = res.get(uid)
            if not item or item.get("entrytype") != "GSE":
                continue
            pmids = item.get("pubmedids", [])
            if isinstance(pmids, list):
                pmid_str = ";".join(str(x) for x in pmids)
            else:
                pmid_str = str(pmids)
            records.append(
                {
                    "gds_uid": uid,
                    "gse": item.get("accession", ""),
                    "bioproject": item.get("bioproject", ""),
                    "title": (item.get("title") or "").replace("\t", " ").replace("\n", " ").strip(),
                    "summary": (item.get("summary") or "").replace("\t", " ").replace("\n", " ").strip(),
                    "taxon": item.get("taxon", ""),
                    "gdstype": item.get("gdstype", ""),
                    "n_samples": int(item.get("n_samples", 0) or 0),
                    "pdat": item.get("pdat", ""),
                    "pubmed_ids": pmid_str,
                    "ftplink": item.get("ftplink", ""),
                }
            )
    return records


def classify_provisional_paradigm(row: dict[str, Any]) -> tuple[str, str]:
    text = f"{row['title']} {row['summary']}".lower()
    gdstype = (row["gdstype"] or "").lower()

    if "array" in gdstype and "high throughput sequencing" not in gdstype:
        return "microarray_auxiliary", "Non-RNA-seq platform; auxiliary only"
    if any(k in text for k in ["single-cell", "single cell", "scrna", "snrna", "10x genomics", "single-nucleus"]):
        return "scrna_auxiliary", "Single-cell/nucleus RNA-seq; cellular localization auxiliary only"

    has_soil = any(
        k in text
        for k in [
            "soil",
            "water withholding",
            "withholding water",
            "withheld water",
            "stop watering",
            "stopped watering",
            "progressive drought",
            "soil drying",
            "soil water",
            "pot",
            "mild drought",
            "moderate drought",
            "severe drought",
            "drought stress",
            "water deficit",
            "water-deficit",
        ]
    )
    has_mimic = any(
        k in text
        for k in [
            "peg",
            "polyethylene glycol",
            "mannitol",
            "osmotic stress",
            "abscisic acid",
            " aba ",
            "aba-treated",
            "aba treatment",
            "dehydration on filter",
            "air-dried",
            "air dried",
        ]
    )
    has_other_stress = any(
        k in text
        for k in [
            "salt stress",
            "nacl",
            "salinity",
            "heat stress",
            "cold stress",
            "freezing",
            "high temperature",
        ]
    )
    has_leaf = any(k in text for k in ["leaf", "leaves", "rosette", "shoot", "aerial"])
    has_root_or_seedling = any(k in text for k in ["root", "seedling"])
    has_mutant_focus = any(k in text for k in ["mutant", "overexpress", "knockout", "crispr", "transgenic"])

    notes = []
    if has_leaf:
        notes.append("mentions_leaf_or_rosette")
    if has_root_or_seedling:
        notes.append("mentions_root_or_seedling")
    if has_mutant_focus:
        notes.append("mentions_mutant_extract_WT_only")

    if has_soil and has_mimic:
        return "mixed_soil_and_mimic", ";".join(notes) or "contains_both_soil_and_mimic_terms"
    if has_mimic and not has_soil:
        return "osmotic_or_aba_mimic", ";".join(notes) or "mimic_candidate"
    if has_soil and has_other_stress:
        return "soil_drought_with_multi_stress", ";".join(notes) or "soil_plus_challenge"
    if has_soil:
        return "soil_drought_candidate", ";".join(notes) or "soil_candidate"
    if has_other_stress:
        return "non_drought_challenge", ";".join(notes) or "challenge_candidate"
    return "needs_manual_review", ";".join(notes) or "unclear_paradigm"


def run_geo_search(
    label: str,
    term: str,
    retmax: int,
    email: str,
    tool: str,
    rate_sec: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    now = dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(timespec="seconds")
    res = eutils_json(
        "esearch.fcgi",
        {
            "db": "gds",
            "term": term,
            "retmax": retmax,
            "sort": "date",
            "retmode": "json",
            "email": email,
            "tool": tool,
        },
        rate_sec,
    )
    es = res.get("esearchresult", {})
    total = int(es.get("count", 0) or 0)
    idlist = es.get("idlist", [])
    summaries = fetch_gds_summaries(idlist, email, tool, rate_sec) if idlist else []
    for s in summaries:
        s["search_source"] = label
    log_row = {
        "timestamp_cst": now,
        "source": f"NCBI_GEO_{label}",
        "query_or_url": term,
        "total_hits": total,
        "retrieved_records": len(summaries),
        "status": "ok",
        "notes": f"retmax={retmax}",
    }
    return summaries, log_row


def run_pubmed_search(email: str, tool: str, rate_sec: float) -> tuple[pd.DataFrame, dict[str, Any]]:
    now = dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(timespec="seconds")
    term = (
        '(Arabidopsis[Title/Abstract] AND (drought[Title/Abstract] OR "water deficit"[Title/Abstract]) '
        'AND (transcriptom*[Title/Abstract] OR "RNA-seq"[Title/Abstract])) '
        'AND ("meta-analysis"[Title/Abstract] OR "machine learning"[Title/Abstract] OR "cross-study"[Title/Abstract])'
    )
    res = eutils_json(
        "esearch.fcgi",
        {
            "db": "pubmed",
            "term": term,
            "retmax": 60,
            "sort": "pub date",
            "retmode": "json",
            "email": email,
            "tool": tool,
        },
        rate_sec,
    )
    es = res.get("esearchresult", {})
    total = int(es.get("count", 0) or 0)
    pmids = es.get("idlist", [])
    rows: list[dict[str, Any]] = []
    if pmids:
        summ = eutils_json(
            "esummary.fcgi",
            {
                "db": "pubmed",
                "id": ",".join(pmids),
                "retmode": "json",
                "email": email,
                "tool": tool,
            },
            rate_sec,
        ).get("result", {})
        for pid in pmids:
            item = summ.get(pid)
            if not item:
                continue
            doi = ""
            for aid in item.get("articleids", []):
                if aid.get("idtype") == "doi":
                    doi = aid.get("value", "")
            rows.append(
                {
                    "pmid": pid,
                    "doi": doi,
                    "pubdate": item.get("pubdate", ""),
                    "journal": item.get("fulljournalname", ""),
                    "title": (item.get("title") or "").replace("\t", " ").strip(),
                    "first_author": item.get("sortfirstauthor", ""),
                }
            )
    log_row = {
        "timestamp_cst": now,
        "source": "NCBI_PubMed_Methods_Overlap",
        "query_or_url": term,
        "total_hits": total,
        "retrieved_records": len(rows),
        "status": "ok",
        "notes": "retmax=60; sorted by pub date",
    }
    return pd.DataFrame(rows), log_row


def main() -> int:
    cfg = load_config()
    email = cfg["ncbi"]["email"]
    tool = cfg["ncbi"]["tool"]
    rate_sec = float(cfg["ncbi"]["rate_limit_sec"])
    cache_dir = pathlib.Path(cfg["paths"]["cache_dir"])

    search_logs: list[dict[str, Any]] = []

    print("[1/5] Downloading VanBuren et al. (2026) GitHub metadata...")
    vb_paths, vb_logs = download_vanburen_metadata(cache_dir)
    search_logs.extend(vb_logs)
    vb_summary_df, vb_bioprojects, vb_accessions = parse_vanburen_arabidopsis(vb_paths)
    vb_summary_path = PROJECT_ROOT / "metadata" / "vanburen_2026_summary.tsv"
    vb_summary_df.to_csv(vb_summary_path, sep="\t", index=False)
    print(f"      VanBuren BioProjects detected: {len(vb_bioprojects)}; rows in summary: {len(vb_summary_df)}")

    all_gse_records: list[dict[str, Any]] = []

    print("[2/5] Verifying 8 seed GSEs from original guide...")
    seed_term = " OR ".join(f"{g}[ACCN]" for g in SEED_GSES) + ' AND "gse"[Entry Type]'
    seed_recs, seed_log = run_geo_search("seed_guide_gses", seed_term, 30, email, tool, rate_sec)
    all_gse_records.extend(seed_recs)
    search_logs.append(seed_log)
    print(f"      Seed GSEs verified: {len(seed_recs)}/{len(SEED_GSES)}")

    print("[3/5] Running systematic GEO RNA-seq searches (Soil Drought / Mimics / Multi-Stress)...")
    queries = [
        (
            "soil_drought_rnaseq",
            '"Arabidopsis thaliana"[Organism] AND ("water withholding" OR "soil drying" OR "soil water" OR "progressive drought" OR "mild drought" OR "drought stress" OR "water deficit") AND "Expression profiling by high throughput sequencing"[DataSet Type] AND "gse"[Entry Type]',
            80,
        ),
        (
            "osmotic_aba_mimic_rnaseq",
            '"Arabidopsis thaliana"[Organism] AND ("PEG" OR "polyethylene glycol" OR "mannitol" OR "abscisic acid" OR "ABA treatment") AND ("drought" OR "osmotic" OR "water deficit" OR "dehydration") AND "Expression profiling by high throughput sequencing"[DataSet Type] AND "gse"[Entry Type]',
            60,
        ),
        (
            "multi_stress_challenge_rnaseq",
            '"Arabidopsis thaliana"[Organism] AND ("salt stress" OR "NaCl" OR "heat stress" OR "cold stress") AND ("drought" OR "water deficit") AND "Expression profiling by high throughput sequencing"[DataSet Type] AND "gse"[Entry Type]',
            50,
        ),
    ]
    for label, q, rmax in queries:
        recs, qlog = run_geo_search(label, q, rmax, email, tool, rate_sec)
        all_gse_records.extend(recs)
        search_logs.append(qlog)
        print(f"      {label}: total_hits={qlog['total_hits']}, retrieved={len(recs)}")

    print("[4/5] Running PubMed literature overlap search...")
    pm_df, pm_log = run_pubmed_search(email, tool, rate_sec)
    search_logs.append(pm_log)
    pm_path = PROJECT_ROOT / "literature" / "pubmed_hits.tsv"
    pm_df.to_csv(pm_path, sep="\t", index=False)
    print(f"      PubMed hits: total={pm_log['total_hits']}, retrieved={len(pm_df)}")

    print("[5/5] Deduplicating GEO records and cross-checking VanBuren 2026...")
    dedup: dict[str, dict[str, Any]] = {}
    for rec in all_gse_records:
        gse = rec["gse"]
        if not gse:
            continue
        if gse in dedup:
            existing_sources = set(dedup[gse]["search_source"].split(";"))
            existing_sources.add(rec["search_source"])
            dedup[gse]["search_source"] = ";".join(sorted(existing_sources))
        else:
            dedup[gse] = rec

    rows = []
    for gse, rec in dedup.items():
        bp = rec.get("bioproject", "")
        in_vb = (bp in vb_bioprojects) or (gse in vb_accessions)
        paradigm, notes = classify_provisional_paradigm(rec)
        # Filter to Arabidopsis thaliana only
        is_arab = "arabidopsis thaliana" in (rec.get("taxon") or "").lower()
        rows.append(
            {
                "gse": gse,
                "bioproject": bp,
                "pdat": rec["pdat"],
                "n_samples_total": rec["n_samples"],
                "gdstype": rec["gdstype"],
                "taxon": rec["taxon"],
                "is_arabidopsis": is_arab,
                "search_source": rec["search_source"],
                "in_vanburen_2026": in_vb,
                "paradigm_provisional": paradigm,
                "heuristic_notes": notes,
                "pubmed_ids": rec["pubmed_ids"],
                "audit_status": "needs_T02_sample_audit",
                "title": rec["title"],
                "summary_snippet": rec["summary"][:320],
            }
        )

    studies_df = pd.DataFrame(rows)
    if not studies_df.empty:
        studies_df = studies_df.sort_values(
            by=["is_arabidopsis", "paradigm_provisional", "pdat", "gse"],
            ascending=[False, True, False, True],
        )

    raw_studies_path = PROJECT_ROOT / "metadata" / "studies_candidates_raw.tsv"
    studies_df.to_csv(raw_studies_path, sep="\t", index=False)

    log_df = pd.DataFrame(search_logs)
    log_path = PROJECT_ROOT / "metadata" / "search_log.tsv"
    log_df.to_csv(log_path, sep="\t", index=False)

    print("\n=== T01 SEARCH SUMMARY ===")
    print(f"Unique GSEs retrieved: {len(studies_df)}")
    if not studies_df.empty:
        arab = studies_df[studies_df["is_arabidopsis"]]
        print(f"Arabidopsis thaliana GSEs: {len(arab)}")
        print("Overlap with VanBuren 2026:", int(arab["in_vanburen_2026"].sum()))
        print("\nProvisional paradigm breakdown (Arabidopsis):")
        print(arab["paradigm_provisional"].value_counts().to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
