#!/usr/bin/env python3
"""Publish offline g:Profiler ORA and an exhaustive candidate evidence table."""

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control
import yaml


ROOT = Path(__file__).resolve().parents[1]
CONFIG = "config/project_config.yaml"
ORAS = {key: f"results/enrichment/ora_soil_{key}.tsv" for key in ("up", "down", "all")}
EVIDENCE = "results/candidates/evidence_table.tsv"
SUMMARY = "results/candidates/candidate_summary.json"
SOIL = "meta/meta_soil_discovery.tsv"
REFERENCE = "meta/positive_reference_genes.tsv"
LOSO = "meta/meta_soil_loso_sensitivity.tsv"
FEATURES = "results/validation/frozen_model_features.tsv"
FREEZE = "results/validation/frozen_model_manifest.json"
STABILITY = "results/ml/feature_stability.tsv"
EXTERNAL = ("GSE222529", "GSE248433")
PARADIGMS = {
    "mimic_aba_beta": ("meta/meta_mimic_aba.tsv", "beta"),
    "mimic_mannitol_beta": ("meta/meta_mimic_mannitol.tsv", "beta"),
    "bulk3_plate_lfc": ("deg/GSE220276_Bulk3_deseq2.tsv", "log2FoldChange"),
    "salt_lfc": ("deg/GSE339580_salt_deseq2.tsv", "log2FoldChange"),
    "heat_39c_lfc": ("deg/GSE339580_heat_deseq2.tsv", "log2FoldChange"),
    "thermal_31c_lfc": ("deg/GSE311803_deseq2.tsv", "log2FoldChange"),
}
TIERS = ("Tier_A", "Tier_B", "Tier_C")
SPECIFICITIES = ("soil_preferential", "salt_shared", "broad_abiotic")


def cache_root():
    config = yaml.safe_load((ROOT / CONFIG).read_text(encoding="utf-8"))
    return Path(config["paths"]["cache_dir"])


def t04_results():
    override = os.environ.get("ARABIDOPSIS_T04_RESULTS")
    if override:
        return Path(override).resolve()
    results = ROOT / "results"
    try:
        with (results / SOIL).open("rb"):
            return results
    except PermissionError:
        # The Windows project also stores a readable, frozen T04 copy in the cache.
        mirror = cache_root() / "t04_acl_rebuild" / "results"
        if not (mirror / SOIL).is_file():
            raise
        return mirror


T04 = t04_results()


def tsv(path, **options):
    return pd.read_csv(ROOT / path, sep="\t", float_precision="round_trip", **options)


def genes(path, columns=None):
    data = tsv(path, index_col="AGI", usecols=["AGI", *columns] if columns else None)
    if not data.index.is_unique or data.index.hasnans:
        raise ValueError(f"Expected unique, nonmissing AGIs in {path}")
    return data


def read_json(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8-sig"))


def save_tsv(frame, path):
    frame.to_csv(path, sep="\t", index=frame.index.name is not None, na_rep="NA", lineterminator="\n")


def deg_path(accession):
    return f"deg/{accession}_deseq2.tsv"


@contextmanager
def stage_outputs(paths):
    """Build every artifact before publishing it, including the handoff last."""
    with TemporaryDirectory(prefix=".t07_t08_", dir=ROOT) as directory:
        staging = Path(directory)
        for path in paths:
            (staging / path).parent.mkdir(parents=True, exist_ok=True)
        yield staging
        for path in paths:
            destination = ROOT / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            (staging / path).replace(destination)


def write_receipt(staging, path, stage, next_stage, script, inputs, outputs, packages, observed):
    data = {
        "stage": stage, "status": "passed", "next_stage": next_stage, "protocol_version": "v1.2.2",
        "completed_at_cst": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        "command": f"python scripts/{script}.py", "verification_command": "python tests/test_t07_t08_final.py",
        "inputs": [Path(item).as_posix() for item in inputs], "outputs": outputs,
        "versions": {name: version(name) for name in packages}, "observed_results": observed,
    }
    (staging / path).write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def high_confidence(soil):
    return soil.padj_reml.lt(0.05) & soil.beta.abs().ge(0.5) & soil.direction_concordance.ge(0.75)


def cache_ora(payload, selected, symbols, background_size):
    meta = payload["meta"]
    query = meta["query_metadata"]
    [query_name] = query["queries"]
    submitted = pd.Index(query["queries"][query_name])
    if (query["organism"] != "athaliana" or query["domain_scope"] != "custom"
            or query["significance_threshold_method"] != "fdr"
            or not submitted.is_unique or set(submitted) != set(selected)):
        raise ValueError("Cached ORA metadata disagrees with the requested query or correction")
    query_genes = meta["genes_metadata"]["query"][query_name]["ensgs"]
    rows = []
    for term in payload["result"]:
        hits = [agi for agi, evidence in zip(query_genes, term["intersections"], strict=True) if evidence]
        if term["query"] != query_name or len(hits) != term["intersection_size"] or not set(hits) <= set(selected):
            raise ValueError(f"Inconsistent cached term intersections for {term['native']}")
        fields = ("source", "native", "name", "query_size", "effective_domain_size", "term_size", "intersection_size")
        rows.append({**{field: term[field] for field in fields}, "p_value_fdr": term["p_value"],
                     "gene_ratio": len(hits) / term["query_size"], "hit_agis": "|".join(hits),
                     "hit_symbols": "|".join(symbols.get(agi, agi) for agi in hits), "background_size": background_size})
    order = ["source", "native", "name", "p_value_fdr", "query_size", "effective_domain_size", "term_size",
             "intersection_size", "gene_ratio", "hit_agis", "hit_symbols", "background_size"]
    return pd.DataFrame(rows, columns=order).sort_values(["p_value_fdr", "source", "native"])


def candidate_bh(pvalues):
    valid = pvalues.notna()
    corrected = pvalues.copy()
    if valid.any():
        corrected.loc[valid] = false_discovery_control(pvalues.loc[valid].to_numpy(), method="bh")
    return corrected


def same_direction(effect, soil):
    return (effect.gt(0) & soil.gt(0)) | (effect.lt(0) & soil.lt(0))


def add_classes(frame):
    moderate, mild = [same_direction(frame[f"ext_{accession}_log2FoldChange"], frame.beta) for accession in EXTERNAL]
    frame["ext_same_direction_count"] = moderate.astype(int) + mild.astype(int)
    salt = frame.salt_lfc.abs().ge(1) & same_direction(frame.salt_lfc, frame.beta)
    heat = frame.heat_39c_lfc.abs().ge(1) & same_direction(frame.heat_39c_lfc, frame.beta)
    frame["specificity_class"] = np.select([salt & heat, salt], ["broad_abiotic", "salt_shared"],
                                          default="soil_preferential")
    stable = frame.in_high_conf_meta & frame.loso_all_same_direction.eq(True)
    tier_a = stable & moderate & frame.ext_GSE222529_cand_bh.lt(0.05) & (
        mild | frame.in_frozen_model | frame.l1_selection_frequency.ge(0.33))
    tier_b = stable & frame.ext_same_direction_count.ge(1)
    frame["evidence_tier"] = np.select([tier_a, tier_b], TIERS[:2], default=TIERS[2])
    frame["evidence_tier_reason"] = np.select(
        [tier_a, tier_b, ~frame.in_high_conf_meta, frame.ext_same_direction_count.eq(0)],
        ["meta_loso_moderate_bh_and_secondary_support", "meta_loso_and_external_direction",
         "frozen_model_only_below_meta_threshold", "no_external_same_direction"],
        default="loso_direction_not_consistent",
    )


def build_evidence(soil, high, annotations, frozen, representation):
    selected = high.index.union(frozen.index, sort=True)
    evidence = annotations[["symbol", "description"]].reindex(selected)
    evidence["symbol"] = evidence.symbol.fillna(selected.to_series())
    evidence["is_positive_reference"] = selected.isin(tsv(T04 / REFERENCE, usecols=["AGI"]).AGI)
    evidence["in_high_conf_meta"] = selected.isin(high.index)
    evidence["in_frozen_model"] = selected.isin(frozen.index)
    evidence["frozen_model_coef"] = frozen
    fields = ["beta", "se_reml", "padj_reml", "pval_knha", "padj_knha", "I2", "k", "direction_concordance"]
    evidence = evidence.join(soil[fields])
    loso = genes(T04 / LOSO, ["loso_all_same_direction", "loso_n_sig_of_6", "loso_min_abs_beta"])
    if set(loso.index) != set(high.index):
        raise ValueError("Soil LOSO input does not cover the high-confidence query")
    evidence = evidence.join(loso)

    stability = tsv(STABILITY).loc[lambda data: data.representation.eq(representation)]
    frequencies = stability.pivot(index="AGI", columns="model", values="selection_frequency").reindex(selected)
    models = {"l1": "L1_LogReg", "elasticnet": "ElasticNet_LogReg", "rf": "RandomForest"}
    for name, model in models.items():
        evidence[f"{name}_selection_frequency"] = frequencies[model].fillna(0) if model in frequencies else np.nan
    for accession in EXTERNAL:
        effects = genes(T04 / deg_path(accession), ["log2FoldChange", "pvalue", "padj"]).reindex(selected)
        effects["cand_bh"] = candidate_bh(effects.pvalue)
        evidence = evidence.join(effects.add_prefix(f"ext_{accession}_"))
    for column, (path, statistic) in PARADIGMS.items():
        evidence[column] = genes(T04 / path, [statistic])[statistic]
    add_classes(evidence)
    return evidence, sorted(set(models.values()) - set(frequencies.columns))


def main():
    cache = cache_root() / "annotations"
    annotation_path = cache / "arabidopsis_agi_annotations.tsv"
    annotations = genes(annotation_path)
    soil = genes(T04 / SOIL)
    high = soil.loc[high_confidence(soil)]
    manifest = read_json(FREEZE)
    coefficients = genes(FEATURES).coefficient
    frozen = coefficients.loc[np.isfinite(coefficients) & coefficients.ne(0)]
    if len(frozen) != manifest["n_nonzero_features"]:
        raise ValueError("Frozen feature count disagrees with the manifest")
    evidence, missing_models = build_evidence(soil, high, annotations, frozen, manifest["representation"])

    queries = {"up": high.index[high.beta.gt(0)], "down": high.index[high.beta.lt(0)], "all": high.index}
    cache_files = {key: cache / f"gprofiler_soil_hc_{key}.json" for key in queries}
    payloads = {key: read_json(path) for key, path in cache_files.items()}
    ora = {key: cache_ora(payloads[key], query, annotations.symbol.dropna(), len(soil)) for key, query in queries.items()}
    domains = sorted({int(size) for table in ora.values() for size in table.effective_domain_size})
    summary = {
        "n_measured_soil_genes": len(soil), "n_high_conf_meta": len(high),
        "n_high_conf_up": len(queries["up"]), "n_high_conf_down": len(queries["down"]),
        "n_frozen_model": len(frozen), "n_frozen_only": len(frozen.index.difference(high.index)),
        "n_candidates": len(evidence), "n_high_conf_loso_same_direction": int(evidence.loso_all_same_direction.eq(True).sum()),
        "tier_counts": evidence.evidence_tier.value_counts().reindex(TIERS, fill_value=0).to_dict(),
        "specificity_counts": evidence.specificity_class.value_counts().reindex(SPECIFICITIES, fill_value=0).to_dict(),
        "external_candidate_bh_n_tested": {key: int(evidence[f"ext_{key}_cand_bh"].notna().sum()) for key in EXTERNAL},
        "feature_stability_representation": manifest["representation"], "feature_stability_unavailable_models": missing_models,
        "ora": {
            "background_size": len(soil), "background_basis": "Unique AGIs in the Soil Discovery REML table",
            "effective_domain_sizes": domains, "effective_domain_matches_measured_background": domains == [len(soil)],
            "submitted_background_identifiers_available_in_cache": False,
            "n_terms": {key: len(table) for key, table in ora.items()},
            "gprofiler_versions": sorted({payload["meta"]["version"] for payload in payloads.values()}),
        },
    }
    receipt = "logs/handoff_T07.yaml"
    outputs = [*ORAS.values(), EVIDENCE, SUMMARY, receipt]
    inputs = [CONFIG, "logs/handoff_T06.yaml", FEATURES, FREEZE, STABILITY, annotation_path, *cache_files.values(),
              *(T04 / path for path in (SOIL, REFERENCE, LOSO, *(deg_path(key) for key in EXTERNAL),
                                        *(path for path, _ in PARADIGMS.values())))]
    with stage_outputs(outputs) as staging:
        for key, path in ORAS.items():
            save_tsv(ora[key], staging / path)
        save_tsv(evidence, staging / EVIDENCE)
        (staging / SUMMARY).write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        write_receipt(staging, receipt, "T07", "T08", Path(__file__).stem, inputs, outputs,
                      ("numpy", "pandas", "scipy"), summary)
    print(json.dumps(summary, allow_nan=False))


if __name__ == "__main__":
    main()
