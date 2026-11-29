#!/usr/bin/env python3
"""Fit within-contrast PyDESeq2 models and frozen random-effects meta-analyses."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from importlib.metadata import version
from itertools import combinations_with_replacement, repeat
import json
from pathlib import Path
from shutil import rmtree
from uuid import uuid4
import warnings

import numpy as np
import pandas as pd
from scipy.linalg import helmert
from scipy.optimize import brentq, minimize_scalar
from scipy.special import gammaincc, ndtr, stdtr
from scipy.stats import rankdata, t
from statsmodels.stats.multitest import multipletests
import yaml


ROOT = Path(__file__).resolve().parents[1]
FROZEN_SPLITS = {
    "soil_discovery": ("GSE134945", "GSE181083", "GSE196602", "GSE201379", "GSE206890", "GSE220276"),
    "soil_external": ("GSE222529", "GSE248433"),
    "mimic_aba": ("GSE135607", "GSE225062", "GSE236189"),
    "mimic_mannitol": ("GSE60870", "GSE306047", "GSE339443"),
    "paired_plate_sensitivity": ("GSE220276_Bulk3",),
    "challenge_non_drought": ("GSE339580_salt", "GSE339580_heat", "GSE311803"),
}
MIN_K = {"soil_discovery": 4, "mimic_all": 4, "mimic_aba": 3, "mimic_mannitol": 3}
DE_FIELDS = "baseMean log2FoldChange lfcSE stat pvalue padj".split()
META_FIELDS = "beta se_reml pval_reml se_knha q pval_knha ci_low ci_high Q Q_pval I2 tau2 k direction_concordance".split()
TESTS = ("reml", "knha")
REFERENCES = {
    "AT5G52310": "RD29A", "AT5G52300": "RD29B", "AT5G66400": "RAB18", "AT5G05410": "DREB2A",
    "AT3G14440": "NCED3", "AT2G33380": "RD20", "AT1G45249": "ABF2",
    "AT4G34000": "ABF3", "AT2G39800": "P5CS1",
}


def select_meta_arms(contrasts, manifest):
    """Check membership and independent study IDs against the frozen protocol."""
    fields = ["contrast_id", "gse", "study_group_id", "split", "paradigm"]
    observed = contrasts[fields].set_index("contrast_id").sort_index()
    frozen = manifest[fields].set_index("contrast_id").sort_index()
    expected_splits = {cid: split for split, ids in FROZEN_SPLITS.items() for cid in ids}
    if not observed.index.is_unique or not observed.equals(frozen) or observed["split"].to_dict() != expected_splits:
        raise ValueError("T04 contrast metadata disagrees with the frozen v1.2.1 cohort")
    primary = observed[observed["split"].ne("paired_plate_sensitivity")]
    if primary.groupby("study_group_id")["split"].nunique().gt(1).any():
        raise ValueError("An independent study group crosses primary splits")
    if observed.loc[["GSE220276", "GSE220276_Bulk3"], "study_group_id"].tolist() != ["SG_GSE220276"] * 2:
        raise ValueError("Bulk1 and Bulk3 must retain their common SuperSeries study group")
    arms = {name: FROZEN_SPLITS[name] for name in ("soil_discovery", "mimic_aba", "mimic_mannitol")}
    arms["mimic_all"] = arms["mimic_aba"] + arms["mimic_mannitol"]
    for name, ids in arms.items():
        if not observed.loc[list(ids), "study_group_id"].is_unique:
            raise ValueError(f"{name} repeats an independent study group")
    return arms


def fit_contrast(quant, contrast, samples):
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.ds import DeseqStats

    cid = contrast["contrast_id"]
    counts = pd.read_csv(quant / f"{cid}_counts.tsv", sep="\t", index_col="AGI")
    metadata = samples.set_index("sample_uid")[["condition", "replicate_group"]].copy()
    expected = {name: contrast[f"n_{name}"] for name in ("control", "treated")}
    if (not metadata.index.equals(counts.columns) or metadata["condition"].value_counts().to_dict() != expected
            or not counts.index.is_unique or not counts.index.str.fullmatch(r"AT[1-5MC]G\d{5}").all()
            or not all(pd.api.types.is_integer_dtype(dtype) for dtype in counts.dtypes)
            or counts.lt(0).any().any()):
        raise ValueError(f"{cid}: counts and sample metadata failed alignment or integer validation")
    keep = counts.ge(10).sum(axis=1).ge(min(expected.values()))
    if not keep.any():
        raise ValueError(f"{cid}: no genes passed the low-expression filter")
    metadata["condition"] = pd.Categorical(metadata["condition"], categories=["control", "treated"])
    formula = "~ replicate_group + condition" if cid == "GSE181083" else "~ condition"
    if contrast["design_formula"] != formula:
        raise ValueError(f"{cid}: frozen design does not match {formula}")
    if cid == "GSE181083":
        blocks = ["ZT1", "ZT8", "ZT12", "ZT16"]
        metadata["replicate_group"] = pd.Categorical(metadata["replicate_group"], categories=blocks)
        if not pd.crosstab(metadata["replicate_group"], metadata["condition"]).reindex(blocks).eq(2).all().all():
            raise ValueError(f"{cid}: expected two replicates per condition in each ZT block")
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        dds = DeseqDataSet(counts=counts.loc[keep].T, metadata=metadata, design=formula, n_cpus=1, quiet=True)
        dds.deseq2()
        stats = DeseqStats(dds, contrast=["condition", "treated", "control"], alpha=0.05, n_cpus=1, quiet=True)
        stats.summary()
    result = stats.results_df[DE_FIELDS].rename_axis("AGI")
    return result, deg_audit(contrast, result, len(counts)), sorted({str(w.message) for w in captured})


def deg_audit(contrast, result, n_input_genes):
    sig = result["padj"].lt(0.05) & result["log2FoldChange"].abs().ge(1)
    return {
        **{key: contrast[key] for key in ("contrast_id", "split", "design_formula", "n_control", "n_treated")},
        "n_input_genes": n_input_genes, "n_genes_after_filter": len(result),
        "n_genes_with_padj": int(result["padj"].notna().sum()), "n_deg": int(sig.sum()),
        "n_up": int((sig & result["log2FoldChange"].gt(0)).sum()),
        "n_down": int((sig & result["log2FoldChange"].lt(0)).sum()),
    }


def reuse_contrast(root, quant, contrast):
    cid = contrast["contrast_id"]
    result = pd.read_csv(root / f"results/deg/{cid}_deseq2.tsv", sep="\t", index_col="AGI",
                         float_precision="round_trip")
    if result.columns.tolist() != DE_FIELDS or result.empty or not result.index.is_unique:
        raise ValueError(f"{cid}: existing DESeq2 table failed validation")
    n_input_genes = len(pd.read_csv(quant / f"{cid}_counts.tsv", sep="\t", usecols=["AGI"]))
    return result, deg_audit(contrast, result, n_input_genes), []


@lru_cache(maxsize=None)
def helmert_and_t(k):
    return helmert(k), t.ppf(0.975, k - 1)


def reml_tau2(y, v, basis):
    """Minimize the restricted negative log likelihood in orthonormal contrasts."""
    scatter = y @ y
    if scatter == 0:
        return 0.0
    scale = max(scatter, v.max())
    values, vectors = np.linalg.eigh((basis * (v / scale)) @ basis.T)
    energy = (vectors.T @ (basis @ y)) ** 2 / scale
    if np.all(energy <= values):
        return 0.0

    def objective(tau):
        # Subtract the constant value at zero to resolve minima near the boundary.
        return np.sum(np.log1p(tau / values) - (energy / values) * (tau / (values + tau)))

    def score(tau):
        variance = values + tau
        return np.sum((1 - energy / variance) / variance)

    upper = scatter / scale  # All score terms are nonnegative at or above this point.
    if values[-1] <= 2 * values[0]:
        # The ratio sum(energy / variance²) / sum(1 / variance) decreases in this case.
        if score(0) >= 0:
            return 0.0
        boundaries = [0.0, upper]
    else:
        # Unequal variances can yield multiple minima. On [0, upper] the
        # denominator of the score is positive, so bracket minima using roots
        # of its numerator and compare their likelihoods with the zero boundary.
        polynomial = np.zeros(2 * len(values), dtype=float)
        for j, (value, effect) in enumerate(zip(values, energy)):
            roots = np.repeat(-np.delete(values, j), 2)
            factors = np.polynomial.polynomial.polyfromroots(roots)
            polynomial += np.convolve(factors, [value - effect, 1])
        roots = np.roots(polynomial[::-1])
        interior = sorted(root.real for root in roots if abs(root.imag) < 1e-10 and 0 < root.real < upper)
        midpoints = [(left + right) / 2 for left, right in zip(interior, interior[1:])]
        boundaries = [0.0, *midpoints, upper]

    best_tau, best_loss = 0.0, 0.0
    for left, right in zip(boundaries, boundaries[1:]):
        if score(left) >= 0 or score(right) <= 0:
            continue
        fit = minimize_scalar(objective, bounds=(left, right), method="bounded", options={"xatol": 1e-13})
        if not fit.success:
            raise RuntimeError(f"REML optimization failed: {fit.message}")
        # Refine the minimum with the analytic score when function values round
        # to the same double near the optimum.
        tau = brentq(score, left, right, xtol=1e-14)
        loss = objective(tau)
        if loss < best_loss:
            best_tau, best_loss = tau, loss
    return float(best_tau * scale)


def reml_knha(yi, vi):
    """Fit one intercept-only REML model with Wald z and unmodified KH t inference."""
    y, v = np.asarray(yi, dtype=float), np.asarray(vi, dtype=float)
    valid = np.isfinite(y) & np.isfinite(v) & (v > 0)
    y, v = y[valid], v[valid]
    k = y.size
    if k < 2:
        raise ValueError("REML and Knapp–Hartung require at least two valid studies")
    basis, critical = helmert_and_t(k)
    center = y[0] + (y - y[0]).mean()  # Preserve exactly identical observations.
    centered = y - center
    tau2 = reml_tau2(centered, v, basis)
    w = 1 / (v + tau2)
    var_reml = 1 / w.sum()
    offset = (w @ centered) * var_reml
    beta = center + offset
    se_reml = np.sqrt(var_reml)
    q = (w @ (centered - offset) ** 2) / (k - 1)
    se_knha = np.sqrt(q * var_reml)
    pval = 2 * stdtr(k - 1, -abs(beta) / se_knha) if se_knha else float(beta == 0)
    fixed = 1 / v
    fixed_total = fixed.sum()
    fixed_mean = (fixed @ centered) / fixed_total
    Q = fixed @ (centered - fixed_mean) ** 2
    # metafor's REML I² uses the typical sampling variance, not Q's method-of-moments I².
    typical_variance = (k - 1) / (fixed @ (1 - fixed / fixed_total))
    return dict(
        beta=beta, se_reml=se_reml, pval_reml=2 * ndtr(-abs(beta) / se_reml),
        se_knha=se_knha, q=q, pval_knha=pval,
        ci_low=beta - critical * se_knha, ci_high=beta + critical * se_knha,
        Q=Q, Q_pval=gammaincc((k - 1) / 2, Q / 2), I2=100 * tau2 / (tau2 + typical_variance),
        tau2=tau2, k=k, direction_concordance=np.mean(np.sign(y) == np.sign(beta)),
    )


def meta_analyze(effects, errors, min_k):
    """Fit and adjust the batch on the union of eligible genes for this arm."""
    y = effects.to_numpy(dtype=float)
    se = errors.reindex_like(effects).to_numpy(dtype=float)
    with np.errstate(over="ignore", under="ignore"):
        v = np.where(se > 0, se**2, np.nan)
    valid = np.isfinite(y) & np.isfinite(v) & (v > 0)
    keep = valid.sum(axis=1) >= min_k
    estimates = [reml_knha(gene_y, gene_v) for gene_y, gene_v in zip(y[keep], v[keep])]
    result = pd.DataFrame(estimates, index=effects.index[keep].rename("AGI"), columns=META_FIELDS)
    for method in TESTS:
        result[f"padj_{method}"] = multipletests(result[f"pval_{method}"], method="fdr_bh")[1] if len(result) else np.nan
    return result


def high_confidence(soil):
    return soil["padj_reml"].lt(0.05) & soil["beta"].abs().ge(0.5) & soil["direction_concordance"].ge(0.75)


def loso_sensitivity(soil, effects, errors, soil_ids):
    selected = soil.index[high_confidence(soil)]
    fields = ("beta", "pval_reml", "padj_reml", "pval_knha", "padj_knha", "k")
    estimates = {field: {} for field in fields}
    for omitted in soil_ids:
        keep = [cid for cid in soil_ids if cid != omitted]
        if len(selected):
            # At least 60% of the five remaining studies. Correct across all
            # eligible genes in the fold before selecting the full-model hits.
            fold = meta_analyze(effects[keep], errors[keep], min_k=3).reindex(selected)
        else:
            fold = pd.DataFrame(index=selected, columns=fields, dtype=float)
        for field in fields:
            estimates[field][omitted] = fold[field]
    tables = {field: pd.DataFrame(values, index=selected) for field, values in estimates.items()}
    beta, fdr = tables["beta"], tables["padj_reml"]
    summary = pd.DataFrame({
        "loso_all_same_direction": np.sign(beta).eq(np.sign(soil.loc[selected, "beta"]), axis=0).all(axis=1),
        "loso_min_abs_beta": beta.abs().min(axis=1), "loso_max_fdr": fdr.max(axis=1),
        "loso_n_sig_of_6": fdr.lt(0.05).sum(axis=1),
    }, index=selected)
    return pd.concat([summary, fdr.add_prefix("padj_without_"),
                      *(frame.add_prefix(f"{field}_without_") for field, frame in tables.items())], axis=1)


def shared_effects(x, y):
    pair = pd.concat([x.rename("x"), y.rename("y")], axis=1)
    return pair.loc[np.isfinite(pair.to_numpy()).all(axis=1)]


def correlation(pair):
    x, y = pair["x"].to_numpy(), pair["y"].to_numpy()
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return {"n_shared_genes": len(x), "spearman": None, "pearson": None}
    return {
        "n_shared_genes": len(x), "spearman": float(np.corrcoef(rankdata(x), rankdata(y))[0, 1]),
        "pearson": float(np.corrcoef(x, y)[0, 1]),
    }


def slope(pair):
    x = pair["x"] - pair["x"].mean()
    ss = x @ x
    return float((x @ (pair["y"] - pair["y"].mean())) / ss) if ss > 0 else None


def concordance_outputs(effects, meta):
    pairwise = []
    for a, b in combinations_with_replacement(effects.columns, 2):
        measures = correlation(shared_effects(effects[a], effects[b]))
        pairwise.append({"contrast_a": a, "contrast_b": b, **measures})
        if a != b:
            pairwise.append({"contrast_a": b, "contrast_b": a, **measures})

    targets = {
        **{name: (split, effects[name]) for split in ("soil_external", "paired_plate_sensitivity", "challenge_non_drought")
           for name in FROZEN_SPLITS[split]},
        **{name: (name, meta[name]["beta"]) for name in ("mimic_all", "mimic_aba", "mimic_mannitol")},
    }
    soil = meta["soil_discovery"]
    significant = soil.index[soil["padj_reml"].lt(0.05)]
    high = soil.index[high_confidence(soil)]
    rows = []
    for target, (arm, target_effect) in targets.items():
        pair = shared_effects(soil["beta"], target_effect)
        sig_pair, high_pair = (pair.loc[pair.index.intersection(genes)] for genes in (significant, high))
        same = np.sign(pair["x"]).eq(np.sign(pair["y"]))
        rows.append({
            "reference": "soil_discovery", "target": target, "target_arm": arm, **correlation(pair),
            "n_soil_significant_shared": len(sig_pair),
            "direction_concordance": float(same.loc[sig_pair.index].mean()) if len(sig_pair) else None,
            "attenuation_slope": slope(pair), "attenuation_slope_soil_significant": slope(sig_pair),
            "n_soil_high_confidence_shared": len(high_pair),
            "high_confidence_direction_concordance": float(same.loc[high_pair.index].mean()) if len(high_pair) else None,
        })
    methods = {
        "gene_overlap": "Pairwise complete cases for finite unshrunk study log2FC or finite meta beta.",
        "soil_significant": "Soil Discovery REML Wald padj_reml < 0.05.",
        "soil_high_confidence": "Soil significant plus abs(beta) >= 0.5 and direction_concordance >= 0.75.",
        "direction": "Fraction of matched genes with equal signs (zero has its own sign).",
        "attenuation_slope": "OLS slope with intercept, target effect as response and Soil Discovery beta as predictor.",
        "same_lab": "Bulk3 shares SG_GSE220276 with Bulk1 and serves as a descriptive sensitivity comparison.",
    }
    return pd.DataFrame(pairwise), {"methods": methods, "comparisons": rows}


def reference_observations(de, meta):
    panel = []
    for cohort, frame in {**meta, **de}.items():
        if cohort not in meta and cohort not in {
            cid for split in ("soil_external", "paired_plate_sensitivity", "challenge_non_drought")
            for cid in FROZEN_SPLITS[split]
        }:
            continue
        is_meta = cohort in meta
        columns = (["beta", "se_knha", "pval_knha", "padj_knha", "k"] if is_meta
                   else ["log2FoldChange", "lfcSE", "pvalue", "padj"])
        references = frame.reindex(REFERENCES)
        selected = references[columns].copy()
        selected.columns = ["log2_effect", "se", "pvalue", "padj", *(["k"] if is_meta else [])]
        if is_meta:
            for method in TESTS:
                for statistic in ("pval", "padj"):
                    name = f"{statistic}_{method}"
                    selected[name] = references[name]
        selected["symbol"] = selected.index.map(REFERENCES)
        selected["cohort"] = cohort
        selected["model"] = "REML_KH" if is_meta else "PyDESeq2"
        selected["effect_observed"] = np.isfinite(selected["log2_effect"])
        panel.append(selected)
    fields = ["symbol", "cohort", "model", "effect_observed", "log2_effect", "se", "pvalue", "padj", "k"]
    return pd.concat(panel)[[*fields, *(f"{stat}_{test}" for test in TESTS for stat in ("pval", "padj"))]]


def write_outputs(stage, output_root, de, deg, meta, loso, skip_deseq2):
    def save(path, frame, index=True):
        (stage / path).parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(stage / path, sep="\t", index=index, na_rep="NA", lineterminator="\n")

    if not skip_deseq2:
        for cid, result in de.items():
            save(f"results/deg/{cid}_deseq2.tsv", result)
    if not skip_deseq2 or not (output_root / "results/deg/deg_summary.tsv").is_file():
        save("results/deg/deg_summary.tsv", pd.DataFrame(deg), index=False)
    for name, result in meta.items():
        save(f"results/meta/meta_{name}.tsv", result)
    save("results/meta/meta_soil_loso_sensitivity.tsv", loso)
    effects = pd.DataFrame({cid: frame["log2FoldChange"] for cid, frame in de.items()})
    pairwise, concordance = concordance_outputs(effects, meta)
    save("results/meta/pairwise_lfc_correlation.tsv", pairwise, index=False)
    save("results/meta/paradigm_concordance_summary.tsv", pd.DataFrame(concordance["comparisons"]), index=False)
    (stage / "results/meta/paradigm_concordance_summary.json").write_text(
        json.dumps(concordance, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    save("results/meta/positive_reference_genes.tsv", reference_observations(de, meta))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4, help="Parallel independent contrasts (default: 4).")
    parser.add_argument("--skip-deseq2", action="store_true", help="Reuse all 18 existing DESeq2 tables without rewriting them.")
    parser.add_argument("--output-root", type=Path, default=ROOT, help="Root for results and handoff paths.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    config = yaml.safe_load((ROOT / "config/project_config.yaml").read_text(encoding="utf-8"))
    quant = Path(config["paths"]["quant_dir"])
    contrasts = pd.read_csv(ROOT / "metadata/contrasts.tsv", sep="\t", keep_default_na=False)
    samples = pd.read_csv(ROOT / "metadata/samples.tsv", sep="\t", keep_default_na=False)
    manifest = pd.read_csv(ROOT / "config/split_manifest.tsv", sep="\t", keep_default_na=False)
    arms = select_meta_arms(contrasts, manifest)
    groups = samples.groupby("contrast_id", sort=False)
    if len(samples) != 134 or not samples["sample_uid"].is_unique or set(groups.groups) != set(contrasts["contrast_id"]):
        raise ValueError("T04 requires all 134 samples from the frozen v1.2.1 cohort")

    de, deg, fit_warnings = {}, [], {}
    records = contrasts.to_dict(orient="records")
    if args.skip_deseq2:
        fits = [reuse_contrast(args.output_root, quant, contrast) for contrast in records]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            fits = list(pool.map(fit_contrast, repeat(quant), records,
                                 (groups.get_group(c["contrast_id"]) for c in records)))
    for result, audit, messages in fits:
        cid = audit["contrast_id"]
        de[cid] = result
        deg.append(audit)
        if messages:
            fit_warnings[cid] = messages
        print(f"{cid}: {audit['n_genes_after_filter']} genes after filtering, {audit['n_deg']} DEG", flush=True)
    effects = pd.DataFrame({cid: frame["log2FoldChange"] for cid, frame in de.items()})
    errors = pd.DataFrame({cid: frame["lfcSE"] for cid, frame in de.items()})
    meta = {}
    for name, minimum in MIN_K.items():
        ids = list(arms[name])
        meta[name] = meta_analyze(effects[ids], errors[ids], minimum)
        print(f"{name}: {len(meta[name])} genes eligible for meta-analysis", flush=True)
    soil = meta["soil_discovery"]
    loso = loso_sensitivity(soil, effects, errors, arms["soil_discovery"])

    handoff_path = Path("logs/handoff_T04.yaml")
    stage = args.output_root / "results" / f".t04-{uuid4().hex}"
    stage.mkdir(parents=True)
    try:
        write_outputs(stage, args.output_root, de, deg, meta, loso, args.skip_deseq2)
        outputs = sorted(path.relative_to(stage) for path in stage.rglob("*") if path.is_file())
        deg_tables = [f"results/deg/{cid}_deseq2.tsv" for cid in de]
        counts = [str(quant / f"{cid}_counts.tsv") for cid in de]
        handoff = {
            "stage": "T04", "status": "passed", "next_stage": "T05", "protocol_version": "v1.2.2",
            "completed_at_cst": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
            "inputs": ["metadata/contrasts.tsv", "metadata/samples.tsv", "config/split_manifest.tsv",
                       "logs/handoff_T03.yaml", *counts, *(deg_tables if args.skip_deseq2 else [])],
            "outputs": [path.as_posix() for path in [*outputs, handoff_path]],
            "command": f"python scripts/04_deseq2_meta.py --workers {args.workers}" +
                       (" --skip-deseq2" if args.skip_deseq2 else "") +
                       (f' --output-root "{args.output_root}"' if args.output_root != ROOT else ""),
            "verification_command": "python tests/test_t04_meta.py",
            "versions": {name: version(name) for name in ("numpy", "scipy", "pandas", "statsmodels", "pydeseq2", "PyYAML")},
            "observed_results": {
                "n_contrasts": len(de), "n_samples": len(samples),
                "n_high_confidence_soil": len(loso),
                **{f"n_fdr_{method}_lt_0_05": int(soil[f"padj_{method}"].lt(0.05).sum()) for method in TESTS},
                "n_loso_same_direction": int(loso["loso_all_same_direction"].sum()),
                "n_loso_significant_all_folds": int(loso["loso_n_sig_of_6"].eq(6).sum()),
            },
            "meta_arms": {name: {
                "contrast_ids": list(arms[name]), "min_k": MIN_K[name], "n_tested": len(frame),
                **{f"n_fdr_{method}_lt_0_05": int(frame[f"padj_{method}"].lt(0.05).sum()) for method in TESTS},
            } for name, frame in meta.items()},
            "methods": {
                "deseq2": "Separate unshrunk treated vs control models with gene counts >=10 in >=min(n_control,n_treated) samples.",
                "meta": "REML Wald z and unmodified Knapp–Hartung t tests, each BH-adjusted over all eligible genes per arm.",
                "loso": "Fit all k>=3 genes per omission with fold-level BH. Unqualified LOSO FDR columns use REML Wald.",
                "pairwise": "Long-form matrices with 18×18 ordered contrast pairs and pair-specific gene overlap.",
            },
            "deseq2_warnings": fit_warnings,
            "deseq2_reused": args.skip_deseq2,
        }
        (stage / handoff_path).parent.mkdir()
        (stage / handoff_path).write_text(yaml.safe_dump(handoff, sort_keys=False, allow_unicode=True), encoding="utf-8")
        for path in [*outputs, handoff_path]:
            (args.output_root / path).parent.mkdir(parents=True, exist_ok=True)
            (stage / path).replace(args.output_root / path)
    finally:
        rmtree(stage)
    print(f"T04 published {len(de)} contrast fits, {len(meta)} meta-analyses and {len(loso)} soil LOSO rows.")


if __name__ == "__main__":
    main()
