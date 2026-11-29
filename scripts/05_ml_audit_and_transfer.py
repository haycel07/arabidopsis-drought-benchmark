#!/usr/bin/env python3
"""Run the research-level discovery audit and bidirectional paradigm transfers."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib import import_module
from itertools import combinations, product
import json
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold
from threadpoolctl import threadpool_limits

from ml_data import (
    ABA_SPLIT, BULK_SPLIT, DEVELOPMENT_IDS, MANNITOL_SPLIT, REPRESENTATIONS, ROOT, SOIL_SPLIT,
    development_samples, load_expression, macro_metrics, predict, quant_dir, scores, study_groups,
    study_and_macro, study_metrics, write_handoff, write_table,
)
from ml_models import (
    AUDIT_MODELS, CORE_MODELS, ELASTIC, L1, META, SEED, TRANSFER_MODELS, XGB,
    coefficients, fit_model, fit_on, fit_select, mean_jaccard, selected_features,
)


L0 = "L0_LeakFree_Nested_LOSO"
L1_LEAK = "L1_PreScreen_Leak_LOSO"
L2_LEAK = "L2_RandomSampleCV_Leak"
L3_LEAK = "L3_DoubleLeak_PreScreen_RandomCV"
NULL = "Permuted_Null_L0"
AUDIT_REPRESENTATION = "log2cpm"
TRANSFER_TARGETS = {
    "Soil_Discovery": ("Mimic_All", "Mimic_ABA", "Mimic_Mannitol"),
    "Soil_Discovery_noGSE220276": ("GSE220276_Bulk3",),
    "Mimic_All": ("Soil_Discovery",),
    "Mimic_ABA": ("Soil_Discovery", "Mimic_Mannitol"),
    "Mimic_Mannitol": ("Soil_Discovery", "Mimic_ABA"),
}


def meta_panel(deg_dir, mapping):
    # Every requested file originates from the soil development allowlist.
    estimates = {group: pd.read_csv(deg_dir / f"{cid}_deseq2.tsv", sep="\t", index_col="AGI",
                                    usecols=["AGI", "log2FoldChange", "lfcSE"], float_precision="round_trip")
                 for group, cid in mapping}
    effects = pd.DataFrame({key: table["log2FoldChange"] for key, table in estimates.items()})
    errors = pd.DataFrame({key: table["lfcSE"] for key, table in estimates.items()})
    meta = import_module("04_deseq2_meta").meta_analyze(effects, errors, min_k=ceil(0.6 * len(mapping)))
    eligible = meta.loc[meta["padj_reml"].lt(0.05) & meta["direction_concordance"].ge(0.8)]
    order = eligible["beta"].abs().sort_index().sort_values(ascending=False, kind="stable")
    return tuple(group for group, _ in mapping), order.index.to_list()


def build_meta_panels(pool, deg_dir, soil):
    mapping = tuple(sorted(soil[["study_group_id", "contrast_id"]].drop_duplicates()
                           .itertuples(index=False, name=None)))
    # Five studies for the outer refits, four for each inner selection.
    jobs = [pool.submit(meta_panel, deg_dir, subset) for n in (4, 5) for subset in combinations(mapping, n)]
    panels = dict(job.result() for job in as_completed(jobs))
    print(f"T05 fold-local REML panels: {len(panels)}", flush=True)
    return panels


def init_worker(samples, matrices, panels):
    global MATRICES, META_PANELS, SOIL, ARMS, PRESCREENED, THREAD_LIMIT
    THREAD_LIMIT = threadpool_limits(limits=1)
    MATRICES, META_PANELS = matrices, panels
    SOIL = samples.loc[samples["split"].eq(SOIL_SPLIT)]
    bulk = samples.loc[samples["split"].eq(BULK_SPLIT)]
    aba, mannitol = (samples.loc[samples["split"].eq(arm)] for arm in (ABA_SPLIT, MANNITOL_SPLIT))
    ARMS = {
        "Soil_Discovery": SOIL,
        "Soil_Discovery_noGSE220276": SOIL.loc[~SOIL["study_group_id"].isin(study_groups(bulk))],
        "GSE220276_Bulk3": bulk, "Mimic_All": pd.concat([aba, mannitol]),
        "Mimic_ABA": aba, "Mimic_Mannitol": mannitol,
    }
    PRESCREENED = None


def loso_fold(representation, held_out):
    matrix = MATRICES[representation]
    train, test = (SOIL.loc[mask] for mask in (SOIL["study_group_id"].ne(held_out), SOIL["study_group_id"].eq(held_out)))
    names = (*CORE_MODELS, XGB) if representation == AUDIT_REPRESENTATION else CORE_MODELS
    predictions, sparse, selection = [], {}, {}
    for name in names:
        model, params = fit_on(name, matrix, train, meta=META_PANELS)
        predictions.append(predict(model, matrix, train, test, representation=representation, model=name,
                                   best_params=json.dumps(params, sort_keys=True)))
        if name in (L1, ELASTIC):
            sparse[name] = coefficients(model)
        if name in AUDIT_MODELS:
            selection[name] = selected_features(model)
    return pd.concat(predictions, ignore_index=True), sparse, selection


def feature_stability(results):
    rows = []
    for representation, name in product(REPRESENTATIONS, (L1, ELASTIC)):
        folds = {study: fold[1][name] for (rep, study), fold in results.items() if rep == representation}
        nonzero = [set(s.index[s.ne(0)]) for s in folds.values()]
        jaccard = mean_jaccard(nonzero)
        coefficients_by_study = pd.DataFrame(folds).fillna(0)
        for gene, values in coefficients_by_study.loc[coefficients_by_study.ne(0).any(axis=1)].iterrows():
            active = values.loc[values.ne(0)]
            rows.append(dict(
                representation=representation, model=name, AGI=gene, n_selected_folds=len(active),
                selection_frequency=len(active) / len(folds), mean_coefficient=values.mean(),
                mean_coefficient_when_selected=active.mean(),
                sign_consistency=max(active.gt(0).mean(), active.lt(0).mean()),
                mean_pairwise_jaccard=jaccard,
                selected_in_studies="|".join(active.index),
            ))
    return pd.DataFrame(rows)


def transfer(representation, source, name):
    matrix = MATRICES[representation]
    train = ARMS[source]
    model, params = fit_on(name, matrix, train)
    return pd.concat([
        predict(model, matrix, train, ARMS[target], representation=representation, model=name,
                source=source, target=target, best_params=json.dumps(params, sort_keys=True))
        for target in TRANSFER_TARGETS[source]
    ], ignore_index=True)


def permute_within_study(y, study, seed):
    rng = np.random.default_rng(seed)
    labels = y.copy()
    for group in sorted(set(study)):
        mask = study == group
        labels[mask] = rng.permutation(y[mask])
    return labels


def audit_scores(y, probabilities, groups, selected):
    by_study = [scores(y[groups == group], probabilities[groups == group]) for group in sorted(set(groups))]
    return dict(roc_auc=float(np.mean([row["roc_auc"] for row in by_study])),
                balanced_accuracy=float(np.mean([row["balanced_accuracy"] for row in by_study])),
                feature_jaccard_mean=mean_jaccard(selected))


def audit_repeat(protocol, seed, name):
    global PRESCREENED
    matrix = MATRICES[AUDIT_REPRESENTATION].loc[SOIL.index]
    y = SOIL["label"].to_numpy()
    groups = SOIL["study_group_id"].to_numpy()
    if protocol in (L1_LEAK, L3_LEAK):
        if PRESCREENED is None:
            screen = fit_select(SelectKBest(f_classif, k=100), matrix, y)
            PRESCREENED = matrix.loc[:, screen.get_support()]
        matrix = PRESCREENED
    if protocol == NULL:
        y = permute_within_study(y, groups, seed)
    random_cv = protocol in (L2_LEAK, L3_LEAK)
    if random_cv:
        splits = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(matrix, y)
    else:
        splits = LeaveOneGroupOut().split(matrix, y, groups)
    probabilities = np.full(len(y), np.nan)
    features = []
    for train, test in splits:
        model, _ = fit_model(name, matrix.iloc[train], y[train], groups[train],
                             cv="random" if random_cv else "study", seed=seed)
        probabilities[test] = model.predict_proba(matrix.iloc[test])[:, 1]
        features.append(selected_features(model))
    return audit_scores(y, probabilities, groups, features)


def leakage_comparison(loso, results, repeats):
    keys = ["roc_auc", "balanced_accuracy", "feature_jaccard_mean"]
    rows = []
    for name in AUDIT_MODELS:
        folds = [fold[2][name] for (rep, _), fold in results.items() if rep == AUDIT_REPRESENTATION]
        predictions = loso.loc[loso["representation"].eq(AUDIT_REPRESENTATION) & loso["model"].eq(name)]
        l0 = audit_scores(predictions["label"].to_numpy(), predictions["probability"].to_numpy(),
                          predictions["study_group_id"].to_numpy(), folds)
        for protocol in (L0, L1_LEAK, L2_LEAK, L3_LEAK, NULL):
            samples = [l0] if protocol == L0 else [
                row for (level, _, model), row in repeats.items() if level == protocol and name == model]
            observations = pd.DataFrame(samples)[keys]
            means = observations.mean()
            rows.append({
                "representation": AUDIT_REPRESENTATION, "model": name, "protocol": protocol,
                "n_repeats": len(samples), "n_outer_folds": 5 if protocol in (L2_LEAK, L3_LEAK) else 6,
                **means.to_dict(), **observations.std(ddof=1).fillna(0).add_suffix("_sd").to_dict(),
                "delta_auc": means["roc_auc"] - l0["roc_auc"],
                "delta_bacc": means["balanced_accuracy"] - l0["balanced_accuracy"],
            })
    return pd.DataFrame(rows)


def experiments(workers, samples, matrices, panels):
    soil = samples.loc[samples["split"].eq(SOIL_SPLIT)]
    groups = soil["study_group_id"].to_numpy()
    held_out = [groups[test[0]] for _, test in LeaveOneGroupOut().split(soil, groups=groups)]
    designs = {
        "LOSO": (loso_fold, list(product(REPRESENTATIONS, held_out))),
        "transfer": (transfer, list(product(REPRESENTATIONS, TRANSFER_TARGETS, TRANSFER_MODELS))),
        "audit": (audit_repeat, [(level, seed, name)
                                 for level, seeds in ((L1_LEAK, [SEED]), (L2_LEAK, range(SEED, SEED + 10)),
                                                      (L3_LEAK, range(SEED, SEED + 10)),
                                                      (NULL, range(SEED + 1000, SEED + 1020)))
                                 for seed, name in product(seeds, AUDIT_MODELS)]),
    }
    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker,
                             initargs=(samples, matrices, panels)) as pool:
        jobs = {pool.submit(fn, *key): (stage, key) for stage, (fn, keys) in designs.items() for key in keys}
        completed = {}
        try:
            for count, job in enumerate(as_completed(jobs), 1):
                completed[jobs[job]] = job.result()
                if count % 10 == 0 or count == len(jobs):
                    print(f"T05 model jobs: {count}/{len(jobs)}", flush=True)
        except BaseException:
            for job in jobs:
                job.cancel()
            raise
    return [{key: completed[(stage, key)] for key in keys} for stage, (_, keys) in designs.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--deg-dir", type=Path, default=ROOT / "results/deg")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    samples = development_samples(include_bulk=True)
    expression_paths = {name: quant_dir() / f"unified_{name}.tsv" for name in REPRESENTATIONS}
    matrices = {name: load_expression(path, samples.index) for name, path in expression_paths.items()}
    if not matrices["log2cpm"].columns.equals(matrices["rank"].columns):
        raise ValueError("The two representations must share the same ordered AGI universe")
    soil = samples.loc[samples["split"].eq(SOIL_SPLIT)]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=threadpool_limits, initargs=(1,)) as pool:
        panels = build_meta_panels(pool, args.deg_dir, soil)
    loso_folds, transfer_fits, audit_repeats = experiments(args.workers, samples, matrices, panels)
    audit_loso = pd.concat([fold[0] for fold in loso_folds.values()], ignore_index=True)
    loso = audit_loso.loc[audit_loso["model"].ne(XGB)]
    loso_by_study = study_metrics(loso, ["representation", "model"])
    loso_summary = macro_metrics(loso_by_study, ["representation", "model"])
    cross = pd.concat(list(transfer_fits.values()), ignore_index=True)
    cross_keys = ["representation", "model", "source", "target"]
    outputs = {
        "loso_predictions": loso, "loso_metrics_by_study": loso_by_study, "loso_summary": loso_summary,
        "feature_stability": feature_stability(loso_folds),
        "leakage_audit_comparison": leakage_comparison(audit_loso, loso_folds, audit_repeats),
        "cross_paradigm_transfer": study_and_macro(cross, cross_keys),
        "cross_paradigm_predictions": cross,
    }
    for name, frame in outputs.items():
        write_table(ROOT / f"results/ml/{name}.tsv", frame)
    deg_tables = [args.deg_dir / f"{cid}_deseq2.tsv" for cid in DEVELOPMENT_IDS[SOIL_SPLIT]]
    write_handoff("T05", "T06", Path(__file__).name,
                  ["config/project_config.yaml", "config/split_manifest.tsv", "metadata/samples.tsv",
                   *expression_paths.values(), *deg_tables],
                  [f"results/ml/{name}.tsv" for name in outputs],
                  parameters={"workers": args.workers, "deg_dir": args.deg_dir.as_posix(), "random_seed": SEED},
                  methods={
                      "sample_scope": "Frozen development allowlist plus matched plate; TSV parsers receive only allowed rows.",
                      "feature_universe": "T03's prespecified common AGI universe in both unified matrices; transformations are per sample.",
                      "tuning": "Inner validation-fold macro AUC, then balanced accuracy and grid order; threshold 0.5.",
                      "meta": "Recompute REML and BH on each inner or outer training study subset; ceil(0.6*n) studies, FDR <0.05, concordance >=0.8; cap K at eligible genes; empty panels use an intercept-only predictor.",
                      "audit": "Fixed log2cpm representation, study-macro metrics across OOF predictions for every protocol, SD across repeat means. Repeated random CV pairs seeds 42–51; within-study label permutation seeds 1042–1061.",
                      "stability": "Pairwise mean Jaccard across outer-fold nonzero coefficients or tree input panels; empty-empty is 1. Mean coefficient includes zero in skipped folds.",
                      "transfer": "Refit with source-only grouped tuning; enforce disjoint study groups for every source-to-target path.",
                  },
                  observed_results={"n_soil_discovery_samples": len(soil), "n_mimic_samples": 36,
                                    "n_matched_plate_samples": 6, "n_common_genes": matrices["rank"].shape[1],
                                    "n_loso_predictions": len(loso), "n_transfer_predictions": len(cross),
                                    "n_meta_panels": len(panels), "n_permutation_repeats": 20})
    print("T05 published LOSO, leakage audit, feature stability and transfer results.", flush=True)


if __name__ == "__main__":
    main()
