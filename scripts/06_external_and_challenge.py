#!/usr/bin/env python3
"""Freeze the soil model before opening either evaluation cohort."""

from datetime import datetime, timedelta, timezone
from hashlib import sha256 as digest
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from threadpoolctl import threadpool_limits

from ml_data import (
    ABA_SPLIT, MANNITOL_SPLIT, REPRESENTATIONS, ROOT, SOIL_SPLIT, atomic_path, development_samples,
    load_expression, load_samples, predict, quant_dir, scores, sha256, study_groups, study_and_macro,
    write_handoff, write_table,
)
from ml_models import ELASTIC, L1, MARKERS, SEED, coefficients, fit_on


SUMMARY = Path("results/ml/loso_summary.tsv")
MODEL = Path("results/validation/frozen_model.joblib")
FEATURES = Path("results/validation/frozen_model_features.tsv")
MANIFEST = Path("results/validation/frozen_model_manifest.json")
HANDOFF = Path("logs/handoff_T06.yaml")
EVAL_IDS = {
    "soil_external": ("GSE222529", "GSE248433"),
    "challenge_non_drought": ("GSE339580_salt", "GSE339580_heat", "GSE311803"),
}
SELECTION_RULE = (
    "Among L1_LogReg and ElasticNet_LogReg on log2cpm and rank from nested soil LOSO, "
    "maximize the equal-weight mean of study-macro ROC-AUC and balanced accuracy; "
    "break ties by ROC-AUC, balanced accuracy, L1 before ElasticNet, then log2cpm before rank."
)


def select_winner(summary):
    results = pd.read_csv(summary, sep="\t")
    candidates = results.loc[results["model"].isin([L1, ELASTIC])].copy()
    metrics = ["roc_auc_mean", "balanced_accuracy_mean"]
    if (set(zip(candidates["representation"], candidates["model"]))
            != {(representation, name) for representation in REPRESENTATIONS for name in (L1, ELASTIC)}
            or len(candidates) != 4 or not candidates["n_studies"].eq(6).all()
            or not candidates["n_samples"].eq(52).all()
            or not all(candidates[metric].between(0, 1).all() for metric in metrics)):
        raise ValueError("Six-study LOSO metrics are required for all sparse candidates")
    candidates["selection_score"] = candidates[metrics].mean(axis=1)
    candidates["model_order"] = candidates["model"].map({L1: 0, ELASTIC: 1})
    candidates["representation_order"] = candidates["representation"].map(dict(zip(REPRESENTATIONS, range(2))))
    return candidates.sort_values(["selection_score", *metrics, "model_order", "representation_order"],
                                  ascending=[False, False, False, True, True]).iloc[0]


def training_digest(matrix, samples):
    """Bind the frozen model and all comparator training rows to one input snapshot."""
    fingerprint = digest()
    fields = ["contrast_id", "study_group_id", "split", "condition"]
    fingerprint.update(samples[fields].to_csv(sep="\t", lineterminator="\n").encode("utf-8"))
    fingerprint.update("\t".join(matrix.columns).encode("utf-8"))
    fingerprint.update(np.asarray(matrix, dtype="<f8").tobytes(order="C"))
    return fingerprint.hexdigest()


def load_frozen(summary_hash):
    frozen = json.loads((ROOT / MANIFEST).read_text(encoding="utf-8"))
    if (frozen["selection_input_sha256"] != summary_hash or frozen["model_path"] != MODEL.as_posix()
            or frozen["model_sha256"] != sha256(ROOT / MODEL)
            or frozen["features_sha256"] != sha256(ROOT / FEATURES)):
        raise ValueError("The frozen model or its provenance failed SHA256 verification")
    return frozen, joblib.load(ROOT / MODEL)


def freeze(matrix, soil, selection, summary_hash, development_hash):
    model, params = fit_on(selection["model"], matrix, soil)
    nonzero = coefficients(model).loc[lambda values: values.ne(0)]
    ordered = nonzero.abs().sort_values(ascending=False, kind="stable").index
    features = nonzero.loc[ordered].rename("coefficient").rename_axis("AGI").reset_index()
    if features.empty:
        raise ValueError("The selected sparse model has no nonzero features after refitting")
    with atomic_path(ROOT / MODEL) as temporary:
        joblib.dump(model, temporary, compress=3)
    write_table(ROOT / FEATURES, features)
    manifest = {
        "protocol_version": "v1.2.2",
        "frozen_at_cst": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        "representation": selection["representation"], "model": selection["model"],
        "selection_rule": SELECTION_RULE, "selection_input_path": SUMMARY.as_posix(),
        "selection_input_sha256": summary_hash, "selection_score": float(selection["selection_score"]),
        "development_input_sha256": development_hash,
        "loso_roc_auc_mean": float(selection["roc_auc_mean"]),
        "loso_balanced_accuracy_mean": float(selection["balanced_accuracy_mean"]),
        "model_path": MODEL.as_posix(), "model_sha256": sha256(ROOT / MODEL),
        "features_path": FEATURES.as_posix(), "features_sha256": sha256(ROOT / FEATURES),
        "n_nonzero_features": len(features), "train_study_groups": study_groups(soil),
        "n_train_samples": len(soil), "best_params": params, "decision_threshold": 0.5, "random_seed": SEED,
        "coefficient_scale": "Standardized training features; positive coefficients favor the treated class.",
    }
    with atomic_path(ROOT / MANIFEST) as temporary:
        temporary.write_text(json.dumps(manifest, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    return load_frozen(summary_hash)


def evaluation_samples():
    samples = load_samples(cid for ids in EVAL_IDS.values() for cid in ids)
    for split, count in (("soil_external", 18), ("challenge_non_drought", 22)):
        arm = samples.loc[samples["split"].eq(split)]
        if len(arm) != count or set(arm["contrast_id"]) != set(EVAL_IDS[split]):
            raise ValueError(f"Unexpected number of samples or contrasts in {split}")
    return samples


def challenge_metrics(predictions):
    keys = ["representation", "model", "contrast_id", "study_group_id", "paradigm"]
    rows = []
    for _, block in predictions.groupby(keys, sort=False):
        control = block.loc[block["label"].eq(0), "probability"]
        treated = block.loc[block["label"].eq(1), "probability"]
        rows.append({
            **dict(block.iloc[0][keys]), "n_control": len(control), "n_treated": len(treated),
            "control_mean_probability": control.mean(), "stress_mean_probability": treated.mean(),
            "control_drought_call_rate": control.ge(0.5).mean(), "stress_drought_call_rate": treated.ge(0.5).mean(),
            "false_positive_drought_rate": block["probability"].ge(0.5).mean(),
            "roc_auc": scores(block["label"], block["probability"])["roc_auc"],
        })
    return pd.DataFrame(rows)


def main():
    summary_hash = sha256(ROOT / SUMMARY)
    if (ROOT / HANDOFF).is_file():
        load_frozen(summary_hash)
        handoff = yaml.safe_load((ROOT / HANDOFF).read_text(encoding="utf-8"))
        if handoff["status"] != "passed" or any(not (ROOT / path).is_file() for path in handoff["outputs"]):
            raise ValueError("Existing T06 handoff has incomplete outputs")
        print("T06 evaluation already published for this frozen model.", flush=True)
        return

    t05 = yaml.safe_load((ROOT / "logs/handoff_T05.yaml").read_text(encoding="utf-8"))
    if t05["stage"] != "T05" or t05["status"] != "passed" or SUMMARY.as_posix() not in t05["outputs"]:
        raise ValueError("A completed T05 handoff is required before freezing")
    samples = development_samples()
    soil = samples.loc[samples["split"].eq(SOIL_SPLIT)]
    already_frozen = (ROOT / MANIFEST).is_file()
    if already_frozen:
        frozen, soil_model = load_frozen(summary_hash)
        representation = frozen["representation"]
    else:
        selected = select_winner(ROOT / SUMMARY)
        representation = selected["representation"]
    expression_path = quant_dir() / f"unified_{representation}.tsv"
    development = load_expression(expression_path, samples.index)
    development_hash = training_digest(development, samples)
    with threadpool_limits(limits=1):
        if not already_frozen:
            frozen, soil_model = freeze(development, soil, selected, summary_hash, development_hash)
        if (frozen["train_study_groups"] != study_groups(soil) or frozen["n_train_samples"] != len(soil)
                or frozen["development_input_sha256"] != development_hash):
            raise ValueError("Frozen soil training cohort failed validation")
        print(f"T06 frozen: {frozen['model']} {representation}, "
              f"{frozen['n_nonzero_features']} nonzero coefficients, SHA256 {frozen['model_sha256']}", flush=True)

        # All comparators complete their training before any target rows are parsed.
        marker_model, marker_params = fit_on(MARKERS, development, soil)
        soil_comparators = [("Frozen_Soil", "Soil_Discovery", soil, soil_model, frozen["best_params"]),
                            (MARKERS, "Soil_Discovery", soil, marker_model, marker_params)]
        comparators = list(soil_comparators)
        for arm, splits in (("Mimic_All", [ABA_SPLIT, MANNITOL_SPLIT]), ("Mimic_ABA", [ABA_SPLIT]),
                            ("Mimic_Mannitol", [MANNITOL_SPLIT])):
            train = samples.loc[samples["split"].isin(splits)]
            model, params = fit_on(frozen["model"], development, train)
            comparators.append((f"{arm}_Model", arm, train, model, params))

        targets = evaluation_samples()
        matrix = load_expression(expression_path, targets.index)
        external = targets.loc[targets["split"].eq("soil_external")]
        challenge = targets.loc[targets["split"].eq("challenge_non_drought")]
        external_predictions = pd.concat([
            predict(model, matrix, train, external, model=name, representation=representation, training_arm=arm,
                    best_params=json.dumps(params, sort_keys=True))
            for name, arm, train, model, params in comparators
        ], ignore_index=True)
        challenge_predictions = pd.concat([
            predict(model, matrix, train, challenge, model=name, representation=representation, training_arm=arm,
                    best_params=json.dumps(params, sort_keys=True))
            for name, arm, train, model, params in soil_comparators
        ], ignore_index=True)

    outputs = {
        "external_predictions": external_predictions,
        "external_metrics": study_and_macro(external_predictions, ["representation", "model", "training_arm"]),
        "challenge_predictions": challenge_predictions, "challenge_metrics": challenge_metrics(challenge_predictions),
    }
    for name, frame in outputs.items():
        write_table(ROOT / f"results/validation/{name}.tsv", frame)
    write_handoff("T06", "T07", Path(__file__).name,
                  ["config/project_config.yaml", "config/split_manifest.tsv", "metadata/samples.tsv",
                   "logs/handoff_T05.yaml", SUMMARY, expression_path],
                  [path.as_posix() for path in [MODEL, MANIFEST, FEATURES,
                   *(Path(f"results/validation/{name}.tsv") for name in outputs)]],
                  freeze=frozen, methods={
                      "external": "Report study-specific metrics and equal-weight study macro averages; freeze selection and fit comparators before reading evaluation samples.",
                      "mimic": "Frozen soil model's representation and model family with source-only grouped tuning for each comparator.",
                      "challenge": "Treated vs. control ROC-AUC is a non-drought stress-response measure; drought call rates use probability >=0.5 for controls, treated and pooled.",
                  },
                  observed_results={"n_external_samples": len(external), "n_challenge_samples": len(challenge),
                                    "n_external_models": len(comparators), "n_challenge_models": len(soil_comparators)})
    print("T06 published external and non-drought challenge results.", flush=True)


if __name__ == "__main__":
    main()
