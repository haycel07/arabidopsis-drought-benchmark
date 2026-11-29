"""Load approved sample rows and publish auditable ML artifacts."""

from contextlib import contextmanager
import csv
from datetime import datetime, timedelta, timezone
from hashlib import file_digest
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, roc_auc_score
import yaml


ROOT = Path(__file__).resolve().parents[1]
REPRESENTATIONS = ("log2cpm", "rank")
SOIL_SPLIT = "soil_discovery"
ABA_SPLIT = "mimic_aba"
MANNITOL_SPLIT = "mimic_mannitol"
BULK_SPLIT = "paired_plate_sensitivity"
DEVELOPMENT_IDS = {
    SOIL_SPLIT: ("GSE134945", "GSE181083", "GSE196602", "GSE201379", "GSE206890", "GSE220276"),
    ABA_SPLIT: ("GSE135607", "GSE225062", "GSE236189"),
    MANNITOL_SPLIT: ("GSE60870", "GSE306047", "GSE339443"),
    BULK_SPLIT: ("GSE220276_Bulk3",),
}
METRICS = ("roc_auc", "average_precision", "balanced_accuracy", "f1", "sensitivity", "specificity")


def quant_dir():
    config = yaml.safe_load((ROOT / "config/project_config.yaml").read_text(encoding="utf-8"))
    return Path(config["paths"]["quant_dir"])


def selected_lines(path, wanted, key=lambda first: first):
    """Pass only allowlisted rows to the TSV parser."""
    with path.open(encoding="utf-8-sig") as source:
        yield next(source)
        for line in source:
            if key(line.partition("\t")[0]) in wanted:
                yield line


def load_samples(contrast_ids):
    approved = set(contrast_ids)
    manifest = pd.DataFrame(csv.DictReader(
        selected_lines(ROOT / "config/split_manifest.tsv", approved), delimiter="\t"))
    keys = ["contrast_id", "gse", "study_group_id", "split", "paradigm"]
    if set(manifest["contrast_id"]) != approved or not manifest["contrast_id"].is_unique:
        raise ValueError("Requested contrasts do not match the frozen manifest")
    samples = pd.DataFrame(csv.DictReader(
        selected_lines(ROOT / "metadata/samples.tsv", approved, lambda uid: uid.partition("__")[0]),
        delimiter="\t")).set_index("sample_uid")
    if (not samples.index.is_unique or not samples["condition"].isin(["control", "treated"]).all()
            or set(samples["contrast_id"]) != approved
            or not samples[keys].drop_duplicates().sort_values(keys).reset_index(drop=True).equals(
                manifest[keys].sort_values(keys).reset_index(drop=True))
            or not samples.groupby("contrast_id")["condition"].nunique().eq(2).all()):
        raise ValueError("Sample metadata failed frozen membership or condition checks")
    samples["label"] = samples["condition"].eq("treated").astype(int)
    return samples


def development_samples(include_bulk=False):
    ids = {split: values for split, values in DEVELOPMENT_IDS.items() if include_bulk or split != BULK_SPLIT}
    samples = load_samples(cid for values in ids.values() for cid in values)
    counts = {SOIL_SPLIT: 52, ABA_SPLIT: 18, MANNITOL_SPLIT: 18, BULK_SPLIT: 6}
    for split, allowed in ids.items():
        arm = samples.loc[samples["split"].eq(split)]
        if (set(arm["contrast_id"]) != set(allowed) or len(arm) != counts[split]
                or arm["study_group_id"].nunique() != len(allowed)):
            raise ValueError(f"Unexpected frozen cohort: {split}")
    return samples


def load_expression(path, sample_index):
    rows = csv.reader(selected_lines(path, set(sample_index)), delimiter="\t")
    header = next(rows)
    if header[0] != "sample_uid" or len(set(header)) != len(header):
        raise ValueError(f"Invalid expression matrix header: {path}")
    values = {}
    for uid, *expression in rows:
        if uid in values or len(expression) != len(header) - 1:
            raise ValueError(f"Duplicate or malformed expression row: {uid}")
        values[uid] = np.asarray(expression, dtype=float)
    if set(values) != set(sample_index):
        raise ValueError(f"Requested samples missing from {path}")
    matrix = pd.DataFrame([values[uid] for uid in sample_index], index=sample_index, columns=header[1:])
    if not np.isfinite(matrix.to_numpy()).all():
        raise ValueError(f"Non-finite expression values in {path}")
    return matrix


def study_groups(samples):
    return sorted(samples["study_group_id"].unique())


def require_independent(source, target):
    if set(study_groups(source)).intersection(study_groups(target)):
        raise ValueError("A study group occurs on both sides of a prediction")


def predict(estimator, matrix, train, evaluation, **context):
    require_independent(train, evaluation)
    fields = ["contrast_id", "study_group_id", "split", "paradigm", "condition", "label"]
    rows = evaluation[fields].reset_index().assign(**context, train_study_groups="|".join(study_groups(train)))
    return rows.assign(probability=estimator.predict_proba(matrix.loc[evaluation.index])[:, 1])


def scores(labels, probabilities):
    decisions = np.asarray(probabilities) >= 0.5
    tn, fp, fn, tp = confusion_matrix(labels, decisions, labels=[0, 1]).ravel()
    if tn + fp == 0 or fn + tp == 0:
        raise ValueError("Evaluation requires both conditions")
    sensitivity, specificity = tp / (tp + fn), tn / (tn + fp)
    return dict(
        roc_auc=roc_auc_score(labels, probabilities), average_precision=average_precision_score(labels, probabilities),
        balanced_accuracy=(sensitivity + specificity) / 2, f1=f1_score(labels, decisions, zero_division=0),
        sensitivity=sensitivity, specificity=specificity,
    )


def study_metrics(predictions, keys):
    rows = []
    for _, block in predictions.groupby([*keys, "contrast_id", "study_group_id"], sort=False):
        fields = dict(block.iloc[0][[*keys, "contrast_id", "study_group_id"]])
        rows.append({**fields, "n_samples": len(block), **scores(block["label"], block["probability"])})
    return pd.DataFrame(rows)


def macro_metrics(by_study, keys):
    grouped = by_study.groupby(keys, sort=False)
    scores_by_study = grouped[list(METRICS)].agg(["mean", "min", "max"])
    scores_by_study.columns = [f"{metric}_{statistic}" for metric, statistic in scores_by_study]
    return (scores_by_study.assign(n_studies=grouped.size(), n_samples=grouped["n_samples"].sum())
            .reset_index())


def study_and_macro(predictions, keys):
    by_study = study_metrics(predictions, keys).assign(aggregation="study", n_studies=1)
    macro = macro_metrics(by_study, keys).assign(aggregation="study_macro")
    macro = macro.rename(columns={col: col.removesuffix("_mean") for col in macro if col.endswith("_mean")})
    return pd.concat([by_study, macro], ignore_index=True)


@contextmanager
def atomic_path(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        yield temporary
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_table(path, frame):
    with atomic_path(path) as temporary:
        frame.to_csv(temporary, sep="\t", index=False, na_rep="NA", lineterminator="\n")


def write_handoff(stage, next_stage, filename, inputs, outputs, **details):
    path = f"logs/handoff_{stage}.yaml"
    data = {
        "stage": stage, "status": "passed", "next_stage": next_stage, "protocol_version": "v1.2.2",
        "completed_at_cst": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        "command": f"python scripts/{filename}", "verification_command": "python tests/test_t05_t06_ml.py",
        "inputs": [Path(item).as_posix() for item in inputs], "outputs": [*outputs, path],
        "versions": {name: version(name) for name in ("numpy", "scipy", "pandas", "scikit-learn", "xgboost", "joblib")},
        **details,
    }
    with atomic_path(ROOT / path) as temporary:
        temporary.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def sha256(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()
