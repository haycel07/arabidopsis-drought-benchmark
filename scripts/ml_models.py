"""Train-only preprocessing, cross-validation, and feature attribution."""

from collections import defaultdict
from itertools import combinations
import warnings

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold, ParameterGrid, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


SEED = 42
L1 = "L1_LogReg"
ELASTIC = "ElasticNet_LogReg"
RF = "RandomForest"
XGB = "XGBoost"
MARKERS = "KnownMarkers_LR"
DUMMY = "DummyClassifier"
META = "MetaInFold_L1_LogReg"
TRANSFER_MODELS = (L1, ELASTIC, RF, MARKERS)
CORE_MODELS = (DUMMY, MARKERS, L1, ELASTIC, RF, META)
AUDIT_MODELS = (L1, RF, XGB)
REFERENCE_GENES = ("AT5G52310", "AT5G52300", "AT5G66400", "AT5G05410", "AT3G14440",
                   "AT2G33380", "AT1G45249", "AT4G34000", "AT2G39800")


CONSTANT_FEATURE_WARNING = r"(?s)Features .* are constant"


def logistic(kind, **params):
    if tuple(int(part) for part in sklearn.__version__.split(".")[:2]) >= (1, 8):
        ratio = {"l1": 1.0, "l2": 0.0, "elasticnet": 0.5}[kind]
        return LogisticRegression(l1_ratio=ratio, class_weight="balanced", random_state=SEED, **params)
    return LogisticRegression(penalty=kind, class_weight="balanced", random_state=SEED, **params)


def spec(name):
    """Return fold-selected feature counts, classifier, and classifier search space."""
    if name == L1:
        return (50, 200, 500), logistic("l1", solver="liblinear"), {"clf__C": [0.1, 0.5, 2., 10.]}
    if name == ELASTIC:
        return (50, 200), logistic("elasticnet", solver="saga", max_iter=5000), {
            "clf__l1_ratio": [0.2, 0.5], "clf__C": [0.1, 1., 5.]}
    if name == RF:
        return (100, 300), RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=SEED, n_jobs=1
        ), {"clf__max_depth": [3, None], "clf__min_samples_leaf": [2, 4]}
    if name == XGB:
        from xgboost import XGBClassifier

        return (100,), XGBClassifier(
            n_estimators=100, learning_rate=0.1, tree_method="hist", max_bin=32,
            eval_metric="logloss", random_state=SEED, n_jobs=1,
        ), {"clf__max_depth": [2, 3]}
    if name == META:
        return (30, 80, 150), logistic("l1", solver="liblinear"), {
            "clf__C": [0.1, 0.5, 2., 10.], "kind": ["l1", "l2"]}
    raise ValueError(f"Unknown model: {name}")


def select_columns(genes):
    return ColumnTransformer([("genes", "passthrough", list(genes))], verbose_feature_names_out=False)


def fit_select(selector, X, y):
    with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
        warnings.filterwarnings("ignore", message=CONSTANT_FEATURE_WARNING, category=UserWarning)
        return selector.fit(X, y)


def f_preprocess(X, y, V, counts, scaled):
    """Share the fold's F statistics across k and classifier configurations."""
    variance = VarianceThreshold()
    reduced = variance.fit_transform(X)
    validation = variance.transform(V)
    selector = fit_select(SelectKBest(f_classif, k="all"), reduced, y)
    for k in counts:
        selector.k = min(k, reduced.shape[1])
        x, v = selector.transform(reduced), selector.transform(validation)
        if scaled:
            scaler = StandardScaler()
            x, v = scaler.fit_transform(x), scaler.transform(v)
        yield k, x, v


def meta_genes(meta, groups, columns, k):
    return [gene for gene in meta[tuple(sorted(set(groups)))] if gene in columns][:k]


def meta_preprocess(X, V, meta, groups, counts):
    for k in counts:
        genes = meta_genes(meta, groups, X.columns, k)
        if genes:
            scaler = StandardScaler()
            yield k, scaler.fit_transform(X[genes]), scaler.transform(V[genes])
        else:
            yield k, np.zeros((len(X), 1)), np.zeros((len(V), 1))


def make_classifier(base, params):
    if "kind" in params:
        return logistic(params["kind"], solver="liblinear", C=params["clf__C"])
    return clone(base).set_params(**{key.removeprefix("clf__"): value for key, value in params.items()})


def fit_model(name, X, y, groups, *, cv="study", seed=SEED, meta=None):
    """Select parameters by inner macro AUC, then balanced accuracy, then grid order."""
    if name == DUMMY:
        return Pipeline([("clf", DummyClassifier(strategy="prior"))]).fit(X, y), {}
    if name == MARKERS:
        genes = [gene for gene in REFERENCE_GENES if gene in X]
        if not genes:
            raise ValueError("No reference markers in the common AGI universe")
        model = Pipeline([("select", select_columns(genes)), ("scale", StandardScaler()),
                          ("clf", logistic("l2", solver="liblinear"))])
        return model.fit(X, y), {"n_markers": len(genes)}

    counts, base, grid = spec(name)
    is_meta = name == META
    scaled = name in (L1, ELASTIC, META)
    if not is_meta:
        counts = tuple(dict.fromkeys(min(k, X.shape[1]) for k in counts))
    parameters = list(ParameterGrid(grid))
    if cv == "study":
        splits = GroupKFold(n_splits=min(5, len(set(groups)))).split(X, y, groups)
    else:
        n_splits = min(5, int(np.bincount(y).min()))
        splits = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(X, y)
    inner_scores = defaultdict(list)
    array = X.to_numpy()
    for train, val in splits:
        if is_meta:
            folds = meta_preprocess(X.iloc[train], X.iloc[val], meta, groups[train], counts)
        else:
            folds = f_preprocess(array[train], y[train], array[val], counts, scaled)
        for k, x_train, x_val in folds:
            for index, params in enumerate(parameters):
                estimator = make_classifier(base, params).fit(x_train, y[train])
                probability = estimator.predict_proba(x_val)[:, 1]
                inner_scores[(k, index)].append((roc_auc_score(y[val], probability),
                                                balanced_accuracy_score(y[val], probability >= 0.5)))
    k, index = max(inner_scores, key=lambda choice: tuple(np.mean(inner_scores[choice], axis=0)))
    params = {"select__k": k, **parameters[index]}
    if is_meta:
        genes = meta_genes(meta, groups, X.columns, k)
        if not genes:
            return Pipeline([("clf", DummyClassifier(strategy="prior"))]).fit(X, y), {**params, "no_meta_hits": True}
        steps = [("select", select_columns(genes))]
    else:
        variance = VarianceThreshold().fit(X)
        steps = [("variance", variance), ("select", SelectKBest(f_classif, k=min(k, variance.get_support().sum())))]
    if scaled:
        steps.append(("scale", StandardScaler()))
    with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
        warnings.filterwarnings("ignore", message=CONSTANT_FEATURE_WARNING, category=UserWarning)
        model = Pipeline([*steps, ("clf", make_classifier(base, parameters[index]))]).fit(X, y)
    return model, params


def coefficients(model):
    values = model[-1].coef_.ravel()
    return pd.Series(values, index=model[:-1].get_feature_names_out(), dtype=float)


def fit_on(name, matrix, train, **params):
    return fit_model(name, matrix.loc[train.index], train["label"].to_numpy(),
                     train["study_group_id"].to_numpy(), **params)


def selected_features(model):
    if len(model) == 1:
        return set()
    if hasattr(model[-1], "coef_"):
        values = coefficients(model)
        return set(values.index[values.ne(0)])
    return set(model[:-1].get_feature_names_out())


def mean_jaccard(sets):
    return float(np.mean([len(a & b) / len(a | b) if a or b else 1.0 for a, b in combinations(sets, 2)]))
