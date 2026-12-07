#!/usr/bin/env python3
"""Render the six manuscript figures and three tables from local frozen outputs."""

from importlib import import_module
from pathlib import Path
from textwrap import fill

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
import numpy as np
import pandas as pd
from scipy.stats import linregress, spearmanr
import seaborn as sns


t07 = import_module("07_enrichment_and_candidates")
T04 = t07.T04
BLUE, ORANGE, INK, GRAY = "#287592", "#bd572e", "#172b3b", "#617483"
ARM_LABELS = {
    "soil_discovery": "Soil discovery", "soil_external": "External soil", "mimic_aba": "ABA mimic",
    "mimic_mannitol": "Mannitol mimic", "paired_plate_sensitivity": "Paired low-water plate",
    "challenge_non_drought": "Salt and heat challenges",
}
CONTRASTS = "metadata/contrasts.tsv"
STUDIES = "metadata/studies.tsv"
DEG_SUMMARY = T04 / "deg/deg_summary.tsv"
PAIRWISE = T04 / "meta/pairwise_lfc_correlation.tsv"
AUDIT = "results/ml/leakage_audit_comparison.tsv"
TRANSFER = "results/ml/cross_paradigm_transfer.tsv"
EXTERNAL = "results/validation/external_metrics.tsv"
CHALLENGE = "results/validation/challenge_metrics.tsv"
PREDICTIONS = [f"results/validation/{name}_predictions.tsv" for name in ("external", "challenge")]
METRICS = {"roc_auc": "ROC AUC", "balanced_accuracy": "Balanced accuracy"}
AUDIT_LABELS = {
    "L0_LeakFree_Nested_LOSO": "L0 Leak-free LOSO", "L1_PreScreen_Leak_LOSO": "L1 Prescreen",
    "L2_RandomSampleCV_Leak": "L2 Random CV", "L3_DoubleLeak_PreScreen_RandomCV": "L3 Double leak",
    "Permuted_Null_L0": "Permuted null",
}
MODEL_LABELS = {"L1_LogReg": "L1 logistic", "RandomForest": "Random forest", "XGBoost": "XGBoost"}
VALIDATION_LABELS = {
    "Frozen_Soil": "Frozen soil", "KnownMarkers_LR": "Known markers LR", "Mimic_All_Model": "Mimic all",
    "Mimic_ABA_Model": "Mimic ABA", "Mimic_Mannitol_Model": "Mimic mannitol",
}
FIGURE_NAMES = (
    "Fig1_Cohort_QC_and_Design", "Fig2_Meta_Volcano_and_Pairwise_Heatmap",
    "Fig3_Cross_Paradigm_Effect_Attenuation", "Fig4_Enrichment_and_Candidate_Heatmap",
    "Fig5_Leakage_Audit_and_Transfer_Matrix", "Fig6_External_Validation_and_Specificity_Challenge",
)
TABLE_NAMES = [f"manuscript/{name}.tsv" for name in (
    "Table1_Included_Studies", "Table2_Candidate_Genes_Top", "Table3_ML_Audit_External_Summary",
)]


def included_studies():
    contrasts = t07.tsv(CONTRASTS, index_col="contrast_id")
    studies = t07.tsv(STUDIES, index_col="gse")
    dates = pd.to_datetime(contrasts.gse.map(studies.pdat), format="%Y/%m/%d")
    contrasts.insert(2, "geo_release_year", dates.dt.year.astype("Int64"))
    deg = t07.tsv(DEG_SUMMARY, index_col="contrast_id").reindex(contrasts.index)
    overlap = contrasts.columns.intersection(deg.columns)
    if not contrasts[overlap].equals(deg[overlap]):
        raise ValueError("DESeq2 study design and counts disagree with the contrast metadata")
    return contrasts.drop(columns=["raw_count_url", "local_filename"]).join(deg.drop(columns=overlap))


def top_candidates():
    evidence = t07.genes(t07.EVIDENCE)
    top = (evidence.loc[evidence.evidence_tier.eq("Tier_A")].assign(abs_beta=lambda d: d.beta.abs())
           .sort_values(["ext_GSE222529_cand_bh", "abs_beta", "AGI"], ascending=[True, False, True]).head(20))
    extra = evidence.index[evidence.in_frozen_model].difference(top.index)
    table = evidence.loc[top.index.append(extra)].copy()
    table.insert(0, "tier_a_rank", pd.Series(range(1, len(top) + 1), index=top.index, dtype="Int64"))
    return table


def panel(ax, letter, title):
    ax.set_title(f"{letter}  {title}", loc="left", fontweight="bold", pad=10)


def negative_log10(values):
    return -np.log10(values.clip(lower=np.finfo(float).tiny))


def arm_ranges(cohorts):
    start = 0
    for arm, size in cohorts.groupby("split", sort=False).size().items():
        yield ARM_LABELS[arm], start, start + size
        start += size


def figure_cohorts(cohorts):
    fig, (sample, deg) = plt.subplots(1, 2, figsize=(12, 7), layout="constrained", width_ratios=(1, 1.55))
    y = np.arange(len(cohorts))
    for index, (label, start, end) in enumerate(arm_ranges(cohorts)):
        for ax in (sample, deg):
            ax.axhspan(start - 0.5, end - 0.5, color=("#e9f2f6", "#f6f4ec")[index % 2], zorder=0)
        deg.text(1.02, (start + end - 1) / 2, label, fontsize=8,
                 transform=deg.get_yaxis_transform(), va="center", color=INK)
    verified_meta = {
        "GSE339580_salt": ("2026", "whole seedlings (9d)"),
        "GSE339580_heat": ("2026", "whole seedlings (9d)"),
        "GSE311803": ("2026", "root tip"),
    }
    labels = []
    for cid, row in cohorts.iterrows():
        if cid in verified_meta:
            yr, tis = verified_meta[cid]
        else:
            yr = str(int(row.geo_release_year)) if pd.notna(row.geo_release_year) else "Year unavailable"
            tis = str(row.tissue) if pd.notna(row.tissue) else "Tissue unavailable"
        labels.append(f"{cid}  |  {yr}  |  {tis}")
    sample.barh(y, cohorts.n_control, color=BLUE, label="Control", height=0.62)
    sample.barh(y, cohorts.n_treated, left=cohorts.n_control, color=ORANGE, label="Treated", height=0.62)
    sample.set_yticks(y, labels, fontsize=8)
    sample.set(xlabel="Samples per contrast", ylim=(len(y) - 0.5, -0.5))
    sample.xaxis.set_major_locator(MaxNLocator(integer=True))
    deg.barh(y, -cohorts.n_down, color=BLUE, height=0.62, label="Downregulated")
    deg.barh(y, cohorts.n_up, color=ORANGE, height=0.62, label="Upregulated")
    deg.axvline(0, color=INK, lw=0.8)
    deg.set(xlabel="Differentially expressed genes", yticks=[], ylim=sample.get_ylim())
    deg.xaxis.set_major_formatter(lambda value, _: f"{abs(value):,.0f}")
    for ax in (sample, deg):
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncols=2, frameon=False)
    panel(sample, "A", "Samples by cohort")
    panel(deg, "B", "DESeq2 response by contrast")
    sns.despine(fig, left=True)
    return fig


def figure_meta(cohorts, soil, references):
    fig, (volcano, corr) = plt.subplots(1, 2, figsize=(13, 6.3), layout="constrained", width_ratios=(1, 1.3))
    high = t07.high_confidence(soil)
    scores = negative_log10(soil.pval_reml)
    volcano.scatter(soil.beta[~high], scores[~high], s=4, color="#a7b3ba", alpha=0.28, linewidths=0)
    for sign, color, label in ((-1, BLUE, "High-confidence down"), (1, ORANGE, "High-confidence up")):
        mask = high & (soil.beta * sign).gt(0)
        volcano.scatter(soil.beta[mask], scores[mask], s=18, color=color, linewidths=0,
                        label=f"{label} (n = {int(mask.sum())})")
    labels = pd.concat([references.set_index("AGI").symbol, t07.genes(t07.EVIDENCE).symbol])
    labels = labels.loc[~labels.index.duplicated()].loc[lambda s: s.isin({"RD29A", "RD29B", "RAB18", "NCED3", "P5CS1", "PP2CA"})]
    targets = pd.DataFrame({"beta": soil.beta, "score": scores, "symbol": labels}).dropna(subset=["symbol", "score"])
    # Vertically separate reference labels while preserving their ordering along the p-value axis.
    for group in (targets[targets.beta.lt(0)], targets[targets.beta.ge(0)]):
        previous = -np.inf
        gap = volcano.get_ylim()[1] * 0.055
        custom_offsets = {
            "RD29A": (-1.15, -0.35, "right"),
            "NCED3": (-0.95, 1.55, "right"),
            "RAB18": (0.45, -0.85, "left"),
            "P5CS1": (1.15, 2.35, "left"),
            "PP2CA": (0.75, 1.95, "left"),
            "RD29B": (0.65, 2.25, "left"),
        }
        for row in group.sort_values("score").itertuples():
            ypos = max(row.score, gap, previous + gap)
            previous = ypos
            sign = -1 if row.beta < 0 else 1
            volcano.scatter(row.beta, row.score, s=25, marker="D", facecolors="none", edgecolors=INK, linewidths=0.7)
            if row.symbol in custom_offsets:
                dx, dy, align = custom_offsets[row.symbol]
                tx, ty = row.beta + dx, row.score + dy
            else:
                tx, ty, align = row.beta + sign * 0.18, ypos, ("right" if sign < 0 else "left")
            volcano.annotate(row.symbol, (row.beta, row.score), (tx, ty),
                             fontsize=8, ha=align, va="center",
                             arrowprops={"arrowstyle": "-", "color": GRAY, "lw": 0.6})
    volcano.set(xlabel=r"Soil discovery REML effect ($\beta$)", ylabel=r"$-\log_{10}$(REML Wald $P$)")
    volcano.margins(x=0.14, y=0.11)
    volcano.legend(loc="upper left", frameon=False)
    panel(volcano, "A", "Soil discovery meta-analysis")
    pairwise = t07.tsv(PAIRWISE).pivot(index="contrast_a", columns="contrast_b", values="spearman")
    matrix = pairwise.loc[cohorts.index, cohorts.index]
    sns.heatmap(matrix, ax=corr, cmap="vlag", vmin=-1, vmax=1, square=True,
                cbar_kws={"label": "Spearman correlation", "shrink": 0.78})
    corr.collections[0].colorbar.solids.set_rasterized(False)
    corr.set(xlabel=None, ylabel=None)
    corr.tick_params(axis="both", labelsize=7, length=0)
    corr.tick_params(axis="x", labelrotation=60)
    for _, start, end in arm_ranges(cohorts):
        corr.axhline(end, lw=0.7, color="#415362")
        corr.axvline(end, lw=0.7, color="#415362")
        corr.add_patch(Rectangle((start, start), end - start, end - start, fill=False, edgecolor=INK, linewidth=1.25))
    panel(corr, "B", "Pairwise transcriptomic concordance")
    sns.despine(ax=volcano)
    return fig


def figure_attenuation(soil, targets):
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 8.6), layout="constrained")
    for letter, ax, (title, effect) in zip("ABCD", axes.flat, targets.items(), strict=True):
        pair = pd.concat([soil.beta.rename("x"), effect.rename("y")], axis=1).dropna()
        x, y = pair.x, pair.y
        fit = linregress(x, y)
        bounds = (min(x.min(), y.min()), max(x.max(), y.max()))
        grid = np.array([x.min(), x.max()])
        ax.scatter(x, y, color=BLUE, alpha=0.17, s=5, linewidths=0)
        ax.plot(bounds, bounds, "--", color=GRAY, lw=1, label="Identity")
        ax.plot(grid, fit.intercept + fit.slope * grid, color=ORANGE, lw=1.5, label="OLS fit")
        ax.set(xlim=bounds, ylim=bounds, xlabel=r"Soil discovery REML $\beta$", ylabel=r"Target log$_2$ effect")
        ax.text(0.045, 0.96, f"Pearson r = {fit.rvalue:.2f}\nSpearman rho = {spearmanr(x, y).statistic:.2f}\n"
                f"OLS slope = {fit.slope:.2f}\nn = {len(pair):,} genes", transform=ax.transAxes, va="top",
                fontsize=9, bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9, "pad": 3})
        panel(ax, letter, title)
    axes[0, 0].legend(loc="lower right", frameon=False)
    sns.despine(fig)
    return fig


def figure_enrichment(candidates, ora, info):
    fig = plt.figure(figsize=(13.6, 9.4), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=(1, 1.4))
    color_for_direction = {"up": ORANGE, "down": BLUE}
    selected = {key: data.loc[data.source.str.startswith("GO:") | data.source.eq("KEGG")].head(8)
                for key, data in ora.items()}
    max_score = max(negative_log10(terms.p_value_fdr).max() for terms in selected.values())
    for index, (direction, terms) in enumerate(selected.items()):
        ax = fig.add_subplot(grid[index, 0])
        y = np.arange(len(terms))
        ax.scatter(negative_log10(terms.p_value_fdr), y, s=terms.gene_ratio * 240, color=color_for_direction[direction], alpha=0.9)
        ax.set_yticks(y, [fill(f"{row.name}  [{row.source}]", 33) for row in terms.itertuples()], fontsize=8)
        ax.invert_yaxis()
        ax.set(xlabel=r"$-\log_{10}$(FDR)", xlim=(0, max_score * 1.07))
        ratio_ticks = np.linspace(terms.gene_ratio.min(), terms.gene_ratio.max(), num=2)
        handles = [ax.scatter([], [], s=ratio * 240, color=color_for_direction[direction], label=f"{ratio:.2f}")
                   for ratio in np.unique(ratio_ticks)]
        ax.legend(handles=handles, title="Gene ratio", loc="center left", frameon=False, fontsize=8)
        if index == 0:
            domains = ", ".join(f"{size:,}" for size in info["effective_domain_sizes"])
            panel(ax, "A", f"GO and KEGG enrichment\nSoil REML {info['background_size']:,} | Cached domain {domains}")
            ax.text(0.98, 0.96, "Upregulated", transform=ax.transAxes, ha="right", va="top",
                    color=color_for_direction[direction], fontweight="bold", fontsize=9)
        else:
            ax.set_title("Downregulated", loc="right", color=color_for_direction[direction], fontsize=9, fontweight="bold")
        sns.despine(ax=ax, left=True)
    ax = fig.add_subplot(grid[:, 1])
    fields = {
        "beta": "Soil meta", "ext_GSE222529_log2FoldChange": "GSE222529", "ext_GSE248433_log2FoldChange": "GSE248433",
        "mimic_aba_beta": "ABA meta", "mimic_mannitol_beta": "Mannitol meta", "bulk3_plate_lfc": "Bulk3 plate",
        "salt_lfc": "Salt", "heat_39c_lfc": "Heat 39 °C",
    }
    values = candidates[list(fields)].rename(columns=fields)
    labels = candidates.symbol + candidates.in_frozen_model.map({True: " *", False: ""})
    span = np.nanmax(np.abs(values.to_numpy()))
    ax.set_facecolor("#ccd5dc")
    sns.heatmap(values, ax=ax, cmap="vlag", norm=TwoSlopeNorm(vmin=-span, vcenter=0, vmax=span),
                yticklabels=labels.tolist(), linewidths=0.45, linecolor="white",
                cbar_kws={"label": r"log$_2$ fold change", "shrink": 0.74})
    ax.collections[0].colorbar.solids.set_rasterized(False)
    ax.set(xlabel="* Frozen model feature   |   Gray cells indicate missing effects", ylabel=None)
    ax.tick_params(axis="x", labelrotation=28, labelsize=8)
    ax.tick_params(axis="y", labelrotation=0, labelsize=8)
    panel(ax, "B", "Tier A candidates and frozen model features")
    return fig


def grouped_scores(ax, data, group, groups, series, series_order, metric, palette, deltas=None, width=0.23):
    positions = np.arange(len(groups))
    for i, (key, label) in enumerate(series_order.items()):
        rows = data.loc[data[series].eq(key)].set_index(group).loc[list(groups)]
        offset = (i - (len(series_order) - 1) / 2) * width
        bars = ax.bar(positions + offset, rows[metric], width, label=label, color=palette[i])
        if deltas is not None:
            values = [f"{value:+.2f}" if index in deltas else "" for index, value in rows.delta_auc.items()]
            ax.bar_label(bars, values, fontsize=7, padding=3)
    ax.set_xticks(positions, [fill(label, 13) for label in groups.values()], fontsize=8)
    ax.set(ylim=(0, 1.13), ylabel=METRICS[metric])
    ax.axhline(0.5, color=GRAY, lw=0.8, ls="--")
    ax.set_yticks(np.linspace(0, 1, 5))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.2f}"))
    sns.despine(ax=ax)


def figure_ml(audit, transfer, frozen_model):
    fig = plt.figure(figsize=(12.6, 8.3), layout="constrained")
    upper, lower = fig.subfigures(2, height_ratios=(1.14, 1))
    upper.suptitle("A  Leakage audit", x=0.015, ha="left", fontweight="bold")
    axes = upper.subplots(1, 2)
    for ax, metric in zip(axes, METRICS, strict=True):
        deltas = set(list(AUDIT_LABELS)[1:-1]) if metric == "roc_auc" else None
        grouped_scores(ax, audit, "protocol", AUDIT_LABELS, "model", MODEL_LABELS, metric,
                       [BLUE, ORANGE, "#4e7662"], deltas=deltas)
        ax.set_title("ROC AUC and change from L0" if deltas else METRICS[metric], loc="left", fontsize=10)
    axes[1].legend(ncols=3, loc="upper right", frameon=False, fontsize=8)
    lower.suptitle(f"B  Cross-paradigm transfer ({MODEL_LABELS[frozen_model]}; study-macro scores)",
                   x=0.015, ha="left", fontweight="bold")
    arms = {"Soil_Discovery": "Soil", "Mimic_ABA": "ABA", "Mimic_Mannitol": "Mannitol", "GSE220276_Bulk3": "Bulk3"}
    data = transfer.loc[transfer.aggregation.eq("study_macro") & transfer.model.eq(frozen_model)].copy()
    data["source"] = data.source.replace({"Soil_Discovery_noGSE220276": "Soil_Discovery"})
    axes = lower.subplots(1, 4)
    combinations = [(rep, metric) for rep in ("log2cpm", "rank") for metric in METRICS]
    for i, (ax, (rep, metric)) in enumerate(zip(axes, combinations, strict=True)):
        matrix = data.loc[data.representation.eq(rep)].pivot(index="source", columns="target", values=metric)
        matrix = matrix.reindex(index=arms, columns=arms).rename(index=arms, columns=arms)
        ax.set_facecolor("#e1e5e8")
        sns.heatmap(matrix, ax=ax, cmap="YlGnBu", vmin=0, vmax=1, annot=True, fmt=".2f", square=True,
                    cbar=False, linewidths=1, linecolor="white", yticklabels=i == 0)
        for row, col in np.argwhere(matrix.isna().to_numpy()):
            ax.text(col + 0.5, row + 0.5, "–", ha="center", va="center", color=GRAY)
        label = "log₂(CPM + 1)" if rep == "log2cpm" else "Within-sample rank"
        ax.set_title(f"{label}\n{METRICS[metric]}", fontsize=10)
        ax.set(xlabel="Test arm", ylabel="Training arm" if i == 0 else None)
        ax.tick_params(axis="both", rotation=0, length=0, labelsize=8)
    lower.supxlabel("Gray cells were unevaluated. The soil-to-Bulk3 fit excludes the shared GSE220276 study group.", fontsize=9)
    return fig


def figure_validation(cohorts, external, predictions, frozen):
    fig = plt.figure(figsize=(11.8, 8.7), layout="constrained")
    top, bottom = fig.subfigures(2, height_ratios=(1, 1.15))
    ext = external.loc[external.aggregation.eq("study")]
    years = cohorts.loc[list(t07.EXTERNAL), "geo_release_year"].dropna()
    period = f" ({years.min()}–{years.max()})" if not years.empty else ""
    top.suptitle(f"A  Independent external soil validation{period}", x=0.015, ha="left", fontweight="bold")
    labels = dict(zip(t07.EXTERNAL, ("GSE222529 · moderate soil", "GSE248433 · mild soil"), strict=True))
    axes = top.subplots(1, 2)
    for ax, metric in zip(axes, METRICS, strict=True):
        grouped_scores(ax, ext, "model", VALIDATION_LABELS, "contrast_id", labels, metric, [BLUE, ORANGE], width=0.31)
    axes[-1].legend(loc="upper right", ncols=2, frameon=False, fontsize=8)

    samples = predictions.loc[predictions.model.eq("Frozen_Soil") & predictions.representation.eq(frozen["representation"])].copy()
    threshold = frozen["decision_threshold"]
    samples["drought_call"] = samples.probability.ge(threshold)
    salt = samples[samples.paradigm.eq("salt") & samples.condition.eq("treated")]
    heat = samples[samples.paradigm.eq("heat")]
    challenges = {"GSE339580_salt": "Salt", "GSE339580_heat": "Heat 39 °C", "GSE311803": "Heat 31 °C"}
    order = [*labels, *challenges]
    ax = bottom.subplots()
    panel(ax, "B", "Frozen soil model probabilities")
    ax.text(1, 1.02, f"Drought calls: salt-treated {salt.drought_call.sum()}/{len(salt)}  |  "
            f"all heat samples {heat.drought_call.sum()}/{len(heat)}", transform=ax.transAxes, ha="right", fontsize=9)
    palette = {"control": BLUE, "treated": ORANGE}
    common = {"data": samples, "x": "contrast_id", "y": "probability", "hue": "condition", "order": order,
              "hue_order": list(palette), "palette": palette, "ax": ax, "legend": False}
    sns.boxplot(**common, width=0.62, showfliers=False, saturation=0.34, linewidth=0.85)
    sns.swarmplot(**common, dodge=True, size=4.6, edgecolor="white", linewidth=0.5, zorder=3)
    ax.axhline(threshold, color=GRAY, lw=1, ls="--")
    ax.axvline(len(labels) - 0.5, color="#cbd3d8", lw=1)
    ticks = ["GSE222529\nModerate soil", "GSE248433\nMild soil", *[f"{cid.split('_')[0]}\n{label}" for cid, label in challenges.items()]]
    ax.set_xticks(np.arange(len(order)), ticks)
    ax.set(xlabel=None, ylabel="Predicted drought probability", ylim=(-0.03, 1.08))
    handles = [Line2D([], [], marker="o", linestyle="none", color=color, label=key.capitalize()) for key, color in palette.items()]
    handles.append(Line2D([], [], color=GRAY, ls="--", lw=1, label=f"Threshold p = {threshold:g}"))
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.29), ncols=3, frameon=False)
    sns.despine(ax=ax)
    return fig, {"salt_treated_drought_calls": int(salt.drought_call.sum()), "salt_treated_n": len(salt),
                 "heat_drought_calls": int(heat.drought_call.sum()), "heat_n": len(heat), "decision_threshold": threshold}


def main():
    sns.set_theme(style="ticks", font="DejaVu Sans", rc={"pdf.fonttype": 42, "font.size": 9, "text.color": INK,
                  "axes.labelcolor": INK, "axes.edgecolor": GRAY, "axes.titlesize": 11,
                  "xtick.color": INK, "ytick.color": INK, "savefig.facecolor": "white"})
    cohorts, candidates = included_studies(), top_candidates()
    audit, external, challenge = (t07.tsv(path) for path in (AUDIT, EXTERNAL, CHALLENGE))
    ml = pd.concat({"leakage_audit": audit, "external_validation": external, "specificity_challenge": challenge},
                   names=["analysis"]).reset_index(level=0).reset_index(drop=True)
    soil = t07.genes(T04 / t07.SOIL)
    refs = t07.tsv(T04 / t07.REFERENCE).loc[lambda d: d.cohort.eq("soil_discovery")]
    effects = {
        "External moderate soil · GSE222529": (t07.deg_path("GSE222529"), "log2FoldChange"),
        "External mild soil · GSE248433": (t07.deg_path("GSE248433"), "log2FoldChange"),
        "ABA mimic meta-analysis": t07.PARADIGMS["mimic_aba_beta"],
        "Mannitol mimic meta-analysis": t07.PARADIGMS["mimic_mannitol_beta"],
    }
    targets = {label: t07.genes(T04 / path, [stat])[stat] for label, (path, stat) in effects.items()}
    ora = {key: t07.tsv(t07.ORAS[key]) for key in ("up", "down")}
    ora_info = t07.read_json(t07.SUMMARY)["ora"]
    frozen = t07.read_json(t07.FREEZE)
    predictions = pd.concat([t07.tsv(path) for path in PREDICTIONS], ignore_index=True)
    validation, calls = figure_validation(cohorts, external, predictions, frozen)
    renderers = (lambda: figure_cohorts(cohorts), lambda: figure_meta(cohorts, soil, refs),
                 lambda: figure_attenuation(soil, targets), lambda: figure_enrichment(candidates, ora, ora_info),
                 lambda: figure_ml(audit, t07.tsv(TRANSFER), frozen["model"]), lambda: validation)
    receipt = "logs/handoff_T08_figures.yaml"
    figures = [f"figures/{stem}.{suffix}" for stem in FIGURE_NAMES for suffix in ("png", "pdf")]
    outputs = [*figures, *TABLE_NAMES, receipt]
    inputs = [CONTRASTS, STUDIES, DEG_SUMMARY, PAIRWISE, T04 / t07.SOIL, T04 / t07.REFERENCE,
              *(T04 / path for path, _ in effects.values()), t07.EVIDENCE, t07.SUMMARY, t07.FREEZE, AUDIT, TRANSFER,
              EXTERNAL, CHALLENGE, *PREDICTIONS, *(t07.ORAS[key] for key in ora), "logs/handoff_T07.yaml"]
    observed = {"n_figures": len(FIGURE_NAMES), "n_tables": len(TABLE_NAMES), "n_contrasts": len(cohorts),
                "n_arms": int(cohorts.split.nunique()), "n_samples": int(cohorts[["n_control", "n_treated"]].sum().sum()),
                "n_shown_candidates": len(candidates), "n_geo_release_year_unavailable": int(cohorts.geo_release_year.isna().sum()),
                "candidate_ranking": "Tier A by GSE222529 candidate BH ascending, absolute soil beta descending, then AGI; append remaining frozen genes.",
                "ora": ora_info, **calls}
    with t07.stage_outputs(outputs) as staging:
        for stem, render in zip(FIGURE_NAMES, renderers, strict=True):
            fig = render()
            fig.savefig(staging / f"figures/{stem}.png", dpi=300)
            fig.savefig(staging / f"figures/{stem}.pdf", metadata={"CreationDate": None})
            plt.close(fig)
            print(f"Rendered {stem}", flush=True)
        for path, table in zip(TABLE_NAMES, (cohorts, candidates, ml), strict=True):
            t07.save_tsv(table, staging / path)
        t07.write_receipt(staging, receipt, "T08", "complete", Path(__file__).stem, inputs, outputs,
                          ("numpy", "pandas", "scipy", "matplotlib", "seaborn"), observed)


if __name__ == "__main__":
    main()
