"""Figure 3. Data quality and integration.

a  Per-sample QC of the 47 selected experiments: detected genes, unique UMIs and mitochondrial fraction of the
   retained cells (violins, assay colour) with each sample's adaptive thresholds (ticks) and the hard floors
   (dashed); below, the fate of every source cell (revision analysis A2).
b  Integration metrics by component for the unintegrated PCA, scVI and scANVI latents (A3).
c  Per displayed type, from PCA to scANVI: cross-cohort mixing within the type against same-type neighbour purity
   (A4); right, retention of within-cohort covariate structure relative to PCA.
d  Whole-cohort label masking: row-normalised confusion of held-out L2 labels (release cross-validation).
e  Cohort size: held-out accuracy against cohort size, and same-cohort neighbour enrichment before and after
   integration (A5).

Inputs: outputs/cosra/revision/r1/{a2_qc, a3_integration}/ and the v1.1.0 figure source data 3c and 3e.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import data as D
from . import palette as P
from .style import (AXIS, GRID, LW_THIN, PT_SMALL, TEXT, TEXT2, Canvas, clean, minor, quartiles, ref_line, repel,
                    text_width, violin)

NAME = "Figure_3_quality_and_integration"
WIDTH, HEIGHT = 180.0, 206.0
A2 = D.REVISION / "a2_qc"
A3 = D.REVISION / "a3_integration"
EMBED_STYLE = {
    "PCA (unintegrated)": {"marker": "o", "fc": "white", "ec": "#7D8790", "label": "PCA (unintegrated)"},
    "scVI": {"marker": "s", "fc": "#9DB4C0", "ec": "#4E565E", "label": "scVI"},
    "scANVI": {"marker": "o", "fc": TEXT, "ec": TEXT, "label": "scANVI (released)"},
}
FATE_COLOUR = {"retained": "#4E565E", "removed_adaptive": "#9299A0", "removed_hard_floor": "#DFE2E6",
               "removed_confirmed_doublet": "#E69F00"}
FATE_LABEL = {"retained": "Retained", "removed_adaptive": "Two-signal rule", "removed_hard_floor": "Fixed floor",
              "removed_confirmed_doublet": "Confirmed doublet"}


def _sample_order(samples: pd.DataFrame, per_sample: pd.DataFrame) -> pd.DataFrame:
    stage_index = {s: i for i, s in enumerate(P.STAGE_ORDER)}
    cohorts = (samples.assign(stage_i=samples["curated_age_stage"].map(stage_index))
               .groupby("study_accession").agg(first_stage=("stage_i", "min"), cells=("n_cells", "sum"))
               .sort_values(["first_stage", "cells"], ascending=[True, False]))
    order = {study: i for i, study in enumerate(cohorts.index)}
    frame = per_sample.copy()
    frame["cohort_rank"] = frame["study_accession"].map(order)
    frame = frame.sort_values(["cohort_rank", "sample_status", "sample_id"]).reset_index(drop=True)
    return frame


def panel_a(cv: Canvas, log: D.SourceLog, samples: pd.DataFrame, y0: float) -> float:
    cv.letter(0, y0, "a", "Quality control of every selected experiment")
    cells = pd.read_parquet(A2 / "per_cell_qc.parquet")
    per_sample = pd.read_csv(A2 / "per_sample_qc.csv")
    log.use(A2 / "per_cell_qc.parquet", A2 / "per_sample_qc.csv")
    order = _sample_order(samples, per_sample)
    left, right = 17.0, 179.0
    gaps = order["cohort_rank"].nunique() - 1
    gap = 1.1
    pitch = (right - left - gaps * gap) / len(order)
    xs, x, previous = [], left + pitch / 2, None
    for rank in order["cohort_rank"]:
        if previous is not None and rank != previous:
            x += gap
        xs.append(x)
        x += pitch
        previous = rank
    order["x"] = xs
    rows = [("n_genes", "Genes/cell", True, (100, 20000), [100, 1000, 10000], ["10²", "10³", "10⁴"], 13.0),
            ("n_umis", "UMIs/cell", True, (200, 200000), [1000, 10000, 100000], ["10³", "10⁴", "10⁵"], 13.0),
            ("mt_fraction", "Mito. %", False, (0, 50), [0, 25, 50], ["0", "25", "50"], 9.5)]
    top = y0 + 5.0
    retained = cells[cells["qc_status"] == "retained"]
    grouped = {sample: group for sample, group in retained.groupby("sample_id", observed=True)}
    for column, label, log_scale, lim, ticks, tick_labels, height in rows:
        ax = cv.axes(left, top, right - left, height)
        ax.set_xlim(left, right)
        if log_scale:
            ax.set_yscale("log")
        ax.set_ylim(*lim)
        for row in order.itertuples(index=False):
            values = grouped.get(row.sample_id)
            if values is None or values.empty:
                ax.scatter([row.x], [lim[0] * 1.6 if log_scale else 2], marker="x", s=4, color=TEXT2, linewidths=0.5)
                continue
            data = values[column].to_numpy(dtype=float) * (100 if column == "mt_fraction" else 1)
            colour = P.ASSAY_COLOUR.get(row.assay_mode, "#9A9A9A")
            violin(ax, row.x, data, colour, width=pitch * 0.46, log=log_scale, alpha=0.85)
            quartiles(ax, row.x, data, colour=TEXT, lw=0.45, ms=1.2, log=log_scale)
            threshold = {"n_genes": "threshold_low_genes_log1p", "n_umis": "threshold_low_umi_log1p",
                         "mt_fraction": "threshold_high_mt_fraction"}[column]
            value = getattr(row, threshold)
            if pd.notna(value):
                level = np.expm1(value) if column != "mt_fraction" else value * 100
                if lim[0] < level < lim[1]:
                    ax.plot([row.x - pitch * 0.42, row.x + pitch * 0.42], [level, level], color="#B2182B",
                            lw=0.55, solid_capstyle="butt", zorder=5)
        if column == "n_genes":
            ref_line(ax, 200, colour="#7D8790")
        if column == "n_umis":
            ref_line(ax, 500, colour="#7D8790")
        clean(ax, bottom=False)
        ax.set_yticks(ticks, tick_labels)
        ax.tick_params(axis="y", labelsize=PT_SMALL, length=1.5, pad=0.8)
        if log_scale:
            minor(ax, x=False)
        cv.text(left - 7.0, top + height / 2, label, size=PT_SMALL, ha="center", va="center", rotation=90)
        top += height + 1.4
    # fate of every source cell
    fate_h = 6.0
    cv.text(left - 7.0, top + fate_h / 2, "Fate", size=PT_SMALL, ha="center", va="center", rotation=90)
    for row in order.itertuples(index=False):
        bottom = top + fate_h
        for fate in ("retained", "removed_confirmed_doublet", "removed_adaptive", "removed_hard_floor"):
            n = {"retained": row.n_atlas, "removed_confirmed_doublet": row.n_removed_confirmed_doublet,
                 "removed_adaptive": row.n_removed_adaptive, "removed_hard_floor": row.n_removed_hard_floor}[fate]
            part = fate_h * n / row.n_source
            if part > 0:
                cv.box(row.x - pitch * 0.4, bottom - part, pitch * 0.8, part, fc=FATE_COLOUR[fate])
                bottom -= part
    cv.text(left - 1.0, top + 0.9, "1", size=PT_SMALL, ha="right", va="center", color=TEXT2)
    cv.text(left - 1.0, top + fate_h, "0", size=PT_SMALL, ha="right", va="center", color=TEXT2)
    top += fate_h + 1.0
    # cohort labels
    for rank, group in order.groupby("cohort_rank"):
        x_mid = group["x"].mean()
        x_a, x_b = group["x"].min() - pitch * 0.45, group["x"].max() + pitch * 0.45
        cv.line([x_a, x_b], [top, top], colour=AXIS, lw=LW_THIN)
        cv.text(x_mid, top + 0.7, D.STUDY_LABEL[group["study_accession"].iloc[0]], size=PT_SMALL, ha="center",
                va="top", rotation=90)
    label_bottom = top + 0.7 + max(text_width(s, PT_SMALL) for s in D.STUDY_LABEL.values())
    ky = label_bottom + 2.4
    x = cv.key(left, ky, [([{"kind": "box", "fc": P.ASSAY_COLOUR[a]}], P.ASSAY_LABEL[a]) for a in P.ASSAY_ORDER],
               gap=2.0)
    x = cv.key(x + 3.0, ky, [([{"kind": "hline", "colour": "#B2182B", "w": 2.4, "lw": 0.6}], "Sample threshold"),
                             ([{"kind": "hline", "colour": "#7D8790", "w": 2.4, "lw": 0.5, "ls": (0, (2, 1.5))}],
                              "Fixed floor"),
                             ([{"kind": "mark", "marker": "x", "s": 5, "fc": TEXT2, "ec": TEXT2, "lw": 0.5}],
                              "No cell passed")], gap=2.0)
    cv.key(x + 3.0, ky, [([{"kind": "box", "fc": FATE_COLOUR[f]}], FATE_LABEL[f]) for f in FATE_COLOUR], gap=2.0)
    summary = order.drop(columns=["cohort_rank", "x"])
    log.save(summary, "a", "per_sample_qc", "Per-sample QC counts, thresholds and medians of retained cells")
    return ky + 2.5


def panel_b(cv: Canvas, log: D.SourceLog, x0: float, y0: float, w: float) -> None:
    cv.letter(x0, y0, "b", "Integration metrics by component")
    components = pd.read_csv(A3 / "metric_components.csv")
    log.use(A3 / "metric_components.csv")
    rows = [
        ("Batch removal (cohort)", None),
        ("cohort (batch)", "batch_lisi", "Batch LISI (scaled)"),
        ("cohort (batch)", "batch_asw", "Batch ASW (1 − |s|)"),
        ("cohort (batch)", "batch_neighbor_mixing", "Other-cohort neighbours"),
        ("cohort (batch)", "batch_composite", "Batch composite"),
        ("Biology, cohort labels before integration", None),
        ("cohort-level L2 (before integration)", "biology_clisi", "Label LISI (1 − scaled)"),
        ("cohort-level L2 (before integration)", "biology_asw", "Label ASW ((s + 1)/2)"),
        ("cohort-level L2 (before integration)", "biology_neighbor_purity", "Same-label neighbours"),
        ("cohort-level L2 (before integration)", "label_vote_macro_f1", "Neighbour-vote macro-F1"),
        ("cohort-level L2 (before integration)", "biology_composite", "Biology composite"),
        ("Biology composite, other labels", None),
        ("scANVI seed labels", "biology_composite", "scANVI training labels"),
        ("final expert L2", "biology_composite", "Final class labels"),
    ]
    label_w = 26.0
    ax_x, ax_w = x0 + label_w, w - label_w - 1.0
    pitch = 2.75
    top = y0 + 6.0
    ax = cv.axes(ax_x, top, ax_w, pitch * len(rows))
    ax.set_xlim(0, 1.0)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    records = []
    for i, row in enumerate(rows):
        y_mm = top + (i + 0.5) * pitch
        if row[1] is None:
            cv.text(x0 + 1.0, y_mm, row[0], size=PT_SMALL, ha="left", va="center", fontweight="bold")
            continue
        label_set, metric, label = row
        cv.text(ax_x - 1.0, y_mm, label, size=PT_SMALL, ha="right", va="center")
        values = {}
        for embedding in EMBED_STYLE:
            match = components[(components["embedding"] == embedding) & (components["label_set"] == label_set)
                               & (components["metric"] == metric)]
            values[embedding] = float(match["value"].iloc[0])
            records.append({"label_set": label_set, "metric": metric, "embedding": embedding,
                            "value": values[embedding]})
        ax.plot([values["PCA (unintegrated)"], values["scANVI"]], [i, i], color=GRID, lw=0.9, zorder=1,
                solid_capstyle="butt")
        for embedding, style in EMBED_STYLE.items():
            ax.scatter([values[embedding]], [i], marker=style["marker"], s=6.5, facecolor=style["fc"],
                       edgecolor=style["ec"], linewidth=0.5, zorder=3)
        ax.axhline(i, color="#F0F0F0", lw=0.3, zorder=0)
    clean(ax, left=False)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"])
    ax.tick_params(axis="x", labelsize=PT_SMALL, length=1.5, pad=0.8)
    ky = top + pitch * len(rows) + 4.6
    cv.key(x0 + 1.0, ky, [([{"kind": "mark", "marker": s["marker"], "s": 6.5, "fc": s["fc"], "ec": s["ec"]}],
                           s["label"]) for s in EMBED_STYLE.values()], gap=2.0)
    log.save(pd.DataFrame(records), "b", "integration_components", "Metric components per embedding and label set")


def panel_c(cv: Canvas, log: D.SourceLog, pal: pd.DataFrame, x0: float, y0: float, w: float, h: float) -> None:
    cv.letter(x0, y0, "c", "Cross-cohort mixing, same-type purity and within-cohort structure")
    types = pd.read_csv(A3 / "celltype_purity_mixing.csv")
    covariates = pd.read_csv(A3 / "covariate_enrichment.csv")
    log.use(A3 / "celltype_purity_mixing.csv", A3 / "covariate_enrichment.csv")
    colour = dict(zip(pal["cell_type"], pal["colour"]))
    parent = dict(zip(pal["cell_type"], pal["parent_level"]))
    short = dict(zip(pal["cell_type"], pal["short"]))
    pivot = types.pivot_table(index="cell_type", columns="embedding",
                              values=["mixing_ratio", "same_type_purity", "n_cells_sample", "n_cohorts_sample"])
    keep = ((pivot["n_cells_sample"]["scANVI"] >= 50) & (pivot["n_cohorts_sample"]["scANVI"] >= 2)
            & ~pivot.index.map(parent).astype(bool))
    pivot = pivot[keep]
    scatter_w = w * 0.60
    ax = cv.axes(x0 + 7.0, y0 + 6.0, scatter_w - 7.0, h - 15.0)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0.6, 1.0)
    records = []
    for cell_type, row in pivot.iterrows():
        x_a, x_b = row["mixing_ratio"]["PCA (unintegrated)"], row["mixing_ratio"]["scANVI"]
        y_a, y_b = row["same_type_purity"]["PCA (unintegrated)"], row["same_type_purity"]["scANVI"]
        c = colour[cell_type]
        ax.annotate("", xy=(x_b, y_b), xytext=(x_a, y_a),
                    arrowprops={"arrowstyle": "-|>,head_length=0.25,head_width=0.12", "color": c, "lw": 0.55,
                                "shrinkA": 0, "shrinkB": 0}, zorder=3)
        ax.scatter([x_a], [y_a], s=2.5, facecolor="white", edgecolor=c, linewidth=0.4, zorder=2)
        records.append({"cell_type": cell_type, "mixing_ratio_pca": x_a, "mixing_ratio_scanvi": x_b,
                        "purity_pca": y_a, "purity_scanvi": y_b, "parent_level_label": bool(parent[cell_type])})
        if y_b - y_a < -0.05:
            ax.text(x_b + 0.015, y_b - 0.006, short[cell_type], fontsize=PT_SMALL, va="top", ha="left", color=TEXT)
    clean(ax)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"])
    ax.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0], ["0.6", "0.7", "0.8", "0.9", "1"])
    cv.text(x0 + scatter_w - 1.0, y0 + h - 12.0, f"{len(pivot)} types in ≥2 cohorts;\nparent-level labels omitted",
            size=PT_SMALL, ha="right", va="bottom", color=TEXT2, linespacing=1.1)
    ax.tick_params(labelsize=PT_SMALL, length=1.5, pad=0.8)
    minor(ax)
    cv.text(x0 + 7.0 + (scatter_w - 7.0) / 2, y0 + h - 5.4, "Cross-cohort mixing within type (observed / expected)",
            size=PT_SMALL, ha="center", va="top")
    cv.text(x0 + 2.2, y0 + 6.0 + (h - 15.0) / 2, "Same-type neighbours", size=PT_SMALL, ha="center", va="center",
            rotation=90)
    cv.key(x0 + 7.5, y0 + h - 1.4, [([{"kind": "mark", "s": 3.0, "fc": "white", "ec": TEXT, "lw": 0.4}], "PCA"),
                                    ([{"kind": "hline", "w": 3.0, "lw": 0.6}], "to scANVI (type colour)")], gap=2.0)
    # covariate retention
    bx = x0 + scatter_w + 4.0
    bw = w - scatter_w - 4.0
    labels = [("age_stage", "Life stage"), ("treatment", "Treatment"), ("condition_role", "Condition"),
              ("genotype", "Genotype"), ("all (release metric)", "All four")]
    ax2 = cv.axes(bx + 13.0, y0 + 6.0, bw - 13.0, h - 15.0)
    ax2.set_xlim(0.8, 1.06)
    ax2.set_ylim(len(labels) - 0.5, -0.5)
    cov_records = []
    for i, (key, label) in enumerate(labels):
        cv.text(bx + 12.0, y0 + 6.0 + (i + 0.5) * (h - 15.0) / len(labels), label, size=PT_SMALL, ha="right",
                va="center")
        for embedding, offset in (("scVI", -0.14), ("scANVI", 0.0), ("scANVI (seed 1)", 0.14)):
            value = float(covariates[(covariates["embedding"] == embedding)
                                     & (covariates["covariate"] == key)]["retention_vs_pca"].iloc[0])
            style = EMBED_STYLE.get(embedding, EMBED_STYLE["scANVI"])
            fc = "#7D8790" if embedding == "scANVI (seed 1)" else style["fc"]
            ax2.scatter([value], [i + offset], marker=style["marker"], s=5.5, facecolor=fc, edgecolor=style["ec"],
                        linewidth=0.45, zorder=3)
            cov_records.append({"covariate": key, "embedding": embedding, "retention_vs_pca": value})
    # The model with the sample as batch key (not released) is shown for the overall score only.
    sample_key = json.loads((D.ROOT / "outputs" / "cosra" / "atlas" / "v1.0.0"
                             / "integration_metrics_sample_id_seed0.json").read_text(encoding="utf-8"))
    sample_key_value = float(sample_key["biological_covariate_retention"])
    ax2.scatter([sample_key_value], [len(labels) - 1], marker="^", s=7.0, facecolor="white", edgecolor=TEXT,
                linewidth=0.45, zorder=3)
    cov_records.append({"covariate": "all (release metric)", "embedding": "scANVI, sample as batch key",
                        "retention_vs_pca": sample_key_value})
    ax2.set_xlim(0.72, 1.06)
    ref_line(ax2, 1.0, orient="v", colour="#7D8790")
    clean(ax2, left=False)
    ax2.set_xticks([0.8, 0.9, 1.0], ["0.8", "0.9", "1"])
    ax2.tick_params(axis="x", labelsize=PT_SMALL, length=1.5, pad=0.8)
    cv.text(bx + 13.0 + (bw - 13.0) / 2, y0 + h - 5.4, "Retention vs PCA", size=PT_SMALL, ha="center", va="top")
    scvi_style = EMBED_STYLE["scVI"]
    cv.key(bx + 1.0, y0 + h - 1.4, [([{"kind": "mark", "marker": scvi_style["marker"], "s": 5.5,
                                       "fc": scvi_style["fc"], "ec": scvi_style["ec"]}], "scVI"),
                                     ([{"kind": "mark", "s": 5.5, "fc": "#7D8790", "ec": TEXT}], "scANVI seed 1"),
                                     ([{"kind": "mark", "marker": "^", "s": 6.0, "fc": "white", "ec": TEXT}],
                                      "sample as batch")], gap=1.6)
    log.save(pd.DataFrame(records), "c", "type_mixing_purity", "Per-type mixing ratio and purity, PCA and scANVI")
    log.save(pd.DataFrame(cov_records), "c", "covariate_retention", "Within-cohort covariate structure vs PCA")


def panel_d(cv: Canvas, log: D.SourceLog, x0: float, y0: float, w: float) -> None:
    cv.letter(x0, y0, "d", "Label transfer to cohorts with masked labels")
    confusion = pd.read_csv(D.SOURCE_V11 / "figure_3c_cross_cohort_confusion.csv").set_index("held_out_truth")
    recall = pd.read_csv(D.SOURCE_V11 / "figure_3e_cross_cohort_recall.csv").set_index("l2_cell_type")
    log.use(D.SOURCE_V11 / "figure_3c_cross_cohort_confusion.csv", D.SOURCE_V11 / "figure_3e_cross_cohort_recall.csv")
    order = [c for c in P.L2_ORDER if c in confusion.index]
    confusion = confusion.loc[order, order]
    n = len(order)
    label_w = 27.0
    q = min((w - label_w - 16.0) / n, 2.6)
    gx, gy = x0 + label_w, y0 + 9.5
    ax = cv.axes(gx, gy, n * q, n * q)
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_axis_off()
    for i in range(n):
        ax.add_patch(__import__("matplotlib.patches", fromlist=["Rectangle"]).Rectangle(
            (i - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="#9A9A9A", linewidth=0.35))
    ys, xs = np.meshgrid(range(n), range(n), indexing="ij")
    values = confusion.to_numpy()
    shown = values >= 0.01
    sizes = (np.sqrt(values[shown]) * q * 0.95 / 25.4 * 72) ** 2
    ax.scatter(xs[shown], ys[shown], s=sizes, c=np.where(ys[shown] == xs[shown], TEXT, "#B2182B"), linewidths=0)
    for i, cls in enumerate(order):
        cv.box(gx - 2.2, gy + i * q + q * 0.15, 1.2, q * 0.7, fc=P.L2_COLOUR[cls])
        cv.text(gx - 2.6, gy + (i + 0.5) * q, P.L2_SHORT[cls], size=PT_SMALL, ha="right", va="center")
        cv.box(gx + i * q + q * 0.15, gy - 2.2, q * 0.7, 1.2, fc=P.L2_COLOUR[cls])
    cv.text(gx, gy - 3.4, "Predicted class (columns in row order)", size=PT_SMALL, ha="left", va="bottom",
            color=TEXT2)
    # recall bars
    rx = gx + n * q + 2.0
    rw = w - (rx - x0) - 1.0
    for i, cls in enumerate(order):
        value = float(recall.loc[cls, "recall"])
        cv.box(rx, gy + i * q + q * 0.2, rw * value, q * 0.6, fc="#7D8790")
        cv.text(rx + rw * value + 0.4, gy + (i + 0.5) * q, f"{value:.2f}", size=PT_SMALL, ha="left", va="center")
    cv.text(rx, gy - 1.0, "Recall", size=PT_SMALL, ha="left", va="bottom")
    ky = gy + n * q + 3.0
    x = cv.key(gx, ky, [([{"kind": "mark", "s": 5.0, "fc": TEXT}], "Correct"),
                        ([{"kind": "mark", "s": 5.0, "fc": "#B2182B", "ec": "#B2182B"}], "Confused")], gap=2.0)
    cv.text(x + 3.0, ky, "Dot area: share of the row", size=PT_SMALL, va="center", color=TEXT2)
    log.save(confusion.reset_index(), "d", "masked_label_confusion", "Row-normalised confusion of class labels for cohorts with masked labels")


def panel_e(cv: Canvas, log: D.SourceLog, x0: float, y0: float, w: float, h: float) -> None:
    cv.letter(x0, y0, "e", "Accuracy on masked cohorts and cohort size")
    cohorts = pd.read_csv(A3 / "cohort_size_checks.csv")
    log.use(A3 / "cohort_size_checks.csv")
    cohorts["label"] = cohorts["study_accession"].map(D.STUDY_LABEL)
    half = (h - 8.0) / 2
    ax = cv.axes(x0 + 9.0, y0 + 6.0, w - 11.0, half - 6.0)
    ax.set_xscale("log")
    ax.set_xlim(400, 150000)
    ax.set_ylim(0.25, 1.05)
    ax.scatter(cohorts["atlas_cells"], cohorts["heldout_accuracy"], s=7, color=TEXT, linewidths=0, zorder=3)
    rect = (x0 + 9.0, y0 + 6.0, w - 11.0, half - 6.0)

    def to_mm_point(cells_n: float, accuracy: float) -> tuple[float, float]:
        fx = (np.log10(cells_n) - np.log10(400)) / (np.log10(150000) - np.log10(400))
        fy = (accuracy - 0.25) / (1.05 - 0.25)
        return rect[0] + fx * rect[2], rect[1] + (1 - fy) * rect[3]

    anchors = {row.label: to_mm_point(row.atlas_cells, row.heldout_accuracy) for row in cohorts.itertuples()}
    wanted = {label: (x + text_width(label, PT_SMALL) / 2 + 1.0, y) for label, (x, y) in anchors.items()}
    placed = repel(wanted, rect, size=PT_SMALL, half_height=1.05)
    for label, (lx, ly) in placed.items():
        ax_x, ax_y = anchors[label]
        start = lx - text_width(label, PT_SMALL) / 2
        if np.hypot(start - ax_x, ly - ax_y) > 1.8:
            cv.line([ax_x + 0.5, start - 0.3], [ax_y, ly], colour=GRID, lw=LW_THIN)
        cv.text(lx, ly, label, size=PT_SMALL, ha="center", va="center", color=TEXT2)
    clean(ax)
    ax.set_xticks([1000, 10000, 100000], ["10³", "10⁴", "10⁵"])
    ax.set_yticks([0.4, 0.6, 0.8, 1.0], ["0.4", "0.6", "0.8", "1"])
    ax.tick_params(labelsize=PT_SMALL, length=1.5, pad=0.8)
    minor(ax)
    rho = cohorts[["atlas_cells", "heldout_accuracy"]].corr(method="spearman").iloc[0, 1]
    cv.text(x0 + w - 1.0, y0 + 0.6, f"Spearman ρ = {rho:.2f}, n = {len(cohorts)}", size=PT_SMALL,
            ha="right", va="top", color=TEXT2)
    cv.text(x0 + 2.4, y0 + 6.0 + (half - 6.0) / 2, "Accuracy, masked labels", size=PT_SMALL, ha="center", va="center",
            rotation=90)
    cv.text(x0 + 9.0 + (w - 11.0) / 2, y0 + half + 2.4, "Cells in cohort (log)", size=PT_SMALL, ha="center",
            va="top")
    # same-cohort neighbour enrichment
    top = y0 + half + 8.0
    ordered = cohorts.sort_values("atlas_cells").reset_index(drop=True)
    ax2 = cv.axes(x0 + 20.0, top, w - 22.0, half - 3.0)
    ax2.set_xscale("log")
    ax2.set_xlim(1, 30)
    ax2.set_ylim(len(ordered) - 0.5, -0.5)
    for i, row in ordered.iterrows():
        ax2.plot([row["same_cohort_enrichment_pca"], row["same_cohort_enrichment_scanvi"]], [i, i], color=GRID,
                 lw=0.9, zorder=1)
        ax2.scatter([row["same_cohort_enrichment_pca"]], [i], s=5, facecolor="white", edgecolor="#7D8790",
                    linewidth=0.5, zorder=2)
        ax2.scatter([row["same_cohort_enrichment_scanvi"]], [i], s=5, color=TEXT, linewidths=0, zorder=3)
        cv.text(x0 + 19.0, top + (i + 0.5) * (half - 3.0) / len(ordered), row["label"], size=PT_SMALL, ha="right",
                va="center")
    ref_line(ax2, 1.0, orient="v", colour="#7D8790")
    clean(ax2, left=False)
    ax2.set_xticks([1, 3, 10, 30], ["1", "3", "10", "30"])
    ax2.tick_params(axis="x", labelsize=PT_SMALL, length=1.5, pad=0.8)
    cv.text(x0 + 20.0 + (w - 22.0) / 2, top + half - 0.4, "Same-cohort neighbour enrichment (log)",
            size=PT_SMALL, ha="center", va="top")
    cv.key(x0 + w - 30.0, top - 2.6, [([{"kind": "mark", "s": 5.0, "fc": "white", "ec": "#7D8790"}], "PCA"),
                                     ([{"kind": "mark", "s": 5.0, "fc": TEXT}], "scANVI")], gap=2.0)
    log.save(cohorts.drop(columns=["label"]), "e", "cohort_size", "Accuracy on masked cohorts and neighbour enrichment by cohort")


def build() -> dict:
    log = D.SourceLog("3")
    samples = D.included_samples()
    cells = D.umap_cells()
    pal = D.palette(cells)
    cv = Canvas(WIDTH, HEIGHT)
    bottom = panel_a(cv, log, samples, 0.0)
    y = bottom + 1.5
    panel_b(cv, log, 0.0, y, 64.0)
    panel_c(cv, log, pal, 66.0, y, 114.0, 51.0)
    y2 = y + 54.0
    panel_d(cv, log, 0.0, y2, 96.0)
    panel_e(cv, log, 100.0, y2, 80.0, HEIGHT - y2 - 5.5)
    outputs = cv.save(D.FIGURE_DIR, NAME)
    return log.manifest(outputs)
