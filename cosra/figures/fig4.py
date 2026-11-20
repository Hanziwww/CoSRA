"""Figure 4. Stability of the integrated space.

a  The released model against a model retrained on at most 10,000 cells per cohort (A5): same-type neighbour
   purity and cross-cohort mixing of each display label in both latent spaces, the composites and the
   agreement of types with their neighbours.
b  Two scANVI training seeds: the same per-label scores, and the agreement of predictions, clusters and
   neighbourhoods between seeds (A3 and the v1.1.0 graph-stability table).

Display only; all values come from saved analysis tables.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import data as D
from .style import GRID, PT_SMALL, TEXT, TEXT2, Canvas, clean

NAME = "Figure_4_stability"
WIDTH, HEIGHT = 180.0, 128.0
PANEL_H = 62.0
SCATTERS = (("same_type_purity", "Same-type neighbours", (0.0, 1.0)),
            ("mixing_ratio", "Cross-cohort mixing within type", (0.0, 1.2)))
CAPPED_METRICS = [
    ("batch_composite", "Batch composite"),
    ("biology_composite", "Biology composite"),
    ("fine_label_vote_agreement_training_cells", "Type of neighbours, training cells"),
    ("fine_label_vote_agreement_left_out_cells", "Type of neighbours, other cells"),
]
STABILITY_LABEL = {"Prediction agreement": "Class predictions, two seeds", "Leiden seed ARI": "Clusters, two seeds (ARI)",
                   "30-NN Jaccard": "30 neighbours, two seeds (Jaccard)",
                   "L1 neighbor agreement": "Lineage of neighbours", "L2 neighbor agreement": "Class of neighbours"}


def _scatters(cv: Canvas, pivot: pd.DataFrame, colour: dict, y0: float, x_name: str, y_name: str,
              x_label: str, y_label: str) -> None:
    for k, (metric, label, lim) in enumerate(SCATTERS):
        left = 12.0 + k * 54.0
        ax = cv.axes(left, y0 + 9.0, 40.0, 40.0)
        a, b = pivot[metric][x_name], pivot[metric][y_name]
        ax.plot(lim, lim, color=GRID, lw=0.6, zorder=0)
        ax.scatter(a, b, s=7, c=[colour.get(t, "#999999") for t in a.index], linewidths=0, zorder=3)
        ax.set_xlim(*lim)
        ax.set_ylim(*lim)
        clean(ax)
        ax.tick_params(labelsize=PT_SMALL, length=1.5, pad=0.8)
        cv.text(left + 20.0, y0 + 54.5, f"{label}, {x_label}", size=PT_SMALL, ha="center", va="top")
        cv.text(left - 7.0, y0 + 29.0, y_label, size=PT_SMALL, ha="center", va="center", rotation=90)
        valid = a.notna() & b.notna()
        r = np.corrcoef(a[valid], b[valid])[0, 1]
        cv.text(left + 2.0, y0 + 11.0, f"r = {r:.3f}", size=PT_SMALL, va="top", color=TEXT2)


def panel_seeds(cv: Canvas, log: D.SourceLog, colour: dict, y0: float) -> None:
    cv.letter(0, y0, "b", "Two training seeds")
    types = pd.read_csv(D.REVISION / "a3_integration" / "celltype_purity_mixing.csv")
    graph = pd.read_csv(D.SOURCE_V11 / "figure_3d_graph_stability.csv")
    log.use(D.REVISION / "a3_integration" / "celltype_purity_mixing.csv", D.SOURCE_V11 / "figure_3d_graph_stability.csv")
    pivot = types.pivot_table(index="cell_type", columns="embedding", values=["same_type_purity", "mixing_ratio"])
    _scatters(cv, pivot, colour, y0, "scANVI", "scANVI (seed 1)", "seed 0", "Seed 1")
    graph = graph.assign(label=graph["metric"].map(STABILITY_LABEL).fillna(graph["metric"]))
    ax = cv.axes(148.0, y0 + 9.0, 22.0, 40.0)
    ax.barh(range(len(graph)), graph["value"], color="#7D8790", height=0.55)
    ax.set_yticks(range(len(graph)), graph["label"])
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.5, 1.0], ["0", "0.5", "1"])
    ax.invert_yaxis()
    clean(ax)
    ax.tick_params(labelsize=PT_SMALL, length=1.5, pad=0.8)
    for i, v in enumerate(graph["value"]):
        cv.text(171.0, y0 + 9.0 + (i + 0.5) * 40.0 / len(graph), f"{v:.3f}", size=PT_SMALL, ha="left", va="center",
                color=TEXT2)
    cv.text(159.0, y0 + 54.5, "Agreement", size=PT_SMALL, ha="center", va="top")
    log.save(pivot.reset_index(), "b", "seed_stability", "Per-type purity and mixing for both scANVI seeds")
    log.save(graph[["metric", "label", "value"]], "b", "seed_agreement", "Agreement of predictions, clusters and neighbourhoods between seeds")


def panel_capped(cv: Canvas, log: D.SourceLog, colour: dict, y0: float) -> None:
    cv.letter(0, y0, "a", "Released model and a model retrained on at most 10,000 cells per cohort")
    folder = D.REVISION / "a5_capped"
    comparison = pd.read_csv(folder / "comparison.csv").set_index("metric")
    per_type = pd.read_csv(folder / "per_type.csv")
    log.use(folder / "comparison.csv", folder / "per_type.csv")
    pivot = per_type.pivot_table(index="cell_type", columns="latent", values=["same_type_purity", "mixing_ratio"])
    _scatters(cv, pivot, colour, y0, "released", "capped", "released model", "Retrained model")
    rows = [(label, comparison.loc[m, "released"], comparison.loc[m, "capped"]) for m, label in CAPPED_METRICS]
    ax = cv.axes(148.0, y0 + 9.0, 14.0, 40.0)
    for i, (_, released, capped) in enumerate(rows):
        ax.plot([0, 1], [i, i], color=GRID, lw=0.4, zorder=1)
        ax.scatter([released], [i - 0.16], s=9, color="#7D8790", zorder=3, linewidths=0)
        ax.scatter([capped], [i + 0.16], s=9, color=TEXT, zorder=4, marker="D", linewidths=0)
        cv.text(163.5, y0 + 9.0 + (i + 0.5) * 40.0 / len(rows), f"{released:.3f} / {capped:.3f}", size=PT_SMALL,
                ha="left", va="center", color=TEXT2)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 1.0], ["0", "1"])
    ax.set_ylim(len(rows) - 0.5, -0.5)
    clean(ax)
    ax.tick_params(labelsize=PT_SMALL, length=1.5, pad=0.8)
    cv.key(124.0, y0 + 55.2, [([{"kind": "mark", "s": 9.0, "fc": "#7D8790"}], "Released"),
                              ([{"kind": "mark", "s": 9.0, "fc": TEXT, "marker": "D"}], "Retrained (values: released / retrained)")],
           gap=2.0)
    log.save(pivot.reset_index(), "a", "capped_per_type", "Per-type purity and mixing, released and capped models")
    log.save(comparison.reset_index(), "a", "capped_metrics", "Metrics of the released and capped models")


def build() -> dict:
    log = D.SourceLog("4")
    cells = D.umap_cells()
    pal = D.palette(cells)
    colour = dict(zip(pal["cell_type"], pal["colour"]))
    cv = Canvas(WIDTH, HEIGHT)
    panel_capped(cv, log, colour, 0.0)
    panel_seeds(cv, log, colour, PANEL_H + 2.0)
    outputs = cv.save(D.FIGURE_DIR, NAME)
    return log.manifest(outputs)
