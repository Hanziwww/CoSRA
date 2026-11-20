"""Additional figures for the CoSRA data record (not part of the Data Descriptor).

A1  Coverage of the atlas by each of the 15 cohorts.
A2  Pooled marker dot plot: the 96 panel genes in all 41 display labels.

Display only; inputs are the v1.1.0 figure source data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import data as D
from . import palette as P
from .style import PT_SMALL, TEXT2, Canvas, colourbar, embedding_axes, fmt_int



def _purples():
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list("purples", P.PURPLES)


def s1_markers(pal: pd.DataFrame) -> dict:
    log = D.SourceLog("A2")
    dots = pd.read_parquet(D.SOURCE_V11 / "figure_4a_marker_dotplot_source.parquet")
    panel = pd.read_csv(D.SOURCE_V11 / "figure_4_marker_panel_snapshot.csv")
    log.use(D.SOURCE_V11 / "figure_4a_marker_dotplot_source.parquet", D.SOURCE_V11 / "figure_4_marker_panel_snapshot.csv")
    order = {t: i for i, t in enumerate(pal["cell_type"])}
    panel["type_order"] = panel["atlas_fine_cell_type"].map(order)
    genes = (panel.sort_values(["type_order", "display_order"]).drop_duplicates("gene_id")[["gene_id", "gene_symbol"]]
             .reset_index(drop=True))
    types = [t for t in pal["cell_type"] if t in set(dots["atlas_fine_cell_type"])]
    n_g, n_t = len(genes), len(types)
    cv = Canvas(180.0, 212.0)
    cv.letter(0, 0, "", "Additional figure 2. Panel markers in every displayed type (all life stages pooled)")
    label_w = 14.0
    q = (180.0 - label_w - 4.0) / n_t
    p = (212.0 - 34.0) / n_g
    gx, gy = label_w, 26.0
    cmap = _purples()
    short = dict(zip(pal["cell_type"], pal["short"]))
    colour = dict(zip(pal["cell_type"], pal["colour"]))
    for j, t in enumerate(types):
        cv.box(gx + j * q + q * 0.15, gy - 2.0, q * 0.7, 1.1, fc=colour[t])
        cv.text(gx + (j + 0.5) * q, gy - 2.5, short[t], size=PT_SMALL, ha="center", va="bottom", rotation=90)
    lookup = dots.set_index(["atlas_fine_cell_type", "gene_id"])
    for i, row in genes.iterrows():
        y = gy + (i + 0.5) * p
        cv.text(gx - 0.8, y, row["gene_symbol"], size=PT_SMALL, ha="right", va="center", style="italic")
        for j, t in enumerate(types):
            if (t, row["gene_id"]) not in lookup.index:
                continue
            item = lookup.loc[(t, row["gene_id"])]
            d = 0.25 + 1.45 * np.sqrt(float(item["fraction_detected"]))
            cv.mark(gx + (j + 0.5) * q, y, s=(d / 25.4 * 72) ** 2, fc=cmap(float(item["scaled_mean"])), ec="none", lw=0)
    colourbar(cv, 120.0, 206.0, 22.0, 1.4, cmap, [0, 1], ["0", "1"], title="Scaled mean")
    cv.text(gx, 207.6, "Dot size: fraction of cells detecting the gene (up to 100%)", size=PT_SMALL, va="center",
            color=TEXT2)
    outputs = cv.save(D.FIGURE_DIR / "additional", "Additional_Figure_2_marker_panel")
    log.save(dots, "", "marker_panel_pooled", "Panel-marker expression and detection per displayed type")
    return log.manifest(outputs)



def s3_cohorts(pal: pd.DataFrame) -> dict:
    log = D.SourceLog("A1")
    cells = D.umap_cells()
    log.use(D.UMAP_SOURCE)
    colour = dict(zip(pal["cell_type"], pal["colour"]))
    samples = D.included_samples()
    stage_index = {s: i for i, s in enumerate(P.STAGE_ORDER)}
    order = (samples.assign(stage_i=samples["curated_age_stage"].map(stage_index))
             .groupby("study_accession").agg(first=("stage_i", "min"), cells=("n_cells", "sum"))
             .sort_values(["first", "cells"], ascending=[True, False]).index.tolist())
    xlim = (cells["UMAP1"].min() - 0.4, cells["UMAP1"].max() + 0.4)
    ylim = (cells["UMAP2"].min() - 0.4, cells["UMAP2"].max() + 0.4)
    background = cells.sample(n=50000, random_state=7)
    cv = Canvas(180.0, 118.0)
    cv.letter(0, 0, "", "Additional figure 1. Coverage of the atlas by each cohort (cells coloured by type)")
    cols, cw, rh = 5, 36.0, 36.0
    rows = []
    for i, study in enumerate(order):
        r, c = divmod(i, cols)
        bx, by = c * cw, 6.0 + r * rh
        ax, _, _ = embedding_axes(cv, bx + 1.0, by + 3.6, cw - 2.0, rh - 4.2, xlim, ylim)
        ax.scatter(background["UMAP1"], background["UMAP2"], s=0.04, c="#DEDEDE", linewidths=0, rasterized=True)
        sub = cells[cells["cohort"] == study]
        ax.scatter(sub["UMAP1"], sub["UMAP2"], s=0.25 if len(sub) > 10000 else 0.8,
                   c=sub["atlas_fine_cell_type"].map(colour), linewidths=0, rasterized=True)
        cv.text(bx + 1.0, by + 1.6, D.STUDY_LABEL[study], size=PT_SMALL, va="center")
        cv.text(bx + cw - 1.0, by + 1.6, fmt_int(len(sub)), size=PT_SMALL, va="center", ha="right", color=TEXT2)
        rows.append({"study_accession": study, "n_cells": int(len(sub)),
                     "n_displayed_types_20_cells": int((sub["atlas_fine_cell_type"].value_counts() >= 20).sum())})
    outputs = cv.save(D.FIGURE_DIR / "additional", "Additional_Figure_1_cohort_coverage")
    log.save(pd.DataFrame(rows), "", "cohort_coverage", "Cells and displayed types per cohort")
    return log.manifest(outputs)


def build_all() -> list[dict]:
    cells = D.umap_cells()
    pal = D.palette(cells)
    return [s3_cohorts(pal), s1_markers(pal)]


if __name__ == "__main__":
    for manifest in build_all():
        print(manifest["figure"], "written")
