"""Figure 2. The integrated atlas.

a  Joint UMAP of all 321,152 cells and nuclei coloured by the 41 display labels (class hue, type lightness);
   classes named by keylines; dashed windows mark the zooms in b.
b  Zoomed windows with every displayed type named: i epithelium, ii neurons, glia and stria vascularis.
c  The same embedding split by life stage, assay and experimental design (subset coloured over all cells in grey).
d  Atlas card, columns = displayed types in hierarchy order: annotation hierarchy (L1 > L2 > type), class, cells,
   contributing cohorts, and the shares of life stage, assay, targeted preparations and annotation confidence.

Inputs: v1.1.0 figure_2_umap_source.parquet (UMAP coordinates and labels of every cell). Display-only steps:
random draw order of points (seed 7); a 60,000-cell background sample in c.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from . import data as D
from . import palette as P
from .style import (AXIS, BACKGROUND_CELLS, LW, LW_THIN, PT, PT_SMALL, TEXT, TEXT2, Canvas, blank, embedding_axes,
                    fmt_int, halo, repel, spread, text_width, to_mm)

NAME = "Figure_2_integrated_atlas"
WIDTH, HEIGHT = 180.0, 213.0
SEED = 7
WINDOWS = {
    "i": ((3.0, 20.8), (-8.5, 5.7), "i  Sensory, supporting and developmental epithelium"),
    "ii": ((-0.4, 19.8), (3.0, 13.4), "ii  Neurons, glia and stria vascularis"),
    "iii": ((-7.6, 3.9), (-4.7, 15.7), "iii  Immune, blood, vessels"),
}
WINDOW_CLASSES = {
    "i": ["Developmental epithelial cell", "Sensory hair cell", "Supporting cell", "Nonsensory epithelial cell"],
    "ii": ["Spiral ganglion neuron", "Peripheral glial cell", "Stria vascularis cell"],
    "iii": ["Myeloid cell", "Granulocyte", "Lymphoid cell", "Erythroid cell", "Endothelial lineage", "Mural cell"],
}
CONFIDENCE_COLOUR = {"High": "#4D4D4D", "Medium": "#A6A6A6", "Low": "#E0E0E0"}


def load():
    cells = D.umap_cells()
    pal = D.palette(cells)
    colour = dict(zip(pal["cell_type"], pal["colour"]))
    cells = cells.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    cells["colour"] = cells["atlas_fine_cell_type"].map(colour)
    if cells["colour"].isna().any():
        raise AssertionError("cells without a palette colour")
    return cells, pal


def _limits(cells: pd.DataFrame, pad: float = 0.4):
    return ((cells["UMAP1"].min() - pad, cells["UMAP1"].max() + pad),
            (cells["UMAP2"].min() - pad, cells["UMAP2"].max() + pad))


def panel_a(cv: Canvas, log: D.SourceLog, cells: pd.DataFrame, x0: float, y0: float, w: float, h: float):
    cv.letter(x0, y0, "a", f"{fmt_int(len(cells))} cells and nuclei, 41 display labels")
    xlim, ylim = _limits(cells)
    side = 24.0
    ax, rect, k = embedding_axes(cv, x0 + side, y0 + 5.0, w - 2 * side, h - 6.0, xlim, ylim)
    ax.scatter(cells["UMAP1"], cells["UMAP2"], s=0.32, c=cells["colour"], linewidths=0, rasterized=True)
    for key, ((xa, xb), (ya, yb), _) in WINDOWS.items():
        ax.add_patch(Rectangle((xa, ya), xb - xa, yb - ya, fill=False, linestyle=(0, (2.2, 1.4)), linewidth=0.6,
                               edgecolor=TEXT, zorder=4))
        ax.text(xa + 0.3, yb - 0.3, key, ha="left", va="top", fontsize=PT_SMALL, fontweight="bold", zorder=5,
                path_effects=halo(1.0))
    ax0, ay0, aw, ah = rect
    classes = cells.groupby("atlas_l2").agg(x=("UMAP1", "median"), y=("UMAP2", "median"), n=("UMAP1", "size"))
    mx, my = to_mm(rect, xlim, ylim, k, classes["x"], classes["y"])
    classes["mx"], classes["my"] = mx, my
    classes["side"] = np.where(classes["mx"] < ax0 + aw / 2, "L", "R")
    records = []
    for side_name, group in classes.groupby("side"):
        ys = spread(group["my"].to_numpy(), ay0 + 1.5, ay0 + ah - 1.5, 3.4)
        for (name, row), ly in zip(group.iterrows(), ys):
            lx = ax0 - 1.6 if side_name == "L" else ax0 + aw + 1.6
            members = cells.loc[cells["atlas_l2"] == name, ["UMAP1", "UMAP2"]]
            px, py = to_mm(rect, xlim, ylim, k, members["UMAP1"].to_numpy(), members["UMAP2"].to_numpy())
            j = int(np.argmin((px - lx) ** 2 + (py - ly) ** 2))
            cv.line([lx, px[j]], [ly, py[j]], colour=TEXT2, lw=LW_THIN)
            square = 1.5
            sx = lx - square - 0.5 if side_name == "L" else lx + 0.5
            cv.box(sx, ly - square / 2, square, square, fc=P.L2_COLOUR[name])
            tx = sx - 0.6 if side_name == "L" else sx + square + 0.6
            cv.text(tx, ly, P.L2_SHORT[name], size=PT_SMALL, va="center", ha="right" if side_name == "L" else "left")
            records.append({"l2": name, "n_cells": int(row["n"]), "median_umap1": row["x"], "median_umap2": row["y"]})
    log.save(pd.DataFrame(records), "a", "class_label_positions", "Cells and median UMAP position per class")
    log.copy(D.UMAP_SOURCE, "a-c", "figure_2_umap_cells.parquet",
             "UMAP coordinates, labels, cohort, assay, life stage and design of every cell")


def panel_b(cv: Canvas, log: D.SourceLog, cells: pd.DataFrame, pal: pd.DataFrame, x0: float, y0: float, h: float):
    cv.letter(x0, y0, "b", "Three regions enlarged")
    short = dict(zip(pal["cell_type"], pal["short"]))
    x = x0
    records = []
    for key in ("i", "ii", "iii"):
        (xa, xb), (ya, yb), title = WINDOWS[key]
        ww = h * (xb - xa) / (yb - ya)
        cv.text(x, y0 + 5.0, title, size=PT_SMALL, va="center")
        ax, rect, k = embedding_axes(cv, x, y0 + 7.0, ww, h, (xa, xb), (ya, yb))
        ax.set_axis_on()
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_linestyle((0, (2.2, 1.4)))
            spine.set_linewidth(0.6)
        inside = cells[(cells["UMAP1"].between(xa, xb)) & (cells["UMAP2"].between(ya, yb))]
        own = inside["atlas_l2"].isin(WINDOW_CLASSES[key])
        ax.scatter(inside.loc[~own, "UMAP1"], inside.loc[~own, "UMAP2"], s=0.7, c=BACKGROUND_CELLS, linewidths=0,
                   rasterized=True)
        ax.scatter(inside.loc[own, "UMAP1"], inside.loc[own, "UMAP2"], s=0.7, c=inside.loc[own, "colour"],
                   linewidths=0, rasterized=True)
        mine = inside[own]
        centres = mine.groupby("atlas_fine_cell_type").agg(x=("UMAP1", "median"), y=("UMAP2", "median"),
                                                           n=("UMAP1", "size"))
        centres = centres[centres["n"] >= 30]
        mx, my = to_mm(rect, (xa, xb), (ya, yb), k, centres["x"], centres["y"])
        labels = {short[t]: (float(a), float(b)) for t, a, b in zip(centres.index, mx, my)}
        placed = repel(labels, rect, size=PT_SMALL, half_height=1.3)
        for (cell_type, row), (lx, ly) in zip(centres.iterrows(), placed.values()):
            dot = to_mm(rect, (xa, xb), (ya, yb), k, row["x"], row["y"])
            if np.hypot(dot[0] - lx, dot[1] - ly) > 1.8:
                cv.line([float(dot[0]), lx], [float(dot[1]), ly], colour=TEXT2, lw=LW_THIN)
            cv.text(lx, ly, short[cell_type], size=PT_SMALL, ha="center", va="center", path_effects=halo(1.1))
            records.append({"window": key, "cell_type": cell_type, "n_cells_in_window": int(row["n"]),
                            "median_umap1": row["x"], "median_umap2": row["y"]})
        x += ww + 3.5
    log.save(pd.DataFrame(records), "b", "zoom_labels", "Displayed types named in each zoom window")


def panel_c(cv: Canvas, log: D.SourceLog, cells: pd.DataFrame, x0: float, y0: float, w: float, h: float):
    cv.letter(x0, y0, "c", "Life stage, assay and design")
    xlim, ylim = _limits(cells)
    background = cells.sample(n=60000, random_state=SEED)
    facets = [("age_stage", s, P.STAGE_LABEL[s], P.STAGE_COLOUR[s]) for s in P.STAGE_ORDER]
    facets += [("assay_mode", a, P.ASSAY_LABEL[a], P.ASSAY_COLOUR[a]) for a in P.ASSAY_ORDER]
    facets += [("experimental_group", "Perturbation", "Perturbation samples", P.GROUP_COLOUR["Perturbation"])]
    cols, rows = 2, 4
    cw, rh = w / cols, (h - 5.0) / rows
    records = []
    for i, (column, value, label, colour) in enumerate(facets):
        r, c = divmod(i, cols)
        bx, by = x0 + c * cw, y0 + 5.0 + r * rh
        ax, _, _ = embedding_axes(cv, bx + 1.0, by + 3.2, cw - 2.0, rh - 3.6, xlim, ylim)
        ax.scatter(background["UMAP1"], background["UMAP2"], s=0.05, c="#DADADA", linewidths=0, rasterized=True)
        subset = cells[cells[column] == value]
        size = 0.08 if len(subset) > 20000 else 0.6
        ax.scatter(subset["UMAP1"], subset["UMAP2"], s=size, c=colour, linewidths=0, rasterized=True)
        cv.box(bx + 1.0, by + 0.9, 1.4, 1.4, fc=colour)
        cv.text(bx + 3.0, by + 1.6, label, size=PT_SMALL, va="center")
        cv.text(bx + cw - 1.0, by + 1.6, fmt_int(len(subset)), size=PT_SMALL, va="center", ha="right", color=TEXT2)
        records.append({"facet_column": column, "facet_value": value, "n_cells": int(len(subset))})
    log.save(pd.DataFrame(records), "c", "facet_counts", "Cells in each embedding facet")


def _hierarchy(cv: Canvas, pal: pd.DataFrame, x_of: dict, top: float, height: float) -> None:
    """Annotation hierarchy above the columns: root > L1 lineages > L2 classes > displayed types."""
    y_root, y_l1, y_l2, y_leaf = top, top + height * 0.34, top + height * 0.68, top + height
    l2_x = pal.groupby("l2")["cell_type"].apply(lambda v: np.mean([x_of[t] for t in v]))
    l1_x = {}
    for l1, group in pal.groupby("l1"):
        l2s = group["l2"].unique()
        l1_x[l1] = float(np.mean([l2_x[l2] for l2 in l2s]))
        xs = [l2_x[l2] for l2 in l2s]
        cv.line([min(xs), max(xs)], [y_l2 - (y_l2 - y_l1) * 0.5] * 2, colour=AXIS, lw=LW_THIN)
        cv.line([l1_x[l1], l1_x[l1]], [y_l1, y_l2 - (y_l2 - y_l1) * 0.5], colour=AXIS, lw=LW_THIN)
        for value in xs:
            cv.line([value, value], [y_l2 - (y_l2 - y_l1) * 0.5, y_l2], colour=AXIS, lw=LW_THIN)
    for l2, group in pal.groupby("l2"):
        xs = [x_of[t] for t in group["cell_type"]]
        mid = (y_l2 + y_leaf) / 2
        cv.line([min(xs), max(xs)], [mid, mid], colour=AXIS, lw=LW_THIN)
        cv.line([l2_x[l2], l2_x[l2]], [y_l2, mid], colour=AXIS, lw=LW_THIN)
        for value in xs:
            cv.line([value, value], [mid, y_leaf], colour=AXIS, lw=LW_THIN)
    xs = list(l1_x.values())
    cv.line([min(xs), max(xs)], [(y_root + y_l1) / 2] * 2, colour=AXIS, lw=LW_THIN)
    for value in xs:
        cv.line([value, value], [(y_root + y_l1) / 2, y_l1], colour=AXIS, lw=LW_THIN)
    for l1, value in l1_x.items():
        cv.text(value, y_l1 + 0.25, l1, size=PT_SMALL, ha="center", va="top", color=TEXT,
                bbox={"boxstyle": "square,pad=0.08", "fc": "white", "ec": "none"})


def panel_d(cv: Canvas, log: D.SourceLog, cells: pd.DataFrame, pal: pd.DataFrame, x0: float, y0: float, w: float):
    cv.letter(x0, y0, "d", "Atlas card: support for each displayed type")
    label_w = 20.0
    n = len(pal)
    q = (w - label_w - 1.0) / n
    gx0 = x0 + label_w
    x_of = {t: gx0 + (i + 0.5) * q for i, t in enumerate(pal["cell_type"])}
    top = y0 + 4.8
    _hierarchy(cv, pal, x_of, top, 9.0)
    stats = []
    for cell_type in pal["cell_type"]:
        subset = cells[cells["atlas_fine_cell_type"] == cell_type]
        by_cohort = subset["cohort"].value_counts()
        row = {"cell_type": cell_type, "n_cells": int(len(subset)), "n_cohorts_20_cells": int((by_cohort >= 20).sum())}
        for stage in P.STAGE_ORDER:
            row[f"share_{stage}"] = float((subset["age_stage"] == stage).mean())
        for assay in P.ASSAY_ORDER:
            row[f"share_{assay}"] = float((subset["assay_mode"] == assay).mean())
        targeted = ~subset["cohort"].isin(TARGETED_COHORTS["eligible"])
        row["share_targeted"] = float(targeted.mean())
        for level in ("High", "Medium", "Low"):
            row[f"share_confidence_{level}"] = float((subset["annotation_confidence"] == level).mean())
        stats.append(row)
    stats = pd.DataFrame(stats)
    y = top + 9.0 + 0.6
    # class strip
    for t, colour in zip(pal["cell_type"], pal["colour"]):
        cv.box(x_of[t] - q * 0.42, y, q * 0.84, 1.6, fc=colour)
    cv.text(gx0 - 1.2, y + 0.8, "Type colour", size=PT_SMALL, ha="right", va="center")
    y += 2.6
    # cells (log)
    bar_h = 7.0
    cv.text(gx0 - 1.2, y + bar_h / 2, "Cells (log)", size=PT_SMALL, ha="right", va="center")
    for t, cells_n in zip(stats["cell_type"], stats["n_cells"]):
        length = bar_h * max(np.log10(max(cells_n, 1)) - 1, 0) / 4
        cv.box(x_of[t] - q * 0.36, y + bar_h - length, q * 0.72, length, fc="#7D8790")
    for value, label in ((1, "10"), (3, "10³"), (5, "10⁵")):
        yy = y + bar_h - bar_h * (value - 1) / 4
        cv.line([gx0 - 0.6, gx0 - 0.1], [yy, yy], colour=AXIS, lw=LW_THIN)
    cv.text(gx0 - 0.8, y + 0.3, "10⁵", size=PT_SMALL, ha="right", va="center", color=TEXT2)
    cv.line([gx0 - 0.1, gx0 - 0.1], [y, y + bar_h], colour=AXIS, lw=LW_THIN)
    y += bar_h + 1.2
    # cohorts
    cv.text(gx0 - 1.2, y + 1.1, "Cohorts ≥20 cells", size=PT_SMALL, ha="right", va="center")
    for t, value in zip(stats["cell_type"], stats["n_cohorts_20_cells"]):
        cv.text(x_of[t], y + 1.1, str(value), size=PT_SMALL, ha="center", va="center")
    y += 3.0

    def stacked(label: str, columns: list[str], colours: list[str], height: float = 3.2):
        nonlocal y
        cv.text(gx0 - 1.2, y + height / 2, label, size=PT_SMALL, ha="right", va="center")
        for _, row in stats.iterrows():
            bottom = y + height
            for column, colour in zip(columns, colours):
                part = height * row[column]
                if part > 0:
                    cv.box(x_of[row["cell_type"]] - q * 0.42, bottom - part, q * 0.84, part, fc=colour)
                    bottom -= part
        y += height + 0.9

    stacked("Life stage", [f"share_{s}" for s in P.STAGE_ORDER], [P.STAGE_COLOUR[s] for s in P.STAGE_ORDER])
    stacked("Assay", [f"share_{a}" for a in P.ASSAY_ORDER], [P.ASSAY_COLOUR[a] for a in P.ASSAY_ORDER])
    stats["share_eligible"] = 1 - stats["share_targeted"]
    stacked("Preparation", ["share_eligible", "share_targeted"], [P.ELIGIBLE_COLOUR[True], P.ELIGIBLE_COLOUR[False]])
    stacked("Confidence", [f"share_confidence_{c}" for c in ("High", "Medium", "Low")],
            [CONFIDENCE_COLOUR[c] for c in ("High", "Medium", "Low")])
    for t, label in zip(pal["cell_type"], pal["short"]):
        cv.text(x_of[t], y + 0.2, label, size=PT_SMALL, ha="center", va="top", rotation=90)
    label_bottom = y + 0.2 + max(text_width(s, PT_SMALL) for s in pal["short"])
    # keys
    ky = label_bottom + 2.6
    x = gx0
    x = cv.key(x, ky, [([{"kind": "box", "fc": P.STAGE_COLOUR[s]}], P.STAGE_LABEL[s]) for s in P.STAGE_ORDER],
               gap=1.8)
    x = cv.key(x + 3.0, ky, [([{"kind": "box", "fc": P.ASSAY_COLOUR[a]}], P.ASSAY_LABEL[a]) for a in P.ASSAY_ORDER],
               gap=1.8)
    x = cv.key(x + 3.0, ky, [([{"kind": "box", "fc": P.ELIGIBLE_COLOUR[True]}], "Eligible"),
                             ([{"kind": "box", "fc": P.ELIGIBLE_COLOUR[False]}], "Targeted")], gap=1.8)
    cv.key(x + 3.0, ky, [([{"kind": "box", "fc": CONFIDENCE_COLOUR[c], "ec": TEXT if c == "Low" else "none",
                           "lw": 0.25}], c) for c in ("High", "Medium", "Low")], gap=1.8)
    log.save(stats, "d", "atlas_card", "Per-type cells, contributing cohorts and composition shares")
    return ky


TARGETED_COHORTS: dict[str, set] = {"eligible": set()}


def build() -> dict:
    log = D.SourceLog("2")
    log.use(D.UMAP_SOURCE, D.TABLES / "included_samples_46.csv")
    cells, pal = load()
    samples = D.included_samples()
    eligible = samples.groupby("study_accession")["atlas_abundance_eligible"].all()
    TARGETED_COHORTS["eligible"] = set(eligible[eligible].index)
    cv = Canvas(WIDTH, HEIGHT)
    panel_a(cv, log, cells, 0.0, 0.0, 116.0, 92.0)
    panel_c(cv, log, cells, 118.0, 0.0, 62.0, 92.0)
    panel_b(cv, log, cells, pal, 0.0, 93.5, 41.0)
    panel_d(cv, log, cells, pal, 0.0, 143.5, 180.0)
    outputs = cv.save(D.FIGURE_DIR, NAME)
    return log.manifest(outputs)
