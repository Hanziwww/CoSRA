"""Figure 6. Checks on independent data.

a  An external adult single-nucleus dataset (GSE234926, P90 cochlear duct) mapped to CoSRA with the released
   scANVI model (revision analysis A7): (i) query nuclei at the mean UMAP position of their 30 nearest atlas cells,
   coloured by transferred class, with author labels at each type's median position; (ii) share of each
   author-defined type assigned to each CoSRA displayed type, expected (prespecified) cells outlined; (iii) agreement
   with the expected class and type per author type.
b  Projection onto GeoMx spatial profiles of the adult spiral ganglion (GSE312646; A8): (i) canonical markers per
   segment type, as signal over the negative-probe level; (ii) all scored CoSRA types: median marker score of control
   neuronal and supporting-cell segments (each type's marker signal relative to the segment's overall signal level),
   sorted by their difference, dark lines where the Benjamini-Hochberg q of the difference is below 0.05.

Inputs: outputs/cosra/revision/r1/a7_query/ (when present) and a8_spatial/, plus the GeoMx table for b(i).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import data as D
from . import palette as P
from .style import (AXIS, BACKGROUND_CELLS, GRID, LW_THIN, PT, PT_SMALL, TEXT, TEXT2, Canvas, clean,
                    embedding_axes, fmt_int, halo, minor, ref_line, repel, text_width, to_mm)

NAME = "Figure_6_independent_data"
PANEL_A_H = 92.0
WIDTH, HEIGHT = 180.0, PANEL_A_H + 3.0 + 72.0
A7 = D.REVISION / "a7_query"
A8 = D.REVISION / "a8_spatial"
GEOMX = D.ROOT / "data" / "external" / "revision" / "GSE312646" / "GSE312646_GeoMX_table.csv.gz"
SEGMENT_COLOUR = {"Neuronal segment": "#882255", "Supporting-cell segment": "#D9A0CF"}
SEGMENT_LABEL = {"Neuronal segment": "Neuronal", "Supporting-cell segment": "Supporting cell"}
CANONICAL = [("Nefh", "neuron"), ("Snap25", "neuron"), ("Tubb3", "neuron"), ("Mpz", "glia"), ("Pmp22", "glia"),
             ("Plp1", "glia"), ("Sox10", "glia")]



def _dot(d_mm: float) -> float:
    """Scatter size (points squared) of a dot d_mm in diameter."""
    return (d_mm / 25.4 * 72) ** 2


def panel_a(cv: Canvas, log: D.SourceLog, pal: pd.DataFrame, cells: pd.DataFrame, x0: float, y0: float, w: float,
            h: float) -> None:
    predictions_path, summary_path = A7 / "query_cell_predictions.csv.gz", A7 / "query_summary.csv"
    if not predictions_path.exists():
        cv.letter(x0, y0, "a", "An external adult nucleus dataset mapped to CoSRA")
        cv.text(x0 + w / 2, y0 + h / 2, "Query mapping (GSE234926) pending", size=PT, ha="center", va="center",
                color=TEXT2)
        return
    log.use(predictions_path, summary_path)
    query = pd.read_csv(predictions_path)
    summary = pd.read_csv(summary_path, keep_default_na=False)
    overall_l2 = query["l2_agree"].mean()
    cv.letter(x0, y0, "a", f"An independent adult nucleus data set (GSE234926, {fmt_int(len(query))} nuclei) "
                           f"mapped to CoSRA")
    colour = dict(zip(pal["cell_type"], pal["colour"]))
    short = dict(zip(pal["cell_type"], pal["short"]))
    l2_of = dict(zip(pal["cell_type"], pal["l2"]))
    l2_order = {c: i for i, c in enumerate(P.L2_ORDER)}
    type_order = {c: i for i, c in enumerate(P.TYPE_ORDER)}

    # (i) query nuclei on the published UMAP, coloured by their transferred CoSRA class
    uw = 62.0
    cv.text(x0, y0 + 6.0, "i  Query nuclei on the atlas, coloured by transferred class", size=PT_SMALL,
            va="center")
    pad = 0.4
    xlim = (cells["UMAP1"].min() - pad, cells["UMAP1"].max() + pad)
    ylim = (cells["UMAP2"].min() - pad, cells["UMAP2"].max() + pad)
    uh = uw * (ylim[1] - ylim[0]) / (xlim[1] - xlim[0])
    ax, rect, k = embedding_axes(cv, x0, y0 + 8.0, uw, uh, xlim, ylim)
    background = cells.sample(n=80000, random_state=11)
    ax.scatter(background["UMAP1"], background["UMAP2"], s=0.12, c=BACKGROUND_CELLS, linewidths=0, rasterized=True)
    shuffled = query.sample(frac=1.0, random_state=11)
    ax.scatter(shuffled["umap_projected_1"], shuffled["umap_projected_2"], s=1.6, linewidths=0, rasterized=True,
               c=[P.L2_COLOUR[c] for c in shuffled["cosra_l2"]])
    centres = query.groupby("author_cell_type").agg(x=("umap_projected_1", "median"),
                                                    y=("umap_projected_2", "median"))
    mx, my = to_mm(rect, xlim, ylim, k, centres["x"], centres["y"])
    placed = repel({a: (float(px), float(py)) for a, px, py in zip(centres.index, mx, my)}, rect, size=PT_SMALL,
                   half_height=1.15, pad=1.0)
    for author, (lx, ly) in placed.items():
        px, py = to_mm(rect, xlim, ylim, k, centres.loc[author, "x"], centres.loc[author, "y"])
        if np.hypot(px - lx, py - ly) > 1.6:
            cv.line([float(px), lx], [float(py), ly], colour=TEXT2, lw=LW_THIN)
        cv.text(lx, ly, author, size=PT_SMALL, ha="center", va="center", path_effects=halo(1.1))
    present = [c for c in P.L2_ORDER if c in set(query["cosra_l2"])]
    ky = rect[1] + rect[3] + 2.6
    per_column = (len(present) + 1) // 2
    for i, cls in enumerate(present):
        column, row_i = divmod(i, per_column)
        cv.key(x0 + 1.0 + column * uw / 2, ky + row_i * 2.5,
               [([{"kind": "box", "fc": P.L2_COLOUR[cls], "size": 1.4}], P.L2_SHORT[cls])], gap=1.6)
    log.save(query[["author_cell_id", "author_cell_type", "author_sample", "cosra_label", "cosra_l2",
                    "vote_share", "umap_projected_1", "umap_projected_2"]], "a", "query_nuclei",
             "Every query nucleus: author label, transferred CoSRA label and projected UMAP position")

    # (ii) author types x CoSRA displayed types
    summary["l2_rank"] = summary["expected_l2"].map(l2_order)
    summary["type_rank"] = [min((type_order.get(t, 99) for t in str(f).split(";")), default=99)
                            for f in summary["expected_fine"]]
    summary = summary.sort_values(["l2_rank", "type_rank", "author_cell_type"]).reset_index(drop=True)
    authors = summary["author_cell_type"].tolist()
    table = query.groupby(["author_cell_type", "cosra_label"]).size().rename("n").reset_index()
    table["share"] = table["n"] / table["author_cell_type"].map(query["author_cell_type"].value_counts())
    shown = table.groupby("cosra_label")["share"].max()
    # Expected types are always shown, so every prespecified cell can be outlined, even when it received no nuclei.
    expected_types = {t for f in summary["expected_fine"] for t in str(f).split(";") if t in type_order}
    columns = sorted(set(shown[shown >= 0.02].index) | expected_types, key=lambda t: type_order.get(t, 99))
    other = ~table["cosra_label"].isin(columns)
    table["column"] = np.where(other, "Other", table["cosra_label"])
    matrix = table.groupby(["author_cell_type", "column"])["share"].sum()
    columns = columns + (["Other"] if other.any() else [])
    q, p = 2.7, (h - 34.0) / len(authors)
    label_w = 14.5
    mx0 = x0 + uw + 4.0 + label_w
    col_labels = {c: (short.get(c, c) if c != "Other" else "Other types") for c in columns}
    my0 = y0 + 8.0 + max(text_width(s, PT_SMALL) for s in col_labels.values()) + 2.8
    cv.text(x0 + uw + 4.0, y0 + 6.0, "ii  Author types against CoSRA types (expected cell outlined)", size=PT_SMALL,
            va="center")
    for j, column in enumerate(columns):
        fill = colour.get(column, "#BDBDBD")
        cv.box(mx0 + j * q + q * 0.18, my0 - 2.0, q * 0.64, 1.1, fc=fill)
        cv.text(mx0 + (j + 0.5) * q, my0 - 2.5, col_labels[column], size=PT_SMALL, ha="center", va="bottom",
                rotation=90)
    col_of = {c: j for j, c in enumerate(columns)}
    matrix_rows = []
    for i, row in summary.iterrows():
        author, y = row["author_cell_type"], my0 + (i + 0.5) * p
        if i % 2 == 0:
            cv.box(mx0, y - p / 2, len(columns) * q, p, fc="#F4F4F4")
        cv.box(mx0 - label_w - 1.4, y - p * 0.42, 0.9, p * 0.84, fc=P.L2_COLOUR[row["expected_l2"]])
        cv.text(mx0 - 1.0, y, author, size=PT_SMALL, ha="right", va="center")
        expected_fine = [t for t in str(row["expected_fine"]).split(";") if t]
        if expected_fine:
            for t in expected_fine:
                if t in col_of:
                    cv.box(mx0 + col_of[t] * q, y - p / 2, q, p, fc="none", ec=TEXT, lw=0.45)
        else:  # scored at L2 only: outline the expected class's columns
            js = [col_of[c] for c in columns if c != "Other" and l2_of.get(c) == row["expected_l2"]]
            if js:
                cv.box(mx0 + min(js) * q, y - p / 2, (max(js) - min(js) + 1) * q, p, fc="none", ec=TEXT, lw=0.45,
                       linestyle=(0, (1.6, 1.0)))
        for column in columns:
            share = float(matrix.get((author, column), 0.0))
            matrix_rows.append({"author_cell_type": author, "cosra_type": column, "share_of_author_type": share})
            if share < 0.01:
                continue
            cv.mark(mx0 + (col_of[column] + 0.5) * q, y, s=_dot(q * 0.9 * np.sqrt(share)),
                    fc=colour.get(column, "#9E9E9E"), ec=TEXT if share >= 0.5 else colour.get(column, "#9E9E9E"),
                    lw=0.25)
    log.save(pd.DataFrame(matrix_rows), "a", "author_vs_cosra_types",
             "Share of each author-defined type assigned to each CoSRA displayed type")

    # (iii) agreement per author type
    bx = mx0 + len(columns) * q + 2.5
    gap_bars = 3.0
    bar_w = (x0 + w - bx - 7.0 - gap_bars) / 2
    cv.text(bx + bar_w / 2, my0 - 2.5, "Agree: class, %", size=PT_SMALL, ha="center", va="bottom")
    cv.text(bx + bar_w * 1.5 + gap_bars, my0 - 2.5, "Agree: type, %", size=PT_SMALL, ha="center", va="bottom")
    cv.text(bx + 2 * bar_w + gap_bars + 1.2, my0 - 2.5, "n", size=PT_SMALL, ha="left", va="bottom", color=TEXT2)
    cv.text(bx - 2.0, y0 + 6.0, "iii  Agreement", size=PT_SMALL, va="center")
    for i, row in summary.iterrows():
        y = my0 + (i + 0.5) * p
        for col_i, field in enumerate(["l2_agreement", "fine_agreement"]):
            left = bx + col_i * (bar_w + gap_bars)
            cv.box(left, y - p * 0.32, bar_w, p * 0.64, fc="#EDEDED")
            value = row[field]
            if value == "" or pd.isna(value):
                cv.text(left + bar_w / 2, y, "–", size=PT_SMALL, ha="center", va="center", color=TEXT2)
                continue
            cv.box(left, y - p * 0.32, bar_w * float(value), p * 0.64, fc="#4D4D4D" if col_i == 0 else "#8C8C8C")
        cv.text(bx + 2 * bar_w + gap_bars + 1.2, y, fmt_int(int(row["n_nuclei"])), size=PT_SMALL, ha="left",
                va="center", color=TEXT2)
    axis_y = my0 + len(authors) * p + 0.8
    for col_i in range(2):
        left = bx + col_i * (bar_w + gap_bars)
        cv.line([left, left + bar_w], [axis_y, axis_y], colour=AXIS, lw=LW_THIN)
        for frac, label in ((0, "0"), (0.5, "50"), (1.0, "100")):
            cv.line([left + bar_w * frac] * 2, [axis_y, axis_y + 0.6], colour=AXIS, lw=LW_THIN)
            cv.text(left + bar_w * frac, axis_y + 0.9, label, size=PT_SMALL, ha="center", va="top", color=TEXT2)
    ky = my0 + len(authors) * p + 5.2
    x = cv.key(mx0 - label_w, ky, [([{"kind": "box", "fc": "none", "ec": TEXT, "lw": 0.45, "size": 1.8}],
                                    "expected type"),
                                   ([{"kind": "box", "fc": "none", "ec": TEXT, "lw": 0.45, "size": 1.8,
                                      "ls": (0, (1.6, 1.0))}], "expected class only")], gap=2.2)
    sizes = [0.1, 0.5, 1.0]
    for s in sizes:
        d = q * 0.9 * np.sqrt(s)
        x += 1.6
        cv.mark(x + d / 2, ky, s=_dot(d), fc="#9E9E9E", ec="#9E9E9E", lw=0.25)
        x += d + 0.4
        cv.text(x, ky, f"{int(s * 100)}%", size=PT_SMALL, va="center")
        x += text_width(f"{int(s * 100)}%", PT_SMALL)
    cv.text(x + 1.6, ky, f"of the author type · {overall_l2:.1%} of nuclei agree at class level", size=PT_SMALL,
            va="center", color=TEXT2)
    log.save(summary.drop(columns=["l2_rank", "type_rank"]), "a", "agreement_by_author_type",
             "Agreement with the expected CoSRA class and type for each author-defined type")


def panel_b(cv: Canvas, log: D.SourceLog, pal: pd.DataFrame, x0: float, y0: float, w: float, h: float) -> None:
    cv.letter(x0, y0, "b", "CoSRA marker sets in GeoMx segments of the adult spiral ganglion")
    scores = pd.read_csv(A8 / "marker_scores.csv")
    contrast = pd.read_csv(A8 / "region_contrast.csv").set_index("cell_type")
    log.use(A8 / "marker_scores.csv", A8 / "region_contrast.csv", GEOMX)
    short = dict(zip(pal["cell_type"], pal["short"]))
    # (i) canonical markers per segment, signal over background
    table = pd.read_csv(GEOMX)
    columns = [c for c in table.columns[1:] if not str(c).startswith("Unnamed")]
    names = table.iloc[:, 0].astype(str)
    start = int(names[~names.isin(["AltName", "File Name", "nan"])].index[0])
    values = table.loc[start:, columns].apply(pd.to_numeric, errors="coerce")
    values.index = names.iloc[start:].to_numpy()
    ratio = values.div(values.loc["NegProbe-WTX"], axis=1)
    segment = {c: ("Neuronal segment" if c.startswith("Neu") else "Supporting-cell segment") for c in columns}
    condition = {c: ("Noise" if "Nos" in c else "Control") for c in columns}
    iw = w * 0.36
    ax = cv.axes(x0 + 8.0, y0 + 8.0, iw - 9.0, h - 22.0)
    ax.set_yscale("log", base=2)
    rng = np.random.default_rng(3)
    canonical_rows = []
    for k, (gene, kind) in enumerate(CANONICAL):
        for s_i, seg in enumerate(SEGMENT_COLOUR):
            cols = [c for c in columns if segment[c] == seg]
            vals = ratio.loc[gene, cols].to_numpy(dtype=float)
            xs = k + (s_i - 0.5) * 0.36 + rng.uniform(-0.07, 0.07, len(vals))
            fill = [SEGMENT_COLOUR[seg] if condition[c] == "Control" else "white" for c in cols]
            ax.scatter(xs, vals, s=4, facecolor=fill, edgecolor=SEGMENT_COLOUR[seg], linewidth=0.4, zorder=3)
            ax.plot([k + (s_i - 0.5) * 0.36 - 0.14, k + (s_i - 0.5) * 0.36 + 0.14], [np.median(vals)] * 2,
                    color=TEXT, lw=0.7, zorder=4)
            for c, v in zip(cols, vals):
                canonical_rows.append({"gene": gene, "expected_in": kind, "segment": seg, "condition": condition[c],
                                       "aoi": c, "signal_over_background": float(v)})
    ref_line(ax, 1.0)
    clean(ax)
    ax.set_xlim(-0.6, len(CANONICAL) - 0.4)
    ax.set_xticks(range(len(CANONICAL)), [g for g, _ in CANONICAL], rotation=90, style="italic")
    ax.set_yticks([1, 4, 16, 64], ["1", "4", "16", "64"])
    ax.tick_params(labelsize=PT_SMALL, length=1.5, pad=0.8)
    cv.text(x0 + 2.0, y0 + 8.0 + (h - 22.0) / 2, "Signal / background", size=PT_SMALL, ha="center", va="center",
            rotation=90)
    cv.text(x0 + 8.0, y0 + 5.0, "i  Segment markers", size=PT_SMALL, va="center")
    # (ii) every scored CoSRA type: median marker score of control neuronal and supporting-cell segments, sorted by
    # their difference; a dark line marks a Benjamini-Hochberg q below 0.05 for the difference.
    bx = x0 + iw + 4.0
    bw = w - iw - 4.0
    ctl = contrast.assign(neu=contrast["median_score | Neuronal segment | Control"],
                          sup=contrast["median_score | Supporting-cell segment | Control"],
                          diff=contrast["control_score_neuronal_minus_supporting"],
                          q=contrast["control_score_bh_q"]).sort_values("diff", ascending=False)
    types = list(ctl.index)
    ax2 = cv.axes(bx + 7.0, y0 + 8.0, bw - 8.0, h - 30.0)
    for k, cell_type in enumerate(types):
        row = ctl.loc[cell_type]
        significant = bool(row["q"] < 0.05)
        ax2.plot([k, k], [row["sup"], row["neu"]], color=TEXT if significant else GRID,
                 lw=0.8 if significant else 0.6, zorder=2, solid_capstyle="butt")
        ax2.scatter([k], [row["neu"]], s=8, color=SEGMENT_COLOUR["Neuronal segment"], zorder=3, linewidths=0)
        ax2.scatter([k], [row["sup"]], s=8, color=SEGMENT_COLOUR["Supporting-cell segment"], zorder=3, linewidths=0)
    ref_line(ax2, 0.0)
    clean(ax2)
    ax2.set_xlim(-0.7, len(types) - 0.3)
    ax2.set_ylim(-0.6, 1.7)
    ax2.set_xticks(range(len(types)), [short.get(t, t) for t in types], rotation=90)
    ax2.set_yticks([-0.5, 0, 0.5, 1.0, 1.5], ["−0.5", "0", "0.5", "1", "1.5"])
    ax2.tick_params(labelsize=PT_SMALL, length=1.5, pad=0.8)
    minor(ax2, x=False)
    cv.text(bx + 2.0, y0 + 8.0 + (h - 30.0) / 2, "Marker score (log2, relative)", size=PT_SMALL, ha="center",
            va="center", rotation=90)
    cv.text(bx + 7.0, y0 + 5.0, f"ii  All {len(types)} scored CoSRA types, control segments (medians)",
            size=PT_SMALL, va="center")
    ky = y0 + h - 1.5
    cv.key(x0 + 8.0, ky, [([{"kind": "mark", "s": 6.0, "fc": SEGMENT_COLOUR[s], "ec": SEGMENT_COLOUR[s]}],
                           f"{SEGMENT_LABEL[s]} segment") for s in SEGMENT_COLOUR]
           + [([{"kind": "mark", "s": 6.0, "fc": TEXT, "ec": TEXT}], "control"),
              ([{"kind": "mark", "s": 6.0, "fc": "white", "ec": TEXT, "lw": 0.5}], "noise-exposed (i only)"),
              ([{"kind": "hline", "w": 2.4, "lw": 0.7}], "median (i); difference with q < 0.05 (ii)"),
              ([{"kind": "hline", "w": 2.4, "lw": 0.6, "colour": GRID}], "q ≥ 0.05")], gap=2.2)
    type_rows = ctl[["neu", "sup", "diff", "q"]].rename(columns={
        "neu": "median_score_neuronal_control", "sup": "median_score_supporting_control",
        "diff": "control_neuronal_minus_supporting", "q": "control_bh_q"}).reset_index()
    log.save(pd.DataFrame(canonical_rows), "b", "segment_markers", "Canonical marker signal per GeoMx segment")
    log.save(scores, "b", "type_marker_scores", "Marker score of every scored CoSRA type in every GeoMx segment")
    log.save(type_rows, "b", "type_contrast", "Control-segment medians and neuronal-minus-supporting differences, all types")


def build() -> dict:
    log = D.SourceLog("6")
    cells = D.umap_cells()
    pal = D.palette(cells)
    cv = Canvas(WIDTH, HEIGHT)
    panel_a(cv, log, pal, cells, 0.0, 0.0, WIDTH, PANEL_A_H)
    panel_b(cv, log, pal, 0.0, PANEL_A_H + 3.0, WIDTH, 70.0)
    outputs = cv.save(D.FIGURE_DIR, NAME)
    return log.manifest(outputs)
