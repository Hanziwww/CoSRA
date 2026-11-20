"""Figure 5. Annotation evidence.

a  Each displayed type's own panel markers within each life stage (revision analysis A6): dot size = fraction of the
   type's cells detecting the gene at that stage; colour = the type's rank, among all types with at least 20 cells
   at that stage, by mean log-normalised expression of the gene. Stages with fewer than 20 cells of a type are blank.
b  Support for each displayed type across the 15 cohorts: dot area = cells (log), colour = abundance-eligible or
   targeted cohort.
c  The annotation record: decisions for the 68 subclusters within classes, cells by annotation level and
   confidence, and the share of each cohort's cells with an L3 label.

Inputs: outputs/cosra/revision/r1/a6_stage_markers/, the v1.1.0 figure source data 4b, 4c and 4e, and
tables/expert_fine_annotation_review_68.csv.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import data as D
from . import palette as P
from .style import (AXIS, GRID, LW_THIN, PT, PT_SMALL, TEXT, TEXT2, Canvas, fmt_int, text_width)

NAME = "Figure_5_annotation_evidence"
WIDTH, HEIGHT = 180.0, 178.0
A6 = D.REVISION / "a6_stage_markers"
# 4th-10th is a clearly tinted fill and >10th an open circle with a dark outline, so the two read apart in print.
RANK_BINS = [(1, 1, "#3F007D", "1st"), (2, 3, "#807DBA", "2nd–3rd"), (4, 10, "#CBC9E2", "4th–10th"),
             (11, 999, "#FFFFFF", ">10th")]


def _rank_colour(rank: float) -> str:
    for lo, hi, colour, _ in RANK_BINS:
        if lo <= rank <= hi:
            return colour
    return RANK_BINS[-1][2]


def panel_a(cv: Canvas, log: D.SourceLog, pal: pd.DataFrame, y0: float) -> float:
    spec = pd.read_csv(A6 / "stage_marker_specificity.csv")
    summary = pd.read_csv(A6 / "stage_marker_summary.csv")
    expression = pd.read_parquet(A6 / "stage_marker_expression.parquet")
    log.use(A6 / "stage_marker_specificity.csv", A6 / "stage_marker_summary.csv",
            A6 / "stage_marker_expression.parquet")
    multi = summary[summary["n_stages"] >= 2]
    multi = multi[multi["cell_type"] != multi["l2"]]  # L3 types only; parent-level labels are not types
    robust = int((multi["n_markers_top3_in_every_stage"] >= 1).sum())  # one marker, the same at every stage
    cv.letter(0, y0, "a", "Panel markers within each life stage")
    cv.text(WIDTH - 0.5, y0 + 0.6, f"One marker in the top three types at every stage: {robust} of {len(multi)} "
            "L3 types present at two or more stages", size=PT_SMALL, ha="right", va="top", color=TEXT2)
    present = expression[expression["n_cells"] >= 20][["cell_type", "stage"]].drop_duplicates()
    present_set = set(map(tuple, present.to_numpy()))
    panel = pd.read_csv(D.SOURCE_V11 / "figure_4_marker_panel_snapshot.csv")
    log.use(D.SOURCE_V11 / "figure_4_marker_panel_snapshot.csv")
    genes = (panel.sort_values("display_order").groupby("atlas_fine_cell_type")["gene_symbol"]
             .agg(lambda v: list(dict.fromkeys(v))))
    short = dict(zip(pal["cell_type"], pal["short"]))
    colour = dict(zip(pal["cell_type"], pal["colour"]))
    types = list(pal["cell_type"])
    halves = [types[:21], types[21:]]
    pitch, top = 2.55, y0 + 9.6
    block_w = 88.0
    label_w, gene_w, stage_w = 20.0, 27.4, 9.6
    records = []
    for b, block in enumerate(halves):
        bx = b * (block_w + 4.0)
        sx0 = bx + label_w + gene_w
        for s, stage in enumerate(P.STAGE_ORDER):
            cx = sx0 + (s + 0.5) * stage_w
            cv.text(cx, y0 + 6.6, P.STAGE_LABEL[stage].replace("Embryonic", "Emb."), size=PT_SMALL, ha="center",
                    va="center", color=TEXT2)
        cv.text(bx + label_w + 0.8, y0 + 6.6, "Panel markers", size=PT_SMALL, ha="left", va="center", color=TEXT2)
        for r, cell_type in enumerate(block):
            y = top + r * pitch
            if r % 2 == 0:
                cv.box(bx, y - pitch / 2, block_w, pitch, fc="#F7F8F9")
            cv.box(bx + 0.4, y - 0.65, 0.9, 1.3, fc=colour[cell_type])
            cv.text(bx + 2.0, y, short[cell_type], size=PT_SMALL, ha="left", va="center")
            symbols = genes.get(cell_type, [])
            if symbols:
                cv.text(bx + label_w + 0.8, y, " · ".join(symbols), size=PT_SMALL, ha="left", va="center",
                        color=TEXT2, style="italic")
            else:
                cv.text(bx + label_w + 0.8, y, "class-level label from the life-stage rule", size=PT_SMALL, ha="left",
                        va="center", color=TEXT2)
            rows = spec[spec["cell_type"] == cell_type]
            for s, stage in enumerate(P.STAGE_ORDER):
                cx = sx0 + (s + 0.5) * stage_w
                if (cell_type, stage) not in present_set:
                    cv.line([cx - 1.2, cx + 1.2], [y, y], colour=GRID, lw=LW_THIN)
                    continue
                stage_rows = rows[rows["stage"] == stage].sort_values("display_order")
                n = len(stage_rows)
                for k, row in enumerate(stage_rows.itertuples(index=False)):
                    dx = (k - (n - 1) / 2) * 2.35
                    d = 0.45 + 1.55 * np.sqrt(max(row.fraction_detected, 0.0))
                    fill = _rank_colour(row.rank_within_stage)
                    cv.mark(cx + dx, y, s=(d / 25.4 * 72) ** 2, fc=fill, ec="#525252" if fill == "#FFFFFF" else fill,
                            lw=0.25)
                    records.append({"cell_type": cell_type, "stage": stage, "gene_symbol": row.gene_symbol,
                                    "fraction_detected": row.fraction_detected,
                                    "rank_within_stage": row.rank_within_stage,
                                    "n_types_in_stage": row.n_types_in_stage, "n_cells": row.n_cells})
    bottom = top + (len(halves[0]) - 0.5) * pitch
    ky = bottom + 3.4
    x = cv.key(0.5, ky, [([{"kind": "mark", "s": 9.0, "fc": c, "ec": "#525252" if c == "#FFFFFF" else c,
                            "lw": 0.25}], label) for _, _, c, label in RANK_BINS], gap=2.0)
    cv.text(x + 1.5, ky, "Within-stage rank of the type for its own marker", size=PT_SMALL, va="center", color=TEXT2)
    x = 104.0
    cv.text(x, ky, "Detected in", size=PT_SMALL, va="center")
    x += text_width("Detected in", PT_SMALL) + 1.4
    for frac in (0.1, 0.5, 1.0):
        d = 0.45 + 1.55 * np.sqrt(frac)
        cv.mark(x + d / 2, ky, s=(d / 25.4 * 72) ** 2, fc="#7D7D7D", ec="#7D7D7D", lw=0)
        cv.text(x + d + 0.5, ky, f"{int(frac * 100)}%", size=PT_SMALL, va="center")
        x += d + 0.5 + text_width(f"{int(frac * 100)}%", PT_SMALL) + 1.8
    cv.line([x + 1.0, x + 3.4], [ky, ky], colour=GRID, lw=LW_THIN)
    cv.text(x + 4.0, ky, "<20 cells", size=PT_SMALL, va="center", color=TEXT2)
    log.save(pd.DataFrame(records), "a", "stage_marker_ranks", "Own-marker detection and within-stage rank per type")
    return ky + 2.0


def panel_b(cv: Canvas, log: D.SourceLog, pal: pd.DataFrame, samples: pd.DataFrame, y0: float) -> float:
    cv.letter(0, y0, "b", "Cells per display label and cohort")
    support = pd.read_csv(D.SOURCE_V11 / "figure_4b_cohort_cell_type_support.csv")
    log.use(D.SOURCE_V11 / "figure_4b_cohort_cell_type_support.csv")
    stage_index = {s: i for i, s in enumerate(P.STAGE_ORDER)}
    cohorts = (samples.assign(stage_i=samples["curated_age_stage"].map(stage_index))
               .groupby("study_accession").agg(first_stage=("stage_i", "min"), cells=("n_cells", "sum"),
                                               eligible=("atlas_abundance_eligible", "all"))
               .sort_values(["first_stage", "cells"], ascending=[True, False]))
    label_w = 22.0
    n_types = len(pal)
    q = (WIDTH - label_w - 1.0) / n_types
    gx = label_w
    header = max(text_width(s, PT_SMALL) for s in pal["short"]) + 3.4
    gy = y0 + 4.6 + header
    p = 2.75
    for i, (cell_type, label, col) in enumerate(zip(pal["cell_type"], pal["short"], pal["colour"])):
        cx = gx + (i + 0.5) * q
        cv.box(cx - q * 0.36, gy - 2.0, q * 0.72, 1.1, fc=col)
        cv.text(cx, gy - 2.6, label, size=PT_SMALL, ha="center", va="bottom", rotation=90)
    position = {t: i for i, t in enumerate(pal["cell_type"])}
    records = []
    for r, (study, row) in enumerate(cohorts.iterrows()):
        y = gy + (r + 0.5) * p
        if r % 2 == 0:
            cv.box(gx - label_w + 0.5, y - p / 2, WIDTH - 1.0, p, fc="#F7F8F9")
        cv.text(gx - 1.0, y, D.STUDY_LABEL[study], size=PT_SMALL, ha="right", va="center")
        subset = support[support["cohort"] == study]
        for item in subset.itertuples(index=False):
            if item.atlas_cell_type_display not in position or item.n_cells <= 0:
                continue
            cx = gx + (position[item.atlas_cell_type_display] + 0.5) * q
            d = 0.35 + 0.48 * np.log10(item.n_cells)
            fill = P.ELIGIBLE_COLOUR[bool(row["eligible"])]
            cv.mark(cx, y, s=(d / 25.4 * 72) ** 2, fc=fill, ec=fill, lw=0)
            records.append({"study_accession": study, "cell_type": item.atlas_cell_type_display,
                            "n_cells": int(item.n_cells), "n_samples": int(item.n_samples),
                            "eligible_cohort": bool(row["eligible"])})
    bottom = gy + len(cohorts) * p
    ky = bottom + 2.8
    x = 0.5
    cv.text(x, ky, "Dot size: cells", size=PT_SMALL, va="center")
    x += text_width("Dot size: cells", PT_SMALL) + 1.6
    for cells, label in ((10, "10"), (100, "10²"), (1000, "10³"), (10000, "10⁴")):
        d = 0.35 + 0.48 * np.log10(cells)
        cv.mark(x + d / 2, ky, s=(d / 25.4 * 72) ** 2, fc="#7D7D7D", ec="#7D7D7D", lw=0)
        cv.text(x + d + 0.5, ky, label, size=PT_SMALL, va="center")
        x += d + 0.5 + text_width(label, PT_SMALL) + 1.8
    cv.key(x + 2.0, ky, [([{"kind": "mark", "s": 7.0, "fc": P.ELIGIBLE_COLOUR[True], "ec": P.ELIGIBLE_COLOUR[True]}],
                          "Abundance-eligible cohort"),
                         ([{"kind": "mark", "s": 7.0, "fc": P.ELIGIBLE_COLOUR[False],
                            "ec": P.ELIGIBLE_COLOUR[False]}], "Targeted cohort")], gap=2.4)
    log.save(pd.DataFrame(records), "b", "cohort_type_support", "Cells and samples per cohort and displayed type")
    return ky + 2.5


def panel_c(cv: Canvas, log: D.SourceLog, samples: pd.DataFrame, y0: float) -> None:
    cv.letter(0, y0, "c", "The annotation record")
    review = pd.read_csv(D.TABLES / "expert_fine_annotation_review_68.csv", keep_default_na=False)
    confidence = pd.read_csv(D.SOURCE_V11 / "figure_4c_annotation_confidence.csv")
    by_cohort = pd.read_csv(D.SOURCE_V11 / "figure_4e_annotation_level_by_cohort.csv")
    log.use(D.TABLES / "expert_fine_annotation_review_68.csv", D.SOURCE_V11 / "figure_4c_annotation_confidence.csv",
            D.SOURCE_V11 / "figure_4e_annotation_level_by_cohort.csv")
    # i decisions per subcluster
    groups = [
        ("L3, high confidence", (review["annotation_level"] == "L3") & (review["confidence"] == "High"), "#4D4D4D"),
        ("L3, medium confidence", (review["annotation_level"] == "L3") & (review["confidence"] == "Medium"),
         "#A6A6A6"),
        ("Class kept: genes of a second lineage",
         review["reason_code"] == "parent_fallback_cross_lineage_contamination", "#E3C9A6"),
        ("Class kept: no discriminating marker", review["reason_code"] == "parent_fallback_nondiscriminatory",
         "#F1E4D3"),
    ]
    x0, w = 3.0, 52.0
    cv.text(x0, y0 + 5.0, "i  68 subclusters within classes", size=PT_SMALL, va="center")
    total = len(review)
    x = x0
    rows = []
    for label, mask, colour in groups:
        n = int(mask.sum())
        part = w * n / total
        cv.box(x, y0 + 7.0, part, 3.2, fc=colour)
        if part > 3:
            cv.text(x + part / 2, y0 + 8.6, str(n), size=PT_SMALL, ha="center", va="center",
                    color="white" if colour == "#4D4D4D" else TEXT)
        x += part
        rows.append({"group": label, "n_subclusters": n})
    for k, (label, mask, colour) in enumerate(groups):
        yy = y0 + 13.0 + k * 2.6
        cv.box(x0, yy - 0.7, 1.4, 1.4, fc=colour)
        cv.text(x0 + 2.0, yy, f"{label} ({int(mask.sum())})", size=PT_SMALL, va="center")
    if sum(r["n_subclusters"] for r in rows) != total:
        raise AssertionError("decision groups do not cover all 68 subclusters")
    # ii cells by level and confidence
    x1 = 64.0
    cv.text(x1, y0 + 5.0, "ii  Cells by label level and confidence", size=PT_SMALL, va="center")
    total_cells = int(confidence["n_cells"].sum())
    x = x1
    colours = {("L3", "High"): "#4D4D4D", ("L3", "Medium"): "#A6A6A6", ("L2", "Low"): "#E3C9A6"}
    cell_rows = []
    for (level, conf), colour in colours.items():
        n = int(confidence[(confidence["atlas_annotation_level"] == level)
                           & (confidence["atlas_annotation_confidence"] == conf)]["n_cells"].sum())
        part = 52.0 * n / total_cells
        cv.box(x, y0 + 7.0, part, 3.2, fc=colour)
        cell_rows.append({"level": level, "confidence": conf, "n_cells": n})
        x += part
    for k, item in enumerate(cell_rows):
        yy = y0 + 13.0 + k * 2.6
        cv.box(x1, yy - 0.7, 1.4, 1.4, fc=colours[(item["level"], item["confidence"])])
        cv.text(x1 + 2.0, yy, f"{item['level']} {item['confidence'].lower()}: {fmt_int(item['n_cells'])} "
                f"({100 * item['n_cells'] / total_cells:.1f}%)", size=PT_SMALL, va="center")
    # iii L3 share per cohort
    x2 = 124.0
    cv.text(x2, y0 + 5.0, "iii  Cells with an L3 label, by cohort", size=PT_SMALL, va="center")
    l3 = (by_cohort[by_cohort["atlas_annotation_level"] == "L3"].set_index("cohort")["fraction_within_cohort"]
          .reindex(sorted(D.STUDY_LABEL)).fillna(0.0))
    order = l3.sort_values().index
    bar_w, pitch = 26.0, 1.95
    for k, study in enumerate(order):
        yy = y0 + 7.4 + k * pitch
        cv.text(x2 + 17.0, yy, D.STUDY_LABEL[study], size=PT_SMALL, ha="right", va="center")
        cv.box(x2 + 18.0, yy - 0.6, bar_w * l3[study], 1.2, fc="#4D4D4D")
        cv.text(x2 + 18.0 + bar_w * l3[study] + 0.6, yy, f"{100 * l3[study]:.0f}%", size=PT_SMALL, va="center",
                color=TEXT2)
    log.save(pd.DataFrame(rows), "c", "subcluster_decisions", "Decisions for the 68 subclusters")
    log.save(pd.DataFrame(cell_rows), "c", "cells_by_level", "Cells by annotation level and confidence")
    log.save(l3.rename("fraction_l3").reset_index().rename(columns={"index": "study_accession"}), "c",
             "l3_share_by_cohort", "Share of each cohort's cells with an L3 label")


def build() -> dict:
    log = D.SourceLog("5")
    cells = D.umap_cells()
    pal = D.palette(cells)
    samples = D.included_samples()
    cv = Canvas(WIDTH, HEIGHT)
    y = panel_a(cv, log, pal, 0.0)
    y = panel_b(cv, log, pal, samples, y + 1.5)
    panel_c(cv, log, samples, y + 1.5)
    outputs = cv.save(D.FIGURE_DIR, NAME)
    return log.manifest(outputs)
