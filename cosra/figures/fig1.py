"""Figure 1. Resource design.

a  Pipeline from source records to the released files (drawn in code).
b  Selection of source experiments, from the scBaseCount release to the 46 atlas samples
   (revision analysis A1).
c  The 15 cohorts: life stages, assay, enrichment, samples by design, cells and perturbations.
d  Atlas cells by life stage, split by assay and by abundance eligibility.

Inputs: outputs/cosra/revision/r1/a1_selection/selection_funnel.csv, the v1.1.0 release tables
included_samples_46.csv and sample_design_review_46.csv. Display only; no statistics.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import data as D
from . import palette as P
from .style import (AXIS, GRID, LW_THIN, PT, PT_SMALL, TEXT, TEXT2, Canvas, clean, fmt_int, text_width)

NAME = "Figure_1_resource_design"
WIDTH, HEIGHT = 180.0, 136.0
FUNNEL = D.REVISION / "a1_selection" / "selection_funnel.csv"

STEPS = [
    ("Source records", ["scBaseCount release", "2026-01-12; 61,381", "experiments screened"],
     "47 kept; 15 studies"),
    ("Uniform counts", ["STARsolo", "GeneFull_Ex50pAS,", "Unique UMIs, GRCm38"], "32,285 Ensembl genes"),
    ("Sample QC", ["Fixed floors, 3-MAD", "two-signal rule, then", "confirmed doublets"], "321,152 cells kept"),
    ("Cohort processing", ["One cohort per study;", "HVGs, PCA, Leiden,", "cohort labels"], "15 cohorts"),
    ("Integration", ["scVI then scANVI on", "6,000 consensus HVGs;", "batch cohort, assay"], "30-dim shared latent"),
    ("Annotation", ["68 subclusters in classes;", "labels proposed from a", "catalogue, then reviewed"],
     "7 L1, 15 L2, 32 types"),
    ("Release", ["Count and viewer H5AD,", "sample tables, marker", "ranks, scANVI model"], "Zenodo, CC BY 4.0"),
]

FUNNEL_LABEL = [
    ("scBaseCount experiments", "10x libraries, 27 species"),
    ("Human or mouse", "−4,676 other species"),
    ("Inner-ear term match", "−56,495 without an inner-ear term"),
    ("Inner-ear experiments", "+2 by SRA search, −71 on review"),
    ("Mouse", "−36 human"),
    ("Native cochlear tissue", "−54 organoid, explant, vestibular, unspecified"),
    ("Linked peer-reviewed publication", "−4 without a linked publication"),
    ("Atlas samples", "−1 with no cell passing QC"),
]


def panel_a(cv: Canvas, y0: float) -> float:
    cv.letter(0, y0, "a", "From source records to a released atlas")
    n = len(STEPS)
    gap, x = 2.9, 2.0
    w = (WIDTH - x - 1.0 - gap * (n - 1)) / n
    top, h, band = y0 + 5.2, 20.2, 3.4
    for i, (title, lines, key) in enumerate(STEPS):
        bx = x + i * (w + gap)
        cv.rounded(bx, top, w, h, fc="#F3F5F6", ec="#C9CED2", lw=0.35, radius=0.9)
        cv.rounded(bx, top, w, band, fc="#4E565E", radius=0.9)
        cv.box(bx, top + band - 1.0, w, 1.0, fc="#4E565E")
        cv.text(bx + 1.2, top + band / 2 + 0.05, f"{i + 1}", size=PT_SMALL, va="center", ha="left",
                color="white", fontweight="bold")
        cv.text(bx + 3.4, top + band / 2 + 0.05, title, size=PT_SMALL, va="center", ha="left", color="white",
                fontweight="bold")
        for j, line in enumerate(lines):
            if text_width(line, PT_SMALL) > w - 2.0:
                raise AssertionError(f"step text too wide: {line}")
            cv.text(bx + 1.2, top + band + 2.3 + j * 2.3, line, size=PT_SMALL, va="center", ha="left", color=TEXT)
        key_lines = _wrap(key, w - 2.2, PT_SMALL, bold=True)
        rule = top + band + 2.3 + 2 * 2.3 + 1.9
        cv.line([bx + 1.2, bx + w - 1.2], [rule, rule], colour="#C9CED2", lw=LW_THIN)
        for j, line in enumerate(key_lines):
            cv.text(bx + 1.2, rule + 2.0 + j * 2.25, line, size=PT_SMALL, va="center", ha="left",
                    color=TEXT, fontweight="bold")
        if i < n - 1:
            cv.arrow(bx + w + 0.35, top + h / 2, bx + w + gap - 0.35, top + h / 2, colour=TEXT2, lw=0.6, head=1.0)
    return top + h


def _wrap(text: str, width: float, size: float, bold: bool = False) -> list[str]:
    words, lines, current = text.split(), [], ""
    weight = "bold" if bold else "normal"
    for word in words:
        trial = f"{current} {word}".strip()
        if text_width(trial, size, weight=weight) <= width or not current:
            current = trial
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


def panel_b(cv: Canvas, log: D.SourceLog, y0: float) -> None:
    funnel = pd.read_csv(FUNNEL)
    log.use(FUNNEL)
    cv.letter(0, y0, "b", "Selection of source experiments")
    rows = funnel.sort_values("stage_order").reset_index(drop=True)
    pitch, top = 6.15, y0 + 6.2
    x_num, x_bar, bar_w = 37.6, 38.6, 24.0
    ax = cv.axes(x_bar, top - 1.6, bar_w, pitch * len(rows))
    ax.set_xscale("log")
    ax.set_xlim(10, 1e5)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    for i, row in rows.iterrows():
        n = int(row["n_experiments"])
        final = i == len(rows) - 1
        colour = P.ELIGIBLE_COLOUR[True] if final else ("#7D8790" if i >= 4 else "#B8BFC4")
        ax.barh(i - 0.18, n, left=10, height=0.46, color=colour, lw=0)
        label, note = FUNNEL_LABEL[i]
        y = top + i * pitch
        cv.text(1.0, y - 0.15, label, size=PT_SMALL, va="center", ha="left", color=TEXT,
                fontweight="bold" if final else "normal")
        cv.text(1.0, y + 2.05, note, size=PT_SMALL, va="center", ha="left", color=TEXT2)
        cv.text(x_num, y - 0.15, fmt_int(n), size=PT_SMALL, va="center", ha="right", color=TEXT,
                fontweight="bold" if final else "normal")
    clean(ax, left=False)
    ax.set_xticks([10, 100, 1000, 10000, 100000], ["10", "10²", "10³", "10⁴", "10⁵"])
    ax.tick_params(axis="x", labelsize=PT_SMALL, length=1.5, pad=0.8)
    ax.spines["bottom"].set_linewidth(LW_THIN)
    cv.text(x_bar + bar_w / 2, top + pitch * len(rows) + 2.6, "Experiments (log scale)", size=PT_SMALL,
            ha="center", va="top")
    log.save(rows[["stage_order", "stage", "n_experiments", "excluded_at_stage", "criterion"]], "b",
             "selection_funnel", "Experiments remaining at each selection stage")


def panel_c(cv: Canvas, log: D.SourceLog, samples: pd.DataFrame, x0: float, y0: float) -> float:
    cv.letter(x0, y0, "c", "Cohorts: life stage, assay, design and size")
    stage_index = {s: i for i, s in enumerate(P.STAGE_ORDER)}
    samples = samples.copy()
    samples["stage_i"] = samples["curated_age_stage"].map(stage_index)
    cohorts = (
        samples.groupby("study_accession")
        .agg(label=("study_label", "first"), assay=("assay_mode", "first"), cells=("n_cells", "sum"),
             targeted=("target_enriched", "all"), eligible=("atlas_abundance_eligible", "all"),
             first_stage=("stage_i", "min"), n_samples=("sample_id", "size"))
        .reset_index()
        .sort_values(["first_stage", "cells"], ascending=[True, False])
        .reset_index(drop=True)
    )
    perturbations = (
        samples[samples["atlas_perturbation_class"] != "None/reference"]
        .groupby("study_accession")["atlas_perturbation_class"]
        .agg(lambda v: ", ".join(dict.fromkeys(D.PERTURBATION_SHORT.get(x, x) for x in v)))
    )
    cohorts["perturbation"] = cohorts["study_accession"].map(perturbations).fillna("")

    pitch, top = 5.15, y0 + 11.2
    col_study = x0 + 23.0                     # right edge of the study labels
    col_stage = x0 + 26.0                     # first stage column centre
    stage_pitch = 6.6
    col_tiles = col_stage + 3 * stage_pitch + 5.4
    col_num = col_tiles + 21.0
    col_bar = col_num + 0.9
    bar_w = 14.5
    col_pert = col_bar + bar_w + 2.2

    headers = [(x0 + 1.0, "Study", "left"), (col_stage + 1.5 * stage_pitch, "Life stage", "center"),
               (col_tiles, "Samples", "left"), (col_num + 0.2 + bar_w / 2, "Cells", "center"),
               (col_pert, "Perturbation", "left")]
    for x, label, ha in headers:
        cv.text(x, y0 + 5.0, label, size=PT_SMALL, ha=ha, va="center", fontweight="bold")
    for i, stage in enumerate(P.STAGE_ORDER):
        cv.text(col_stage + i * stage_pitch, y0 + 7.9, P.STAGE_LABEL[stage].replace("Embryonic", "Emb."),
                size=PT_SMALL, ha="center", va="center", color=TEXT2)
    cv.line([x0 + 1.0, col_pert + 22.0], [y0 + 9.4, y0 + 9.4], colour=GRID, lw=LW_THIN)

    max_d = 3.9                                # mm, diameter of the largest cohort-stage dot

    def diameter(cells: float) -> float:
        return max_d * np.sqrt(cells / 85000.0)

    records = []
    for r, row in cohorts.iterrows():
        y = top + r * pitch
        if r % 2 == 0:
            cv.box(x0 + 0.5, y - pitch / 2, col_pert + 22.0 - x0 - 0.5, pitch, fc="#F7F8F9")
        cv.text(x0 + 1.0, y - 0.9, row["label"], size=PT_SMALL, ha="left", va="center", color=TEXT)
        cv.text(x0 + 1.0, y + 1.15, row["study_accession"], size=PT_SMALL, ha="left", va="center", color=TEXT2)
        cohort_samples = samples[samples["study_accession"] == row["study_accession"]]
        colour = P.ASSAY_COLOUR[row["assay"]]
        for stage, group in cohort_samples.groupby("curated_age_stage"):
            cells = int(group["n_cells"].sum())
            d = max(diameter(cells), 0.9)
            x = col_stage + stage_index[stage] * stage_pitch
            s = (d / 25.4 * 72) ** 2
            if row["targeted"]:
                cv.mark(x, y, s=s, fc="white", ec=colour, lw=0.7)
            else:
                cv.mark(x, y, s=s, fc=colour, ec=colour, lw=0.3)
            records.append({"study_accession": row["study_accession"], "life_stage": stage, "cells": cells,
                            "samples": int(len(group)), "assay_mode": row["assay"],
                            "target_enriched": bool(row["targeted"])})
        tiles = cohort_samples.assign(
            group_rank=cohort_samples["atlas_experimental_group"].map({g: i for i, g in enumerate(P.GROUP_ORDER)})
        ).sort_values(["group_rank", "sample_id"])
        for k, group_name in enumerate(tiles["atlas_experimental_group"]):
            cv.box(col_tiles + k * 2.15, y - 0.8, 1.6, 1.6, fc=P.GROUP_COLOUR[group_name])
        cv.text(col_num, y, fmt_int(row["cells"]), size=PT_SMALL, ha="right", va="center")
        length = bar_w * (np.log10(row["cells"]) - 2) / 3
        cv.box(col_bar, y - 0.9, length, 1.8, fc=P.ELIGIBLE_COLOUR[bool(row["eligible"])])
        if row["perturbation"]:
            cv.text(col_pert, y, row["perturbation"], size=PT_SMALL, ha="left", va="center", color=TEXT2)
        else:
            cv.text(col_pert, y, "–", size=PT_SMALL, ha="left", va="center", color=TEXT2)
    bottom = top + (len(cohorts) - 0.5) * pitch
    for tick, label in ((2, "10²"), (3, "10³"), (4, "10⁴"), (5, "10⁵")):
        x = col_bar + bar_w * (tick - 2) / 3
        cv.line([x, x], [bottom, bottom + 0.8], colour=AXIS, lw=LW_THIN)
        cv.text(x, bottom + 1.0, label, size=PT_SMALL, ha="center", va="top")
    cv.line([col_bar, col_bar + bar_w], [bottom, bottom], colour=AXIS, lw=LW_THIN)

    # keys
    ky = bottom + 5.6
    x = x0 + 1.0
    x = cv.key(x, ky, [([{"kind": "mark", "s": 7.0, "fc": P.ASSAY_COLOUR[a], "ec": P.ASSAY_COLOUR[a]}],
                        P.ASSAY_LABEL[a]) for a in P.ASSAY_ORDER], gap=2.2)
    x = cv.key(x + 2.4, ky, [([{"kind": "mark", "s": 7.0, "fc": "white", "ec": TEXT, "lw": 0.7}],
                              "Targeted preparation")])
    ky2 = ky + 3.6
    x = x0 + 1.0
    cv.text(x, ky2, "Dot area: cells", size=PT_SMALL, va="center")
    x += text_width("Dot area: cells", PT_SMALL) + 1.6
    for cells, label in ((2000, "2,000"), (20000, "20,000"), (80000, "80,000")):
        d = diameter(cells)
        cv.mark(x + d / 2, ky2, s=(d / 25.4 * 72) ** 2, fc="#9A9A9A", ec="#9A9A9A", lw=0)
        cv.text(x + d + 0.6, ky2, label, size=PT_SMALL, va="center")
        x += d + 0.6 + text_width(label, PT_SMALL) + 2.0
    x = cv.key(x + 1.2, ky2, [([{"kind": "box", "fc": P.GROUP_COLOUR[g], "size": 1.6}], P.GROUP_LABEL[g])
                              for g in P.GROUP_ORDER], gap=2.0)
    ky3 = ky2 + 3.6
    cv.key(x0 + 1.0, ky3, [([{"kind": "box", "fc": P.ELIGIBLE_COLOUR[True], "size": 1.6}],
                            "Abundance-eligible cohort"),
                           ([{"kind": "box", "fc": P.ELIGIBLE_COLOUR[False], "size": 1.6}],
                            "Targeted cohort (identity and mapping only)")], gap=2.6)
    log.save(pd.DataFrame(records), "c", "cohort_stage_cells", "Cells and samples per cohort and life stage")
    log.save(cohorts.drop(columns=["first_stage"]), "c", "cohort_summary",
             "Cohort design: assay, enrichment, samples, cells, perturbations")
    return ky3


def panel_d(cv: Canvas, log: D.SourceLog, samples: pd.DataFrame, y0: float) -> None:
    cv.letter(0, y0, "d", "Atlas cells by life stage")
    by_assay = samples.pivot_table(index="curated_age_stage", columns="assay_mode", values="n_cells",
                                   aggfunc="sum", fill_value=0).reindex(P.STAGE_ORDER).fillna(0)
    by_eligible = samples.pivot_table(index="curated_age_stage", columns="atlas_abundance_eligible",
                                      values="n_cells", aggfunc="sum", fill_value=0).reindex(P.STAGE_ORDER).fillna(0)
    pitch, top, x_lab, x_bar, bar_w = 7.0, y0 + 8.6, 13.6, 14.6, 40.0
    scale = bar_w / 140000.0
    rows = []
    for i, stage in enumerate(P.STAGE_ORDER):
        y = top + i * pitch
        cv.text(x_lab, y + 0.6, P.STAGE_LABEL[stage], size=PT_SMALL, ha="right", va="center")
        x = x_bar
        for assay in P.ASSAY_ORDER:
            cells = float(by_assay.loc[stage].get(assay, 0))
            if cells:
                cv.box(x, y - 1.0, cells * scale, 1.9, fc=P.ASSAY_COLOUR[assay])
                x += cells * scale
        total = float(by_assay.loc[stage].sum())
        cv.text(x + 0.8, y, fmt_int(total), size=PT_SMALL, ha="left", va="center")
        x = x_bar
        for eligible in (True, False):
            cells = float(by_eligible.loc[stage].get(eligible, 0))
            if cells:
                cv.box(x, y + 1.25, cells * scale, 0.9, fc=P.ELIGIBLE_COLOUR[eligible])
                x += cells * scale
        rows.append({"life_stage": stage, **{f"cells_{a}": int(by_assay.loc[stage].get(a, 0)) for a in P.ASSAY_ORDER},
                     "cells_abundance_eligible": int(by_eligible.loc[stage].get(True, 0)),
                     "cells_targeted": int(by_eligible.loc[stage].get(False, 0)), "cells_total": int(total)})
    axis_y = top + 3 * pitch + 3.3
    cv.line([x_bar, x_bar + bar_w], [axis_y, axis_y], colour=AXIS, lw=LW_THIN)
    for value in (0, 50000, 100000):
        x = x_bar + value * scale
        cv.line([x, x], [axis_y, axis_y + 0.8], colour=AXIS, lw=LW_THIN)
        cv.text(x, axis_y + 1.0, fmt_int(value) if value else "0", size=PT_SMALL, ha="center", va="top")
    cv.text(x_bar + bar_w / 2, axis_y + 3.6, "Cells", size=PT_SMALL, ha="center", va="top")
    cv.text(3.0, y0 + 4.0, "Upper bars, assay; lower bars, abundance eligibility (colours as in c)",
            size=PT_SMALL, ha="left", va="center", color=TEXT2)
    log.save(pd.DataFrame(rows), "d", "cells_by_stage", "Atlas cells per life stage by assay and eligibility")


def build() -> dict:
    log = D.SourceLog("1")
    samples = D.included_samples()
    log.use(D.TABLES / "included_samples_46.csv", D.TABLES / "sample_design_review_46.csv")
    cv = Canvas(WIDTH, HEIGHT)
    bottom_a = panel_a(cv, 0.0)
    y_mid = bottom_a + 4.5
    panel_b(cv, log, y_mid)
    panel_c(cv, log, samples, 66.0, y_mid)
    panel_d(cv, log, samples, y_mid + 63.0)
    outputs = cv.save(D.FIGURE_DIR, NAME)
    return log.manifest(outputs)
