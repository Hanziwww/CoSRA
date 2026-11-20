"""A6. Marker expression resolved by cell type and life stage.

Answers reviewer comment R2.4 (markers of one cell type may change across
development; the published dot plot pooled all stages).

One streaming pass over the atlas count matrix (CSR, 8,192-cell chunks)
computes, for each displayed cell type x curated life stage, the mean
log1p(counts per 10,000) and the detection fraction of every gene in the
publication marker panel, using the same normalisation as the published
dot plot. It then asks, within each life stage separately, where each type
ranks among all types present at that stage for each of its own markers.

Outputs (outputs/cosra/revision/r1/a6_stage_markers/):
  stage_marker_expression.parquet   type x stage x gene statistics
  stage_marker_specificity.csv      within-stage rank of each type for its own markers
  stage_marker_summary.csv          one row per type: stages covered, markers top-ranked in every stage
  a6_stage_markers_receipt.json
"""

from __future__ import annotations

import _common as C  # noqa: I001  (sets thread limits before numpy)
import h5py
import numpy as np
import pandas as pd
from scipy import sparse

PANEL = C.FIGURE_SOURCE / "figure_4_marker_panel_snapshot.csv"
DESIGN_46 = C.TABLES / "sample_design_review_46.csv"
CHUNK = 8192
MIN_CELLS = 20
STAGES = ["embryonic", "P0-P7", "P8-P21", "P22+"]


def read_column(group: h5py.Group, name: str) -> np.ndarray:
    return C.h5_read_node(group[name])


def main() -> None:
    out = C.output_dir("a6_stage_markers")
    panel = pd.read_csv(PANEL, keep_default_na=False)
    design = pd.read_csv(DESIGN_46, keep_default_na=False)
    stage_by_sample = design.set_index("sample_id")["curated_age_stage"]

    with C.resource_guard("a6_stage_markers", ram_gb=6.0) as guard, h5py.File(C.ATLAS_V11, "r") as handle:
        obs = handle["obs"]
        sample = read_column(obs, "sample_id").astype(str)
        display = read_column(obs, "atlas_cell_type_display").astype(str)
        level1 = read_column(obs, "atlas_cell_type_level_1").astype(str)
        level2 = read_column(obs, "atlas_cell_type_level_2").astype(str)
        obs_stage = read_column(obs, "age_stage").astype(str)
        libraries = read_column(obs, "total_counts_unique").astype(np.float64)
        stage = pd.Series(sample).map(stage_by_sample).to_numpy(dtype=object)
        if pd.isna(stage).any():
            raise AssertionError("cells without a curated life stage")
        stage_mismatch = int((stage.astype(str) != obs_stage).sum())

        var_index = read_column(handle["var"], handle["var"].attrs.get("_index", "_index")).astype(str)
        position = pd.Series(np.arange(len(var_index)), index=var_index)
        genes = panel.drop_duplicates("gene_id")[["gene_id", "gene_symbol"]].reset_index(drop=True)
        columns = position.loc[genes["gene_id"]].to_numpy()
        order = np.argsort(columns)
        columns, genes = columns[order], genes.iloc[order].reset_index(drop=True)

        group_key = pd.Series(display) + "||" + pd.Series(stage.astype(str))
        group_labels, group_codes = np.unique(group_key.to_numpy(), return_inverse=True)
        sums = np.zeros((len(group_labels), len(columns)))
        detected = np.zeros_like(sums)
        n_cells = np.bincount(group_codes, minlength=len(group_labels))

        x = handle["X"]
        indptr = x["indptr"]
        n_obs, n_vars = (int(v) for v in x.attrs["shape"])
        for start in range(0, n_obs, CHUNK):
            end = min(start + CHUNK, n_obs)
            ptr = np.asarray(indptr[start:end + 1], dtype=np.int64)
            first, last = int(ptr[0]), int(ptr[-1])
            matrix = sparse.csr_matrix(
                (np.asarray(x["data"][first:last], dtype=np.float32),
                 np.asarray(x["indices"][first:last], dtype=np.int32), ptr - first),
                shape=(end - start, n_vars),
            )
            dense = matrix[:, columns].toarray()
            scale = np.divide(1e4, libraries[start:end], out=np.zeros(end - start), where=libraries[start:end] > 0)
            logged = np.log1p(dense * scale[:, None].astype(np.float32))
            codes = group_codes[start:end]
            np.add.at(sums, codes, logged.astype(np.float64))
            np.add.at(detected, codes, (dense > 0).astype(np.float64))
            print(f"\r  streamed {end:,}/{n_obs:,} cells", end="", flush=True)
        print()

    split = pd.Series(group_labels).str.split(r"\|\|", regex=True, expand=True)
    meta = pd.DataFrame({"cell_type": split[0], "stage": split[1], "n_cells": n_cells})
    lineage = pd.DataFrame({"cell_type": display, "l1": level1, "l2": level2}).drop_duplicates("cell_type")
    meta = meta.merge(lineage, on="cell_type", how="left")
    records = []
    for gene_index, gene in genes.iterrows():
        frame = meta.copy()
        frame["gene_id"] = gene["gene_id"]
        frame["gene_symbol"] = gene["gene_symbol"]
        frame["mean_log1p_10k"] = sums[:, gene_index] / np.maximum(n_cells, 1)
        frame["fraction_detected"] = detected[:, gene_index] / np.maximum(n_cells, 1)
        records.append(frame)
    expression = pd.concat(records, ignore_index=True)
    expression["stage"] = pd.Categorical(expression["stage"], categories=STAGES, ordered=True)
    C.write_table(expression, out / "stage_marker_expression.parquet")

    # Within each stage, rank every type with at least MIN_CELLS cells by mean expression of each panel gene.
    eligible = expression[expression["n_cells"] >= MIN_CELLS].copy()
    eligible["rank_within_stage"] = eligible.groupby(["stage", "gene_id"], observed=True)["mean_log1p_10k"].rank(
        ascending=False, method="min"
    )
    eligible["n_types_in_stage"] = eligible.groupby(["stage", "gene_id"], observed=True)["cell_type"].transform("size")
    own = panel[["atlas_fine_cell_type", "gene_id", "gene_symbol", "display_order"]].rename(
        columns={"atlas_fine_cell_type": "cell_type"}
    )
    specificity = own.merge(eligible, on=["cell_type", "gene_id", "gene_symbol"], how="inner")
    specificity["top3"] = specificity["rank_within_stage"] <= 3
    C.write_table(specificity.sort_values(["cell_type", "display_order", "stage"]), out / "stage_marker_specificity.csv")

    summary_rows = []
    for cell_type, group in specificity.groupby("cell_type"):
        stages = sorted(group["stage"].astype(str).unique(), key=STAGES.index)
        per_gene = group.groupby("gene_symbol")["top3"].all()
        best = group.groupby("stage", observed=True)["rank_within_stage"].min()
        summary_rows.append(
            {
                "cell_type": cell_type,
                "l2": group["l2"].iloc[0],
                "stages_with_20_cells": ";".join(stages),
                "n_stages": len(stages),
                "n_markers": int(per_gene.size),
                "n_markers_top3_in_every_stage": int(per_gene.sum()),
                "best_marker_top3_in_every_stage": bool((best <= 3).all()),
            }
        )
    summary = pd.DataFrame(summary_rows).sort_values(["n_stages", "cell_type"], ascending=[False, True])
    C.write_table(summary, out / "stage_marker_summary.csv")

    multi = summary[summary["n_stages"] >= 2]
    results = {
        "n_cells": int(n_obs),
        "n_panel_genes": int(len(genes)),
        "n_type_stage_groups": int(len(group_labels)),
        "obs_age_stage_vs_curated_mismatches": stage_mismatch,
        "types_in_two_or_more_stages": int(len(multi)),
        "of_which_best_marker_top3_every_stage": int(multi["best_marker_top3_in_every_stage"].sum()),
        "marker_stage_pairs_top3": float(specificity["top3"].mean()),
        "multi_stage_marker_gene_pairs_top3_every_stage": [
            int(multi["n_markers_top3_in_every_stage"].sum()), int(multi["n_markers"].sum())
        ],
    }
    C.write_receipt(
        out, "a6_stage_markers",
        inputs=[PANEL, DESIGN_46, C.ATLAS_V11],
        outputs=[out / "stage_marker_expression.parquet", out / "stage_marker_specificity.csv",
                 out / "stage_marker_summary.csv"],
        parameters={"chunk_cells": CHUNK, "min_cells_per_type_stage": MIN_CELLS, "normalisation": "log1p(1e4 * x / total_counts_unique)"},
        results=results,
        guard_state=guard,
    )
    print(results)
    print(multi.to_string(index=False))


if __name__ == "__main__":
    main()
