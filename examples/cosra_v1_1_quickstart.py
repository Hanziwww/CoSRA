"""Low-memory CoSRA v1.1 access example used by the publication smoke test."""

from __future__ import annotations

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd


def inspect_atlas(atlas_path: Path, *, max_cells: int = 2_000, max_genes: int = 100) -> dict[str, object]:
    """Open the atlas backed, inspect metadata, and materialize only a bounded slice."""

    atlas = ad.read_h5ad(atlas_path, backed="r")
    try:
        required = {
            "sample_id",
            "cohort_id",
            "atlas_cell_type_display",
            "atlas_annotation_level",
            "atlas_abundance_eligible",
        }
        missing = sorted(required - set(atlas.obs.columns))
        if missing:
            raise ValueError(f"atlas is missing publication fields: {missing}")

        obs = atlas.obs
        type_counts = obs["atlas_cell_type_display"].astype(str).value_counts()
        eligible = obs["atlas_abundance_eligible"].astype(str).str.lower().eq("true")
        eligible_counts = (
            obs.loc[eligible]
            .groupby(["cohort_id", "atlas_cell_type_display"], observed=True)
            .size()
            .rename("n_cells")
        )

        example_type = str(type_counts.index[0])
        chosen_cells = np.flatnonzero(obs["atlas_cell_type_display"].astype(str).eq(example_type))[
            :max_cells
        ]
        chosen_genes = np.arange(min(max_genes, atlas.n_vars), dtype=np.int64)
        small = atlas[chosen_cells, chosen_genes].to_memory()
        if small.n_obs > max_cells or small.n_vars > max_genes:
            raise AssertionError("bounded slice exceeded the requested limit")
        if "X_umap" not in atlas.obsm or atlas.obsm["X_umap"].shape != (atlas.n_obs, 2):
            raise ValueError("the final UMAP is missing or misaligned")
        return {
            "shape": tuple(int(value) for value in atlas.shape),
            "n_display_types": int(type_counts.size),
            "abundance_eligible_cells": int(eligible.sum()),
            "example_type": example_type,
            "bounded_slice_shape": tuple(int(value) for value in small.shape),
            "eligible_group_rows": int(len(eligible_counts)),
            "sparse_slice": bool(hasattr(small.X, "tocsr")),
        }
    finally:
        atlas.file.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--atlas",
        type=Path,
        default=Path("atlas/cosra_mouse_cochlea_atlas_v1.1.0.h5ad"),
    )
    args = parser.parse_args()
    print(pd.Series(inspect_atlas(args.atlas)).to_string())


if __name__ == "__main__":
    main()
