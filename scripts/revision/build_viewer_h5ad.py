"""Build the viewer-ready H5AD of CoSRA release 1.2.0.

The count atlas stores raw Unique counts. Interactive viewers and portals (CELLxGENE, gEAR, Scanpy plotting)
expect normalized expression with a ready embedding and labels. This script writes, for all 321,152 cells and
32,285 genes:

  X       log1p(counts per 10,000), float32, CSR; values rounded to two decimals (visualization grade)
  obs     identifiers, design, life stage, assay, QC metrics and the final labels
  var     Ensembl identifier (index) and gene symbol
  obsm    X_umap (the published UMAP) and X_scanvi (30-dimensional latent space)
  uns     provenance (source file, normalization, label fields) and display colours

X is streamed from the count atlas in row chunks and appended to HDF5 datasets, so the full matrix is never
held in memory; obs, var, obsm and uns are written with anndata's element writer.

Output: outputs/cosra/revision/r1/release/cosra_mouse_cochlea_atlas_v1.2.0_viewer.h5ad
"""

from __future__ import annotations

import json

import _common as C  # noqa: I001
import h5py
import numpy as np
import pandas as pd

CHUNK = 16384
DECIMALS = 2
OUT_NAME = "cosra_mouse_cochlea_atlas_v1.2.0_viewer.h5ad"
OBS_FIELDS = [
    "sample_id", "cohort_id", "assay_mode", "age_stage", "atlas_experimental_group", "atlas_perturbation_class",
    "atlas_condition_display", "atlas_abundance_eligible", "atlas_cell_type_level_1", "atlas_cell_type_level_2",
    "atlas_cell_type_level_3", "atlas_cell_type_display", "atlas_annotation_level", "atlas_annotation_confidence",
    "atlas_state", "n_genes_unique", "total_counts_unique", "mt_fraction",
]


def main() -> None:
    import anndata as ad
    from anndata.experimental import write_elem

    out = C.output_dir("release")
    path = out / OUT_NAME
    partial = out / (OUT_NAME + ".partial")
    if partial.exists():
        partial.unlink()
    obs = C.h5_read_obs(C.ATLAS_V11, OBS_FIELDS)
    obs.index = obs.index.astype(str)
    obs.index.name = None
    obs["study_accession"] = obs["cohort_id"].astype(str).str.split("__").str[0].str.upper()
    for column in obs.columns:
        if obs[column].dtype == object:
            obs[column] = pd.Categorical(obs[column].fillna("").astype(str))
    obs["atlas_abundance_eligible"] = obs["atlas_abundance_eligible"].astype(bool)
    var = C.h5_read_obs(C.ATLAS_V11, ["gene_symbol"] , group="var")
    var.index = var.index.astype(str)
    var.index.name = None
    var["gene_symbol"] = var["gene_symbol"].fillna("").astype(str)
    var["feature_name"] = var["gene_symbol"]

    with C.resource_guard("viewer_h5ad", ram_gb=8.0) as guard, h5py.File(C.ATLAS_V11, "r") as source:
        x = source["X"]
        n_obs, n_vars = (int(v) for v in x.attrs["shape"])
        if (n_obs, n_vars) != (len(obs), len(var)):
            raise AssertionError("obs/var do not match the count matrix")
        libraries = obs["total_counts_unique"].to_numpy(dtype=np.float64)
        indptr_in = x["indptr"]
        umap = np.asarray(source["obsm"]["X_umap"][:], dtype=np.float32)
        scanvi = np.asarray(source["obsm"]["X_scanvi"][:], dtype=np.float32)
        with h5py.File(partial, "w") as target:
            group = target.create_group("X")
            group.attrs["encoding-type"] = "csr_matrix"
            group.attrs["encoding-version"] = "0.1.0"
            group.attrs["shape"] = np.array([n_obs, n_vars], dtype=np.int64)
            data = group.create_dataset("data", shape=(0,), maxshape=(None,), dtype="float32", chunks=(1 << 18,),
                                        compression="gzip", compression_opts=4, shuffle=True)
            indices = group.create_dataset("indices", shape=(0,), maxshape=(None,), dtype="int32",
                                           chunks=(1 << 18,), compression="gzip", compression_opts=4, shuffle=True)
            indptr = np.zeros(n_obs + 1, dtype=np.int64)
            written = 0
            for start in range(0, n_obs, CHUNK):
                end = min(start + CHUNK, n_obs)
                ptr = np.asarray(indptr_in[start:end + 1], dtype=np.int64)
                first, last = int(ptr[0]), int(ptr[-1])
                counts = np.asarray(x["data"][first:last], dtype=np.float32)
                cols = np.asarray(x["indices"][first:last], dtype=np.int32)
                per_row = np.diff(ptr)
                scale = np.divide(1e4, libraries[start:end], out=np.zeros(end - start), where=libraries[start:end] > 0)
                values = np.round(np.log1p(counts * np.repeat(scale, per_row).astype(np.float32)), DECIMALS)
                keep = values > 0
                values, cols = values[keep].astype(np.float32), cols[keep]
                kept_per_row = np.add.reduceat(keep.astype(np.int64), np.r_[0, np.cumsum(per_row)[:-1]]) \
                    if len(per_row) else np.zeros(0, dtype=np.int64)
                kept_per_row[per_row == 0] = 0
                n_new = int(values.size)
                data.resize((written + n_new,))
                indices.resize((written + n_new,))
                data[written:written + n_new] = values
                indices[written:written + n_new] = cols
                indptr[start + 1:end + 1] = written + np.cumsum(kept_per_row)
                written += n_new
                print(f"\r  wrote {end:,}/{n_obs:,} cells ({written:,} non-zero)", end="", flush=True)
            print()
            group.create_dataset("indptr", data=indptr, compression="gzip", compression_opts=4)
            write_elem(target, "obs", obs)
            write_elem(target, "var", var)
            write_elem(target, "obsm", {"X_umap": umap, "X_scanvi": scanvi})
            write_elem(target, "layers", {})
            write_elem(target, "obsp", {})
            write_elem(target, "varm", {})
            write_elem(target, "varp", {})
            uns = {
                "cosra": {
                    "release": "1.2.0",
                    "source_file": C.ATLAS_V11.name,
                    "normalization": f"log1p(Unique counts / total_counts_unique * 10,000), float32, rounded to "
                                     f"{DECIMALS} decimals; zeros after rounding not stored",
                    "raw_counts": "Raw Unique counts are in the count atlas of the same release.",
                    "display_label": "atlas_cell_type_display",
                    "embedding": "X_umap is the published UMAP of the scANVI latent space (X_scanvi).",
                    "licence": "CC BY 4.0",
                },
            }
            write_elem(target, "uns", uns)
            target.attrs["encoding-type"] = "anndata"
            target.attrs["encoding-version"] = "0.1.0"
        partial.replace(path)

    check = ad.read_h5ad(path, backed="r")
    try:
        shape = check.shape
        sample = check[:2000, :].to_memory()
        max_value = float(sample.X.max())
    finally:
        check.file.close()
    results = {"shape": list(shape), "nnz": int(written), "file_size_bytes": path.stat().st_size,
               "max_value_first_2000_cells": max_value, "decimals": DECIMALS}
    C.write_receipt(out, "viewer_h5ad", inputs=[C.ATLAS_V11], outputs=[path], results=results, guard_state=guard)
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
