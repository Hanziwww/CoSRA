"""A7. External query mapping: GSE234926 (P90 cochlear-duct single-nucleus RNA-seq) onto CoSRA.

Answers R2.2 and R2.5 (what the atlas is for; whether a new dataset can be placed on it). The dataset is not part
of CoSRA. Steps, all fixed before the mapping was run:

1. Gene identifiers. Author genes are Cell Ranger symbols made unique by Seurat. CoSRA genes are the 32,285 genes of
   refdata-gex-mm10-2020-A in reference order, so applying R's make.unique to the CoSRA symbols in that order gives
   the names Seurat would have produced; query genes are matched to Ensembl identifiers through them.
2. Surgery. The released scANVI model (cohort_id, seed 0) is extended to the query with scArches
   (SCANVI.load_query_data); the query is one new cohort (GSE234926) with assay_mode nucleus_10x_rna and no labels.
   Query training: 100 epochs, weight decay 0, seed 0, CPU.
3. Labels. Every query nucleus receives (a) the scANVI L2 prediction and (b) the majority final CoSRA label of its
   30 nearest atlas cells in the 30-dimensional scANVI latent (Euclidean), with the vote share as confidence; the L2
   class of (b) is its parent. The query is placed on the published UMAP at the mean position of the same 30 cells.
4. Agreement with the author labels is scored against the expected correspondence written before the mapping
   (a7_expected_mapping_gse234926.csv): L2 agreement for every author type, fine agreement where the CoSRA catalogue
   has a counterpart.
5. Check of the shared space. The query model embeds 2,000 atlas cells (50 random blocks of 40 consecutive cells);
   their coordinates are compared with the released X_scanvi.

Run from the repository root (after a7_extract_gse234926.py):
    python -I scripts/revision/a7_query_mapping.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _common as C  # noqa: E402,I001
import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import sparse  # noqa: E402

OUT = C.output_dir("a7_query")
WORK = OUT / "work"
MODEL_DIR = WORK / "model" / "cohort_id_seed0" / "scanvi_l2"
QUERY = WORK / "gse234926_p90_counts.h5ad"
EXPECTED = Path(__file__).resolve().parent / "a7_expected_mapping_gse234926.csv"
N_GENES = 32285
K = 30
QUERY_EPOCHS = 100
QUERY_COHORT = "gse234926__mus-musculus__native_primary_tissue__nucleus__10x_3prime_gex"


def make_unique(names: list[str]) -> list[str]:
    """R's make.unique(names, sep='.')."""

    seen: dict[str, int] = {}
    used = set(names)
    result = []
    for name in names:
        if name not in seen:
            seen[name] = 0
            result.append(name)
            continue
        count = seen[name]
        while True:
            count += 1
            candidate = f"{name}.{count}"
            if candidate not in used:
                break
        seen[name] = count
        used.add(candidate)
        result.append(candidate)
    return result


def atlas_row_blocks(starts: np.ndarray, length: int, columns: np.ndarray) -> sparse.csr_matrix:
    blocks = []
    with h5py.File(C.ATLAS_V11, "r") as handle:
        x = handle["X"]
        for start in starts:
            ptr = np.asarray(x["indptr"][start:start + length + 1], dtype=np.int64)
            first, last = int(ptr[0]), int(ptr[-1])
            block = sparse.csr_matrix(
                (np.asarray(x["data"][first:last], dtype=np.float32),
                 np.asarray(x["indices"][first:last], dtype=np.int64), ptr - first), shape=(length, N_GENES))
            blocks.append(block[:, columns])
    return sparse.vstack(blocks, format="csr")


def main() -> None:
    import anndata as ad
    import scvi
    import torch
    from sklearn.neighbors import NearestNeighbors

    torch.set_num_threads(4)
    expected = pd.read_csv(EXPECTED, keep_default_na=False)
    expected_receipt = C.fingerprint(EXPECTED)

    with C.resource_guard("a7_query_mapping", ram_gb=8.0, gpu_gb=0.0) as guard:
        # ---- 1. genes
        var = C.h5_read_obs(C.ATLAS_V11, ["gene_symbol"], group="var")
        ensembl = var.index.astype(str).to_numpy()
        seurat_names = make_unique([str(s) for s in var["gene_symbol"]])
        symbol_to_ensembl = dict(zip(seurat_names, ensembl))
        query = ad.read_h5ad(QUERY)
        matched = np.array([g in symbol_to_ensembl for g in query.var_names])
        print(f"query genes matched to Ensembl: {matched.sum():,}/{query.n_vars:,}")
        query = query[:, matched].copy()
        query.var["author_gene_symbol"] = query.var_names.astype(str)
        query.var_names = [symbol_to_ensembl[g] for g in query.var_names]
        model_vars = list(torch.load(MODEL_DIR / "model.pt", map_location="cpu", weights_only=False)["var_names"])
        hvg_present = int(np.isin(model_vars, query.var_names).sum())
        print(f"model HVGs present in the query: {hvg_present:,}/{len(model_vars):,}")

        # ---- 2. surgery
        query_obs = query.obs[["author_cell_id", "author_cell_type", "author_sample"]].copy()
        q = ad.AnnData(X=query.layers["counts"].copy(), obs=query_obs, var=query.var[["author_gene_symbol"]].copy())
        q.layers["counts"] = q.X.copy()
        q.obs["cohort_id"] = QUERY_COHORT
        q.obs["assay_mode"] = "nucleus_10x_rna"
        q.obs["atlas_l2_seed"] = "Unknown"
        scvi.model.SCANVI.prepare_query_anndata(q, str(MODEL_DIR))
        q.layers["counts"] = q.X.copy()
        scvi.settings.seed = 0
        query_model = scvi.model.SCANVI.load_query_data(q, str(MODEL_DIR), accelerator="cpu")
        query_model.train(max_epochs=QUERY_EPOCHS, plan_kwargs={"weight_decay": 0.0}, check_val_every_n_epoch=10,
                          accelerator="cpu", devices=1, enable_checkpointing=False)
        latent = query_model.get_latent_representation(q).astype(np.float32)
        scanvi_l2 = np.asarray(query_model.predict(q), dtype=object)
        soft = query_model.predict(q, soft=True)
        scanvi_probability = soft.max(axis=1).to_numpy()

        # ---- 5. shared-space check on atlas cells
        obs_columns = ["cohort_id", "assay_mode", "atlas_l2_seed", "atlas_cell_type_display",
                       "atlas_cell_type_level_2", "atlas_cell_type_level_1"]
        atlas_obs = C.h5_read_obs(C.ATLAS_V11, obs_columns)
        for column in obs_columns:
            atlas_obs[column] = atlas_obs[column].astype(str)
        with h5py.File(C.ATLAS_V11, "r") as handle:
            atlas_latent = np.asarray(handle["obsm"]["X_scanvi"][:], dtype=np.float32)
            atlas_umap = np.asarray(handle["obsm"]["X_umap"][:], dtype=np.float32)
        position = pd.Series(np.arange(N_GENES), index=ensembl)
        hvg_columns = position.loc[model_vars].to_numpy()
        rng = np.random.default_rng(0)
        starts = np.sort(rng.choice(len(atlas_obs) - 40, size=50, replace=False))
        rows = (starts[:, None] + np.arange(40)[None, :]).ravel()
        ref = ad.AnnData(X=atlas_row_blocks(starts, 40, hvg_columns),
                         obs=atlas_obs.iloc[rows][["cohort_id", "assay_mode", "atlas_l2_seed"]].copy(),
                         var=pd.DataFrame(index=model_vars))
        ref.layers["counts"] = ref.X.copy()
        ref_latent = query_model.get_latent_representation(ref)
        difference = np.abs(ref_latent - atlas_latent[rows])
        correlation = float(np.corrcoef(ref_latent.ravel(), atlas_latent[rows].ravel())[0, 1])
        shared_space = {"n_atlas_cells": int(len(rows)), "max_abs_difference": float(difference.max()),
                        "median_abs_difference": float(np.median(difference)), "pearson_r": correlation}
        print("shared space check:", shared_space)

        # ---- 3. neighbour labels
        index = NearestNeighbors(n_neighbors=K, algorithm="brute", n_jobs=4).fit(atlas_latent)
        distances, neighbors = index.kneighbors(latent)
        display = atlas_obs["atlas_cell_type_display"].to_numpy()
        parent = atlas_obs.groupby("atlas_cell_type_display")["atlas_cell_type_level_2"].first().to_dict()
        lineage = atlas_obs.groupby("atlas_cell_type_display")["atlas_cell_type_level_1"].first().to_dict()
        votes = display[neighbors]
        knn_label, knn_share = [], []
        for row in votes:
            labels, counts = np.unique(row, return_counts=True)
            best = int(np.argmax(counts))
            knn_label.append(labels[best])
            knn_share.append(counts[best] / K)
        knn_label = np.asarray(knn_label, dtype=object)
        umap_projected = atlas_umap[neighbors].mean(axis=1)

        # ---- 4. agreement
        cells = q.obs[["author_cell_id", "author_cell_type", "author_sample"]].copy()
        cells["scanvi_l2"] = scanvi_l2
        cells["scanvi_l2_probability"] = scanvi_probability
        cells["cosra_label"] = knn_label
        cells["cosra_l2"] = [parent[v] for v in knn_label]
        cells["cosra_l1"] = [lineage[v] for v in knn_label]
        cells["vote_share"] = knn_share
        cells["mean_neighbor_distance"] = distances.mean(axis=1)
        cells["umap_projected_1"], cells["umap_projected_2"] = umap_projected[:, 0], umap_projected[:, 1]
        author_umap = query.obsm["X_umap_author"]
        cells["author_umap_1"], cells["author_umap_2"] = author_umap[:, 0], author_umap[:, 1]
        cells = cells.merge(expected[["author_cell_type", "expected_l2", "expected_fine", "score_fine"]],
                            on="author_cell_type", how="left", validate="many_to_one")
        if cells["expected_l2"].isna().any():
            raise ValueError("author types without an expected mapping")
        cells["score_fine"] = cells["score_fine"].astype(str).eq("True")
        cells["l2_agree"] = cells["cosra_l2"] == cells["expected_l2"]
        cells["scanvi_l2_agree"] = cells["scanvi_l2"] == cells["expected_l2"]
        cells["fine_agree"] = [
            (label in str(allowed).split(";")) if scored else np.nan
            for label, allowed, scored in zip(cells["cosra_label"], cells["expected_fine"], cells["score_fine"])
        ]
        cells.to_csv(OUT / "query_cell_predictions.csv.gz", index=False, compression="gzip")

        summary = []
        for author, group in cells.groupby("author_cell_type", sort=False):
            top = group["cosra_label"].value_counts()
            row = expected.set_index("author_cell_type").loc[author]
            summary.append({
                "author_cell_type": author, "author_meaning": row["author_meaning"], "n_nuclei": len(group),
                "expected_l2": row["expected_l2"], "expected_fine": row["expected_fine"],
                "top_cosra_label": top.index[0], "top_label_share": round(top.iloc[0] / len(group), 4),
                "l2_agreement": round(float(group["l2_agree"].mean()), 4),
                "fine_agreement": round(float(group["fine_agree"].astype(float).mean()), 4)
                if group["score_fine"].all() else np.nan,
                "scanvi_l2_agreement": round(float(group["scanvi_l2_agree"].mean()), 4),
                "median_vote_share": round(float(group["vote_share"].median()), 4),
            })
        summary = pd.DataFrame(summary).sort_values("n_nuclei", ascending=False)
        C.write_table(summary, OUT / "query_summary.csv")

        crosstab = (cells.groupby(["author_cell_type", "cosra_label"]).size().rename("n_nuclei").reset_index())
        totals = cells.groupby("author_cell_type").size()
        crosstab["fraction_of_author_type"] = crosstab["n_nuclei"] / crosstab["author_cell_type"].map(totals)
        crosstab["cosra_l2"] = crosstab["cosra_label"].map(parent)
        C.write_table(crosstab, OUT / "author_vs_cosra.csv")
        l2_table = (cells.groupby(["author_cell_type", "cosra_l2"]).size().rename("n_nuclei").reset_index())
        l2_table["fraction_of_author_type"] = l2_table["n_nuclei"] / l2_table["author_cell_type"].map(totals)
        C.write_table(l2_table, OUT / "author_vs_cosra_l2.csv")

        scored = cells[cells["score_fine"]]
        results = {
            "n_nuclei": int(len(cells)), "n_author_types": int(cells["author_cell_type"].nunique()),
            "query_genes_matched": int(matched.sum()), "query_genes_total": int(len(matched)),
            "model_hvgs_present": hvg_present, "model_hvgs_total": len(model_vars),
            "l2_agreement_cells": float(cells["l2_agree"].mean()),
            "l2_agreement_macro": float(summary["l2_agreement"].mean()),
            "scanvi_l2_agreement_cells": float(cells["scanvi_l2_agree"].mean()),
            "fine_agreement_cells": float(scored["fine_agree"].astype(float).mean()),
            "fine_agreement_macro": float(summary["fine_agreement"].dropna().mean()),
            "n_fine_scored_types": int(summary["fine_agreement"].notna().sum()),
            "n_fine_scored_nuclei": int(len(scored)),
            "median_vote_share": float(np.median(knn_share)),
            "share_vote_below_half": float(np.mean(np.asarray(knn_share) < 0.5)),
            "scanvi_knn_l2_concordance": float(np.mean(cells["scanvi_l2"] == cells["cosra_l2"])),
            "shared_space_check": shared_space,
            "query_training_epochs": len((query_model.history or {}).get("elbo_train", [])),
        }
        print({k: v for k, v in results.items() if k != "shared_space_check"})
        print(summary.to_string(index=False))

    C.write_receipt(
        OUT, "a7_query_mapping",
        inputs=[QUERY, MODEL_DIR / "model.pt", EXPECTED, C.ATLAS_V11],
        outputs=[OUT / "query_cell_predictions.csv.gz", OUT / "query_summary.csv", OUT / "author_vs_cosra.csv",
                 OUT / "author_vs_cosra_l2.csv"],
        parameters={"k": K, "query_epochs": QUERY_EPOCHS, "weight_decay": 0.0, "seed": 0, "accelerator": "cpu",
                    "query_cohort": QUERY_COHORT, "assay_mode": "nucleus_10x_rna",
                    "expected_mapping": expected_receipt, "scvi_tools": scvi.__version__},
        results=results, guard_state=guard,
    )


if __name__ == "__main__":
    main()
