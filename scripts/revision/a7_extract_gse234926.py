"""A7 step 1: extract raw counts, author labels and the author UMAP from the GSE234926 Seurat object.

GSE234926 (Eshel et al. 2024) is a P90 cochlear-duct single-nucleus RNA-seq dataset (10x 3' v3.1, Venus-sorted
nuclei from Fbxo2-VHC/+ mice, two samples) that is not part of CoSRA. The deposited file is a Seurat 4.3 object.
It is read with the pure-Python reader in rds_reader.py (no R code runs; the download is untrusted input), and the
RNA-assay counts (raw UMIs from Cell Ranger, after the authors' nucleus filters), the author metadata and the author
UMAP are written to an H5AD in the A7 work folder.

Run from the repository root:
    python -I scripts/revision/a7_extract_gse234926.py data/external/revision/GSE234926/GSE234926_P90_Seurat_object.rds.gz
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import fingerprint, output_dir, resource_guard, write_receipt, write_table  # noqa: E402


def main(rds_path: Path) -> None:
    import anndata as ad
    import numpy as np
    import pandas as pd

    import rds_reader as R

    out = output_dir("a7_query")
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)
    with resource_guard("a7_extract_gse234926", ram_gb=7.0) as guard:
        obj = R.read_rds(rds_path, skip_tags={"scale.data"})
        assays = R.as_list(R.slot(obj, "assays"))
        for name, assay in assays.items():
            slots = {key: R.r_class(value) for key, value in assay.attributes.items() if key != "class"}
            print(f"assay {name}: {R.r_class(assay)} {slots}")
        counts, genes, cells = R.to_sparse(R.slot(assays["RNA"], "counts"))
        if not np.allclose(counts.data, np.round(counts.data)):
            raise ValueError("RNA counts are not integer UMI counts")
        meta = R.to_frame(R.slot(obj, "meta.data"))
        if list(meta.index) != cells:
            meta = meta.loc[cells]
        umap = R.slot(R.as_list(R.slot(obj, "reductions"))["umap"], "cell.embeddings")
        n_cells = len(cells)
        embedding = np.reshape(np.asarray(umap.value), (n_cells, 2), order="F")
        umap_cells = [str(v) for v in R.slot(umap, "dimnames").value[0].value] if R.slot(umap, "dimnames") else cells
        if umap_cells != cells:
            order = pd.Index(umap_cells).get_indexer(cells)
            embedding = embedding[order]

        adata = ad.AnnData(
            X=counts.T.tocsr().astype(np.float32),
            obs=meta.reset_index(names="author_cell_id").set_index("author_cell_id", drop=False),
            var=pd.DataFrame(index=pd.Index(genes, name="author_gene_symbol")),
        )
        adata.obs.index.name = None
        adata.obs["author_cell_type"] = adata.obs["celltype"].astype(str)
        adata.obs["author_sample"] = adata.obs["orig.ident"].astype(str)
        adata.obsm["X_umap_author"] = embedding.astype(np.float32)
        adata.layers["counts"] = adata.X.copy()
        target = work / "gse234926_p90_counts.h5ad"
        adata.write_h5ad(target, compression="gzip")

        labels = (
            adata.obs.groupby(["author_cell_type", "author_sample"], observed=True).size()
            .unstack(fill_value=0).reset_index()
        )
        labels.insert(1, "n_cells", labels.drop(columns="author_cell_type").sum(axis=1))
        labels = labels.sort_values("n_cells", ascending=False)
        write_table(labels, out / "gse234926_author_labels.csv")
        print(labels.to_string(index=False))
        print(f"cells {adata.n_obs}, genes {adata.n_vars}, nnz {adata.X.nnz}, "
              f"median UMIs {np.median(np.asarray(adata.X.sum(axis=1)).ravel()):.0f}")

    write_receipt(
        out,
        "a7_extract_gse234926",
        inputs=[rds_path],
        outputs=[target, out / "gse234926_author_labels.csv"],
        parameters={"reader": "scripts/revision/rds_reader.py (pure Python, no R)", "assay": "RNA", "slot": "counts",
                    "skipped": "scale.data"},
        results={"n_cells": int(adata.n_obs), "n_genes": int(adata.n_vars), "nnz": int(adata.X.nnz),
                 "n_author_types": int(adata.obs["author_cell_type"].nunique()),
                 "source": fingerprint(rds_path)},
        guard_state=guard,
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
