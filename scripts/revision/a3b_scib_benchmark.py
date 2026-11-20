"""A3b. Standard integration benchmark (scib-metrics) on the A3 metric sample.

Answers R2.1a-c alongside A3: the same 60,000 cells (seed 0, evenly across cohort and cohort-level L2 class) and the
three released embeddings (unintegrated PCA, scVI, scANVI) are scored with the default scib-metrics Benchmarker
(batch: BRAS, iLISI, kBET per label, graph connectivity, PCR comparison; biology: isolated labels, NMI/ARI of
k-means clusters, label silhouette, cLISI), with cohort as the batch. Two label sets are used:

* cohort-level L2 labels, assigned within each cohort before integration and therefore independent of the
  integrated space;
* final L2 labels, which were assigned by clustering the scANVI space and so favour scANVI.

Scores are reported without min-max scaling (scaled ranks are not comparable across label sets).

Outputs (outputs/cosra/revision/r1/a3_integration/):
  scib_benchmark.csv            embedding x metric, both label sets
  a3b_scib_benchmark_receipt.json

Run from the repository root (one heavy job at a time): python scripts/revision/a3b_scib_benchmark.py
"""

from __future__ import annotations

import _common as C  # noqa: I001
import h5py
import numpy as np
import pandas as pd

F = C.cosra_functions("atlas_model", ["_stratified_indices"])
EMBEDDINGS = {"X_pca_unintegrated": "PCA (unintegrated)", "X_scvi": "scVI", "X_scanvi": "scANVI"}
LABEL_SETS = {"cell_type_level_2": "cohort-level L2 (before integration)",
              "atlas_cell_type_level_2": "final L2 (assigned in the scANVI space)"}


def main() -> None:
    import anndata as ad
    from scib_metrics.benchmark import BatchCorrection, Benchmarker, BioConservation

    out = C.output_dir("a3_integration")
    columns = ["cohort_id", "cell_type_level_2", "atlas_cell_type_level_2"]
    obs = C.h5_read_obs(C.ATLAS_V11, columns)
    for column in columns:
        obs[column] = obs[column].astype(str)
    selected = np.sort(F["_stratified_indices"](obs, maximum=60_000, group_columns=["cohort_id", "cell_type_level_2"],
                                                seed=0))
    tables = []
    with C.resource_guard("a3b_scib_benchmark", ram_gb=10.0, gpu_gb=0.0) as guard:
        with h5py.File(C.ATLAS_V11, "r") as handle:
            embeddings = {key: np.asarray(handle["obsm"][key][:], dtype=np.float32)[selected] for key in EMBEDDINGS}
        for label_key, label_name in LABEL_SETS.items():
            subset = obs.iloc[selected]
            keep = ~subset[label_key].isin(["", "nan", "None", "Unknown"]).to_numpy()
            adata = ad.AnnData(X=np.zeros((int(keep.sum()), 1), dtype=np.float32),
                               obs=subset.loc[keep, ["cohort_id", label_key]].copy())
            adata.obs["cohort_id"] = adata.obs["cohort_id"].astype("category")
            adata.obs[label_key] = adata.obs[label_key].astype("category")
            for key in EMBEDDINGS:
                adata.obsm[key] = embeddings[key][keep]
            benchmark = Benchmarker(adata, batch_key="cohort_id", label_key=label_key,
                                    embedding_obsm_keys=list(EMBEDDINGS),
                                    pre_integrated_embedding_obsm_key="X_pca_unintegrated",
                                    bio_conservation_metrics=BioConservation(),
                                    batch_correction_metrics=BatchCorrection(), n_jobs=C.MAX_THREADS,
                                    progress_bar=False)
            benchmark.benchmark()
            results = benchmark.get_results(min_max_scale=False)
            results = results.drop(index="Metric Type", errors="ignore")
            results.index = [EMBEDDINGS.get(i, i) for i in results.index]
            table = results.reset_index(names="embedding")
            table.insert(0, "label_set", label_name)
            table.insert(1, "n_cells", int(keep.sum()))
            tables.append(table)
            print(table.to_string(index=False))
    benchmark_table = pd.concat(tables, ignore_index=True)
    C.write_table(benchmark_table, out / "scib_benchmark.csv")
    import scib_metrics

    C.write_receipt(out, "a3b_scib_benchmark", inputs=[C.ATLAS_V11], outputs=[out / "scib_benchmark.csv"],
                    parameters={"sample": "60,000 cells, seed 0, stratified by cohort and cohort-level L2",
                                "batch_key": "cohort_id", "label_sets": LABEL_SETS, "embeddings": EMBEDDINGS,
                                "min_max_scale": False, "scib_metrics": scib_metrics.__version__},
                    results={"rows": benchmark_table.round(4).to_dict("records")}, guard_state=guard)


if __name__ == "__main__":
    main()
