from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from cosra.config import ROOT, CosraConfig, load_config


@pytest.fixture
def config(tmp_path: Path) -> CosraConfig:
    base = load_config(ROOT / "config" / "cosra.yaml")
    paths = base.paths.model_copy(
        update={
            "output_dir": tmp_path / "outputs",
            "queue_db": tmp_path / "outputs" / "queue.sqlite3",
        }
    )
    qc = base.qc.model_copy(
        update={
            "min_genes": 2,
            "min_unique_umi": 3,
            "min_sample_cells": 1,
            "min_sample_retention": 0.1,
        }
    )
    markers = base.markers.model_copy(
        update={"pseudobulk_min_samples": 3, "pseudobulk_min_cells_per_side": 2}
    )
    resources = base.resources.model_copy(
        update={"minimum_free_disk_gb": 0.001, "persistent_hard_stop_gb": 100.0}
    )
    return base.model_copy(
        update={"paths": paths, "qc": qc, "markers": markers, "resources": resources}
    )


def write_test_h5ad(path: Path, counts: np.ndarray, sample_id: str = "TEST") -> Path:
    matrix = sparse.csr_matrix(counts.astype(np.int32))
    obs = pd.DataFrame(index=[f"cell-{i}" for i in range(matrix.shape[0])])
    obs["gene_count_Unique"] = np.diff(matrix.indptr)
    obs["umi_count_Unique"] = np.asarray(matrix.sum(axis=1)).ravel()
    obs["SRX_accession"] = pd.Categorical([sample_id] * matrix.shape[0])
    obs["cell_type"] = pd.Categorical([""] * matrix.shape[0])
    obs["cell_ontology_term_id"] = pd.Categorical([""] * matrix.shape[0])
    symbols = ["mt-Nd1", "Rpl3", "Hba-a1", "GeneA", "GeneB"][: matrix.shape[1]]
    var = pd.DataFrame(index=[f"ENSMUSG{i:011d}" for i in range(matrix.shape[1])])
    var["gene_symbols"] = pd.Categorical(symbols)
    adata = ad.AnnData(X=matrix, obs=obs, var=var)
    adata.write_h5ad(path, compression="gzip")
    return path
