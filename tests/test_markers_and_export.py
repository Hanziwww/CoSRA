from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from cosra.catalog import load_catalog
from cosra.config import ROOT
from cosra.export import compact_for_export
from cosra.markers import (
    benjamini_hochberg,
    construct_pseudobulk_inputs,
    observed_sample_counts,
    rare_type_gate,
)


def test_benjamini_hochberg_is_monotone_in_rank() -> None:
    values = np.array([0.01, 0.04, 0.03, np.nan])
    adjusted = benjamini_hochberg(values)
    order = np.argsort(values[:3])
    assert np.all(np.diff(adjusted[:3][order]) >= 0)
    assert np.isnan(adjusted[3])


def test_pseudobulk_pairs_independent_units(config) -> None:
    units = np.repeat(["mouse-1", "mouse-2", "mouse-3"], 6)
    groups = np.tile(["A", "A", "A", "B", "B", "B"], 3)
    counts = sparse.csr_matrix(np.arange(18 * 4, dtype=np.int32).reshape(18, 4) % 5)
    obs = pd.DataFrame(
        {
            "cluster": pd.Categorical(groups),
            "biological_unit_id": units,
            "biological_unit_status": "repository_identifier",
        },
        index=[f"cell-{i}" for i in range(18)],
    )
    var = pd.DataFrame(index=[f"g{i}" for i in range(4)])
    adata = ad.AnnData(X=counts, obs=obs, var=var)
    count_frame, metadata, paired = construct_pseudobulk_inputs(adata, "A", config)
    assert paired == ["mouse-1", "mouse-2", "mouse-3"]
    assert count_frame.shape == (6, 4)
    assert metadata["group"].tolist() == ["target", "comparator"] * 3
    assert np.issubdtype(count_frame.to_numpy().dtype, np.integer)


def test_rare_type_replication_ignores_unused_sample_categories() -> None:
    values = pd.Series(pd.Categorical(["sample_a"] * 16, categories=["sample_a", "sample_b"]))
    counts = observed_sample_counts(values)

    assert counts == {"sample_a": 16}
    assert rare_type_gate(16, len(counts)) == "fail"
    assert rare_type_gate(16, 2) == "pass"
    assert rare_type_gate(20, 1) == "pass"


def test_compact_export_contract(config) -> None:
    catalog = load_catalog(ROOT / "catalog")
    counts = sparse.csr_matrix(np.array([[1, 0], [0, 2]], dtype=np.int32))
    obs = pd.DataFrame({"cluster": pd.Categorical(["0", "1"])}, index=["c0", "c1"])
    var = pd.DataFrame({"gene_symbol": ["A", "B"]}, index=["g0", "g1"])
    adata = ad.AnnData(X=counts, obs=obs, var=var)
    adata.layers["temporary"] = counts.astype(np.float32)
    adata.raw = adata.copy()
    adata.obsm["X_pca"] = np.zeros((2, 2), dtype=np.float32)
    adata.obsm["X_chosen"] = np.zeros((2, 2), dtype=np.float32)
    adata.obsm["X_umap"] = np.zeros((2, 2), dtype=np.float32)
    adata.obsm["X_scVI_seed0"] = np.zeros((2, 2), dtype=np.float32)
    compact = compact_for_export(
        adata,
        "scvi",
        config,
        catalog,
        {"decision_hash": "abc"},
    )
    assert compact.raw is None
    assert [key for key in compact.layers.keys() if key is not None] == []
    assert compact.X.dtype == np.int32
    assert set(compact.obsm) == {"X_pca", "X_chosen", "X_umap", "X_integrated"}
