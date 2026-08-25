from __future__ import annotations

from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from cosra import analysis
from cosra.catalog import load_catalog
from cosra.config import ROOT
from cosra.utils import atomic_output


def _adata(n_samples: int = 2) -> ad.AnnData:
    n_cells = 20
    counts = sparse.csr_matrix(np.ones((n_cells, 5), dtype=np.int32))
    samples = [f"s{i % n_samples}" for i in range(n_cells)]
    obs = pd.DataFrame(
        {
            "sample_id": pd.Categorical(samples),
            "scrublet_predicted": False,
            "high_complexity": False,
        },
        index=[f"c{i}" for i in range(n_cells)],
    )
    var = pd.DataFrame(
        {"gene_symbol": [f"G{i}" for i in range(5)]},
        index=[f"ENSMUSG{i:011d}" for i in range(5)],
    )
    result = ad.AnnData(X=counts, obs=obs, var=var)
    result.uns["cosra"] = {}
    return result


def _fake_pca(adata, config, catalog):
    adata.obsm["X_pca"] = np.arange(adata.n_obs * 4, dtype=np.float32).reshape(adata.n_obs, 4)
    anchors = pd.DataFrame(
        {
            "anchor_type_candidate": "COSRA:0001",
            "anchor_lineage": "Sensory epithelial",
            "anchor_score": 1.0,
            "anchor_lineage_margin": 0.5,
            "anchor_positive_markers_detected": 2,
            "anchor_high_confidence": True,
        },
        index=np.arange(adata.n_obs),
    )
    for column in anchors:
        adata.obs[column] = anchors[column].to_numpy()
    return anchors, np.zeros(adata.n_obs, dtype=bool)


def _baseline_metrics(batch=0.4, biology=0.8):
    return {
        "batch_composite": batch,
        "biology_composite": biology,
        "knn_anchor_purity": biology,
        "anchor_silhouette": biology,
        "per_lineage_purity": {"Sensory epithelial": biology},
        "n_anchor_cells": 20,
    }


def test_scvi_rejection_triggers_harmony_fallback(monkeypatch, tmp_path, config) -> None:
    adata = _adata(2)
    catalog = load_catalog(ROOT / "catalog")
    monkeypatch.setattr(analysis, "_pca_and_anchors", _fake_pca)
    monkeypatch.setattr(analysis, "_write_h5ad_atomic", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        analysis,
        "_scvi_embedding_with_retry",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("synthetic rejection")),
    )
    monkeypatch.setattr(
        analysis,
        "_harmony_embedding",
        lambda adata, config: np.zeros((adata.n_obs, 4), dtype=np.float32),
    )
    metrics = iter([_baseline_metrics(), _baseline_metrics(0.5, 0.76)])
    monkeypatch.setattr(analysis, "_embedding_metrics", lambda *args, **kwargs: next(metrics))
    _, evidence = analysis.preprocess_and_integrate(adata, config, catalog, tmp_path)
    assert not evidence["candidates"]["scvi"]["eligible_numeric_gate"]
    assert evidence["candidates"]["harmony"]["eligible_numeric_gate"]


def test_scvi_pass_skips_harmony_and_repeats_seed(monkeypatch, tmp_path, config) -> None:
    adata = _adata(2)
    catalog = load_catalog(ROOT / "catalog")
    monkeypatch.setattr(analysis, "_pca_and_anchors", _fake_pca)
    monkeypatch.setattr(analysis, "_write_h5ad_atomic", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        analysis,
        "_scvi_embedding_with_retry",
        lambda adata, config, seed: (
            np.full((adata.n_obs, 4), seed + 1, dtype=np.float32),
            {"seed": seed},
        ),
    )
    monkeypatch.setattr(analysis, "_quick_partition", lambda embedding, seed: np.arange(len(embedding)) % 2)
    monkeypatch.setattr(analysis, "_adjusted_rand_score", lambda left, right: 1.0)
    monkeypatch.setattr(
        analysis,
        "_harmony_embedding",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("Harmony must not run")),
    )
    metrics = iter([_baseline_metrics(), _baseline_metrics(0.5, 0.76)])
    monkeypatch.setattr(analysis, "_embedding_metrics", lambda *args, **kwargs: next(metrics))
    _, evidence = analysis.preprocess_and_integrate(adata, config, catalog, tmp_path)
    assert evidence["candidates"]["scvi"]["eligible_numeric_gate"]
    assert evidence["candidates"]["scvi"]["second_seed_cluster_ari"] == 1.0
    assert evidence["candidates"]["harmony"]["reason"].startswith("not_evaluated")


def test_single_sample_uses_baseline_only(monkeypatch, tmp_path, config) -> None:
    adata = _adata(1)
    catalog = load_catalog(ROOT / "catalog")
    monkeypatch.setattr(analysis, "_pca_and_anchors", _fake_pca)
    monkeypatch.setattr(analysis, "_write_h5ad_atomic", lambda *args, **kwargs: None)
    monkeypatch.setattr(analysis, "_embedding_metrics", lambda *args, **kwargs: _baseline_metrics())
    _, evidence = analysis.preprocess_and_integrate(adata, config, catalog, tmp_path)
    assert evidence["allowed_decisions"] == ["baseline"]
    assert evidence["candidates"]["scvi"]["reason"] == "single_sample_cohort"


def test_scvi_oom_retries_once_with_smaller_batch(monkeypatch, config) -> None:
    calls = []

    def fake(adata, config, seed, *, batch_size=None):
        calls.append(batch_size or config.integration.scvi_batch_size)
        if len(calls) == 1:
            raise RuntimeError("CUDA out of memory")
        return np.zeros((adata.n_obs, 2), dtype=np.float32), {"batch_size": batch_size}

    monkeypatch.setattr(analysis, "_scvi_embedding", fake)
    _, summary = analysis._scvi_embedding_with_retry(_adata(2), config, 0)
    assert calls == [512, 256]
    assert summary["oom_retry"] is True


@pytest.mark.parametrize("orientation", ["cells_by_pcs", "pcs_by_cells"])
def test_harmony_accepts_current_and_legacy_output_orientations(
    monkeypatch, config, orientation
) -> None:
    adata = _adata(2)
    adata.obsm["X_pca"] = np.arange(adata.n_obs * 4, dtype=np.float32).reshape(
        adata.n_obs, 4
    )[:, ::-1]
    expected = np.arange(adata.n_obs * 4, dtype=np.float32).reshape(adata.n_obs, 4)
    returned = expected if orientation == "cells_by_pcs" else expected.T
    def fake_run_harmony(pcs, *args, **kwargs):
        assert pcs.flags.c_contiguous
        assert all(stride >= 0 for stride in pcs.strides)
        return SimpleNamespace(Z_corr=returned)

    fake_module = SimpleNamespace(
        run_harmony=fake_run_harmony
    )
    monkeypatch.setitem(__import__("sys").modules, "harmonypy", fake_module)
    observed = analysis._harmony_embedding(adata, config)
    np.testing.assert_array_equal(observed, expected)
    assert observed.flags.c_contiguous


def test_hvg_loess_failure_uses_sparse_sample_aware_fallback(monkeypatch) -> None:
    import scanpy as sc

    adata = _adata(2)
    adata.X = sparse.csr_matrix(
        np.arange(adata.n_obs * adata.n_vars, dtype=np.int32).reshape(
            adata.n_obs, adata.n_vars
        )
    )
    monkeypatch.setattr(
        sc.pp,
        "highly_variable_genes",
        lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("near singularity")),
    )
    report = analysis._compute_hvg_ranks(
        adata, n_top_genes=3, batch_key="sample_id"
    )
    assert report["method"] == "sample_aware_sparse_dispersion_fallback"
    assert len(report["attempt_errors"]) == 3
    assert np.isfinite(adata.var["highly_variable_rank"].to_numpy()).all()
    assert int(adata.var["highly_variable"].sum()) == 3


def test_atomic_output_removes_failed_partial(tmp_path) -> None:
    target = tmp_path / "artifact.bin"
    with pytest.raises(RuntimeError, match="synthetic crash"):
        with atomic_output(target) as partial:
            partial.write_bytes(b"incomplete")
            raise RuntimeError("synthetic crash")
    assert not target.exists()
    assert not (tmp_path / "artifact.bin.partial").exists()
