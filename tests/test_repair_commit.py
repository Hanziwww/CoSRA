from __future__ import annotations

import json
from pathlib import Path

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse


def test_repair_final_validation_uses_atlas_handoff_source_config_hash(tmp_path) -> None:
    from cosra.final_validation import _expected_repair_config_hash

    atlas_root = tmp_path / "atlas" / "v1.0.0"
    atlas_root.mkdir(parents=True)
    (atlas_root / "input_manifest.json").write_text(
        json.dumps({"config_hash": "atlas-hash", "source_config_hash": "repair-hash"}),
        encoding="utf-8",
    )

    locked, source = _expected_repair_config_hash(tmp_path, "current-hash")
    assert locked == "repair-hash"
    assert source == "atlas_v1.0.0_input_manifest.source_config_hash"


def test_repair_final_validation_falls_back_to_current_config_hash(tmp_path) -> None:
    from cosra.final_validation import _expected_repair_config_hash

    assert _expected_repair_config_hash(tmp_path, "current-hash") == (
        "current-hash",
        "current_config_digest",
    )

from cosra.catalog import load_cell_type_vocabulary
from cosra.config import ROOT
from cosra.repair_commit import (
    FORMAL_ANNOTATION_COLUMNS,
    build_formal_obs,
    commit_annotation_patch,
    h5ad_x_fingerprint,
)
from cosra.utils import sha256_file, write_json_atomic


def _patch(index: pd.Index) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "cluster_original": ["old"] * len(index),
            "cluster_repair": ["0"] * len(index),
            "cosra_cell_type_id": ["COSRA:0230"] * len(index),
            "cell_type_level_1": ["Mesenchymal"] * len(index),
            "cell_type_level_2": ["Fibroblast lineage"] * len(index),
            "cell_type_level_3": [""] * len(index),
            "cell_type": ["Fibroblast lineage"] * len(index),
            "annotation_resolution": ["L2"] * len(index),
            "annotation_confidence": ["Confirmed"] * len(index),
            "catalog_version": ["1.1.0"] * len(index),
            "repair_decision_hash": ["decision-hash"] * len(index),
        },
        index=index,
    )


def test_build_formal_obs_removes_legacy_annotation_values() -> None:
    index = pd.Index(["c1", "c2"], name="cell_id")
    existing = pd.DataFrame(
        {
            "sample_id": ["S1", "S1"],
            "source_cell_type": ["source-a", "source-b"],
            "anchor_type_candidate": ["old-a", "old-b"],
            "cluster": ["8", "9"],
            "cell_type": ["Old type", "Old type"],
            "cell_state": ["Old state", "Old state"],
            "state_confidence": ["Confirmed", "Confirmed"],
        },
        index=index,
    )

    result = build_formal_obs(existing, _patch(index))

    assert set(FORMAL_ANNOTATION_COLUMNS).issubset(result.columns)
    assert "anchor_type_candidate" not in result.columns
    assert "cell_state" not in result.columns
    assert "state_confidence" not in result.columns
    assert result["cluster"].astype(str).eq("0").all()
    assert result["cell_type"].astype(str).eq("Fibroblast lineage").all()
    assert result["source_cell_type"].tolist() == ["source-a", "source-b"]


def test_x_fingerprint_ignores_obs_but_detects_count_change(tmp_path: Path) -> None:
    index = pd.Index(["c1", "c2"])
    var = pd.DataFrame(index=["g1", "g2"])
    first = ad.AnnData(
        X=sparse.csr_matrix(np.array([[1, 0], [0, 2]], dtype=np.int32)),
        obs=pd.DataFrame({"label": ["a", "b"]}, index=index),
        var=var,
    )
    second = first.copy()
    second.obs["label"] = ["x", "y"]
    changed = first.copy()
    changed.X[0, 0] = 3
    paths = [tmp_path / name for name in ("first.h5ad", "second.h5ad", "changed.h5ad")]
    for adata, path in zip((first, second, changed), paths, strict=True):
        adata.write_h5ad(path, compression="gzip")

    assert h5ad_x_fingerprint(paths[0]) == h5ad_x_fingerprint(paths[1])
    assert h5ad_x_fingerprint(paths[0]) != h5ad_x_fingerprint(paths[2])


def test_formal_commit_rewrites_only_annotation_schema(config) -> None:
    cohort_id = "testcohort__mus-musculus__native_primary_tissue__cell__10x_3prime_gex"
    cohort_dir = config.paths.output_dir / "cohorts" / cohort_id
    repair_dir = config.paths.output_dir / "repair" / cohort_id
    figure_dir = cohort_dir / "figures"
    cohort_dir.mkdir(parents=True)
    repair_dir.mkdir(parents=True)
    figure_dir.mkdir(parents=True)
    index = pd.Index(["c1", "c2", "c3"], name="cell_id")
    obs = pd.DataFrame(
        {
            "sample_id": ["S1", "S1", "S2"],
            "source_cell_type": ["audit"] * 3,
            "anchor_type_candidate": ["old"] * 3,
            "cluster": ["7"] * 3,
            "cosra_cell_type_id": ["COSRA:0200"] * 3,
            "cell_type_level_1": ["Epithelial"] * 3,
            "cell_type_level_2": [""] * 3,
            "cell_type_level_3": [""] * 3,
            "cell_type": ["Old annotation"] * 3,
            "cell_state": ["Old state"] * 3,
            "annotation_confidence": ["Probable"] * 3,
            "catalog_version": ["1.0.0"] * 3,
            "state_confidence": ["Probable"] * 3,
        },
        index=index,
    )
    var = pd.DataFrame({"gene_symbol": ["GeneA", "GeneB"]}, index=["g1", "g2"])
    adata = ad.AnnData(
        X=sparse.csr_matrix(np.array([[1, 0], [0, 2], [3, 1]], dtype=np.int32)),
        obs=obs,
        var=var,
    )
    adata.obsm["X_umap"] = np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float32)
    adata.obsm["X_pca"] = np.ones((3, 2), dtype=np.float32)
    adata.obsm["X_chosen"] = np.ones((3, 2), dtype=np.float32)
    adata.obsp["connectivities"] = sparse.eye(3, format="csr", dtype=np.float32)
    adata.obsp["distances"] = sparse.eye(3, format="csr", dtype=np.float32)
    adata.uns["cosra"] = {"config_hash": "old-config", "catalog_version": "1.0.0"}
    h5ad_path = cohort_dir / f"{cohort_id}.annotated.h5ad"
    adata.write_h5ad(h5ad_path, compression="gzip")
    pre_hash = sha256_file(h5ad_path)
    write_json_atomic(
        cohort_dir / f"{cohort_id}.manifest.json",
        {
            "cohort_id": cohort_id,
            "h5ad_sha256": pre_hash,
            "h5ad_size_bytes": h5ad_path.stat().st_size,
            "config_hash": "old-config",
            "catalog_version": "1.0.0",
            "catalog_hash": "old-catalog",
        },
    )

    patch = _patch(index)
    patch.to_parquet(repair_dir / "annotation_patch.parquet", compression="zstd", index=True)
    vocabulary = load_cell_type_vocabulary(ROOT / "catalog")
    write_json_atomic(
        repair_dir / "repair_manifest.json",
        {
            "status": "annotated",
            "cohort_id": cohort_id,
            "config_hash": config.digest,
            "catalog_version": vocabulary.version,
            "catalog_hash": vocabulary.digest,
            "source": {"h5ad_sha256": pre_hash},
            "marker_manifest_hash": "marker-hash",
            "annotation_decision_hash": "decision-hash",
        },
    )
    write_json_atomic(
        repair_dir / "annotation_qa.json",
        {
            "one_label_per_cluster": True,
            "ambiguous_count": 0,
            "known_age_conflicts": 0,
            "unknown_fraction": 0.0,
        },
    )
    markers = pd.DataFrame(
        {
            "cluster": ["0"] * 5,
            "gene_id": [f"g{i}" for i in range(5)],
            "gene_symbol": [f"Gene{i}" for i in range(5)],
            "log2fc_scanpy": [5.0, 4.0, 3.0, 2.0, 1.0],
            "marker_rank": [1, 2, 3, 4, 5],
        }
    )
    markers.to_parquet(repair_dir / "markers_ttest_top100.parquet", index=False)
    markers.to_csv(repair_dir / "markers_ttest_top20.csv.gz", index=False, compression="gzip")
    pd.DataFrame({"cluster": ["0"], "n_cells": [3]}).to_csv(
        repair_dir / "cluster_summary.csv", index=False
    )

    for directory, names in (
        (repair_dir / "figures", ["leiden-clusters.png", "annotation-level-1.png", "annotation-level-2.png", "annotation-selected.png", "cluster-sizes.png"]),
        (figure_dir, ["01-qc-distributions.png", "02-retention-reasons.png", "03-doublet-diagnostics.png", "04-integration-comparison.png", "05-integration-metrics.png", "07-umap-by-sample.png", "08-biological-covariates.png"]),
    ):
        directory.mkdir(parents=True, exist_ok=True)
        for name in names:
            fig, ax = plt.subplots(figsize=(1, 1))
            ax.plot([0, 1], [0, 1])
            fig.savefig(directory / name, dpi=20)
            plt.close(fig)
            if directory == figure_dir:
                pd.DataFrame({"x": [0]}).to_csv(directory / name.replace(".png", ".source.csv.gz"), index=False, compression="gzip")

    formal = commit_annotation_patch(config, vocabulary, cohort_id)

    assert formal["old_annotation_values_removed"]
    assert formal["pre_commit_h5ad_sha256"] == pre_hash
    committed = ad.read_h5ad(h5ad_path, backed="r")
    try:
        assert committed.obs["cell_type"].astype(str).eq("Fibroblast lineage").all()
        assert "anchor_type_candidate" not in committed.obs.columns
        assert "cell_state" not in committed.obs.columns
        assert committed.obs["source_cell_type"].astype(str).eq("audit").all()
        assert committed.uns["cosra"]["old_annotation_values_removed"]
    finally:
        committed.file.close()
    assert not list(cohort_dir.glob("*.partial.h5ad"))
