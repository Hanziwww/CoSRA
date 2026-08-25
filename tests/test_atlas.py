from __future__ import annotations

import json
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from cosra.atlas_export import _copy_csr_counts, _write_elements, build_final_obs
from cosra.atlas_fine_markers import l2_with_sibling_branches
from cosra.atlas_graph import _make_neighbor_graph, prediction_summary
from cosra.atlas_model import train_model_chain
from cosra.atlas_pipeline import AtlasRunner
from cosra.atlas_prepare import (
    assay_mode_from_cohort,
    assign_cohort_folds,
    atlas_root,
    build_consensus_hvgs,
    build_l2_seed,
)
from cosra.atlas_state import AtlasStateDB
from cosra.catalog import load_cell_type_vocabulary
from cosra.config import ROOT, CosraConfig


def test_fine_marker_branches_require_multiple_clusters_and_children() -> None:
    assignments = pd.DataFrame(
        {
            "cluster": ["0", "1", "2", "3"],
            "l2": ["Supporting cell", "Supporting cell", "Mural cell", "Myeloid cell"],
        }
    )
    catalog = pd.DataFrame(
        {
            "status": ["active", "active", "active", "active", "active"],
            "annotation_level": ["L3", "L3", "L3", "L3", "L3"],
            "level_2": [
                "Supporting cell",
                "Supporting cell",
                "Mural cell",
                "Mural cell",
                "Myeloid cell",
            ],
        }
    )
    assert l2_with_sibling_branches(assignments, catalog) == {"Supporting cell"}


def test_seed_rules_are_conservative() -> None:
    obs = pd.DataFrame(
        {
            "annotation_resolution": ["L2", "L3", "L3", "L2", "L1", "L2"],
            "annotation_confidence": [
                "Confirmed",
                "Confirmed",
                "Probable",
                "Probable",
                "Probable",
                "Probable",
            ],
            "cell_type_level_2": [
                "Supporting cell",
                "Supporting cell",
                "Supporting cell",
                "Developmental epithelial cell",
                "",
                "Fibroblast lineage",
            ],
        },
        index=[f"c{i}" for i in range(6)],
    )
    active = {
        "Supporting cell",
        "Developmental epithelial cell",
        "Fibroblast lineage",
    }
    seed, source = build_l2_seed(obs, active)
    assert seed.astype(str).tolist() == [
        "Supporting cell",
        "Supporting cell",
        "Supporting cell",
        "Developmental epithelial cell",
        "Unknown",
        "Unknown",
    ]
    assert source.astype(str).tolist()[-1] == "unlabeled"


def test_assay_mode_mapping() -> None:
    assert assay_mode_from_cohort("a__cell__10x_3prime_gex") == "cell_10x_rna"
    assert assay_mode_from_cohort("a__nucleus__10x_3prime_gex") == "nucleus_10x_rna"
    assert (
        assay_mode_from_cohort("a__nucleus__10x_multiome_gex")
        == "nucleus_multiome_rna"
    )


def test_consensus_hvg_is_deterministic_and_excludes_technical() -> None:
    rows = []
    for cohort in ["a", "b"]:
        for rank, gene in enumerate(["g1", "g2", "g3", "g4", "g5"], start=1):
            rows.append(
                {
                    "gene_id": gene,
                    "gene_symbol": gene.upper(),
                    "cohort_id": cohort,
                    "highly_variable": rank <= (3 if cohort == "a" else 4),
                    "rank": float(rank),
                    "rank_percentile": rank / 5,
                    "technical_graph_excluded": gene == "g1",
                }
            )
    table = pd.DataFrame(rows)
    first = build_consensus_hvgs(table, hvg_count=3, mandatory_per_cohort=1)
    second = build_consensus_hvgs(table.sample(frac=1, random_state=7), hvg_count=3, mandatory_per_cohort=1)
    first_selected = set(first.loc[first["atlas_hvg"], "gene_id"])
    second_selected = set(second.loc[second["atlas_hvg"], "gene_id"])
    assert first_selected == second_selected
    assert "g1" not in first_selected
    assert "g2" in first_selected


def test_fold_assignment_keeps_each_class_in_training() -> None:
    rows = []
    for cohort in [f"q{i}" for i in range(6)]:
        for label in ["A", "B"]:
            rows.extend(
                {
                    "cohort_id": cohort,
                    "atlas_l2_seed": label,
                    "assay_mode": "cell_10x_rna",
                }
                for _ in range(3)
            )
    obs = pd.DataFrame(rows)
    folds = assign_cohort_folds(obs, n_folds=3, seed=0, attempts=200)
    assert folds.groupby("fold").size().eq(2).all()
    for fold in range(3):
        held = set(folds.loc[folds["fold"].eq(fold), "cohort_id"])
        training = obs.loc[~obs["cohort_id"].isin(held)]
        assert set(training["atlas_l2_seed"]) == {"A", "B"}


def test_prediction_summary_orders_top_two(tmp_path: Path) -> None:
    table = pd.DataFrame(
        [[0.1, 0.7, 0.2], [0.6, 0.05, 0.35]],
        columns=["A", "B", "C"],
        index=["x", "y"],
    )
    path = tmp_path / "probabilities.parquet"
    table.to_parquet(path)
    result = prediction_summary(path, table.index)
    assert result["prediction"].tolist() == ["B", "A"]
    assert result["second_prediction"].tolist() == ["C", "C"]
    np.testing.assert_allclose(result["margin"], [0.5, 0.25], rtol=1e-6)


def test_neighbor_graph_accepts_read_only_latent() -> None:
    rng = np.random.default_rng(7)
    latent = rng.normal(size=(64, 4)).astype(np.float32)
    latent.setflags(write=False)
    graph = _make_neighbor_graph(latent, neighbors=5, random_state=0)
    assert graph.X.flags.writeable
    assert graph.obsp["connectivities"].shape == (64, 64)


def test_memmap_ndarray_view_is_writable_by_anndata_registry(tmp_path: Path) -> None:
    source = tmp_path / "latent.npy"
    np.save(source, np.arange(12, dtype=np.float32).reshape(4, 3))
    mapped = np.load(source, mmap_mode="r")
    view = np.asarray(mapped)
    assert isinstance(mapped, np.memmap)
    assert not isinstance(view, np.memmap)
    output = tmp_path / "obsm.h5"
    with h5py.File(output, "w") as handle:
        ad.io.write_elem(
            handle,
            "obsm",
            {"X_latent": view},
            dataset_kwargs={"compression": "gzip", "compression_opts": 4},
        )
    with h5py.File(output, "r") as handle:
        np.testing.assert_array_equal(handle["obsm/X_latent"][:], view)


def test_atlas_state_recovers_versions(tmp_path: Path) -> None:
    state = AtlasStateDB(tmp_path / "queue.sqlite3")
    job = state.ensure_job(
        atlas_id="mouse_cochlea",
        atlas_version="1.0.0",
        config_hash="a",
        catalog_version="1.1.0",
        catalog_hash="b",
    )
    state.set_state(job.id, stage="prepare", status="prepared", payload={"ok": True})
    assert state.get("mouse_cochlea").payload == {"ok": True}
    changed = state.ensure_job(
        atlas_id="mouse_cochlea",
        atlas_version="1.0.0",
        config_hash="changed",
        catalog_version="1.1.0",
        catalog_hash="b",
    )
    assert changed.status == "stale"


def test_streamed_csr_append_preserves_counts(tmp_path: Path) -> None:
    paths = []
    matrices = [
        sparse.csr_matrix(np.asarray([[1, 0, 2], [0, 3, 0]], dtype=np.int32)),
        sparse.csr_matrix(np.asarray([[4, 0, 5]], dtype=np.int32)),
    ]
    for index, matrix in enumerate(matrices):
        path = tmp_path / f"source-{index}.h5ad"
        ad.AnnData(
            X=matrix,
            obs=pd.DataFrame(index=[f"c{index}-{row}" for row in range(matrix.shape[0])]),
            var=pd.DataFrame(index=["g1", "g2", "g3"]),
        ).write_h5ad(path, compression="gzip")
        paths.append(path)
    manifest = {
        "n_cells": 3,
        "n_genes": 3,
        "nnz": 5,
        "inputs": [
            {"path": str(path), "n_cells": matrix.shape[0]}
            for path, matrix in zip(paths, matrices, strict=True)
        ],
    }
    output = tmp_path / "combined.h5"
    with h5py.File(output, "w") as handle:
        _copy_csr_counts(handle, manifest, compression_level=4)
    with h5py.File(output, "r") as handle:
        combined = sparse.csr_matrix(
            (handle["X/data"][:], handle["X/indices"][:], handle["X/indptr"][:]),
            shape=(3, 3),
        )
    np.testing.assert_array_equal(combined.toarray(), sparse.vstack(matrices).toarray())


def test_l2_change_invalidates_source_l3(config: CosraConfig) -> None:
    root = atlas_root(config)
    root.mkdir(parents=True, exist_ok=True)
    obs = pd.DataFrame(
        {
            "cell_type_level_1": ["Epithelial", "Epithelial"],
            "cell_type_level_2": ["Supporting cell", "Supporting cell"],
            "cell_type_level_3": ["Pillar cell", "Pillar cell"],
            "cosra_cell_type_id": ["x", "x"],
            "cell_type": ["Pillar cell", "Pillar cell"],
            "annotation_resolution": ["L3", "L3"],
            "annotation_confidence": ["Confirmed", "Confirmed"],
            "catalog_version": ["1.1.0", "1.1.0"],
            "repair_decision_hash": ["a", "a"],
            "annotation_method": ["old", "old"],
            "annotation_marker_method": ["t-test", "t-test"],
            "abundance_eligible": [True, True],
        },
        index=["c1", "c2"],
    )
    obs.to_parquet(root / "atlas_obs.parquet")
    assignments = pd.DataFrame(
        {
            "atlas_cell_type_level_2": ["Supporting cell", "Sensory hair cell"],
            "atlas_cluster": ["0", "1"],
        },
        index=obs.index,
    )
    assignments.to_parquet(root / "atlas_assignments.parquet")
    catalog = load_cell_type_vocabulary(ROOT / "catalog")
    result = build_final_obs(config, catalog)
    assert result.loc["c1", "atlas_cell_type_level_3"] == "Pillar cell"
    assert result.loc["c1", "atlas_l3_status"] == "retained_source_l3"
    assert result.loc["c2", "atlas_cell_type_level_3"] == ""
    assert result.loc["c2", "atlas_l3_status"] == "stale_due_to_l2_change"


def test_unknown_l2_receives_prediction_based_l1_fallback(config: CosraConfig) -> None:
    root = atlas_root(config)
    root.mkdir(parents=True, exist_ok=True)
    obs = pd.DataFrame(
        {
            "cell_type_level_2": [""],
            "cell_type_level_3": [""],
            "abundance_eligible": [True],
        },
        index=["c1"],
    )
    obs.to_parquet(root / "atlas_obs.parquet")
    pd.DataFrame(
        {
            "atlas_cell_type_level_2": ["Unknown"],
            "atlas_l2_prediction": ["Supporting cell"],
            "atlas_cluster": ["0"],
        },
        index=obs.index,
    ).to_parquet(root / "atlas_assignments.parquet")
    catalog = load_cell_type_vocabulary(ROOT / "catalog")

    result = build_final_obs(config, catalog)

    expected_l1 = catalog.cell_types.loc[
        catalog.cell_types["display_name"].eq("Supporting cell"), "level_1"
    ].iloc[0]
    assert result.loc["c1", "atlas_cell_type_level_2"] == "Unknown"
    assert result.loc["c1", "atlas_cell_type_level_1"] == expected_l1
    assert (
        result.loc["c1", "atlas_l1_annotation_source"]
        == "scanvi_prediction_fallback"
    )
    assert result.loc["c1", "atlas_annotation_resolution"] == "Unknown"


def test_direct_anndata_elements_roundtrip(tmp_path: Path) -> None:
    source_path = tmp_path / "source.h5ad"
    matrix = sparse.csr_matrix(np.asarray([[1, 0], [0, 2]], dtype=np.int32))
    ad.AnnData(
        X=matrix,
        obs=pd.DataFrame(index=["a", "b"]),
        var=pd.DataFrame(index=["g1", "g2"]),
    ).write_h5ad(source_path, compression="gzip")
    manifest = {
        "n_cells": 2,
        "n_genes": 2,
        "nnz": 2,
        "inputs": [{"path": str(source_path), "n_cells": 2}],
    }
    output = tmp_path / "atlas.h5ad"
    obs = pd.DataFrame({"label": pd.Categorical(["A", "B"])}, index=["a", "b"])
    var = pd.DataFrame({"atlas_hvg": [True, False]}, index=["g1", "g2"])
    graph = sparse.csr_matrix(np.asarray([[0, 1], [1, 0]], dtype=np.float32))
    with h5py.File(output, "w") as handle:
        handle.attrs["encoding-type"] = "anndata"
        handle.attrs["encoding-version"] = "0.1.0"
        _copy_csr_counts(handle, manifest, compression_level=4)
        _write_elements(
            handle,
            obs=obs,
            var=var,
            obsm={"X_pca": np.ones((2, 2), dtype=np.float32)},
            obsp={"connectivities": graph},
            uns={"cosra_atlas": {"version": "test", "n": 2}},
            compression_level=4,
        )
    reopened = ad.read_h5ad(output, backed="r")
    try:
        assert reopened.shape == (2, 2)
        assert reopened.obs["label"].tolist() == ["A", "B"]
        assert reopened.obsm["X_pca"].shape == (2, 2)
        assert reopened.obsp["connectivities"].shape == (2, 2)
        assert reopened.uns["cosra_atlas"]["version"] == "test"
        assert reopened.raw is None
    finally:
        reopened.file.close()
    with h5py.File(output, "r") as handle:
        assert "raw" not in handle
        assert list(handle["layers"].keys()) == []


def test_reviewed_model_selection_skips_rejected_primary_chain(
    config: CosraConfig, monkeypatch
) -> None:
    root = atlas_root(config)
    root.mkdir(parents=True, exist_ok=True)
    catalog = load_cell_type_vocabulary(ROOT / "catalog")
    manifest = {
        "config_hash": config.digest,
        "catalog_hash": catalog.digest,
        "input_manifest_hash": "locked-input",
    }
    (root / "input_manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    (root / "atlas_model_selection_review.applied.json").write_text(
        json.dumps(
            {
                "selected_batch_key": "cohort_id",
                "accept_below_threshold": True,
            }
        ),
        encoding="utf-8",
    )
    obs = pd.DataFrame(
        {
            "sample_id": ["s1", "s2"],
            "cohort_id": ["q1", "q2"],
            "atlas_l2_seed": ["A", "B"],
        },
        index=["c1", "c2"],
    )
    calls: list[tuple[str, int]] = []

    def fake_train(*args, batch_key: str, seed: int, **kwargs):
        calls.append((batch_key, seed))
        return {
            "batch_key": batch_key,
            "seed": seed,
            "scvi_model": str(root / f"{batch_key}_seed{seed}" / "scvi"),
        }

    monkeypatch.setattr("cosra.atlas_pipeline.load_prepared_obs", lambda _config: obs)
    monkeypatch.setattr(
        "cosra.atlas_pipeline.build_unintegrated_pca",
        lambda *args, **kwargs: {"reused": True},
    )
    monkeypatch.setattr("cosra.atlas_pipeline.train_model_chain", fake_train)
    monkeypatch.setattr(
        "cosra.atlas_pipeline.evaluate_model_chain",
        lambda *args, **kwargs: {"passed": False},
    )
    monkeypatch.setattr(
        "cosra.atlas_pipeline.run_cross_validation",
        lambda *args, **kwargs: {"passed": True},
    )
    monkeypatch.setattr(
        "cosra.atlas_pipeline.remove_hvg_backed_cache",
        lambda *args, **kwargs: {"removed": True},
    )
    monkeypatch.setattr(
        "cosra.atlas_pipeline.build_final_graph",
        lambda *args, **kwargs: {"passed": False, "n_conflict_clusters": 1},
    )
    monkeypatch.setattr(
        "cosra.atlas_pipeline.rank_cluster_markers",
        lambda *args, **kwargs: {"n_clusters": 1},
    )

    result = AtlasRunner(config, catalog).run(force=False)

    assert result["stage"] == "graph_stability"
    assert calls == [("cohort_id", 0), ("cohort_id", 1)]


def test_complete_model_reuse_does_not_rebuild_hvg_cache(
    config: CosraConfig, monkeypatch
) -> None:
    root = atlas_root(config)
    run_name = "cohort_id_seed1"
    run_dir = root / "models" / run_name
    (run_dir / "scvi").mkdir(parents=True)
    (run_dir / "scanvi_l2").mkdir()
    (root / f"X_scvi_{run_name}.npy").write_bytes(b"ready")
    (root / f"X_scanvi_{run_name}.npy").write_bytes(b"ready")
    (root / f"scanvi_predictions_{run_name}.parquet").write_bytes(b"ready")
    (run_dir / "model_manifest.json").write_text(
        json.dumps(
            {
                "input_manifest_hash": "locked-input",
                "hvg_cache_access_mode": "per_cohort_in_memory_sparse_csr",
                "hvg_cache_size_bytes": 123,
                "hvg_cache_estimated_csr_bytes": 456,
            }
        ),
        encoding="utf-8",
    )

    def unexpected_cache_rebuild(*args, **kwargs):
        raise AssertionError("complete model reuse must not rebuild the HVG cache")

    monkeypatch.setattr(
        "cosra.atlas_model.ensure_hvg_backed_cache", unexpected_cache_rebuild
    )
    result = train_model_chain(
        config,
        {"input_manifest_hash": "locked-input"},
        pd.DataFrame(),
        batch_key="cohort_id",
        seed=1,
    )
    assert result["reused"] is True


def test_graph_stability_override_is_explicit_and_resumable(
    config: CosraConfig, monkeypatch
) -> None:
    root = atlas_root(config)
    root.mkdir(parents=True, exist_ok=True)
    catalog = load_cell_type_vocabulary(ROOT / "catalog")
    (root / "input_manifest.json").write_text(
        json.dumps(
            {
                "config_hash": config.digest,
                "catalog_hash": catalog.digest,
                "input_manifest_hash": "locked-input",
            }
        ),
        encoding="utf-8",
    )
    graph = {
        "chosen_resolution": 0.8,
        "prediction_agreement": 0.895,
        "leiden_cross_seed_ari": 0.857,
        "median_30nn_jaccard": 0.265,
        "resolution_evidence": [{"median_seed_ari": 0.87}],
        "n_clusters": 56,
        "n_conflict_clusters": 29,
        "gates": {
            "prediction_agreement": False,
            "leiden_cross_seed_ari": True,
            "neighbor_jaccard": False,
            "within_seed_leiden_stability": True,
        },
        "passed": False,
    }
    (root / "graph_manifest.json").write_text(
        json.dumps(graph), encoding="utf-8"
    )
    runner = AtlasRunner(config, catalog)
    job = runner.ensure_job()
    runner.state.set_state(
        job.id,
        stage="graph_stability",
        status="needs_review",
        selected_batch_key="cohort_id",
        input_manifest_hash="locked-input",
        payload={"graph": graph},
        error=None,
    )
    exported = runner.review_export()
    decision_path = Path(exported["template"])
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    decision.update(
        {
            "reviewer": "USER + GPT",
            "accept_failed_graph_stability": True,
            "acknowledge_cell_level_neighborhood_instability": True,
            "reason": "User-authorized cluster-level continuation with local-neighborhood limitations retained.",
        }
    )
    decision_path.write_text(json.dumps(decision), encoding="utf-8")
    monkeypatch.setattr(
        AtlasRunner,
        "run",
        lambda self, force=False: {"status": "continued"},
    )

    applied = runner.review_apply(decision_path)

    assert applied["status"] == "continued"
    saved = json.loads(
        (root / "graph_stability_review.applied.json").read_text(encoding="utf-8")
    )
    assert saved["acknowledge_cell_level_neighborhood_instability"] is True


def test_fine_decision_requires_closed_hierarchical_coverage() -> None:
    from cosra.atlas_fine_annotation import validate_fine_decision

    catalog = load_cell_type_vocabulary(ROOT / "catalog")
    summary = pd.DataFrame(
        {
            "fine_subcluster": ["supporting_cell::0"],
            "coarse_l2": ["Supporting cell"],
        }
    )
    decision = {
        "catalog_version": catalog.version,
        "assignments": [
            {
                "fine_subcluster": "supporting_cell::0",
                "l2": "Supporting cell",
                "l3": "Deiters cell",
                "confidence": "High",
                "evidence_markers": ["Lfng", "Mfng"],
                "reason_code": "marker_confirmed",
                "rationale": "Sibling marker support.",
            }
        ],
    }

    result = validate_fine_decision(decision, summary, catalog)

    assert result["supporting_cell::0"]["l3"] == "Deiters cell"


def test_fine_decision_rejects_l3_outside_locked_l2_branch() -> None:
    from cosra.atlas_fine_annotation import validate_fine_decision

    catalog = load_cell_type_vocabulary(ROOT / "catalog")
    summary = pd.DataFrame(
        {
            "fine_subcluster": ["supporting_cell::0"],
            "coarse_l2": ["Supporting cell"],
        }
    )
    decision = {
        "catalog_version": catalog.version,
        "assignments": [
            {
                "fine_subcluster": "supporting_cell::0",
                "l2": "Supporting cell",
                "l3": "Schwann cell",
                "confidence": "High",
                "evidence_markers": ["Mpz"],
                "reason_code": "bad_branch",
                "rationale": "Invalid cross-tree assignment.",
            }
        ],
    }

    with pytest.raises(ValueError, match="does not descend"):
        validate_fine_decision(decision, summary, catalog)
