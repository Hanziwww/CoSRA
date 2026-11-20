"""Streaming monolithic H5AD export and final atlas validation."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import sparse

from .atlas_prepare import (
    EXPECTED_ABUNDANCE_ELIGIBLE,
    EXPECTED_CELLS,
    EXPECTED_GENES,
    EXPECTED_NNZ,
    atlas_root,
    load_prepared_obs,
)
from .catalog import Catalog
from .config import CosraConfig
from .utils import (
    recorded_path,
    assert_resource_budget,
    atomic_output,
    sha256_file,
    utc_now,
    write_json_atomic,
)


FINAL_FILENAME = "cosra_mouse_cochlea_atlas_v1.0.0.h5ad"
FINAL_OBS_CONTRACT_VERSION = 2


def final_atlas_path(config: CosraConfig) -> Path:
    return atlas_root(config) / FINAL_FILENAME


def _safe_string(series: pd.Series) -> pd.Series:
    if isinstance(series.dtype, pd.CategoricalDtype):
        return series.cat.add_categories([""]).fillna("") if "" not in series.cat.categories else series.fillna("")
    if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
        return series.fillna("").astype(str)
    return series


def build_final_obs(config: CosraConfig, catalog: Catalog) -> pd.DataFrame:
    root = atlas_root(config)
    obs = load_prepared_obs(config)
    assignments = pd.read_parquet(root / "atlas_assignments.parquet")
    assignments.index = assignments.index.astype(str)
    if not assignments.index.equals(obs.index.astype(str)):
        raise ValueError("atlas assignments are not aligned to prepared obs")

    source_label_columns = [
        "cosra_cell_type_id",
        "cell_type_level_1",
        "cell_type_level_2",
        "cell_type_level_3",
        "cell_type",
        "annotation_resolution",
        "annotation_confidence",
        "catalog_version",
        "repair_decision_hash",
        "annotation_method",
        "annotation_marker_method",
    ]
    for column in source_label_columns:
        if column in obs:
            obs[f"pre_atlas_{column}"] = obs[column]
    for column in assignments.columns:
        if column in obs.columns:
            raise ValueError(f"atlas assignment would overwrite source obs field: {column}")
        obs[column] = assignments[column].to_numpy()

    l2_table = catalog.cell_types.loc[
        catalog.cell_types["status"].eq("active")
        & catalog.cell_types["annotation_level"].eq("L2")
    ].set_index("display_name")
    l2 = obs["atlas_cell_type_level_2"].fillna("Unknown").astype(str)
    invalid = set(l2) - set(l2_table.index.astype(str)) - {"Unknown"}
    if invalid:
        raise ValueError(f"final atlas contains labels outside active L2 vocabulary: {invalid}")
    obs["atlas_cosra_cell_type_id"] = l2.map(l2_table["cosra_id"]).fillna("")
    atlas_l1 = l2.map(l2_table["level_1"]).fillna("Unknown")
    predicted_l2 = (
        obs["atlas_l2_prediction"].fillna("Unknown").astype(str)
        if "atlas_l2_prediction" in obs
        else pd.Series("Unknown", index=obs.index, dtype=object)
    )
    predicted_l1 = predicted_l2.map(l2_table["level_1"]).fillna("Unknown")
    l1_fallback = l2.eq("Unknown") & predicted_l1.ne("Unknown")
    atlas_l1.loc[l1_fallback] = predicted_l1.loc[l1_fallback]
    obs["atlas_cell_type_level_1"] = atlas_l1
    obs["atlas_l1_annotation_source"] = np.select(
        [l1_fallback, l2.ne("Unknown")],
        ["scanvi_prediction_fallback", "atlas_l2"],
        default="Unknown",
    )
    source_l2 = obs["cell_type_level_2"].fillna("").astype(str)
    source_l3 = obs["cell_type_level_3"].fillna("").astype(str)
    l2_unchanged = l2.eq(source_l2) & l2.ne("Unknown")
    obs["atlas_cell_type_level_3"] = np.where(l2_unchanged, source_l3, "")
    obs["atlas_l3_status"] = np.select(
        [~l2_unchanged & source_l3.ne(""), l2_unchanged & source_l3.ne("")],
        ["stale_due_to_l2_change", "retained_source_l3"],
        default="not_available",
    )
    obs["atlas_annotation_resolution"] = np.where(
        obs["atlas_cell_type_level_3"].astype(str).ne(""), "L3", "L2"
    )
    obs.loc[l2.eq("Unknown"), "atlas_annotation_resolution"] = "Unknown"
    obs["atlas_version"] = config.atlas.version
    obs["atlas_catalog_version"] = catalog.version
    obs["atlas_annotation_method"] = "scVI_to_scANVI_L2_with_cluster_marker_review"
    obs["atlas_marker_method"] = "scanpy_t-test_full_gene_counts"
    obs["atlas_abundance_eligible"] = obs["abundance_eligible"].astype(bool)
    for column in obs.columns:
        obs[column] = _safe_string(obs[column])
    return obs


def build_final_var(config: CosraConfig, manifest: dict[str, Any]) -> pd.DataFrame:
    source = ad.read_h5ad(recorded_path(manifest["inputs"][0]["path"]), backed="r")
    try:
        var = source.var.copy()
    finally:
        source.file.close()
    hvg = pd.read_csv(atlas_root(config) / "atlas_hvgs.csv.gz", dtype={"gene_id": str})
    hvg = hvg.set_index("gene_id").reindex(var.index.astype(str))
    if hvg["atlas_hvg"].isna().any():
        raise ValueError("consensus HVG table is not aligned to full atlas var")
    var["atlas_hvg"] = hvg["atlas_hvg"].astype(bool).to_numpy()
    rank = pd.to_numeric(hvg["atlas_hvg_rank"], errors="coerce")
    var["atlas_hvg_rank"] = rank.to_numpy(dtype=np.float32)
    var["atlas_hvg_mandatory"] = hvg["mandatory"].astype(bool).to_numpy()
    var["atlas_hvg_cohort_count"] = hvg["hvg_cohort_count"].to_numpy(dtype=np.int16)
    return var


def _copy_csr_counts(
    destination: h5py.File,
    manifest: dict[str, Any],
    *,
    compression_level: int,
) -> None:
    group = destination.create_group("X")
    group.attrs["encoding-type"] = "csr_matrix"
    group.attrs["encoding-version"] = "0.1.0"
    group.attrs["shape"] = np.asarray([manifest["n_cells"], manifest["n_genes"]], dtype=np.int64)
    nnz = int(manifest["nnz"])
    chunk = max(1, min(nnz, min(max(nnz // 1024, 16_384), 1_000_000)))
    data_out = group.create_dataset(
        "data",
        shape=(nnz,),
        dtype=np.int32,
        chunks=(chunk,),
        compression="gzip",
        compression_opts=compression_level,
        shuffle=True,
    )
    indices_out = group.create_dataset(
        "indices",
        shape=(nnz,),
        dtype=np.int32,
        chunks=(chunk,),
        compression="gzip",
        compression_opts=compression_level,
        shuffle=True,
    )
    indptr_out = group.create_dataset(
        "indptr",
        shape=(int(manifest["n_cells"]) + 1,),
        dtype=np.int64,
        chunks=(min(int(manifest["n_cells"]) + 1, 262_144),),
        compression="gzip",
        compression_opts=compression_level,
        shuffle=True,
    )
    cell_offset = 0
    nnz_offset = 0
    indptr_out[0] = 0
    copy_chunk = 8_000_000
    for item in manifest["inputs"]:
        with h5py.File(recorded_path(item["path"]), "r") as source:
            x = source["X"]
            source_nnz = int(x["data"].shape[0])
            for start in range(0, source_nnz, copy_chunk):
                end = min(start + copy_chunk, source_nnz)
                values = x["data"][start:end]
                if values.size and np.min(values) < 0:
                    raise ValueError(f"negative count encountered while exporting {item['path']}")
                data_out[nnz_offset + start : nnz_offset + end] = values.astype(
                    np.int32, copy=False
                )
                indices_out[nnz_offset + start : nnz_offset + end] = x["indices"][start:end].astype(
                    np.int32, copy=False
                )
            source_indptr = x["indptr"][:].astype(np.int64, copy=False)
            n_cells = int(item["n_cells"])
            indptr_out[
                cell_offset + 1 : cell_offset + n_cells + 1
            ] = source_indptr[1:] + nnz_offset
        cell_offset += n_cells
        nnz_offset += source_nnz
    if cell_offset != int(manifest["n_cells"]) or nnz_offset != nnz:
        raise ValueError("streamed atlas CSR totals do not match the locked input manifest")


def _write_elements(
    handle: h5py.File,
    *,
    obs: pd.DataFrame,
    var: pd.DataFrame,
    obsm: dict[str, np.ndarray],
    obsp: dict[str, sparse.csr_matrix],
    uns: dict[str, Any],
    compression_level: int,
) -> None:
    kwargs = {"compression": "gzip", "compression_opts": compression_level}
    ad.io.write_elem(handle, "obs", obs, dataset_kwargs=kwargs)
    ad.io.write_elem(handle, "var", var, dataset_kwargs=kwargs)
    ad.io.write_elem(handle, "obsm", obsm, dataset_kwargs=kwargs)
    ad.io.write_elem(handle, "varm", {}, dataset_kwargs=kwargs)
    ad.io.write_elem(handle, "obsp", obsp, dataset_kwargs=kwargs)
    ad.io.write_elem(handle, "varp", {}, dataset_kwargs=kwargs)
    ad.io.write_elem(handle, "layers", {}, dataset_kwargs=kwargs)
    ad.io.write_elem(handle, "uns", uns, dataset_kwargs=kwargs)


def _validate_partial_readback(path: Path, expected_obs: pd.Index, expected_var: pd.Index) -> None:
    # In current anndata backed mode an empty, standards-compliant /layers
    # mapping may be exposed as a phantom ``None`` key.  Inspect the physical
    # HDF5 layout so the gate tests persisted expression, not that view bug.
    with h5py.File(path, "r") as handle:
        raw_persisted = "raw" in handle
        layer_keys = list(handle["layers"].keys()) if "layers" in handle else []
    if raw_persisted or layer_keys:
        raise ValueError(
            "partial atlas contains forbidden raw/layers expression: "
            f"raw={raw_persisted}, layers={layer_keys}"
        )
    atlas = ad.read_h5ad(path, backed="r")
    try:
        if atlas.shape != (EXPECTED_CELLS, EXPECTED_GENES):
            raise ValueError(f"partial atlas shape mismatch: {atlas.shape}")
        if not atlas.obs_names.equals(expected_obs):
            raise ValueError("partial atlas cell index differs from assembled obs")
        if not atlas.var_names.equals(expected_var):
            raise ValueError("partial atlas gene index differs from source var")
        for key, dimensions in {
            "X_pca_unintegrated": 50,
            "X_scvi": 30,
            "X_scanvi": 30,
            "X_umap": 2,
        }.items():
            if key not in atlas.obsm or atlas.obsm[key].shape != (EXPECTED_CELLS, dimensions):
                raise ValueError(f"partial atlas obsm {key} has invalid dimensions")
        for key in ("distances", "connectivities"):
            if key not in atlas.obsp or atlas.obsp[key].shape != (EXPECTED_CELLS, EXPECTED_CELLS):
                raise ValueError(f"partial atlas obsp {key} has invalid dimensions")
    finally:
        atlas.file.close()


def export_final_atlas(
    config: CosraConfig,
    catalog: Catalog,
    *,
    selected_batch_key: str,
    force: bool = False,
) -> dict[str, Any]:
    root = atlas_root(config)
    output = final_atlas_path(config)
    export_manifest_path = root / "final_export_manifest.json"
    if output.exists() and export_manifest_path.exists() and not force:
        existing = json.loads(export_manifest_path.read_text(encoding="utf-8"))
        if existing.get("final_obs_contract_version") == FINAL_OBS_CONTRACT_VERSION:
            return existing | {"reused": True}
    input_manifest = json.loads((root / "input_manifest.json").read_text(encoding="utf-8"))
    obs = build_final_obs(config, catalog)
    var = build_final_var(config, input_manifest)
    seed = config.atlas.seeds[0]
    run_name = f"{selected_batch_key}_seed{seed}"
    obsm = {
        # anndata's HDF5 registry does not dispatch on numpy.memmap.  np.asarray
        # exposes the same read-only mapped bytes as an ndarray without copying
        # these compact embeddings into a second in-memory buffer.
        "X_pca_unintegrated": np.asarray(
            np.load(root / "X_pca_unintegrated.npy", mmap_mode="r")
        ),
        "X_scvi": np.asarray(
            np.load(root / f"X_scvi_{run_name}.npy", mmap_mode="r")
        ),
        "X_scanvi": np.asarray(
            np.load(root / f"X_scanvi_{run_name}.npy", mmap_mode="r")
        ),
        "X_umap": np.asarray(np.load(root / "X_umap.npy", mmap_mode="r")),
    }
    obsp = {
        "distances": sparse.load_npz(root / "atlas_distances.npz").tocsr(),
        "connectivities": sparse.load_npz(root / "atlas_connectivities.npz").tocsr(),
    }
    integration = json.loads(
        (root / f"integration_metrics_{selected_batch_key}_seed{seed}.json").read_text(
            encoding="utf-8"
        )
    )
    graph = json.loads((root / "graph_manifest.json").read_text(encoding="utf-8"))
    cross_validation = json.loads(
        (root / "cross_validation_metrics.json").read_text(encoding="utf-8")
    )
    decision_path = root / "atlas_review_decision.applied.json"
    decision_hash = ""
    if decision_path.exists():
        decision_hash = str(json.loads(decision_path.read_text(encoding="utf-8")).get("decision_hash", ""))
    model_selection_path = root / "atlas_model_selection_review.applied.json"
    cross_validation_review_path = root / "cross_validation_review.applied.json"
    graph_stability_review_path = root / "graph_stability_review.applied.json"
    model_selection_review_hash = (
        str(json.loads(model_selection_path.read_text(encoding="utf-8")).get("decision_hash", ""))
        if model_selection_path.exists()
        else ""
    )
    cross_validation_review_hash = (
        str(
            json.loads(cross_validation_review_path.read_text(encoding="utf-8")).get(
                "decision_hash", ""
            )
        )
        if cross_validation_review_path.exists()
        else ""
    )
    graph_stability_review_hash = (
        str(
            json.loads(graph_stability_review_path.read_text(encoding="utf-8")).get(
                "decision_hash", ""
            )
        )
        if graph_stability_review_path.exists()
        else ""
    )
    uns = {
        "cosra_atlas": {
            "schema_version": 1,
            "atlas_id": "mouse_cochlea",
            "atlas_version": config.atlas.version,
            "final_obs_contract_version": FINAL_OBS_CONTRACT_VERSION,
            "created_at": utc_now(),
            "catalog_version": catalog.version,
            "catalog_hash": catalog.digest,
            "config_hash": config.digest,
            "input_manifest_hash": input_manifest["input_manifest_hash"],
            "selected_batch_key": selected_batch_key,
            "categorical_covariates": np.asarray(["assay_mode"], dtype=str),
            "count_matrix": "X/raw_unique_counts",
            "model_gene_count": config.atlas.hvg_count,
            "normalised_expression_persisted": False,
            "source_h5ad_modified": False,
            "review_decision_hash": decision_hash,
            "model_selection_review_hash": model_selection_review_hash,
            "cross_validation_review_hash": cross_validation_review_hash,
            "graph_stability_review_hash": graph_stability_review_hash,
            "integration_metrics_json": json.dumps(integration, sort_keys=True),
            "cross_validation_metrics_json": json.dumps(cross_validation, sort_keys=True),
            "graph_metrics_json": json.dumps(graph, sort_keys=True),
        }
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with atomic_output(output) as partial:
        with h5py.File(partial, "w") as handle:
            handle.attrs["encoding-type"] = "anndata"
            handle.attrs["encoding-version"] = "0.1.0"
            _copy_csr_counts(
                handle,
                input_manifest,
                compression_level=config.output.compression_level,
            )
            _write_elements(
                handle,
                obs=obs,
                var=var,
                obsm=obsm,
                obsp=obsp,
                uns=uns,
                compression_level=config.output.compression_level,
            )
            handle.flush()
        _validate_partial_readback(partial, obs.index, var.index)
    result = {
        "schema_version": 1,
        "created_at": utc_now(),
        "path": str(output.resolve()),
        "sha256": sha256_file(output),
        "size_bytes": output.stat().st_size,
        "shape": [EXPECTED_CELLS, EXPECTED_GENES],
        "nnz": EXPECTED_NNZ,
        "selected_batch_key": selected_batch_key,
        "final_obs_contract_version": FINAL_OBS_CONTRACT_VERSION,
        "input_manifest_hash": input_manifest["input_manifest_hash"],
        "model_selection_review_hash": model_selection_review_hash,
        "cross_validation_review_hash": cross_validation_review_hash,
        "graph_stability_review_hash": graph_stability_review_hash,
        "annotation_review_hash": decision_hash,
        "source_files_modified": False,
        "reused": False,
    }
    write_json_atomic(export_manifest_path, result)
    assert_resource_budget(
        config.paths.output_dir,
        config.resources.persistent_hard_stop_gb,
        config.resources.minimum_free_disk_gb,
        config.resources.persistent_warning_gb,
    )
    return result


def _neighbor_discordance(
    distances: sparse.csr_matrix,
    labels: np.ndarray,
    *,
    neighbors: int,
) -> float:
    discordant = 0
    total = 0
    for row in range(distances.shape[0]):
        start, end = distances.indptr[row], distances.indptr[row + 1]
        indices = distances.indices[start:end]
        values = distances.data[start:end]
        if len(indices) > neighbors:
            chosen = np.argpartition(values, neighbors - 1)[:neighbors]
            indices = indices[chosen]
        discordant += int(np.sum(labels[indices] != labels[row]))
        total += len(indices)
    return discordant / total if total else 0.0


def validate_final_atlas(
    config: CosraConfig,
    catalog: Catalog,
    *,
    verify_all_source_hashes: bool = True,
) -> dict[str, Any]:
    root = atlas_root(config)
    path = final_atlas_path(config)
    manifest = json.loads((root / "input_manifest.json").read_text(encoding="utf-8"))
    checks: dict[str, bool] = {}
    details: dict[str, Any] = {}
    export_manifest = json.loads(
        (root / "final_export_manifest.json").read_text(encoding="utf-8")
    )
    selected_batch_key = str(export_manifest["selected_batch_key"])
    integration = json.loads(
        (
            root
            / f"integration_metrics_{selected_batch_key}_seed{config.atlas.seeds[0]}.json"
        ).read_text(encoding="utf-8")
    )
    model_review_path = root / "atlas_model_selection_review.applied.json"
    model_review = (
        json.loads(model_review_path.read_text(encoding="utf-8"))
        if model_review_path.exists()
        else {}
    )
    integration_reviewed = (
        model_review.get("selected_batch_key") == selected_batch_key
        and model_review.get("accept_below_threshold") is True
    )
    checks["integration_gate_or_review"] = bool(integration["passed"] or integration_reviewed)
    details["integration_formal_gate_passed"] = bool(integration["passed"])
    details["integration_review_override"] = integration_reviewed
    cv = json.loads((root / "cross_validation_metrics.json").read_text(encoding="utf-8"))
    cv_review_path = root / "cross_validation_review.applied.json"
    cv_review = (
        json.loads(cv_review_path.read_text(encoding="utf-8"))
        if cv_review_path.exists()
        else {}
    )
    cv_reviewed = (
        cv_review.get("accept_failed_cross_validation") is True
        and cv_review.get("acknowledge_formal_thresholds_failed") is True
    )
    checks["cross_validation_gate_or_review"] = bool(cv["passed"] or cv_reviewed)
    details["cross_validation_formal_gate_passed"] = bool(cv["passed"])
    details["cross_validation_review_override"] = cv_reviewed
    graph_metrics = json.loads((root / "graph_manifest.json").read_text(encoding="utf-8"))
    graph_review_path = root / "graph_stability_review.applied.json"
    graph_review = (
        json.loads(graph_review_path.read_text(encoding="utf-8"))
        if graph_review_path.exists()
        else {}
    )
    graph_reviewed = (
        graph_review.get("accept_failed_graph_stability") is True
        and graph_review.get("acknowledge_cell_level_neighborhood_instability")
        is True
        and graph_review.get("graph_manifest_sha256")
        == sha256_file(root / "graph_manifest.json")
    )
    checks["graph_stability_gate_or_review"] = bool(
        graph_metrics["passed"] or graph_reviewed
    )
    details["graph_stability_formal_gate_passed"] = bool(graph_metrics["passed"])
    details["graph_stability_review_override"] = graph_reviewed
    atlas = ad.read_h5ad(path, backed="r")
    try:
        checks["shape"] = atlas.shape == (EXPECTED_CELLS, EXPECTED_GENES)
        checks["unique_cell_index"] = bool(atlas.obs_names.is_unique)
        source = ad.read_h5ad(recorded_path(manifest["inputs"][0]["path"]), backed="r")
        try:
            checks["gene_order"] = atlas.var_names.equals(source.var_names)
        finally:
            source.file.close()
        with h5py.File(path, "r") as handle:
            checks["no_raw"] = "raw" not in handle
            checks["no_layers"] = (
                "layers" not in handle or len(handle["layers"].keys()) == 0
            )
        required_obs = {
            "atlas_cluster",
            "atlas_l2_seed",
            "atlas_l2_prediction",
            "atlas_l2_probability",
            "atlas_l2_margin",
            "atlas_l2_normalized_entropy",
            "atlas_cell_type_level_1",
            "atlas_cell_type_level_2",
            "atlas_cell_type_level_3",
            "atlas_annotation_confidence",
            "atlas_review_status",
            "atlas_version",
        }
        checks["required_obs"] = required_obs.issubset(atlas.obs.columns)
        checks["obsm_dimensions"] = all(
            key in atlas.obsm and atlas.obsm[key].shape == (EXPECTED_CELLS, dimensions)
            for key, dimensions in {
                "X_pca_unintegrated": 50,
                "X_scvi": 30,
                "X_scanvi": 30,
                "X_umap": 2,
            }.items()
        )
        checks["obsp_dimensions"] = all(
            key in atlas.obsp and atlas.obsp[key].shape == (EXPECTED_CELLS, EXPECTED_CELLS)
            for key in ("distances", "connectivities")
        )
        obs = atlas.obs.copy()
    finally:
        atlas.file.close()
    with h5py.File(path, "r") as handle:
        x = handle["X"]
        checks["csr_encoding"] = "csr" in str(x.attrs.get("encoding-type", ""))
        checks["integer_counts"] = np.issubdtype(x["data"].dtype, np.integer)
        checks["nnz"] = int(x["data"].shape[0]) == EXPECTED_NNZ
        nonnegative = True
        for start in range(0, int(x["data"].shape[0]), 8_000_000):
            values = x["data"][start : min(start + 8_000_000, x["data"].shape[0])]
            if values.size and np.min(values) < 0:
                nonnegative = False
                break
        checks["nonnegative_counts"] = nonnegative

    active = catalog.cell_types.loc[
        catalog.cell_types["status"].eq("active")
        & catalog.cell_types["annotation_level"].eq("L2")
    ]
    active_labels = set(active["display_name"].astype(str))
    final_l2 = obs["atlas_cell_type_level_2"].fillna("Unknown").astype(str)
    final_l1 = obs["atlas_cell_type_level_1"].fillna("Unknown").astype(str)
    confidence = obs["atlas_annotation_confidence"].fillna("Low").astype(str)
    unknown_or_low = final_l2.eq("Unknown") | confidence.eq("Low")
    details["l1_coverage"] = float(final_l1.ne("Unknown").mean())
    details["l2_coverage"] = float(final_l2.ne("Unknown").mean())
    details["unknown_or_low_confidence_fraction"] = float(unknown_or_low.mean())
    checks["active_l2_vocabulary"] = set(final_l2) <= active_labels | {"Unknown"}
    checks["l1_coverage"] = details["l1_coverage"] == 1.0
    checks["l2_coverage"] = details["l2_coverage"] >= 0.95
    checks["unknown_or_low_confidence"] = details["unknown_or_low_confidence_fraction"] <= 0.05
    abundance = obs["atlas_abundance_eligible"].astype(bool)
    details["abundance_eligible_cells"] = int(abundance.sum())
    checks["abundance_eligible_lock"] = int(abundance.sum()) == EXPECTED_ABUNDANCE_ELIGIBLE

    age_lookup = active.set_index("display_name")["allowed_age_stages"].to_dict()
    age = obs["age_stage"].fillna("unknown").astype(str)
    age_conflict = np.zeros(len(obs), dtype=bool)
    for position, (label, stage) in enumerate(zip(final_l2, age, strict=True)):
        if label == "Unknown" or stage == "unknown":
            continue
        allowed = {item for item in str(age_lookup[label]).split("|") if item}
        age_conflict[position] = stage not in allowed
    details["known_age_conflicts"] = int(age_conflict.sum())
    checks["known_age_conflicts"] = not age_conflict.any()

    distances = sparse.load_npz(root / "atlas_distances.npz").tocsr()
    l1_discordance = _neighbor_discordance(
        distances, final_l1.to_numpy(), neighbors=15
    )
    l2_discordance = _neighbor_discordance(
        distances, final_l2.to_numpy(), neighbors=15
    )
    details["l1_15nn_discordance"] = l1_discordance
    details["l2_15nn_discordance"] = l2_discordance
    checks["l1_15nn_discordance"] = l1_discordance <= 0.05
    checks["l2_15nn_discordance"] = l2_discordance <= 0.15

    source_results: list[dict[str, Any]] = []
    for item in manifest["inputs"]:
        current = sha256_file(recorded_path(item["path"])) if verify_all_source_hashes else item["sha256"]
        source_results.append(
            {
                "path": item["path"],
                "expected_sha256": item["sha256"],
                "current_sha256": current,
                "unchanged": current == item["sha256"],
            }
        )
    checks["15_cohort_source_hashes_unchanged"] = all(
        item["unchanged"] for item in source_results
    )
    raw_source_results: list[dict[str, Any]] = []
    audit_path = config.paths.output_dir / "audit" / "input_audit_all.csv"
    if audit_path.exists():
        audit = pd.read_csv(audit_path)
        for row in audit.itertuples(index=False):
            source_path = recorded_path(str(row.path))
            current = sha256_file(source_path) if verify_all_source_hashes else str(row.sha256)
            raw_source_results.append(
                {
                    "path": str(source_path.resolve()),
                    "expected_sha256": str(row.sha256),
                    "current_sha256": current,
                    "unchanged": current == str(row.sha256),
                }
            )
    checks["141_raw_source_hashes_unchanged"] = (
        len(raw_source_results) == 141
        and all(item["unchanged"] for item in raw_source_results)
    )
    partials = [str(item.resolve()) for item in root.rglob("*.partial")]
    checks["no_partial_files"] = not partials
    resource = assert_resource_budget(
        config.paths.output_dir,
        config.resources.persistent_hard_stop_gb,
        config.resources.minimum_free_disk_gb,
        config.resources.persistent_warning_gb,
    )
    checks["persistent_output_budget"] = (
        resource["persistent_output_gb"] < config.resources.persistent_hard_stop_gb
    )
    result = {
        "schema_version": 1,
        "validated_at": utc_now(),
        "atlas_path": str(path.resolve()),
        "atlas_sha256": sha256_file(path),
        "checks": checks,
        "details": details,
        "source_cohort_hashes": source_results,
        "raw_source_hashes": raw_source_results,
        "partial_files": partials,
        "resource_budget": resource,
        "valid": all(checks.values()),
    }
    write_json_atomic(root / "final_validation_report.json", result)
    return result
