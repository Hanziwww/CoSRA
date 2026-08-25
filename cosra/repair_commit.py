"""Atomic promotion of lightweight GPT annotation patches into cohort H5ADs."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
from pathlib import Path
from typing import Any

import anndata as ad
import h5py
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .catalog import Catalog
from .config import CosraConfig
from .simple_repair import _cohort_h5ad, _save_figure, resolve_cohort_dir
from .utils import (
    ResourceMonitor,
    assert_resource_budget,
    safe_remove_generated,
    sha256_file,
    sha256_text,
    utc_now,
    write_json_atomic,
)


LEGACY_ANNOTATION_COLUMNS = (
    "anchor_type_candidate",
    "anchor_lineage",
    "anchor_score",
    "anchor_lineage_margin",
    "anchor_positive_markers_detected",
    "anchor_high_confidence",
    "lineage_conflict",
    "cluster",
    "cosra_cell_type_id",
    "cell_type_level_1",
    "cell_type_level_2",
    "cell_type_level_3",
    "cell_type",
    "cell_state",
    "annotation_confidence",
    "catalog_version",
    "state_confidence",
    "annotation_resolution",
    "annotation_method",
    "annotation_marker_method",
    "repair_decision_hash",
    "cluster_original",
    "cluster_repair",
)

FORMAL_ANNOTATION_COLUMNS = (
    "cluster_original",
    "cluster",
    "cosra_cell_type_id",
    "cell_type_level_1",
    "cell_type_level_2",
    "cell_type_level_3",
    "cell_type",
    "annotation_resolution",
    "annotation_confidence",
    "annotation_method",
    "annotation_marker_method",
    "catalog_version",
    "repair_decision_hash",
)

OBSOLETE_FIGURE_NAMES = (
    "06-cluster-stability.png",
    "06-cluster-stability.source.csv.gz",
    "11-cell-type-level-3.png",
    "11-cell-type-level-3.source.csv.gz",
    "12-state-and-confidence.png",
    "12-state-and-confidence.source.csv.gz",
    "13-catalog-marker-dotplot.png",
    "13-catalog-marker-dotplot.source.csv.gz",
    "14-de-novo-marker-heatmap.png",
    "14-de-novo-marker-heatmap.source.csv.gz",
)


def _categorical(values: pd.Series) -> pd.Categorical:
    return pd.Categorical(values.fillna("").astype(str))


def build_formal_obs(existing: pd.DataFrame, patch: pd.DataFrame) -> pd.DataFrame:
    """Replace every previous CoSRA annotation field with one patch schema."""

    if not patch.index.equals(existing.index):
        patch = patch.reindex(existing.index)
        if patch.isna().any().any():
            raise ValueError("annotation patch cannot align exactly to formal H5AD obs")
    required = {
        "cluster_original",
        "cluster_repair",
        "cosra_cell_type_id",
        "cell_type_level_1",
        "cell_type_level_2",
        "cell_type_level_3",
        "cell_type",
        "annotation_resolution",
        "annotation_confidence",
        "catalog_version",
        "repair_decision_hash",
    }
    missing = sorted(required - set(patch.columns))
    if missing:
        raise ValueError(f"annotation patch missing formal columns: {missing}")

    result = existing.drop(columns=list(LEGACY_ANNOTATION_COLUMNS), errors="ignore").copy()
    result["cluster_original"] = _categorical(patch["cluster_original"])
    result["cluster"] = _categorical(patch["cluster_repair"])
    for column in (
        "cosra_cell_type_id",
        "cell_type_level_1",
        "cell_type_level_2",
        "cell_type_level_3",
        "cell_type",
        "annotation_resolution",
        "annotation_confidence",
        "catalog_version",
        "repair_decision_hash",
    ):
        result[column] = _categorical(patch[column])
    result["annotation_method"] = pd.Categorical(["Leiden + Scanpy t-test + GPT"] * len(result))
    result["annotation_marker_method"] = pd.Categorical(["scanpy_t-test"] * len(result))
    return result


def h5ad_x_fingerprint(path: Path, chunk_items: int = 4_000_000) -> str:
    """Hash X values and sparse structure without materialising the matrix."""

    digest = hashlib.sha256()
    with h5py.File(path, "r") as handle:
        node = handle["X"]
        digest.update(str(node.attrs.get("encoding-type", "")).encode("utf-8"))
        digest.update(np.asarray(node.attrs.get("shape", ())).tobytes())
        datasets = [node] if isinstance(node, h5py.Dataset) else [node[key] for key in sorted(node.keys())]
        for dataset in datasets:
            digest.update(dataset.name.encode("utf-8"))
            digest.update(str(dataset.dtype).encode("utf-8"))
            digest.update(np.asarray(dataset.shape, dtype=np.int64).tobytes())
            if dataset.ndim == 0:
                digest.update(np.asarray(dataset[()]).tobytes())
                continue
            for start in range(0, dataset.shape[0], chunk_items):
                stop = min(dataset.shape[0], start + chunk_items)
                digest.update(np.asarray(dataset[start:stop]).tobytes())
    return digest.hexdigest()


def _write_csv_gzip_atomic(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    if partial.exists():
        partial.unlink()
    try:
        frame.to_csv(
            partial,
            index=False,
            encoding="utf-8",
            lineterminator="\n",
            compression={"method": "gzip", "compresslevel": 9, "mtime": 0},
        )
        os.replace(partial, path)
    finally:
        if partial.exists():
            partial.unlink()


def _copy_atomic(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".partial")
    if partial.exists():
        partial.unlink()
    try:
        shutil.copyfile(source, partial)
        os.replace(partial, target)
    finally:
        if partial.exists():
            partial.unlink()


def _render_confidence(
    umap: np.ndarray,
    confidence: np.ndarray,
    path: Path,
    config: CosraConfig,
) -> None:
    labels = sorted(np.unique(confidence))
    colors = {"Confirmed": "#2a9d8f", "Probable": "#e9c46a", "Unknown": "#8d99ae"}
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    for label in labels:
        rows = confidence == label
        ax.scatter(
            umap[rows, 0],
            umap[rows, 1],
            s=1.2,
            c=colors.get(label, "#8d99ae"),
            linewidths=0,
            alpha=0.75,
            rasterized=True,
            label=label,
        )
    ax.set_title("GPT annotation confidence")
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(frameon=False, markerscale=4, fontsize=7, bbox_to_anchor=(1.02, 1), loc="upper left")
    _save_figure(fig, path, config)


def _render_marker_ranking(markers: pd.DataFrame, path: Path, config: CosraConfig) -> None:
    top = markers.loc[markers["marker_rank"] <= 5].copy()
    top["cluster_order"] = pd.to_numeric(top["cluster"], errors="coerce")
    top = top.sort_values(["cluster_order", "marker_rank"])
    clusters = top["cluster"].astype(str).drop_duplicates().tolist()
    positions = {cluster: index for index, cluster in enumerate(clusters)}
    fig_height = max(3.4, min(9.5, 0.23 * len(clusters) + 1.8))
    fig, ax = plt.subplots(figsize=(7.2, fig_height))
    x = top["marker_rank"].to_numpy(dtype=float)
    y = top["cluster"].astype(str).map(positions).to_numpy(dtype=float)
    values = pd.to_numeric(top["log2fc_scanpy"], errors="coerce").fillna(0).to_numpy()
    scatter = ax.scatter(x, y, c=values, cmap="viridis", s=110, edgecolors="white", linewidths=0.3)
    for item in top.itertuples(index=False):
        symbol = str(item.gene_symbol or item.gene_id)
        ax.text(float(item.marker_rank), positions[str(item.cluster)], symbol, ha="center", va="center", fontsize=4.5)
    ax.set_xticks(range(1, 6), [f"Rank {rank}" for rank in range(1, 6)])
    ax.set_yticks(range(len(clusters)), clusters)
    ax.invert_yaxis()
    ax.set_xlabel("Scanpy t-test marker rank")
    ax.set_ylabel("Leiden cluster")
    ax.set_title("Top cluster markers")
    fig.colorbar(scatter, ax=ax, label="Scanpy log fold change", fraction=0.035, pad=0.02)
    _save_figure(fig, path, config)


def _render_composition(composition: pd.DataFrame, path: Path, config: CosraConfig) -> None:
    pivot = composition.pivot(index="sample_id", columns="cell_type", values="fraction").fillna(0)
    fig_width = max(6.0, min(10.0, 0.45 * len(pivot) + 4.5))
    fig, ax = plt.subplots(figsize=(fig_width, 4.8))
    bottom = np.zeros(len(pivot), dtype=float)
    cmap = plt.get_cmap("tab20")
    for index, cell_type in enumerate(pivot.columns):
        values = pivot[cell_type].to_numpy(dtype=float)
        ax.bar(pivot.index.astype(str), values, bottom=bottom, label=cell_type, color=cmap(index % 20))
        bottom += values
    ax.set_ylim(0, 1)
    ax.set_ylabel("Fraction of QC-pass cells")
    ax.set_xlabel("Sample")
    ax.set_title("Sample composition by selected cell type")
    ax.tick_params(axis="x", rotation=45, labelsize=6)
    ax.legend(frameon=False, fontsize=5.5, bbox_to_anchor=(1.02, 1), loc="upper left")
    _save_figure(fig, path, config)


def update_formal_annotation_figures(
    cohort_id: str,
    adata: ad.AnnData,
    patch: pd.DataFrame,
    repair_dir: Path,
    cohort_dir: Path,
    config: CosraConfig,
) -> dict[str, Any]:
    """Replace obsolete cluster/annotation panels with lightweight outputs."""

    figure_dir = cohort_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    repair_figures = repair_dir / "figures"
    copies = {
        "leiden-clusters.png": "06-leiden-clusters.png",
        "annotation-level-1.png": "09-cell-type-level-1.png",
        "annotation-level-2.png": "10-cell-type-level-2.png",
        "annotation-selected.png": "11-cell-type-selected-resolution.png",
        "cluster-sizes.png": "14-cluster-sizes.png",
    }
    for source_name, target_name in copies.items():
        source = repair_figures / source_name
        if not source.exists():
            raise FileNotFoundError(f"missing staged repair figure: {source}")
        _copy_atomic(source, figure_dir / target_name)

    umap = np.asarray(adata.obsm["X_umap"], dtype=np.float32)
    base = pd.DataFrame(
        {
            "cell_id": adata.obs_names.astype(str),
            "umap_1": umap[:, 0],
            "umap_2": umap[:, 1],
            "cluster": patch["cluster_repair"].astype(str).to_numpy(),
        }
    )
    sources = {
        "06-leiden-clusters.source.csv.gz": base,
        "09-cell-type-level-1.source.csv.gz": base.assign(
            cell_type_level_1=patch["cell_type_level_1"].astype(str).to_numpy()
        ),
        "10-cell-type-level-2.source.csv.gz": base.assign(
            cell_type_level_2=patch["cell_type_level_2"].astype(str).to_numpy()
        ),
        "11-cell-type-selected-resolution.source.csv.gz": base.assign(
            cell_type=patch["cell_type"].astype(str).to_numpy(),
            annotation_resolution=patch["annotation_resolution"].astype(str).to_numpy(),
        ),
        "12-annotation-confidence.source.csv.gz": base.assign(
            annotation_confidence=patch["annotation_confidence"].astype(str).to_numpy()
        ),
    }
    for name, frame in sources.items():
        _write_csv_gzip_atomic(frame, figure_dir / name)

    _render_confidence(
        umap,
        patch["annotation_confidence"].astype(str).to_numpy(),
        figure_dir / "12-annotation-confidence.png",
        config,
    )
    markers = pd.read_parquet(repair_dir / "markers_ttest_top100.parquet")
    _render_marker_ranking(markers, figure_dir / "13-ttest-marker-ranking.png", config)
    _copy_atomic(repair_dir / "markers_ttest_top20.csv.gz", figure_dir / "13-ttest-marker-ranking.source.csv.gz")

    summary = pd.read_csv(repair_dir / "cluster_summary.csv", dtype={"cluster": str})
    _write_csv_gzip_atomic(summary, figure_dir / "14-cluster-sizes.source.csv.gz")
    composition = (
        pd.DataFrame(
            {
                "sample_id": adata.obs["sample_id"].astype(str).to_numpy(),
                "cell_type": patch["cell_type"].astype(str).to_numpy(),
            }
        )
        .groupby(["sample_id", "cell_type"], observed=True)
        .size()
        .reset_index(name="n_cells")
    )
    composition["fraction"] = composition["n_cells"] / composition.groupby("sample_id")["n_cells"].transform("sum")
    _write_csv_gzip_atomic(composition, figure_dir / "15-sample-by-type-composition.source.csv.gz")
    _render_composition(composition, figure_dir / "15-sample-by-type-composition.png", config)

    for name in OBSOLETE_FIGURE_NAMES:
        target = figure_dir / name
        if target.exists():
            safe_remove_generated(target, config.paths.output_dir)

    entries = []
    for number, figure, source in (
        ("01", "01-qc-distributions.png", "01-qc-distributions.source.csv.gz"),
        ("02", "02-retention-reasons.png", "02-retention-reasons.source.csv.gz"),
        ("03", "03-doublet-diagnostics.png", "03-doublet-diagnostics.source.csv.gz"),
        ("04", "04-integration-comparison.png", "04-integration-comparison.source.csv.gz"),
        ("05", "05-integration-metrics.png", "05-integration-metrics.source.csv.gz"),
        ("06", "06-leiden-clusters.png", "06-leiden-clusters.source.csv.gz"),
        ("07", "07-umap-by-sample.png", "07-umap-by-sample.source.csv.gz"),
        ("08", "08-biological-covariates.png", "08-biological-covariates.source.csv.gz"),
        ("09", "09-cell-type-level-1.png", "09-cell-type-level-1.source.csv.gz"),
        ("10", "10-cell-type-level-2.png", "10-cell-type-level-2.source.csv.gz"),
        ("11", "11-cell-type-selected-resolution.png", "11-cell-type-selected-resolution.source.csv.gz"),
        ("12", "12-annotation-confidence.png", "12-annotation-confidence.source.csv.gz"),
        ("13", "13-ttest-marker-ranking.png", "13-ttest-marker-ranking.source.csv.gz"),
        ("14", "14-cluster-sizes.png", "14-cluster-sizes.source.csv.gz"),
        ("15", "15-sample-by-type-composition.png", "15-sample-by-type-composition.source.csv.gz"),
    ):
        if not (figure_dir / figure).exists() or not (figure_dir / source).exists():
            raise FileNotFoundError(f"formal figure pair is incomplete: {figure} / {source}")
        entries.append({"slot": number, "figure": figure, "source": source, "status": "complete"})
    manifest = {
        "schema_version": 2,
        "created_at": utc_now(),
        "cohort_id": cohort_id,
        "figure_dpi": config.output.figure_dpi,
        "language": "English",
        "annotation_method": "Leiden + Scanpy t-test + GPT",
        "n_figures": len(entries),
        "figures": entries,
    }
    write_json_atomic(figure_dir / "figure_manifest.json", manifest)
    return manifest


def _validate_formal_h5ad(
    path: Path,
    patch: pd.DataFrame,
    *,
    expected_shape: tuple[int, int],
    expected_var_names: pd.Index,
    expected_obsm_shapes: dict[str, tuple[int, ...]],
    expected_obsp_shapes: dict[str, tuple[int, ...]],
    expected_x_fingerprint: str,
) -> dict[str, Any]:
    backed = ad.read_h5ad(path, backed="r")
    try:
        if tuple(backed.shape) != expected_shape:
            raise ValueError(f"formal H5AD shape changed: {backed.shape} != {expected_shape}")
        if not backed.obs_names.equals(patch.index):
            raise ValueError("formal H5AD obs index does not match annotation patch")
        if not backed.var_names.equals(expected_var_names):
            raise ValueError("formal H5AD var index changed")
        if backed.raw is not None:
            raise ValueError("formal H5AD unexpectedly contains .raw")
        missing_columns = sorted(set(FORMAL_ANNOTATION_COLUMNS) - set(backed.obs.columns))
        if missing_columns:
            raise ValueError(f"formal H5AD missing annotation columns: {missing_columns}")
        stale_columns = sorted(
            (set(LEGACY_ANNOTATION_COLUMNS) - set(FORMAL_ANNOTATION_COLUMNS))
            & set(backed.obs.columns)
        )
        if stale_columns:
            raise ValueError(f"formal H5AD retains legacy annotation columns: {stale_columns}")
        if not backed.obs["cluster"].astype(str).equals(patch["cluster_repair"].astype(str)):
            raise ValueError("formal H5AD cluster values differ from patch")
        for column in (
            "cosra_cell_type_id",
            "cell_type_level_1",
            "cell_type_level_2",
            "cell_type_level_3",
            "cell_type",
            "annotation_resolution",
            "annotation_confidence",
            "catalog_version",
            "repair_decision_hash",
        ):
            if not backed.obs[column].astype(str).equals(patch[column].astype(str)):
                raise ValueError(f"formal H5AD {column} differs from patch")
        obsm_shapes = {key: tuple(backed.obsm[key].shape) for key in backed.obsm.keys()}
        obsp_shapes = {key: tuple(backed.obsp[key].shape) for key in backed.obsp.keys()}
        if obsm_shapes != expected_obsm_shapes or obsp_shapes != expected_obsp_shapes:
            raise ValueError("formal H5AD graph or embedding shapes changed")
        x_dtype = str(backed.X.dtype)
    finally:
        backed.file.close()
    current_x_fingerprint = h5ad_x_fingerprint(path)
    if current_x_fingerprint != expected_x_fingerprint:
        raise ValueError("formal H5AD X fingerprint changed during annotation-only rewrite")
    with h5py.File(path, "r") as handle:
        layers = list(handle["layers"].keys())
    if layers:
        raise ValueError(f"formal H5AD unexpectedly contains layers: {layers}")
    return {
        "shape": list(expected_shape),
        "x_dtype": x_dtype,
        "x_fingerprint": current_x_fingerprint,
        "obsm_shapes": {key: list(value) for key, value in expected_obsm_shapes.items()},
        "obsp_shapes": {key: list(value) for key, value in expected_obsp_shapes.items()},
        "layers": layers,
        "has_raw": False,
    }


def _finalize_commit_manifests(
    config: CosraConfig,
    catalog: Catalog,
    cohort_dir: Path,
    repair_dir: Path,
    repair_manifest: dict[str, Any],
    validation: dict[str, Any],
    pre_commit_sha256: str,
) -> dict[str, Any]:
    cohort_id = cohort_dir.name
    h5ad_path = _cohort_h5ad(cohort_dir)
    post_hash = sha256_file(h5ad_path)
    decision_hash = str(repair_manifest["annotation_decision_hash"])
    formal = {
        "schema_version": 1,
        "committed_at": utc_now(),
        "cohort_id": cohort_id,
        "pre_commit_h5ad_sha256": pre_commit_sha256,
        "post_commit_h5ad_sha256": post_hash,
        "post_commit_h5ad_size_bytes": h5ad_path.stat().st_size,
        "annotation_decision_hash": decision_hash,
        "marker_manifest_hash": repair_manifest["marker_manifest_hash"],
        "catalog_version": catalog.version,
        "catalog_hash": catalog.digest,
        "config_hash": config.digest,
        "old_annotation_values_removed": True,
        "source_annotation_preserved_as_audit_only": True,
        "validation": validation,
    }
    write_json_atomic(repair_dir / "formal_commit.json", formal)

    cohort_manifest_path = next(cohort_dir.glob("*.manifest.json"))
    cohort_manifest = json.loads(cohort_manifest_path.read_text(encoding="utf-8"))
    cohort_manifest.setdefault("pre_lightweight_annotation", {})
    cohort_manifest["pre_lightweight_annotation"].update(
        {
            "h5ad_sha256": pre_commit_sha256,
            "catalog_version": cohort_manifest.get("catalog_version", ""),
            "catalog_hash": cohort_manifest.get("catalog_hash", ""),
            "config_hash": cohort_manifest.get("config_hash", ""),
        }
    )
    patch = pd.read_parquet(repair_dir / "annotation_patch.parquet")
    cohort_manifest.update(
        {
            "updated_at": utc_now(),
            "h5ad_sha256": post_hash,
            "h5ad_size_bytes": h5ad_path.stat().st_size,
            "n_clusters": int(patch["cluster_repair"].astype(str).nunique()),
            "n_cell_types": int(patch["cell_type"].astype(str).nunique()),
            "config_hash": config.digest,
            "catalog_version": catalog.version,
            "catalog_hash": catalog.digest,
            "annotation_method": "Leiden + Scanpy t-test + GPT",
            "annotation_decision_hash": decision_hash,
            "marker_manifest_hash": repair_manifest["marker_manifest_hash"],
            "old_annotation_values_removed": True,
        }
    )
    write_json_atomic(cohort_manifest_path, cohort_manifest)

    repair_manifest["status"] = "committed"
    repair_manifest["formal_commit"] = str((repair_dir / "formal_commit.json").resolve())
    repair_manifest["formal_h5ad_sha256"] = post_hash
    repair_manifest["updated_at"] = utc_now()
    write_json_atomic(repair_dir / "repair_manifest.json", repair_manifest)
    return formal


def commit_annotation_patch(
    config: CosraConfig,
    catalog: Catalog,
    cohort_query: str,
) -> dict[str, Any]:
    """Atomically replace a cohort H5AD's previous annotation with its patch."""

    assert_resource_budget(
        config.paths.output_dir,
        config.resources.persistent_hard_stop_gb,
        config.resources.minimum_free_disk_gb,
        config.resources.persistent_warning_gb,
    )
    cohort_dir = resolve_cohort_dir(config, cohort_query)
    cohort_id = cohort_dir.name
    repair_dir = config.paths.output_dir / "repair" / cohort_id
    repair_manifest_path = repair_dir / "repair_manifest.json"
    repair_manifest = json.loads(repair_manifest_path.read_text(encoding="utf-8"))
    if repair_manifest.get("catalog_version") != catalog.version or repair_manifest.get("catalog_hash") != catalog.digest:
        raise ValueError("repair manifest uses a stale cell-type vocabulary")
    if repair_manifest.get("status") == "committed":
        formal = json.loads((repair_dir / "formal_commit.json").read_text(encoding="utf-8"))
        current_hash = sha256_file(_cohort_h5ad(cohort_dir))
        if current_hash != formal.get("post_commit_h5ad_sha256"):
            raise ValueError("committed H5AD hash differs from formal commit manifest")
        return formal | {"reused": True}
    if repair_manifest.get("status") != "annotated":
        raise ValueError(f"repair must be annotated before formal commit: {repair_manifest.get('status')}")

    qa = json.loads((repair_dir / "annotation_qa.json").read_text(encoding="utf-8"))
    if not qa.get("one_label_per_cluster") or qa.get("ambiguous_count") != 0 or qa.get("known_age_conflicts") != 0:
        raise ValueError("annotation QA does not permit formal commit")
    if float(qa.get("unknown_fraction", 1.0)) > 0.05:
        raise ValueError("annotation QA has more than 5% Unknown cells")
    patch = pd.read_parquet(repair_dir / "annotation_patch.parquet")
    h5ad_path = _cohort_h5ad(cohort_dir)
    current_hash = sha256_file(h5ad_path)
    expected_pre_hash = str(repair_manifest["source"]["h5ad_sha256"])
    if current_hash != expected_pre_hash:
        raise ValueError("formal H5AD changed since marker export; rerun repair before commit")

    partial = h5ad_path.with_name(h5ad_path.stem + ".repair.partial.h5ad")
    if partial.exists():
        safe_remove_generated(partial, config.paths.output_dir)
    resource_path = repair_dir / "formal_commit_resource_usage.json"
    try:
        with ResourceMonitor(
            resource_path,
            config.paths.output_dir,
            max_ram_gb=config.repair.max_ram_gb,
            max_gpu_gb=0.0,
        ):
            adata = ad.read_h5ad(h5ad_path)
            if not patch.index.equals(adata.obs_names):
                patch = patch.reindex(adata.obs_names)
                if patch.isna().any().any():
                    raise ValueError("annotation patch cannot align to H5AD before commit")
            expected_shape = tuple(adata.shape)
            expected_var_names = adata.var_names.copy()
            expected_obsm_shapes = {key: tuple(value.shape) for key, value in adata.obsm.items()}
            expected_obsp_shapes = {key: tuple(value.shape) for key, value in adata.obsp.items()}
            x_fingerprint = h5ad_x_fingerprint(h5ad_path)
            old_cosra = dict(adata.uns.get("cosra", {}))
            if old_cosra.get("config_hash") and "preprocessing_config_hash" not in old_cosra:
                old_cosra["preprocessing_config_hash"] = old_cosra["config_hash"]
            old_cosra.update(
                {
                    "schema_version": 2,
                    "annotation_method": "Leiden + Scanpy t-test + GPT",
                    "annotation_marker_method": "scanpy_t-test",
                    "annotation_decision_hash": repair_manifest["annotation_decision_hash"],
                    "marker_manifest_hash": repair_manifest["marker_manifest_hash"],
                    "catalog_version": catalog.version,
                    "catalog_hash": catalog.digest,
                    "config_hash": config.digest,
                    "old_annotation_values_removed": True,
                    "source_cell_type_audit_only": True,
                    "formal_commit_created_at": utc_now(),
                }
            )
            adata.obs = build_formal_obs(adata.obs, patch)
            adata.uns["cosra"] = old_cosra
            adata.write_h5ad(partial, compression="gzip", compression_opts=4)
            validation = _validate_formal_h5ad(
                partial,
                patch,
                expected_shape=expected_shape,
                expected_var_names=expected_var_names,
                expected_obsm_shapes=expected_obsm_shapes,
                expected_obsp_shapes=expected_obsp_shapes,
                expected_x_fingerprint=x_fingerprint,
            )
            update_formal_annotation_figures(
                cohort_id, adata, patch, repair_dir, cohort_dir, config
            )
            del adata
        os.replace(partial, h5ad_path)
    finally:
        if partial.exists():
            safe_remove_generated(partial, config.paths.output_dir)

    # Reopen the promoted file before updating either authoritative manifest.
    validation = _validate_formal_h5ad(
        h5ad_path,
        patch,
        expected_shape=expected_shape,
        expected_var_names=expected_var_names,
        expected_obsm_shapes=expected_obsm_shapes,
        expected_obsp_shapes=expected_obsp_shapes,
        expected_x_fingerprint=x_fingerprint,
    )
    return _finalize_commit_manifests(
        config,
        catalog,
        cohort_dir,
        repair_dir,
        repair_manifest,
        validation,
        current_hash,
    )


def audit_committed_repairs(config: CosraConfig, catalog: Catalog) -> dict[str, Any]:
    cohort_dirs = sorted(path for path in (config.paths.output_dir / "cohorts").iterdir() if path.is_dir())
    rows: list[dict[str, Any]] = []
    for cohort_dir in cohort_dirs:
        repair_dir = config.paths.output_dir / "repair" / cohort_dir.name
        manifest_path = repair_dir / "repair_manifest.json"
        if not manifest_path.exists():
            rows.append({"cohort_id": cohort_dir.name, "status": "missing_repair"})
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        row = {
            "cohort_id": cohort_dir.name,
            "status": manifest.get("status"),
            "catalog_version": manifest.get("catalog_version"),
            "catalog_hash": manifest.get("catalog_hash"),
            "config_hash": manifest.get("config_hash"),
            "h5ad_hash_matches": False,
        }
        if manifest.get("status") == "committed" and (repair_dir / "formal_commit.json").exists():
            formal = json.loads((repair_dir / "formal_commit.json").read_text(encoding="utf-8"))
            row["h5ad_hash_matches"] = sha256_file(_cohort_h5ad(cohort_dir)) == formal.get("post_commit_h5ad_sha256")
        rows.append(row)
    valid = bool(rows) and all(
        row["status"] == "committed"
        and row["catalog_version"] == catalog.version
        and row["catalog_hash"] == catalog.digest
        and row["config_hash"] == config.digest
        and row["h5ad_hash_matches"]
        for row in rows
    )
    return {"valid": valid, "n_cohorts": len(rows), "rows": rows}


def cleanup_legacy_annotation_artifacts(config: CosraConfig, catalog: Catalog) -> dict[str, Any]:
    """Remove only superseded v1 annotation evidence after 15/15 commit."""

    audit = audit_committed_repairs(config, catalog)
    if not audit["valid"] or audit["n_cohorts"] != 15:
        raise RuntimeError("legacy annotation cleanup requires 15/15 verified formal commits")
    targets: list[Path] = []
    cohort_root = config.paths.output_dir / "cohorts"
    for cohort_dir in sorted(path for path in cohort_root.iterdir() if path.is_dir()):
        evidence = cohort_dir / "evidence"
        for name in (
            "markers_cell_level.parquet",
            "markers_pseudobulk.parquet",
            "annotation_evidence.json",
            "anchor_evidence.parquet",
            "signature_scores.parquet",
            "clustering_candidates.parquet",
            "clustering_evidence.json",
            "lineage_clustering_evidence.json",
        ):
            path = evidence / name
            if path.exists():
                targets.append(path)
        lineage_dir = evidence / "lineage_clustering"
        if lineage_dir.exists():
            targets.extend(path for path in lineage_dir.rglob("*") if path.is_file())
    review_root = config.paths.output_dir / "reviews"
    if review_root.exists():
        for pattern in ("*.annotation.*", "*.clustering.*", "*annotation_review.md"):
            targets.extend(path for path in review_root.glob(pattern) if path.is_file())
    targets = sorted(set(targets))
    new_records = [
        {
            "path": str(path.resolve()),
            "relative_path": str(path.resolve().relative_to(config.paths.output_dir.resolve())),
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in targets
    ]
    cleanup_manifest_path = config.paths.output_dir / "repair" / "legacy_annotation_cleanup.json"
    previous = (
        json.loads(cleanup_manifest_path.read_text(encoding="utf-8"))
        if cleanup_manifest_path.exists()
        else {}
    )
    records_by_path = {
        str(item["relative_path"]): item for item in previous.get("targets", [])
    }
    records_by_path.update({str(item["relative_path"]): item for item in new_records})
    records = [records_by_path[key] for key in sorted(records_by_path)]
    cleanup_runs = list(previous.get("cleanup_runs", []))
    cleanup_runs.append(
        {
            "started_at": utc_now(),
            "new_targets": len(new_records),
            "new_bytes": int(sum(item["size_bytes"] for item in new_records)),
        }
    )
    planned = {
        "schema_version": 2,
        "started_at": previous.get("started_at", utc_now()),
        "status": "deleting",
        "catalog_version": catalog.version,
        "catalog_hash": catalog.digest,
        "n_targets": len(records),
        "total_bytes": int(sum(item["size_bytes"] for item in records)),
        "targets": records,
        "cleanup_runs": cleanup_runs,
    }
    write_json_atomic(cleanup_manifest_path, planned)
    for path in targets:
        safe_remove_generated(path, config.paths.output_dir)
    for cohort_dir in sorted(path for path in cohort_root.iterdir() if path.is_dir()):
        evidence = cohort_dir / "evidence"
        lineage_dir = evidence / "lineage_clustering"
        if lineage_dir.exists() and not any(lineage_dir.iterdir()):
            lineage_dir.rmdir()
        if evidence.exists() and not any(evidence.iterdir()):
            evidence.rmdir()
    planned["status"] = "completed"
    planned["completed_at"] = utc_now()
    planned["remaining_targets"] = [item["relative_path"] for item in records if (config.paths.output_dir / item["relative_path"]).exists()]
    write_json_atomic(cleanup_manifest_path, planned)
    if planned["remaining_targets"]:
        raise RuntimeError("some legacy annotation targets remain after cleanup")
    return planned
