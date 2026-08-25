"""Closed-vocabulary annotation application and compact cohort export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd

from .analysis import _write_h5ad_atomic, chosen_representation
from .catalog import Catalog, validate_annotation_decision
from .config import CosraConfig
from .utils import atomic_output, sha256_file, utc_now, write_json_atomic


def apply_annotations(
    adata: ad.AnnData,
    catalog: Catalog,
    decision: dict[str, Any],
) -> ad.AnnData:
    validate_annotation_decision(catalog, decision)
    lookup = catalog.cell_types.set_index("cosra_id")
    labels = {str(key): value for key, value in decision["labels"].items()}
    clusters = adata.obs["cluster"].astype(str)
    missing = sorted(set(clusters.unique()) - set(labels))
    extra = sorted(set(labels) - set(clusters.unique()))
    if missing or extra:
        raise ValueError(f"annotation cluster mismatch; missing={missing}, extra={extra}")

    output = {
        "cosra_cell_type_id": [],
        "cell_type_level_1": [],
        "cell_type_level_2": [],
        "cell_type_level_3": [],
        "cell_type": [],
        "cell_state": [],
        "annotation_confidence": [],
    }
    for cluster in clusters:
        payload = labels[cluster]
        cosra_id = str(payload.get("cosra_id", ""))
        confidence = str(payload["confidence"])
        if cosra_id:
            row = lookup.loc[cosra_id]
            output["cosra_cell_type_id"].append(cosra_id)
            output["cell_type_level_1"].append(row["level_1"])
            output["cell_type_level_2"].append(row["level_2"])
            output["cell_type_level_3"].append(row["level_3"])
            output["cell_type"].append(row["display_name"])
        else:
            output["cosra_cell_type_id"].append("")
            output["cell_type_level_1"].append(confidence)
            output["cell_type_level_2"].append(confidence)
            output["cell_type_level_3"].append(confidence)
            output["cell_type"].append(confidence)
        output["cell_state"].append(str(payload.get("state", "Unassigned")))
        output["annotation_confidence"].append(confidence)
    for column, values in output.items():
        adata.obs[column] = pd.Categorical(values)
    adata.obs["catalog_version"] = catalog.version
    return adata


def compact_for_export(
    adata: ad.AnnData,
    integration_choice: str,
    config: CosraConfig,
    catalog: Catalog,
    decision: dict[str, Any],
) -> ad.AnnData:
    adata = adata.copy()
    adata.X = adata.X.astype(np.int32)
    adata.raw = None
    for layer in [key for key in adata.layers.keys() if key is not None]:
        del adata.layers[layer]
    selected_rep = chosen_representation(integration_choice)
    keep_obsm = {"X_pca", "X_umap", "X_chosen"}
    if integration_choice != "baseline" and selected_rep in adata.obsm:
        adata.obsm["X_integrated"] = np.asarray(adata.obsm[selected_rep], dtype=np.float32)
        keep_obsm.add("X_integrated")
    for key in list(adata.obsm.keys()):
        if key not in keep_obsm:
            del adata.obsm[key]
    for key in list(adata.obsp.keys()):
        if key not in {"connectivities", "distances"}:
            del adata.obsp[key]
    adata.uns.clear()
    adata.uns["cosra"] = {
        "schema_version": 1,
        "config_hash": config.digest,
        "catalog_version": catalog.version,
        "catalog_hash": catalog.digest,
        "count_layer": "X/Unique",
        "normalised_expression_persisted": False,
        "integration_choice": integration_choice,
        "source_cell_type_audit_only": True,
        "annotation_decision_hash": decision.get("decision_hash", ""),
        "created_at": utc_now(),
    }
    return adata


def export_cohort(
    adata: ad.AnnData,
    cohort_id: str,
    integration_choice: str,
    catalog: Catalog,
    decision: dict[str, Any],
    config: CosraConfig,
    output_dir: Path,
) -> tuple[Path, dict[str, Any]]:
    annotated = apply_annotations(adata, catalog, decision)
    compact = compact_for_export(annotated, integration_choice, config, catalog, decision)
    output_dir.mkdir(parents=True, exist_ok=True)
    h5ad_path = output_dir / f"{cohort_id}.annotated.h5ad"
    _write_h5ad_atomic(compact, h5ad_path, config)
    cell_index_path = output_dir / f"{cohort_id}.cell_index.csv.gz"
    columns = [
        "sample_id",
        "source_cell_id",
        "cluster",
        "cosra_cell_type_id",
        "cell_type_level_1",
        "cell_type_level_2",
        "cell_type_level_3",
        "cell_type",
        "cell_state",
        "annotation_confidence",
        "catalog_version",
    ]
    with atomic_output(cell_index_path) as partial:
        compact.obs[columns].to_csv(partial, compression="gzip", encoding="utf-8")
    manifest = {
        "schema_version": 1,
        "created_at": utc_now(),
        "cohort_id": cohort_id,
        "h5ad_path": str(h5ad_path.resolve()),
        "h5ad_sha256": sha256_file(h5ad_path),
        "h5ad_size_bytes": h5ad_path.stat().st_size,
        "n_cells": int(compact.n_obs),
        "n_genes": int(compact.n_vars),
        "n_clusters": int(compact.obs["cluster"].nunique()),
        "n_cell_types": int(compact.obs["cell_type"].nunique()),
        "x_dtype": str(compact.X.dtype),
        "has_raw": compact.raw is not None,
        "layers": [key for key in compact.layers.keys() if key is not None],
        "obsm": list(compact.obsm.keys()),
        "obsp": list(compact.obsp.keys()),
        "config_hash": config.digest,
        "catalog_version": catalog.version,
        "catalog_hash": catalog.digest,
    }
    write_json_atomic(output_dir / f"{cohort_id}.manifest.json", manifest)
    return h5ad_path, manifest
