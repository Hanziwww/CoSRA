"""Hierarchical Leiden subclustering beneath atlas coarse L2 branches."""

from __future__ import annotations

import gc
import json
import re
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd

from .atlas_graph import _write_parquet_atomic
from .atlas_prepare import atlas_root, load_prepared_obs
from .catalog import load_cell_type_vocabulary
from .config import CosraConfig
from .utils import atomic_output, sha256_file, utc_now, write_json_atomic


FINE_SUBCLUSTER_SCHEMA_VERSION = 1
FINE_LEIDEN_RESOLUTION = 0.1


def _branch_slug(label: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")


def build_fine_subclusters(
    config: CosraConfig,
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Run default Scanpy Leiden independently inside each branched L2 node."""

    import scanpy as sc

    root = atlas_root(config)
    output_path = root / "atlas_fine_subclusters.parquet"
    summary_path = root / "atlas_fine_subcluster_summary.csv"
    manifest_path = root / "atlas_fine_subcluster_manifest.json"
    if output_path.exists() and summary_path.exists() and manifest_path.exists() and not force:
        return json.loads(manifest_path.read_text(encoding="utf-8")) | {"reused": True}

    obs = load_prepared_obs(config)
    clusters = pd.read_parquet(root / "atlas_clusters.parquet").reindex(obs.index)
    if clusters["atlas_cluster"].isna().any():
        raise ValueError("atlas clusters are not aligned to prepared obs")
    decision_path = root / "atlas_cluster_annotation_onepass.decision.json"
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    assignments = pd.DataFrame(decision["assignments"])
    assignments["cluster"] = assignments["cluster"].astype(str)
    cluster_to_l2 = assignments.set_index("cluster")["l2"].astype(str)
    coarse_l2 = clusters["atlas_cluster"].astype(str).map(cluster_to_l2)
    if coarse_l2.isna().any():
        raise ValueError("coarse decision does not cover every atlas cluster")

    catalog = load_cell_type_vocabulary(config.paths.catalog_dir).cell_types
    active_children = (
        catalog.loc[
            catalog["status"].eq("active")
            & catalog["annotation_level"].eq("L3")
        ]
        .groupby("level_2")
        .size()
    )
    represented_l2 = set(coarse_l2.astype(str).unique())
    branched_l2 = {
        str(label)
        for label, n_children in active_children.items()
        if str(label) in represented_l2 and int(n_children) > 1
    }
    selected_batch_key = json.loads(
        (root / "final_export_manifest.json").read_text(encoding="utf-8")
    )["selected_batch_key"]
    latent_path = root / f"X_scanvi_{selected_batch_key}_seed{config.atlas.seeds[0]}.npy"
    latent = np.load(latent_path, mmap_mode="r")
    if latent.shape != (len(obs), config.atlas.latent_dimensions):
        raise ValueError(f"unexpected scANVI latent shape: {latent.shape}")

    result = pd.DataFrame(
        {
            "coarse_l2": coarse_l2.astype(str),
            "coarse_cluster": clusters["atlas_cluster"].astype(str),
            "local_leiden": "0",
            "fine_subcluster": "",
            "subclustering_method": "single_catalog_leaf",
        },
        index=obs.index,
    )
    branch_records: list[dict[str, Any]] = []
    for l2 in sorted(coarse_l2.unique()):
        rows = np.flatnonzero(coarse_l2.to_numpy() == l2)
        slug = _branch_slug(str(l2))
        if l2 not in branched_l2:
            result.iloc[rows, result.columns.get_loc("fine_subcluster")] = f"{slug}::0"
            branch_records.append(
                {
                    "coarse_l2": str(l2),
                    "n_cells": int(len(rows)),
                    "active_l3_children": int(active_children.get(l2, 0)),
                    "subclustering_method": "single_catalog_leaf",
                    "n_fine_subclusters": 1,
                }
            )
            continue

        branch_obs = pd.DataFrame(index=obs.index[rows].astype(str))
        branch = ad.AnnData(obs=branch_obs)
        branch.obsm["X_scanvi"] = np.asarray(latent[rows], dtype=np.float32)
        # Keep Scanpy's default 15-neighbor graph.  A conservative local
        # resolution avoids turning cohort/state structure into hundreds of
        # purported biological cell types.
        sc.pp.neighbors(branch, use_rep="X_scanvi")
        sc.tl.leiden(
            branch,
            resolution=FINE_LEIDEN_RESOLUTION,
            random_state=0,
            flavor="igraph",
            n_iterations=2,
            directed=False,
        )
        labels = branch.obs["leiden"].astype(str).to_numpy()
        result.iloc[rows, result.columns.get_loc("local_leiden")] = labels
        result.iloc[rows, result.columns.get_loc("fine_subcluster")] = np.asarray(
            [f"{slug}::{label}" for label in labels],
            dtype=object,
        )
        result.iloc[rows, result.columns.get_loc("subclustering_method")] = "scanpy_default_leiden"
        branch_records.append(
            {
                "coarse_l2": str(l2),
                "n_cells": int(len(rows)),
                "active_l3_children": int(active_children.get(l2, 0)),
                "subclustering_method": "scanpy_default_leiden",
                "n_fine_subclusters": int(pd.Series(labels).nunique()),
            }
        )
        del branch
        gc.collect()

    if result["fine_subcluster"].eq("").any():
        raise ValueError("fine subclustering left unassigned cells")
    _write_parquet_atomic(output_path, result, index=True)
    summary = (
        result.reset_index(names="cell_id")
        .groupby(
            ["coarse_l2", "fine_subcluster", "local_leiden", "subclustering_method"],
            observed=True,
        )
        .agg(
            n_cells=("cell_id", "size"),
            n_coarse_clusters=("coarse_cluster", "nunique"),
        )
        .reset_index()
    )
    with atomic_output(summary_path) as partial:
        summary.to_csv(partial, index=False, encoding="utf-8", lineterminator="\n")
    report = {
        "schema_version": FINE_SUBCLUSTER_SCHEMA_VERSION,
        "created_at": utc_now(),
        "method": "hierarchical_scanpy_leiden_on_scanvi_latent",
        "scanpy_defaults": {
            "n_neighbors": 15,
            "neighbor_method": "umap",
            "leiden_resolution": FINE_LEIDEN_RESOLUTION,
            "random_state": 0,
            "leiden_flavor": "igraph",
            "n_iterations": 2,
        },
        "n_cells": int(len(result)),
        "n_coarse_l2": int(result["coarse_l2"].nunique()),
        "n_branched_l2": len(branched_l2),
        "n_fine_subclusters": int(result["fine_subcluster"].nunique()),
        "branches": branch_records,
        "coarse_decision_sha256": sha256_file(decision_path),
        "latent_path": str(latent_path.resolve()),
        "latent_sha256": sha256_file(latent_path),
        "output_path": str(output_path.resolve()),
        "output_sha256": sha256_file(output_path),
        "summary_path": str(summary_path.resolve()),
        "summary_sha256": sha256_file(summary_path),
        "graphs_persisted": False,
        "reused": False,
    }
    write_json_atomic(manifest_path, report)
    return report
