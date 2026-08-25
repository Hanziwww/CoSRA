"""Low-memory within-lineage marker ranking for fine atlas annotation."""

from __future__ import annotations

import gc
import json
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd

from .atlas_graph import _read_global_rows, _stratified_rows, _write_parquet_atomic
from .atlas_prepare import atlas_root, load_prepared_obs
from .catalog import load_cell_type_vocabulary
from .config import CosraConfig
from .utils import atomic_output, sha256_file, utc_now, write_json_atomic


SIBLING_MARKER_SCHEMA_VERSION = 1


def l2_with_sibling_branches(
    assignments: pd.DataFrame,
    catalog: pd.DataFrame,
) -> set[str]:
    """Return represented L2 nodes with multiple legal active L3 children."""

    active_children = (
        catalog.loc[
            catalog["status"].eq("active")
            & catalog["annotation_level"].eq("L3")
        ]
        .groupby("level_2")
        .size()
    )
    represented = assignments.groupby("l2").size()
    return {
        str(label)
        for label, n_clusters in represented.items()
        if int(n_clusters) > 1 and int(active_children.get(label, 0)) > 1
    }


def rank_sibling_markers(
    config: CosraConfig,
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Rank each cluster against other clusters on the same coarse L2 branch."""

    import scanpy as sc

    root = atlas_root(config)
    output_path = root / "atlas_cluster_markers_sibling_top100.parquet"
    sampling_path = root / "atlas_sibling_marker_sampling.csv"
    manifest_path = root / "atlas_sibling_marker_manifest.json"
    if output_path.exists() and sampling_path.exists() and manifest_path.exists() and not force:
        return json.loads(manifest_path.read_text(encoding="utf-8")) | {"reused": True}

    input_manifest_path = root / "input_manifest.json"
    input_manifest = json.loads(input_manifest_path.read_text(encoding="utf-8"))
    obs = load_prepared_obs(config)
    clusters = pd.read_parquet(root / "atlas_clusters.parquet").reindex(obs.index)
    if clusters["atlas_cluster"].isna().any():
        raise ValueError("atlas clusters are not aligned to prepared obs")
    decision_path = root / "atlas_cluster_annotation_onepass.decision.json"
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    assignments = pd.DataFrame(decision["assignments"])
    assignments["cluster"] = assignments["cluster"].astype(str)
    if assignments["cluster"].duplicated().any():
        raise ValueError("coarse decision contains duplicate cluster identifiers")
    cluster_to_l2 = assignments.set_index("cluster")["l2"].astype(str)

    catalog = load_cell_type_vocabulary(config.paths.catalog_dir).cell_types
    eligible_l2 = l2_with_sibling_branches(assignments, catalog)
    sampling = obs[["sample_id", "cohort_id"]].copy()
    sampling["atlas_cluster"] = clusters["atlas_cluster"].astype(str)
    sampling["coarse_l2"] = sampling["atlas_cluster"].map(cluster_to_l2)
    if sampling["coarse_l2"].isna().any():
        raise ValueError("coarse L2 decision does not cover every atlas cluster")
    sampling["_global_row"] = np.arange(len(sampling), dtype=np.int64)

    results: list[pd.DataFrame] = []
    sampling_records: list[dict[str, Any]] = []
    cluster_order = sorted(assignments["cluster"].unique(), key=int)
    ordinal = 0
    for cluster in cluster_order:
        l2 = str(cluster_to_l2.loc[cluster])
        if l2 not in eligible_l2:
            continue
        branch = sampling.loc[sampling["coarse_l2"].eq(l2)]
        target = branch.loc[branch["atlas_cluster"].eq(cluster)]
        comparator = branch.loc[branch["atlas_cluster"].ne(cluster)]
        if target.empty or comparator.empty:
            continue
        target_rows = _stratified_rows(
            target,
            maximum=config.atlas.marker_cells_per_cluster,
            columns=["sample_id"],
            seed=config.random_seed + 20_000 + ordinal,
        )
        comparator_rows = _stratified_rows(
            comparator,
            maximum=config.atlas.marker_cells_per_cluster,
            columns=["atlas_cluster", "sample_id"],
            seed=config.random_seed + 30_000 + ordinal,
        )
        rows = np.concatenate([target_rows, comparator_rows])
        matrix, var = _read_global_rows(input_manifest, obs, rows)
        marker_obs = pd.DataFrame(
            {
                "group": pd.Categorical(
                    ["target"] * len(target_rows) + ["sibling"] * len(comparator_rows),
                    categories=["sibling", "target"],
                )
            },
            index=[f"fine-marker-{index}" for index in range(len(rows))],
        )
        marker_data = ad.AnnData(X=matrix.astype(np.float32), obs=marker_obs, var=var)
        sc.pp.normalize_total(marker_data, target_sum=config.atlas.target_sum)
        sc.pp.log1p(marker_data)
        sc.tl.rank_genes_groups(
            marker_data,
            groupby="group",
            groups=["target"],
            reference="sibling",
            method=config.atlas.marker_method,
            n_genes=config.atlas.marker_n_genes,
            use_raw=False,
            pts=True,
            tie_correct=False,
        )
        ranked = sc.get.rank_genes_groups_df(marker_data, group="target")
        ranked = ranked.head(config.atlas.marker_n_genes).copy()
        symbol = var.get(
            "gene_symbol",
            var.get("gene_symbols", pd.Series("", index=var.index)),
        )
        ranked.insert(0, "rank", np.arange(1, len(ranked) + 1, dtype=np.int16))
        ranked.insert(0, "coarse_l2", l2)
        ranked.insert(0, "atlas_cluster", cluster)
        ranked = ranked.rename(columns={"names": "gene_id"})
        ranked.insert(
            4,
            "gene_symbol",
            ranked["gene_id"].astype(str).map(symbol.astype(str).to_dict()).fillna(""),
        )
        ranked["n_target_cells"] = len(target_rows)
        ranked["n_comparator_cells"] = len(comparator_rows)
        results.append(ranked)
        sampling_records.append(
            {
                "atlas_cluster": cluster,
                "coarse_l2": l2,
                "target_cells_total": int(len(target)),
                "sibling_cells_total": int(len(comparator)),
                "target_cells_used": int(len(target_rows)),
                "sibling_cells_used": int(len(comparator_rows)),
                "target_samples_used": int(
                    obs.iloc[target_rows]["sample_id"].astype(str).nunique()
                ),
            }
        )
        ordinal += 1
        del marker_data, matrix, var, ranked
        gc.collect()

    if not results:
        raise ValueError("no L2 branch was eligible for sibling marker ranking")
    combined = pd.concat(results, ignore_index=True)
    _write_parquet_atomic(output_path, combined, index=False)
    with atomic_output(sampling_path) as partial:
        pd.DataFrame(sampling_records).to_csv(
            partial,
            index=False,
            encoding="utf-8",
            lineterminator="\n",
        )
    result = {
        "schema_version": SIBLING_MARKER_SCHEMA_VERSION,
        "created_at": utc_now(),
        "method": "scanpy-t-test",
        "comparison": "one_cluster_vs_other_clusters_within_coarse_l2",
        "normalization": f"library_size_{config.atlas.target_sum:g}_log1p_temporary",
        "full_gene_counts_used": True,
        "eligible_l2": sorted(eligible_l2),
        "n_l2_branches": len(eligible_l2),
        "n_clusters": int(combined["atlas_cluster"].nunique()),
        "n_rows": int(len(combined)),
        "top_genes_per_cluster": config.atlas.marker_n_genes,
        "maximum_cells_per_side": config.atlas.marker_cells_per_cluster,
        "coarse_decision_sha256": sha256_file(decision_path),
        "input_manifest_sha256": sha256_file(input_manifest_path),
        "marker_path": str(output_path.resolve()),
        "marker_sha256": sha256_file(output_path),
        "sampling_path": str(sampling_path.resolve()),
        "sampling_sha256": sha256_file(sampling_path),
        "reused": False,
    }
    write_json_atomic(manifest_path, result)
    return result


def rank_fine_subcluster_markers(
    config: CosraConfig,
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Rank hierarchical fine subclusters against siblings on the same L2 branch."""

    import scanpy as sc

    root = atlas_root(config)
    output_path = root / "atlas_fine_subcluster_markers_top100.parquet"
    sampling_path = root / "atlas_fine_subcluster_marker_sampling.csv"
    manifest_path = root / "atlas_fine_subcluster_marker_manifest.json"
    if output_path.exists() and sampling_path.exists() and manifest_path.exists() and not force:
        return json.loads(manifest_path.read_text(encoding="utf-8")) | {"reused": True}

    input_manifest_path = root / "input_manifest.json"
    input_manifest = json.loads(input_manifest_path.read_text(encoding="utf-8"))
    obs = load_prepared_obs(config)
    subcluster_path = root / "atlas_fine_subclusters.parquet"
    fine = pd.read_parquet(subcluster_path).reindex(obs.index)
    required = {"coarse_l2", "fine_subcluster", "subclustering_method"}
    if not required.issubset(fine.columns) or fine[list(required)].isna().any().any():
        raise ValueError("fine subclusters are missing or not aligned to prepared obs")

    sampling = obs[["sample_id", "cohort_id"]].copy()
    sampling["coarse_l2"] = fine["coarse_l2"].astype(str)
    sampling["fine_subcluster"] = fine["fine_subcluster"].astype(str)
    sampling["subclustering_method"] = fine["subclustering_method"].astype(str)
    sampling["_global_row"] = np.arange(len(sampling), dtype=np.int64)
    branch_counts = sampling.groupby("coarse_l2")["fine_subcluster"].nunique()

    results: list[pd.DataFrame] = []
    sampling_records: list[dict[str, Any]] = []
    keys = (
        sampling.loc[
            sampling["coarse_l2"].map(branch_counts).gt(1),
            ["coarse_l2", "fine_subcluster"],
        ]
        .drop_duplicates()
        .sort_values(["coarse_l2", "fine_subcluster"], kind="mergesort")
    )
    for ordinal, key in enumerate(keys.itertuples(index=False)):
        l2 = str(key.coarse_l2)
        fine_id = str(key.fine_subcluster)
        branch = sampling.loc[sampling["coarse_l2"].eq(l2)]
        target = branch.loc[branch["fine_subcluster"].eq(fine_id)]
        comparator = branch.loc[branch["fine_subcluster"].ne(fine_id)]
        target_rows = _stratified_rows(
            target,
            maximum=config.atlas.marker_cells_per_cluster,
            columns=["sample_id"],
            seed=config.random_seed + 40_000 + ordinal,
        )
        comparator_rows = _stratified_rows(
            comparator,
            maximum=config.atlas.marker_cells_per_cluster,
            columns=["fine_subcluster", "sample_id"],
            seed=config.random_seed + 50_000 + ordinal,
        )
        rows = np.concatenate([target_rows, comparator_rows])
        matrix, var = _read_global_rows(input_manifest, obs, rows)
        marker_obs = pd.DataFrame(
            {
                "group": pd.Categorical(
                    ["target"] * len(target_rows) + ["sibling"] * len(comparator_rows),
                    categories=["sibling", "target"],
                )
            },
            index=[f"fine-leaf-marker-{index}" for index in range(len(rows))],
        )
        marker_data = ad.AnnData(X=matrix.astype(np.float32), obs=marker_obs, var=var)
        sc.pp.normalize_total(marker_data, target_sum=config.atlas.target_sum)
        sc.pp.log1p(marker_data)
        sc.tl.rank_genes_groups(
            marker_data,
            groupby="group",
            groups=["target"],
            reference="sibling",
            method=config.atlas.marker_method,
            n_genes=config.atlas.marker_n_genes,
            use_raw=False,
            pts=True,
            tie_correct=False,
        )
        ranked = sc.get.rank_genes_groups_df(marker_data, group="target")
        ranked = ranked.head(config.atlas.marker_n_genes).copy()
        symbol = var.get(
            "gene_symbol",
            var.get("gene_symbols", pd.Series("", index=var.index)),
        )
        ranked.insert(0, "rank", np.arange(1, len(ranked) + 1, dtype=np.int16))
        ranked.insert(0, "coarse_l2", l2)
        ranked.insert(0, "fine_subcluster", fine_id)
        ranked = ranked.rename(columns={"names": "gene_id"})
        ranked.insert(
            4,
            "gene_symbol",
            ranked["gene_id"].astype(str).map(symbol.astype(str).to_dict()).fillna(""),
        )
        ranked["n_target_cells"] = len(target_rows)
        ranked["n_comparator_cells"] = len(comparator_rows)
        results.append(ranked)
        sampling_records.append(
            {
                "fine_subcluster": fine_id,
                "coarse_l2": l2,
                "target_cells_total": int(len(target)),
                "sibling_cells_total": int(len(comparator)),
                "target_cells_used": int(len(target_rows)),
                "sibling_cells_used": int(len(comparator_rows)),
                "target_samples_used": int(
                    obs.iloc[target_rows]["sample_id"].astype(str).nunique()
                ),
            }
        )
        del marker_data, matrix, var, ranked
        gc.collect()

    if not results:
        raise ValueError("no hierarchical fine subcluster had sibling comparators")
    combined = pd.concat(results, ignore_index=True)
    _write_parquet_atomic(output_path, combined, index=False)
    with atomic_output(sampling_path) as partial:
        pd.DataFrame(sampling_records).to_csv(
            partial,
            index=False,
            encoding="utf-8",
            lineterminator="\n",
        )
    result = {
        "schema_version": SIBLING_MARKER_SCHEMA_VERSION,
        "created_at": utc_now(),
        "method": "scanpy-t-test",
        "comparison": "fine_subcluster_vs_siblings_within_coarse_l2",
        "normalization": f"library_size_{config.atlas.target_sum:g}_log1p_temporary",
        "full_gene_counts_used": True,
        "n_l2_branches": int(combined["coarse_l2"].nunique()),
        "n_fine_subclusters": int(combined["fine_subcluster"].nunique()),
        "n_rows": int(len(combined)),
        "top_genes_per_subcluster": config.atlas.marker_n_genes,
        "maximum_cells_per_side": config.atlas.marker_cells_per_cluster,
        "fine_subcluster_sha256": sha256_file(subcluster_path),
        "input_manifest_sha256": sha256_file(input_manifest_path),
        "marker_path": str(output_path.resolve()),
        "marker_sha256": sha256_file(output_path),
        "sampling_path": str(sampling_path.resolve()),
        "sampling_sha256": sha256_file(sampling_path),
        "reused": False,
    }
    write_json_atomic(manifest_path, result)
    return result
