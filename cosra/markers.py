"""Sparse Welch marker ranking, pseudobulk DESeq2 and catalog signature evidence."""

from __future__ import annotations

import contextlib
import io
import json
import math
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse, stats

from .analysis import normalized_log1p
from .catalog import Catalog
from .config import CosraConfig
from .utils import atomic_output, utc_now, write_json_atomic


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    values = np.asarray(p_values, dtype=np.float64)
    result = np.full(values.shape, np.nan, dtype=np.float64)
    finite = np.isfinite(values)
    if not finite.any():
        return result
    p = values[finite]
    order = np.argsort(p)
    ranked = p[order]
    adjusted = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    restored = np.empty_like(adjusted)
    restored[order] = np.minimum(adjusted, 1.0)
    result[finite] = restored
    return result


def _sparse_group_stats(matrix: sparse.csr_matrix, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    group = matrix[mask]
    n = int(mask.sum())
    if n == 0:
        raise ValueError("empty marker comparison group")
    sums = np.asarray(group.sum(axis=0)).ravel().astype(np.float64)
    sumsq = np.asarray(group.power(2).sum(axis=0)).ravel().astype(np.float64)
    means = sums / n
    variances = np.maximum((sumsq - sums * sums / n) / max(n - 1, 1), 0.0)
    detected = np.asarray(group.getnnz(axis=0)).ravel() / n
    return means, variances, detected


def _welch_table(
    log_matrix: sparse.csr_matrix,
    linear_matrix: sparse.csr_matrix,
    counts: sparse.csr_matrix,
    target: np.ndarray,
    comparator: np.ndarray,
    var: pd.DataFrame,
    *,
    cluster: str,
    comparison: str,
    comparator_label: str,
    config: CosraConfig,
) -> pd.DataFrame:
    n1 = int(target.sum())
    n0 = int(comparator.sum())
    mean1, var1, detection1 = _sparse_group_stats(log_matrix, target)
    mean0, var0, detection0 = _sparse_group_stats(log_matrix, comparator)
    linear1, _, _ = _sparse_group_stats(linear_matrix, target)
    linear0, _, _ = _sparse_group_stats(linear_matrix, comparator)
    denominator = np.sqrt(var1 / n1 + var0 / n0)
    t_stat = np.divide(mean1 - mean0, denominator, out=np.zeros_like(mean1), where=denominator > 0)
    numerator_df = (var1 / n1 + var0 / n0) ** 2
    denominator_df = (var1 / n1) ** 2 / max(n1 - 1, 1) + (var0 / n0) ** 2 / max(n0 - 1, 1)
    degrees = np.divide(numerator_df, denominator_df, out=np.full_like(numerator_df, np.inf), where=denominator_df > 0)
    p_values = 2 * stats.t.sf(np.abs(t_stat), degrees)
    padj = benjamini_hochberg(p_values)
    pseudocount = 1e-9
    log2fc = np.log2((linear1 + pseudocount) / (linear0 + pseudocount))
    detection_difference = detection1 - detection0
    table = pd.DataFrame(
        {
            "cluster": cluster,
            "comparison": comparison,
            "comparator": comparator_label,
            "gene_id": var.index.astype(str),
            "gene_symbol": var["gene_symbol"].astype(str).to_numpy(),
            "n_target_cells": n1,
            "n_comparator_cells": n0,
            "mean_log1p_target": mean1,
            "mean_log1p_comparator": mean0,
            "log2fc": log2fc,
            "detection_target": detection1,
            "detection_comparator": detection0,
            "detection_difference": detection_difference,
            "welch_t": t_stat,
            "welch_df": degrees,
            "p_value_descriptive": p_values,
            "p_adj_descriptive": padj,
        }
    )
    table["auc"] = np.nan
    detection_min = config.markers.rare_detection_min if n1 < 20 else config.markers.detection_min
    table["passes_marker_filter_without_auc"] = (
        (table["log2fc"] >= config.markers.log2fc_min)
        & (table["detection_target"] >= detection_min)
        & (table["detection_difference"] >= config.markers.detection_difference_min)
    )
    candidate_indices = (
        table.loc[table["passes_marker_filter_without_auc"]]
        .sort_values(["p_adj_descriptive", "log2fc"], ascending=[True, False])
        .head(200)
        .index
    )
    if len(candidate_indices):
        from sklearn.metrics import roc_auc_score

        labels = np.concatenate([np.ones(n1, dtype=np.int8), np.zeros(n0, dtype=np.int8)])
        selected_rows = np.concatenate([np.flatnonzero(target), np.flatnonzero(comparator)])
        # Slice several candidate genes at once. Repeated single-column access
        # from CSR is disproportionately slow; the adaptive cap keeps each
        # temporary dense block near 20 MB even for a large cohort.
        candidate_array = np.asarray(candidate_indices, dtype=np.int64)
        auc_block_size = max(1, min(64, 5_000_000 // max(len(selected_rows), 1)))
        for start in range(0, len(candidate_array), auc_block_size):
            block_indices = candidate_array[start : start + auc_block_size]
            block = log_matrix[selected_rows][:, block_indices].toarray()
            for offset, gene_index in enumerate(block_indices):
                try:
                    table.at[int(gene_index), "auc"] = float(
                        roc_auc_score(labels, block[:, offset])
                    )
                except ValueError:
                    table.at[int(gene_index), "auc"] = 0.5
    table["passes_marker_filter"] = table["passes_marker_filter_without_auc"] & (
        table["auc"].fillna(0) >= config.markers.auc_min
    )
    return table.sort_values(["p_adj_descriptive", "log2fc"], ascending=[True, False])


def _nearest_sibling_clusters(adata: ad.AnnData) -> dict[str, str]:
    labels = adata.obs["cluster"].astype(str)
    embedding = np.asarray(adata.obsm["X_chosen"], dtype=np.float32)
    centroids = {
        cluster: embedding[labels.to_numpy() == cluster].mean(axis=0)
        for cluster in sorted(labels.unique())
    }
    result = {}
    for cluster, centroid in centroids.items():
        other = [(name, float(np.linalg.norm(centroid - value))) for name, value in centroids.items() if name != cluster]
        result[cluster] = min(other, key=lambda item: item[1])[0] if other else cluster
    return result


def cell_level_markers(adata: ad.AnnData, config: CosraConfig) -> tuple[pd.DataFrame, dict[str, str]]:
    if "cluster" not in adata.obs:
        raise ValueError("cluster labels are required")
    counts = adata.X.tocsr()
    totals = np.asarray(counts.sum(axis=1)).ravel()
    scale = np.divide(
        config.preprocessing.target_sum,
        totals,
        out=np.zeros_like(totals, dtype=np.float32),
        where=totals > 0,
    )
    linear = (sparse.diags(scale, format="csr") @ counts).tocsr().astype(np.float32)
    log_matrix = linear.copy()
    log_matrix.data = np.log1p(log_matrix.data).astype(np.float32, copy=False)
    labels = adata.obs["cluster"].astype(str).to_numpy()
    siblings = _nearest_sibling_clusters(adata)
    tables: list[pd.DataFrame] = []
    for cluster in sorted(np.unique(labels)):
        target = labels == cluster
        rest = ~target
        if target.sum() < 2 or rest.sum() < 2:
            continue
        tables.append(
            _welch_table(
                log_matrix,
                linear,
                counts,
                target,
                rest,
                adata.var,
                cluster=cluster,
                comparison="one_vs_rest",
                comparator_label="rest",
                config=config,
            )
        )
        sibling = siblings[cluster]
        sibling_mask = labels == sibling
        if sibling != cluster and sibling_mask.sum() >= 2:
            tables.append(
                _welch_table(
                    log_matrix,
                    linear,
                    counts,
                    target,
                    sibling_mask,
                    adata.var,
                    cluster=cluster,
                    comparison="nearest_sibling",
                    comparator_label=sibling,
                    config=config,
                )
            )
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(), siblings


def construct_pseudobulk_inputs(
    adata: ad.AnnData,
    cluster: str,
    config: CosraConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Construct paired sample-by-group count rows without densifying cells-by-genes."""
    labels = adata.obs["cluster"].astype(str).to_numpy()
    units = adata.obs["biological_unit_id"].astype(str).to_numpy()
    unit_status = adata.obs["biological_unit_status"].astype(str).to_numpy()
    eligible_unit = unit_status != "srx_proxy_not_confirmed_independent"
    counts = adata.X.tocsr()
    paired_units: list[str] = []
    rows: list[np.ndarray] = []
    metadata: list[dict[str, str]] = []
    for unit in sorted(np.unique(units[eligible_unit])):
        unit_mask = (units == unit) & eligible_unit
        target = unit_mask & (labels == cluster)
        comparator = unit_mask & (labels != cluster)
        if (
            target.sum() < config.markers.pseudobulk_min_cells_per_side
            or comparator.sum() < config.markers.pseudobulk_min_cells_per_side
        ):
            continue
        paired_units.append(unit)
        rows.extend(
            [
                np.asarray(counts[target].sum(axis=0)).ravel(),
                np.asarray(counts[comparator].sum(axis=0)).ravel(),
            ]
        )
        metadata.extend(
            [
                {"sample_id": unit, "group": "target"},
                {"sample_id": unit, "group": "comparator"},
            ]
        )
    index = [f"{item['sample_id']}|{item['group']}" for item in metadata]
    count_frame = pd.DataFrame(
        np.asarray(rows, dtype=np.int64), index=index, columns=adata.var_names
    ) if rows else pd.DataFrame(columns=adata.var_names, dtype=np.int64)
    meta_frame = pd.DataFrame(metadata, index=index, columns=["sample_id", "group"])
    return count_frame, meta_frame, paired_units


def pseudobulk_markers(adata: ad.AnnData, config: CosraConfig) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    labels = adata.obs["cluster"].astype(str).to_numpy()
    reports: list[dict[str, Any]] = []
    results: list[pd.DataFrame] = []
    try:
        from pydeseq2.dds import DeseqDataSet
        from pydeseq2.ds import DeseqStats
    except ImportError:
        return pd.DataFrame(), [{"status": "dependency_unavailable"}]

    for cluster in sorted(np.unique(labels)):
        count_frame, meta_frame, paired_units = construct_pseudobulk_inputs(
            adata, cluster, config
        )
        if len(paired_units) < config.markers.pseudobulk_min_samples:
            reports.append(
                {
                    "cluster": cluster,
                    "status": "direction_only_insufficient_independent_units",
                    "n_paired_units": len(paired_units),
                }
            )
            continue
        try:
            try:
                dds = DeseqDataSet(
                    counts=count_frame,
                    metadata=meta_frame,
                    design="~ sample_id + group",
                    refit_cooks=True,
                    n_cpus=1,
                )
            except TypeError:
                dds = DeseqDataSet(
                    counts=count_frame,
                    metadata=meta_frame,
                    design_factors=["sample_id", "group"],
                    refit_cooks=True,
                    n_cpus=1,
                )
            dds.deseq2()
            stats_model = DeseqStats(dds, contrast=["group", "target", "comparator"], n_cpus=1)
            # ``summary`` populates ``results_df`` but also prints the complete
            # 32k-gene table.  Capture that presentation-only output so cohort
            # workers keep compact, useful logs without changing the result.
            with contextlib.redirect_stdout(io.StringIO()):
                stats_model.summary()
            frame = stats_model.results_df.reset_index(names="gene_id")
            frame.insert(0, "cluster", cluster)
            frame["gene_symbol"] = frame["gene_id"].map(adata.var["gene_symbol"].to_dict())
            frame["n_paired_units"] = len(paired_units)
            frame["inferential_status"] = "eligible_paired_pseudobulk"
            results.append(frame)
            reports.append({"cluster": cluster, "status": "completed", "n_paired_units": len(paired_units)})
        except Exception as exc:
            reports.append(
                {
                    "cluster": cluster,
                    "status": "failed",
                    "n_paired_units": len(paired_units),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
    return pd.concat(results, ignore_index=True) if results else pd.DataFrame(), reports


def ucell_cluster_scores(adata: ad.AnnData, catalog: Catalog, config: CosraConfig) -> tuple[pd.DataFrame, str]:
    try:
        import pyucell as uc
    except ImportError:
        return pd.DataFrame(), "dependency_unavailable"
    symbols = adata.var["gene_symbol"].astype(str)
    keep = symbols.ne("") & ~symbols.duplicated(keep=False)
    matrix = normalized_log1p(adata.X, config.preprocessing.target_sum)[:, keep.to_numpy()]
    work = ad.AnnData(X=matrix, obs=adata.obs[["cluster", "sample_id"]].copy())
    work.var_names = symbols[keep].to_numpy()
    signatures = {}
    for cosra_id, signature in catalog.signatures().items():
        if cosra_id not in catalog.active_ids:
            continue
        genes = [gene for gene in signature["positive"] if gene in work.var_names]
        genes += [f"{gene}-" for gene in signature["negative"] if gene in work.var_names]
        if len([gene for gene in genes if not gene.endswith("-")]) >= 2:
            signatures[cosra_id.replace(":", "_")] = genes
    try:
        uc.compute_ucell_scores(work, signatures=signatures)
    except Exception as exc:
        return pd.DataFrame(), f"failed:{type(exc).__name__}:{exc}"
    score_columns = [column for column in work.obs if column.endswith("_UCell")]
    frame = work.obs[["cluster", "sample_id", *score_columns]].copy()
    cluster_scores = frame.groupby("cluster", observed=True)[score_columns].mean().reset_index()
    return cluster_scores, "completed"


def observed_sample_counts(values: pd.Series) -> dict[str, int]:
    """Count samples that actually contribute cells, excluding unused categories."""
    counts = values.value_counts()
    return {str(key): int(value) for key, value in counts.items() if int(value) > 0}


def rare_type_gate(n_cells: int, n_samples: int) -> str:
    if n_cells >= 20:
        return "pass"
    if 10 <= n_cells < 20 and n_samples >= 2:
        return "pass"
    return "fail"


def build_annotation_evidence(
    adata: ad.AnnData,
    catalog: Catalog,
    config: CosraConfig,
    cache_dir: Path,
) -> dict[str, Any]:
    cell_markers, siblings = cell_level_markers(adata, config)
    pseudobulk, pseudobulk_reports = pseudobulk_markers(adata, config)
    signature_scores, signature_status = ucell_cluster_scores(adata, catalog, config)
    cell_path = cache_dir / "markers_cell_level.parquet"
    with atomic_output(cell_path) as partial:
        cell_markers.to_parquet(partial, index=False, compression="zstd")
    pseudobulk_path = cache_dir / "markers_pseudobulk.parquet"
    with atomic_output(pseudobulk_path) as partial:
        pseudobulk.to_parquet(partial, index=False, compression="zstd")
    signature_path = cache_dir / "signature_scores.parquet"
    with atomic_output(signature_path) as partial:
        signature_scores.to_parquet(partial, index=False, compression="zstd")

    labels = adata.obs["cluster"].astype(str)
    cluster_packets = []
    for cluster in sorted(labels.unique()):
        mask = labels == cluster
        if cell_markers.empty:
            overall = pd.DataFrame(
                columns=["log2fc", "gene_symbol", "passes_marker_filter"]
            )
            sibling = overall.copy()
        else:
            overall = cell_markers.loc[
                (cell_markers["cluster"] == cluster) & (cell_markers["comparison"] == "one_vs_rest")
            ]
            sibling = cell_markers.loc[
                (cell_markers["cluster"] == cluster) & (cell_markers["comparison"] == "nearest_sibling")
            ]
        top_overall = overall.loc[overall["log2fc"] > 0].head(50)["gene_symbol"].tolist()
        top_sibling = sibling.loc[sibling["log2fc"] > 0].head(30)["gene_symbol"].tolist()
        depleted = overall.sort_values("log2fc").head(20)["gene_symbol"].tolist()
        sample_counts = observed_sample_counts(adata.obs.loc[mask, "sample_id"])
        n_cells = int(mask.sum())
        n_samples = len(sample_counts)
        rare_gate = rare_type_gate(n_cells, n_samples)
        cluster_packets.append(
            {
                "cluster": cluster,
                "n_cells": n_cells,
                "n_samples": n_samples,
                "sample_counts": sample_counts,
                "nearest_sibling": siblings.get(cluster),
                "rare_type_gate": rare_gate,
                "top_50_overall": top_overall,
                "top_30_sibling_specific": top_sibling,
                "top_20_depleted": depleted,
                "n_markers_passing_filter": int(overall["passes_marker_filter"].sum()),
            }
        )
    evidence = {
        "schema_version": 1,
        "created_at": utc_now(),
        "config_hash": config.digest,
        "catalog_version": catalog.version,
        "catalog_hash": catalog.digest,
        "n_cells": int(adata.n_obs),
        "n_clusters": int(labels.nunique()),
        "cluster_packets": cluster_packets,
        "pseudobulk_runs": pseudobulk_reports,
        "ucell_status": signature_status,
        "cell_level_p_values_are_biological_inference": False,
        "annotation_decision_required": True,
    }
    write_json_atomic(cache_dir / "annotation_evidence.json", evidence)
    return evidence
