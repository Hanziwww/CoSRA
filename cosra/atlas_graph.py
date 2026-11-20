"""Final atlas graph, stability evidence, conflict detection, and markers."""

from __future__ import annotations

import gc
import json
import math
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from .atlas_model import _stratified_indices
from .atlas_prepare import atlas_root
from .config import CosraConfig
from .utils import recorded_path, atomic_output, sha256_file, utc_now, write_json_atomic


def _write_npy_atomic(path: Path, values: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_output(path) as partial:
        with partial.open("wb") as handle:
            np.save(handle, np.asarray(values))


def _write_parquet_atomic(path: Path, frame: pd.DataFrame, *, index: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_output(path) as partial:
        frame.to_parquet(partial, compression="zstd", index=index)


def _save_sparse_atomic(path: Path, matrix: sparse.spmatrix) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_output(path) as partial:
        with partial.open("wb") as handle:
            sparse.save_npz(handle, matrix.tocsr(), compressed=True)


def prediction_summary(probability_path: Path, expected_index: pd.Index) -> pd.DataFrame:
    probabilities = pd.read_parquet(probability_path)
    probabilities.index = probabilities.index.astype(str)
    expected = expected_index.astype(str)
    if not probabilities.index.equals(expected):
        raise ValueError(f"prediction rows are not aligned: {probability_path}")
    values = probabilities.to_numpy(dtype=np.float32, copy=False)
    if values.shape[1] < 2:
        raise ValueError("scANVI prediction table must contain at least two labels")
    candidates = np.argpartition(values, kth=values.shape[1] - 2, axis=1)[:, -2:]
    candidate_values = np.take_along_axis(values, candidates, axis=1)
    candidate_order = np.argsort(candidate_values, axis=1)
    second = np.take_along_axis(candidates, candidate_order[:, :1], axis=1).ravel()
    top = np.take_along_axis(candidates, candidate_order[:, 1:], axis=1).ravel()
    rows = np.arange(len(values))
    labels = np.asarray(probabilities.columns.astype(str))
    top_probability = values[rows, top]
    second_probability = values[rows, second]
    safe = np.clip(values, 1e-12, 1.0)
    entropy = -np.sum(safe * np.log(safe), axis=1) / math.log(values.shape[1])
    return pd.DataFrame(
        {
            "prediction": labels[top],
            "probability": top_probability.astype(np.float32),
            "second_prediction": labels[second],
            "second_probability": second_probability.astype(np.float32),
            "margin": (top_probability - second_probability).astype(np.float32),
            "normalized_entropy": entropy.astype(np.float32),
        },
        index=expected_index,
    )


def _leiden_labels(
    adata: ad.AnnData,
    *,
    resolution: float,
    seeds: tuple[int, ...],
) -> list[np.ndarray]:
    import scanpy as sc

    results: list[np.ndarray] = []
    for seed in seeds:
        key = f"_leiden_{resolution:g}_{seed}"
        sc.tl.leiden(
            adata,
            resolution=resolution,
            random_state=seed,
            key_added=key,
            n_iterations=2,
            flavor="igraph",
            directed=False,
        )
        results.append(adata.obs.pop(key).astype(str).to_numpy())
    return results


def _median_pairwise_ari(labels: list[np.ndarray]) -> float:
    from sklearn.metrics import adjusted_rand_score

    scores = [
        adjusted_rand_score(labels[left], labels[right])
        for left in range(len(labels))
        for right in range(left + 1, len(labels))
    ]
    return float(np.median(scores)) if scores else 1.0


def _neighbor_jaccard(
    left: sparse.csr_matrix,
    right: sparse.csr_matrix,
    *,
    maximum: int,
    seed: int,
) -> tuple[float, int]:
    if left.shape != right.shape:
        raise ValueError("neighbor graphs have different shapes")
    rng = np.random.default_rng(seed)
    rows = (
        np.arange(left.shape[0], dtype=np.int64)
        if left.shape[0] <= maximum
        else np.sort(rng.choice(left.shape[0], size=maximum, replace=False))
    )
    scores = np.empty(len(rows), dtype=np.float32)
    for position, row in enumerate(rows):
        first = left.indices[left.indptr[row] : left.indptr[row + 1]]
        second = right.indices[right.indptr[row] : right.indptr[row + 1]]
        intersection = np.intersect1d(first, second, assume_unique=False).size
        union = np.union1d(first, second).size
        scores[position] = intersection / union if union else 1.0
    return float(np.median(scores)), int(len(rows))


def _make_neighbor_graph(
    embedding: np.ndarray,
    *,
    neighbors: int,
    random_state: int,
) -> ad.AnnData:
    import scanpy as sc

    # np.load(..., mmap_mode="r") yields a read-only array.  pynndescent's
    # numba kernels require a writable, aligned C-contiguous dense input.
    # The atlas latent is only n_cells x 30, so this bounded copy is small
    # compared with the sparse count matrix and avoids materializing counts.
    writable_embedding = np.array(
        embedding, dtype=np.float32, order="C", copy=True
    )
    data = ad.AnnData(X=writable_embedding)
    sc.pp.neighbors(
        data,
        n_neighbors=neighbors,
        use_rep="X",
        random_state=random_state,
        metric="euclidean",
        method="umap",
    )
    return data


def build_final_graph(
    config: CosraConfig,
    obs: pd.DataFrame,
    *,
    selected_batch_key: str,
    force: bool = False,
) -> dict[str, Any]:
    """Build both seed graphs, select stable Leiden resolution, and save seed-0 graph."""

    from sklearn.metrics import adjusted_rand_score
    import scanpy as sc

    root = atlas_root(config)
    manifest_path = root / "graph_manifest.json"
    required = [
        root / "atlas_connectivities.npz",
        root / "atlas_distances.npz",
        root / "X_umap.npy",
        root / "atlas_clusters.parquet",
        root / "atlas_assignments.pre_review.parquet",
    ]
    if manifest_path.exists() and all(path.exists() for path in required) and not force:
        return json.loads(manifest_path.read_text(encoding="utf-8")) | {"reused": True}

    seed_zero, seed_one = config.atlas.seeds
    run_zero = f"{selected_batch_key}_seed{seed_zero}"
    run_one = f"{selected_batch_key}_seed{seed_one}"
    latent_zero = np.load(root / f"X_scanvi_{run_zero}.npy", mmap_mode="r")
    latent_one = np.load(root / f"X_scanvi_{run_one}.npy", mmap_mode="r")
    if latent_zero.shape != (len(obs), config.atlas.latent_dimensions):
        raise ValueError("seed-0 scANVI latent shape mismatch")
    if latent_one.shape != latent_zero.shape:
        raise ValueError("final scANVI seed latent shapes differ")

    predictions_zero = prediction_summary(
        root / f"scanvi_predictions_{run_zero}.parquet", obs.index
    )
    predictions_one = prediction_summary(
        root / f"scanvi_predictions_{run_one}.parquet", obs.index
    )
    prediction_agreement = float(
        np.mean(predictions_zero["prediction"].to_numpy() == predictions_one["prediction"].to_numpy())
    )

    graph_zero = _make_neighbor_graph(
        latent_zero, neighbors=config.atlas.neighbors, random_state=seed_zero
    )
    graph_one = _make_neighbor_graph(
        latent_one, neighbors=config.atlas.neighbors, random_state=seed_one
    )
    resolution_evidence: list[dict[str, Any]] = []
    chosen_resolution = config.atlas.leiden_resolutions[-1]
    labels_zero: list[np.ndarray] | None = None
    for resolution in config.atlas.leiden_resolutions:
        candidates = _leiden_labels(
            graph_zero, resolution=resolution, seeds=config.atlas.leiden_seeds
        )
        ari = _median_pairwise_ari(candidates)
        resolution_evidence.append(
            {
                "resolution": float(resolution),
                "median_seed_ari": ari,
                "n_clusters": [int(len(np.unique(values))) for values in candidates],
                "passed": ari >= config.atlas.leiden_ari_min,
            }
        )
        if ari >= config.atlas.leiden_ari_min:
            chosen_resolution = resolution
            labels_zero = candidates
            break
    if labels_zero is None:
        labels_zero = _leiden_labels(
            graph_zero,
            resolution=chosen_resolution,
            seeds=config.atlas.leiden_seeds,
        )
    labels_one = _leiden_labels(
        graph_one,
        resolution=chosen_resolution,
        seeds=(config.atlas.leiden_seeds[0],),
    )[0]
    final_labels = labels_zero[0]
    leiden_cross_seed_ari = float(adjusted_rand_score(final_labels, labels_one))
    neighbor_jaccard, neighbor_jaccard_cells = _neighbor_jaccard(
        graph_zero.obsp["distances"].tocsr(),
        graph_one.obsp["distances"].tocsr(),
        maximum=20_000,
        seed=config.random_seed,
    )

    sc.tl.umap(
        graph_zero,
        min_dist=config.atlas.umap_min_dist,
        spread=config.atlas.umap_spread,
        random_state=config.random_seed,
    )
    umap = np.asarray(graph_zero.obsm["X_umap"], dtype=np.float32)
    _save_sparse_atomic(root / "atlas_connectivities.npz", graph_zero.obsp["connectivities"])
    _save_sparse_atomic(root / "atlas_distances.npz", graph_zero.obsp["distances"])
    _write_npy_atomic(root / "X_umap.npy", umap)
    clusters = pd.DataFrame({"atlas_cluster": final_labels}, index=obs.index)
    _write_parquet_atomic(root / "atlas_clusters.parquet", clusters, index=True)

    high_confidence = (
        predictions_zero["probability"].ge(config.atlas.prediction_probability_min)
        & predictions_zero["margin"].ge(config.atlas.prediction_margin_min)
    )
    current_l2 = obs["cell_type_level_2"].fillna("").astype(str).replace("", "Unknown")
    assignments = clusters.join(predictions_zero.add_prefix("atlas_l2_"))
    assignments["atlas_prediction_high_confidence"] = high_confidence.to_numpy()
    assignments["atlas_prediction_seed_agreement"] = (
        predictions_zero["prediction"].to_numpy() == predictions_one["prediction"].to_numpy()
    )
    assignments["atlas_l2_current"] = current_l2.to_numpy()
    assignments["atlas_cell_type_level_2"] = current_l2.to_numpy()
    unlabeled = assignments["atlas_cell_type_level_2"].eq("Unknown")
    accept_prediction = unlabeled & assignments["atlas_prediction_high_confidence"]
    assignments.loc[accept_prediction, "atlas_cell_type_level_2"] = assignments.loc[
        accept_prediction, "atlas_l2_prediction"
    ]

    cluster_evidence: list[dict[str, Any]] = []
    conflict_clusters: set[str] = set()
    for cluster, group in assignments.groupby("atlas_cluster", sort=True):
        current_counts = group["atlas_l2_current"].value_counts()
        prediction_counts = group["atlas_l2_prediction"].value_counts()
        current_dominant = str(current_counts.index[0])
        predicted_dominant = str(prediction_counts.index[0])
        current_purity = float(current_counts.iloc[0] / len(group))
        prediction_purity = float(prediction_counts.iloc[0] / len(group))
        discordant_high_confidence = (
            group["atlas_prediction_high_confidence"]
            & group["atlas_l2_current"].ne("Unknown")
            & group["atlas_l2_prediction"].ne(group["atlas_l2_current"])
        )
        discordant_fraction = float(discordant_high_confidence.sum() / len(group))
        mean_probability = float(group["atlas_l2_probability"].mean())
        stability = float(group["atlas_prediction_seed_agreement"].mean())
        reasons: list[str] = []
        if current_purity < config.atlas.conflict_current_purity_min:
            reasons.append("current_l2_purity_below_threshold")
        if discordant_fraction >= config.atlas.conflict_prediction_fraction_min:
            reasons.append("high_confidence_prediction_conflict")
        if current_dominant != "Unknown" and current_dominant != predicted_dominant:
            reasons.append("dominant_l2_disagreement")
        if mean_probability < config.atlas.prediction_probability_min:
            reasons.append("cluster_prediction_probability_low")
        if stability < config.atlas.seed_prediction_agreement_min:
            reasons.append("prediction_seed_stability_low")
        if reasons:
            conflict_clusters.add(str(cluster))
        cluster_evidence.append(
            {
                "atlas_cluster": str(cluster),
                "n_cells": int(len(group)),
                "n_samples": int(obs.loc[group.index, "sample_id"].astype(str).nunique()),
                "current_dominant_l2": current_dominant,
                "current_l2_purity": current_purity,
                "prediction_dominant_l2": predicted_dominant,
                "prediction_l2_purity": prediction_purity,
                "high_confidence_conflict_fraction": discordant_fraction,
                "mean_prediction_probability": mean_probability,
                "prediction_seed_agreement": stability,
                "conflict": bool(reasons),
                "reason_codes": "|".join(reasons),
            }
        )
    assignments["atlas_review_status"] = np.where(
        assignments["atlas_cluster"].isin(conflict_clusters), "pending", "not_required"
    )
    _write_parquet_atomic(root / "atlas_assignments.pre_review.parquet", assignments, index=True)
    evidence = pd.DataFrame(cluster_evidence).sort_values(
        ["conflict", "n_cells"], ascending=[False, False], kind="mergesort"
    )
    with atomic_output(root / "cluster_conflict_evidence.csv") as partial:
        evidence.to_csv(partial, index=False, encoding="utf-8", lineterminator="\n")

    graph_gates = {
        "prediction_agreement": prediction_agreement
        >= config.atlas.seed_prediction_agreement_min,
        "leiden_cross_seed_ari": leiden_cross_seed_ari >= config.atlas.leiden_ari_min,
        "neighbor_jaccard": neighbor_jaccard >= config.atlas.neighbor_jaccard_min,
        "within_seed_leiden_stability": _median_pairwise_ari(labels_zero)
        >= config.atlas.leiden_ari_min,
    }
    result = {
        "schema_version": 1,
        "created_at": utc_now(),
        "selected_batch_key": selected_batch_key,
        "chosen_resolution": float(chosen_resolution),
        "resolution_evidence": resolution_evidence,
        "prediction_agreement": prediction_agreement,
        "leiden_cross_seed_ari": leiden_cross_seed_ari,
        "median_30nn_jaccard": neighbor_jaccard,
        "neighbor_jaccard_cells": neighbor_jaccard_cells,
        "n_clusters": int(len(np.unique(final_labels))),
        "n_conflict_clusters": int(len(conflict_clusters)),
        "conflict_clusters": sorted(conflict_clusters),
        "gates": graph_gates,
        "passed": all(graph_gates.values()),
        "artifacts": {
            "connectivities": str((root / "atlas_connectivities.npz").resolve()),
            "distances": str((root / "atlas_distances.npz").resolve()),
            "umap": str((root / "X_umap.npy").resolve()),
            "clusters": str((root / "atlas_clusters.parquet").resolve()),
            "assignments": str((root / "atlas_assignments.pre_review.parquet").resolve()),
            "conflict_evidence": str((root / "cluster_conflict_evidence.csv").resolve()),
        },
        "reused": False,
    }
    write_json_atomic(manifest_path, result)
    del graph_one, graph_zero, latent_zero, latent_one
    gc.collect()
    return result


def _stratified_rows(
    frame: pd.DataFrame,
    *,
    maximum: int,
    columns: list[str],
    seed: int,
) -> np.ndarray:
    if len(frame) <= maximum:
        return frame["_global_row"].to_numpy(dtype=np.int64)
    local = frame.reset_index(drop=True)
    selected = _stratified_indices(
        local, maximum=maximum, group_columns=columns, seed=seed
    )
    return local.iloc[selected]["_global_row"].to_numpy(dtype=np.int64)


def _read_global_rows(
    manifest: dict[str, Any],
    obs: pd.DataFrame,
    rows: np.ndarray,
) -> tuple[sparse.csr_matrix, pd.DataFrame]:
    rows = np.asarray(rows, dtype=np.int64)
    requested = obs.iloc[rows][["cohort_id", "atlas_source_row"]].copy()
    requested["_output_order"] = np.arange(len(rows), dtype=np.int64)
    matrices: list[sparse.csr_matrix] = []
    orders: list[np.ndarray] = []
    var: pd.DataFrame | None = None
    for item in manifest["inputs"]:
        selected = requested["cohort_id"].astype(str).eq(str(item["cohort_id"]))
        if not selected.any():
            continue
        group = requested.loc[selected].sort_values("atlas_source_row", kind="mergesort")
        local_rows = group["atlas_source_row"].to_numpy(dtype=np.int64)
        source = ad.read_h5ad(recorded_path(item["path"]), backed="r")
        try:
            matrix = source[local_rows, :].X
            if hasattr(matrix, "to_memory"):
                matrix = matrix.to_memory()
            matrices.append(sparse.csr_matrix(matrix))
            orders.append(group["_output_order"].to_numpy(dtype=np.int64))
            if var is None:
                var = source.var.copy()
        finally:
            source.file.close()
    if not matrices or var is None:
        raise ValueError("no atlas rows were read")
    combined = sparse.vstack(matrices, format="csr")
    combined_order = np.concatenate(orders)
    reorder = np.argsort(combined_order, kind="mergesort")
    return combined[reorder], var


def rank_cluster_markers(
    config: CosraConfig,
    manifest: dict[str, Any],
    obs: pd.DataFrame,
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Run low-memory one-cluster-at-a-time Scanpy t-tests on full gene counts."""

    import scanpy as sc

    root = atlas_root(config)
    marker_path = root / "atlas_cluster_markers_top100.parquet"
    manifest_path = root / "atlas_marker_manifest.json"
    if marker_path.exists() and manifest_path.exists() and not force:
        return json.loads(manifest_path.read_text(encoding="utf-8")) | {"reused": True}
    clusters = pd.read_parquet(root / "atlas_clusters.parquet").reindex(obs.index)
    if clusters["atlas_cluster"].isna().any():
        raise ValueError("atlas cluster rows are not aligned to prepared obs")
    sampling = obs[["sample_id", "cohort_id"]].copy()
    sampling["atlas_cluster"] = clusters["atlas_cluster"].astype(str)
    sampling["_global_row"] = np.arange(len(sampling), dtype=np.int64)
    results: list[pd.DataFrame] = []
    sampling_records: list[dict[str, Any]] = []
    for ordinal, (cluster, target) in enumerate(
        sampling.groupby("atlas_cluster", sort=True)
    ):
        comparator = sampling.loc[sampling["atlas_cluster"].ne(cluster)]
        target_rows = _stratified_rows(
            target,
            maximum=config.atlas.marker_cells_per_cluster,
            columns=["sample_id"],
            seed=config.random_seed + ordinal,
        )
        comparator_rows = _stratified_rows(
            comparator,
            maximum=config.atlas.marker_cells_per_cluster,
            columns=["atlas_cluster", "sample_id"],
            seed=config.random_seed + 10_000 + ordinal,
        )
        rows = np.concatenate([target_rows, comparator_rows])
        matrix, var = _read_global_rows(manifest, obs, rows)
        marker_obs = pd.DataFrame(
            {
                "group": pd.Categorical(
                    ["target"] * len(target_rows) + ["rest"] * len(comparator_rows),
                    categories=["rest", "target"],
                )
            },
            index=[f"marker-{index}" for index in range(len(rows))],
        )
        marker_data = ad.AnnData(X=matrix.astype(np.float32), obs=marker_obs, var=var)
        sc.pp.normalize_total(marker_data, target_sum=config.atlas.target_sum)
        sc.pp.log1p(marker_data)
        sc.tl.rank_genes_groups(
            marker_data,
            groupby="group",
            groups=["target"],
            reference="rest",
            method=config.atlas.marker_method,
            n_genes=config.atlas.marker_n_genes,
            use_raw=False,
            pts=True,
            tie_correct=False,
        )
        ranked = sc.get.rank_genes_groups_df(marker_data, group="target")
        ranked = ranked.head(config.atlas.marker_n_genes).copy()
        symbol = var.get("gene_symbol", var.get("gene_symbols", pd.Series("", index=var.index)))
        symbol_map = symbol.astype(str).to_dict()
        ranked.insert(0, "rank", np.arange(1, len(ranked) + 1, dtype=np.int16))
        ranked.insert(0, "atlas_cluster", str(cluster))
        ranked = ranked.rename(columns={"names": "gene_id"})
        ranked.insert(
            3,
            "gene_symbol",
            ranked["gene_id"].astype(str).map(symbol_map).fillna(""),
        )
        ranked["n_target_cells"] = len(target_rows)
        ranked["n_comparator_cells"] = len(comparator_rows)
        results.append(ranked)
        sampling_records.append(
            {
                "atlas_cluster": str(cluster),
                "target_cells_total": int(len(target)),
                "target_cells_used": int(len(target_rows)),
                "comparator_cells_used": int(len(comparator_rows)),
                "target_samples_used": int(obs.iloc[target_rows]["sample_id"].astype(str).nunique()),
            }
        )
        del marker_data, matrix, var, ranked
        gc.collect()
    combined = pd.concat(results, ignore_index=True)
    _write_parquet_atomic(marker_path, combined, index=False)
    sampling_path = root / "atlas_marker_sampling.csv"
    with atomic_output(sampling_path) as partial:
        pd.DataFrame(sampling_records).to_csv(
            partial, index=False, encoding="utf-8", lineterminator="\n"
        )
    result = {
        "schema_version": 1,
        "created_at": utc_now(),
        "method": "scanpy_t-test",
        "comparison": "one_cluster_vs_stratified_rest",
        "normalization": f"library_size_{config.atlas.target_sum:g}_log1p_temporary",
        "full_gene_counts_used": True,
        "n_clusters": int(combined["atlas_cluster"].nunique()),
        "n_rows": int(len(combined)),
        "top_genes_per_cluster": config.atlas.marker_n_genes,
        "maximum_cells_per_side": config.atlas.marker_cells_per_cluster,
        "marker_path": str(marker_path.resolve()),
        "marker_sha256": sha256_file(marker_path),
        "sampling_path": str(sampling_path.resolve()),
        "reused": False,
    }
    write_json_atomic(manifest_path, result)
    return result
