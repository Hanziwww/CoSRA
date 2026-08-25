"""Cohort aggregation, preprocessing, candidate integration and clustering evidence."""

from __future__ import annotations

import json
import math
import os
import re
from itertools import combinations
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from .catalog import Catalog
from .config import CosraConfig
from .h5ad_io import read_obs, read_unique_counts, read_var, resolve_source_path
from .qc import load_qc_table
from .utils import atomic_output, sha256_file, slugify, utc_now, write_json_atomic


STATE_GRAPH_EXCLUDE = {
    "Mki67",
    "Top2a",
    "Pcna",
    "Cdk1",
    "Ccnb1",
    "Ccnb2",
    "Fos",
    "Fosb",
    "Jun",
    "Junb",
    "Jund",
    "Egr1",
    "Egr2",
    "Egr3",
    "Atf3",
    "Ddit3",
    "Hspa1a",
    "Hspa1b",
    "Hsp90aa1",
}


class RepeatedOOMError(RuntimeError):
    """Raised after the single permitted reduced-batch retry also exhausts memory."""


def _write_h5ad_atomic(adata: ad.AnnData, path: Path, config: CosraConfig) -> None:
    with atomic_output(path) as partial:
        adata.write_h5ad(
            partial,
            compression=config.output.compression,
            compression_opts=config.output.compression_level,
        )
        check = ad.read_h5ad(partial, backed="r")
        try:
            if check.shape != adata.shape:
                raise RuntimeError(f"H5AD round-trip shape mismatch: {check.shape} != {adata.shape}")
        finally:
            check.file.close()


def _sample_covariates(master: pd.DataFrame, sample_id: str) -> dict[str, str]:
    row = master.loc[sample_id]
    fields = {
        "age": "attr_age_or_dev_stage",
        "sex": "attr_sex",
        "strain": "attr_strain",
        "genotype": "attr_genotype",
        "treatment": "attr_treatment",
        "condition": "attr_condition",
        "region": "mapped_region",
    }
    return {target: str(row.get(source, "")) for target, source in fields.items()}


def aggregate_cohort(
    cohort: dict[str, Any],
    source_audit: pd.DataFrame,
    config: CosraConfig,
    cache_dir: Path,
) -> tuple[ad.AnnData, dict[str, Any]]:
    """Load only Unique counts for QC-passed cells in one cohort."""
    project_root = Path(__file__).resolve().parents[1]
    sample_ids = [item for item in str(cohort["sample_ids"]).split(";") if item]
    audit = source_audit.set_index("srx_accession", drop=False)
    master = pd.read_csv(config.paths.sample_master, dtype=str, keep_default_na=False, low_memory=False).set_index(
        "srx_accession", drop=False
    )
    matrices: list[sparse.csr_matrix] = []
    obs_frames: list[pd.DataFrame] = []
    reference_var: pd.DataFrame | None = None
    skipped_samples: list[dict[str, str]] = []
    source_summaries: list[dict[str, Any]] = []

    for sample_id in sample_ids:
        row = audit.loc[sample_id]
        source_path = resolve_source_path(project_root, row["local_h5ad_relative_path"])
        qc_path = cache_dir / "qc" / f"{sample_id}.qc.parquet"
        qc_summary_path = cache_dir / "qc" / f"{sample_id}.qc.json"
        if not qc_path.exists() or not qc_summary_path.exists():
            raise FileNotFoundError(f"sample QC missing for {sample_id}")
        summary = json.loads(qc_summary_path.read_text(encoding="utf-8"))
        if summary["sample_status"] != "passed":
            skipped_samples.append({"sample_id": sample_id, "reason": summary["sample_status"]})
            continue
        qc = load_qc_table(qc_path)
        source_obs = read_obs(source_path)
        if qc["cell_id"].tolist() != source_obs.index.astype(str).tolist():
            raise ValueError(f"QC/source cell order mismatch for {sample_id}")
        keep = qc["qc_pass"].to_numpy(dtype=bool) & ~qc["doublet_confirmed"].to_numpy(dtype=bool)
        counts = read_unique_counts(source_path)
        var = read_var(source_path)
        if reference_var is None:
            reference_var = var.copy()
        elif not reference_var.index.equals(var.index):
            raise ValueError(f"Ensembl var index mismatch within cohort at {sample_id}")
        subset = counts[keep].tocsr()
        subset.sum_duplicates()
        subset.eliminate_zeros()
        matrices.append(subset)

        selected_qc = qc.loc[keep].reset_index(drop=True)
        selected_source = source_obs.iloc[np.flatnonzero(keep)]
        covariates = _sample_covariates(master, sample_id)
        output_obs = pd.DataFrame(index=[f"{sample_id}:{cell}" for cell in selected_qc["cell_id"]])
        output_obs.index.name = "cell_id"
        output_obs["sample_id"] = sample_id
        output_obs["source_cell_id"] = selected_qc["cell_id"].to_numpy()
        output_obs["biological_unit_id"] = row["biological_unit_id"]
        output_obs["biological_unit_status"] = row["biological_unit_status"]
        output_obs["condition_role"] = row["condition_role"]
        output_obs["target_enriched"] = bool(row["target_enriched"])
        output_obs["abundance_eligible"] = bool(row["abundance_eligible"])
        for key, value in covariates.items():
            output_obs[key] = value
        output_obs["source_cell_type"] = selected_source.get("cell_type", "").astype(str).to_numpy()
        output_obs["source_cell_ontology_term_id"] = selected_source.get(
            "cell_ontology_term_id", ""
        ).astype(str).to_numpy()
        for column in selected_qc.columns:
            if column not in {"cell_id", "sample_id"}:
                output_obs[column] = selected_qc[column].to_numpy()
        obs_frames.append(output_obs)
        source_summaries.append(
            {
                "sample_id": sample_id,
                "n_source": int(summary["n_source"]),
                "n_qc_pass": int(keep.sum()),
                "retention": float(keep.mean()),
            }
        )

    if not matrices or reference_var is None:
        raise RuntimeError(f"cohort {cohort['cohort_id']} has no QC-passed samples")
    combined = sparse.vstack(matrices, format="csr", dtype=np.int32)
    combined.sum_duplicates()
    obs = pd.concat(obs_frames, axis=0)
    var = reference_var.copy()
    var["gene_id"] = var.index.astype(str)
    var["gene_symbol"] = var["gene_symbols"].astype(str)
    adata = ad.AnnData(X=combined, obs=obs, var=var)
    adata.uns["cosra"] = {
        "schema_version": 1,
        "cohort_id": str(cohort["cohort_id"]),
        "config_hash": config.digest,
        "count_layer": "X/Unique",
        "source_cell_type_audit_only": True,
        "source_h5ad_modified": False,
        "created_at": utc_now(),
    }
    report = {
        "cohort_id": cohort["cohort_id"],
        "n_cells": int(adata.n_obs),
        "n_genes": int(adata.n_vars),
        "n_samples": int(adata.obs["sample_id"].nunique()),
        "samples": source_summaries,
        "skipped_samples": skipped_samples,
        "counts_integer": np.issubdtype(adata.X.dtype, np.integer),
        "source_layers_loaded": False,
    }
    cache_dir.mkdir(parents=True, exist_ok=True)
    _write_h5ad_atomic(adata, cache_dir / "aggregated_counts.h5ad", config)
    write_json_atomic(cache_dir / "aggregation.json", report)
    return adata, report


def technical_gene_mask(var: pd.DataFrame) -> np.ndarray:
    symbols = var["gene_symbol"].fillna("").astype(str).to_numpy()
    return np.fromiter(
        (
            symbol in STATE_GRAPH_EXCLUDE
            or bool(re.match(r"^(mt-|Rp[sl]|Hb[ab]-?)", symbol, flags=re.I))
            for symbol in symbols
        ),
        dtype=bool,
        count=len(symbols),
    )


def normalized_log1p(counts: sparse.csr_matrix, target_sum: float) -> sparse.csr_matrix:
    matrix = counts.astype(np.float32, copy=True).tocsr()
    totals = np.asarray(matrix.sum(axis=1)).ravel()
    scale = np.divide(target_sum, totals, out=np.zeros_like(totals, dtype=np.float32), where=totals > 0)
    matrix = sparse.diags(scale, offsets=0, format="csr") @ matrix
    matrix.data = np.log1p(matrix.data).astype(np.float32, copy=False)
    return matrix.tocsr()


def _signature_scores(
    log_matrix: sparse.csr_matrix,
    var: pd.DataFrame,
    catalog: Catalog,
) -> tuple[pd.DataFrame, np.ndarray]:
    symbol_to_index: dict[str, int] = {}
    duplicate_symbols: set[str] = set()
    for index, symbol in enumerate(var["gene_symbol"].astype(str)):
        if symbol in symbol_to_index:
            duplicate_symbols.add(symbol)
        else:
            symbol_to_index[symbol] = index
    for symbol in duplicate_symbols:
        symbol_to_index.pop(symbol, None)
    cell_lookup = catalog.cell_types.set_index("cosra_id")
    scores: dict[str, np.ndarray] = {}
    detected_positive: dict[str, np.ndarray] = {}
    for cosra_id, signature in catalog.signatures().items():
        if cosra_id not in catalog.active_ids:
            continue
        positive = [symbol_to_index[s] for s in signature["positive"] if s in symbol_to_index]
        negative = [symbol_to_index[s] for s in signature["negative"] if s in symbol_to_index]
        if len(positive) < 2:
            continue
        positive_values = np.asarray(log_matrix[:, positive].mean(axis=1)).ravel()
        negative_values = np.asarray(log_matrix[:, negative].mean(axis=1)).ravel() if negative else 0.0
        scores[cosra_id] = (positive_values - negative_values).astype(np.float32)
        detected_positive[cosra_id] = np.asarray((log_matrix[:, positive] > 0).sum(axis=1)).ravel()
    if not scores:
        return pd.DataFrame(index=np.arange(log_matrix.shape[0])), np.zeros(log_matrix.shape[0], dtype=bool)
    score_frame = pd.DataFrame(scores)
    type_ids = score_frame.columns.to_numpy()
    raw_scores = score_frame.to_numpy()
    order = np.argsort(raw_scores, axis=1)
    best_idx = order[:, -1]
    best_type = type_ids[best_idx]
    best_score = raw_scores[np.arange(len(raw_scores)), best_idx]

    lineage_names = sorted(cell_lookup.loc[list(scores), "level_1"].unique())
    lineage_score_matrix = np.full((len(score_frame), len(lineage_names)), -np.inf, dtype=np.float32)
    for idx, lineage in enumerate(lineage_names):
        members = [cosra_id for cosra_id in scores if cell_lookup.at[cosra_id, "level_1"] == lineage]
        lineage_score_matrix[:, idx] = score_frame[members].max(axis=1).to_numpy()
    lineage_order = np.argsort(lineage_score_matrix, axis=1)
    best_lineage_idx = lineage_order[:, -1]
    second_lineage_idx = lineage_order[:, -2] if len(lineage_names) > 1 else best_lineage_idx
    best_lineage_score = lineage_score_matrix[np.arange(len(score_frame)), best_lineage_idx]
    second_lineage_score = lineage_score_matrix[np.arange(len(score_frame)), second_lineage_idx]
    lineage_margin = best_lineage_score - second_lineage_score
    best_lineage = np.asarray(lineage_names, dtype=object)[best_lineage_idx]
    positive_count = np.asarray([detected_positive[type_id][i] for i, type_id in enumerate(best_type)])
    high_confidence = (best_lineage_score > 0.15) & (lineage_margin > 0.05) & (positive_count >= 2)
    lineage_conflict = (best_lineage_score > 0.15) & (second_lineage_score > 0.15) & (lineage_margin < 0.05)
    summary = pd.DataFrame(
        {
            "anchor_type_candidate": best_type,
            "anchor_lineage": np.where(high_confidence, best_lineage, "Unassigned"),
            "anchor_score": best_score,
            "anchor_lineage_margin": lineage_margin,
            "anchor_positive_markers_detected": positive_count,
            "anchor_high_confidence": high_confidence,
        }
    )
    return summary, lineage_conflict


def _sample_aware_sparse_dispersion_rank(
    adata: ad.AnnData, batch_key: str | None
) -> np.ndarray:
    """Rank genes without densifying when LOESS-based HVG fitting is singular."""
    from scipy.stats import rankdata

    if batch_key is None:
        groups = [np.arange(adata.n_obs)]
    else:
        labels = adata.obs[batch_key].astype(str).to_numpy()
        groups = [np.flatnonzero(labels == value) for value in sorted(set(labels))]
    per_group_ranks = []
    for indices in groups:
        if len(indices) < 2:
            continue
        matrix = adata.X[indices]
        if sparse.issparse(matrix):
            numeric = matrix.astype(np.float64, copy=False)
            mean = np.asarray(numeric.mean(axis=0)).ravel()
            mean_square = np.asarray(numeric.multiply(numeric).mean(axis=0)).ravel()
            variance = np.maximum(mean_square - mean * mean, 0.0)
        else:
            numeric = np.asarray(matrix, dtype=np.float64)
            mean = numeric.mean(axis=0)
            variance = numeric.var(axis=0)
        dispersion = np.divide(
            variance,
            mean,
            out=np.zeros_like(variance, dtype=np.float64),
            where=mean > 0,
        )
        per_group_ranks.append(rankdata(-dispersion, method="average"))
    if not per_group_ranks:
        raise RuntimeError("no sample contains enough cells for fallback HVG ranking")
    return np.median(np.vstack(per_group_ranks), axis=0)


def _compute_hvg_ranks(
    adata: ad.AnnData,
    *,
    n_top_genes: int,
    batch_key: str | None,
) -> dict[str, Any]:
    """Run sample-aware Seurat v3 HVGs with documented numerical fallbacks."""
    import scanpy as sc

    errors = []
    for span in (0.3, 0.5, 0.8):
        try:
            sc.pp.highly_variable_genes(
                adata,
                flavor="seurat_v3",
                n_top_genes=min(n_top_genes, adata.n_vars),
                batch_key=batch_key,
                span=span,
                inplace=True,
                subset=False,
            )
            rank = pd.to_numeric(
                adata.var.get("highly_variable_rank", np.inf), errors="coerce"
            ).fillna(np.inf)
            if int(np.isfinite(rank.to_numpy()).sum()) >= min(2, adata.n_vars):
                return {
                    "method": "seurat_v3",
                    "span": span,
                    "batch_key": batch_key,
                    "attempt_errors": errors,
                }
            raise RuntimeError("seurat_v3 returned fewer than two finite HVG ranks")
        except Exception as exc:
            errors.append(f"span={span}: {type(exc).__name__}: {exc}")

    rank = _sample_aware_sparse_dispersion_rank(adata, batch_key)
    order = np.argsort(rank, kind="stable")
    selected = np.zeros(adata.n_vars, dtype=bool)
    selected[order[: min(n_top_genes, adata.n_vars)]] = True
    adata.var["highly_variable_rank"] = rank
    adata.var["highly_variable"] = selected
    return {
        "method": "sample_aware_sparse_dispersion_fallback",
        "span": None,
        "batch_key": batch_key,
        "attempt_errors": errors,
    }


def _select_hvgs(adata: ad.AnnData, config: CosraConfig) -> np.ndarray:
    batch_key = "sample_id" if adata.obs["sample_id"].nunique() > 1 else None
    hvg_run = _compute_hvg_ranks(
        adata,
        n_top_genes=min(config.preprocessing.hvg_count + 512, adata.n_vars),
        batch_key=batch_key,
    )
    technical = technical_gene_mask(adata.var)
    rank = pd.to_numeric(adata.var.get("highly_variable_rank", np.inf), errors="coerce").fillna(np.inf).to_numpy()
    order = np.argsort(rank, kind="stable")
    selected = np.zeros(adata.n_vars, dtype=bool)
    eligible = order[~technical[order]]
    selected[eligible[: min(config.preprocessing.hvg_count, len(eligible))]] = True
    adata.var["highly_variable"] = selected
    adata.var["technical_graph_excluded"] = technical
    adata.uns.setdefault("cosra", {})["global_hvg_selection"] = hvg_run
    return selected


def _pca_and_anchors(
    adata: ad.AnnData,
    config: CosraConfig,
    catalog: Catalog,
) -> tuple[pd.DataFrame, np.ndarray]:
    import scanpy as sc

    hvg = _select_hvgs(adata, config)
    analysis = adata[:, hvg].copy()
    sc.pp.normalize_total(analysis, target_sum=config.preprocessing.target_sum)
    sc.pp.log1p(analysis)
    n_comps = min(config.preprocessing.n_pcs, analysis.n_obs - 1, analysis.n_vars - 1)
    if n_comps < 2:
        raise RuntimeError("not enough cells/genes for PCA")
    sc.pp.pca(analysis, n_comps=n_comps, zero_center=True, svd_solver="arpack", random_state=config.random_seed)
    adata.obsm["X_pca"] = np.asarray(analysis.obsm["X_pca"], dtype=np.float32)
    if "PCs" in analysis.varm:
        loadings = np.zeros((adata.n_vars, n_comps), dtype=np.float32)
        loadings[hvg] = np.asarray(analysis.varm["PCs"], dtype=np.float32)
        adata.varm["PCs"] = loadings
    log_full = normalized_log1p(adata.X, config.preprocessing.target_sum)
    anchor_frame, lineage_conflict = _signature_scores(log_full, adata.var, catalog)
    for column in anchor_frame.columns:
        adata.obs[column] = anchor_frame[column].to_numpy()
    return anchor_frame, lineage_conflict


def _neighbors_k(n_cells: int) -> int:
    if n_cells >= 500:
        return 15
    if n_cells >= 100:
        return 10
    if n_cells >= 30:
        return 5
    return max(2, n_cells - 1)


def _embedding_metrics(embedding: np.ndarray, obs: pd.DataFrame) -> dict[str, Any]:
    from sklearn.metrics import silhouette_score
    from sklearn.neighbors import NearestNeighbors

    n = len(embedding)
    k = min(_neighbors_k(n), max(2, n - 1))
    nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean", n_jobs=1).fit(embedding)
    indices = nn.kneighbors(return_distance=False)[:, 1:]
    samples = obs["sample_id"].astype(str).to_numpy()
    lineages = obs["anchor_lineage"].astype(str).to_numpy()
    anchor_mask = lineages != "Unassigned"
    cross_batch = (samples[indices] != samples[:, None]).mean(axis=1)
    same_lineage = (lineages[indices] == lineages[:, None]).mean(axis=1)
    batch_score = float(cross_batch[anchor_mask].mean()) if anchor_mask.any() else float(cross_batch.mean())
    purity = float(same_lineage[anchor_mask].mean()) if anchor_mask.any() else math.nan
    bio_silhouette = math.nan
    if anchor_mask.sum() >= 20 and len(set(lineages[anchor_mask])) >= 2:
        sample_idx = np.flatnonzero(anchor_mask)
        if len(sample_idx) > 20000:
            rng = np.random.default_rng(0)
            sample_idx = np.sort(rng.choice(sample_idx, 20000, replace=False))
        bio_silhouette = float((silhouette_score(embedding[sample_idx], lineages[sample_idx]) + 1) / 2)
    biology_composite = float(np.nanmean([purity, bio_silhouette]))
    per_lineage = {}
    for lineage in sorted(set(lineages[anchor_mask])):
        mask = lineages == lineage
        per_lineage[lineage] = float(same_lineage[mask].mean())
    return {
        "batch_composite": batch_score,
        "biology_composite": biology_composite,
        "knn_anchor_purity": purity,
        "anchor_silhouette": bio_silhouette,
        "per_lineage_purity": per_lineage,
        "n_anchor_cells": int(anchor_mask.sum()),
    }


def _evaluate_candidate(
    metrics: dict[str, Any], baseline: dict[str, Any], config: CosraConfig
) -> dict[str, Any]:
    batch_gain = metrics["batch_composite"] - baseline["batch_composite"]
    biology_ratio = (
        metrics["biology_composite"] / baseline["biology_composite"]
        if baseline["biology_composite"] and np.isfinite(baseline["biology_composite"])
        else math.nan
    )
    lineage_drops = {
        lineage: baseline_value - metrics["per_lineage_purity"].get(lineage, math.nan)
        for lineage, baseline_value in baseline["per_lineage_purity"].items()
    }
    finite_drops = [value for value in lineage_drops.values() if np.isfinite(value)]
    max_drop = max(finite_drops, default=math.nan)
    eligible = bool(
        np.isfinite(biology_ratio)
        and batch_gain >= config.integration.batch_composite_min_gain
        and biology_ratio >= config.integration.biology_retention_min
        and (not np.isfinite(max_drop) or max_drop <= config.integration.lineage_drop_max)
    )
    return {
        **metrics,
        "batch_gain_vs_baseline": batch_gain,
        "biology_ratio_vs_baseline": biology_ratio,
        "per_lineage_drop_vs_baseline": lineage_drops,
        "max_lineage_drop_vs_baseline": max_drop,
        "eligible_numeric_gate": eligible,
    }


def _scvi_embedding(
    adata: ad.AnnData,
    config: CosraConfig,
    seed: int,
    *,
    batch_size: int | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    import scvi
    import torch

    torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():
        device = torch.cuda.current_device()
        total_memory = torch.cuda.get_device_properties(device).total_memory
        fraction = min(1.0, config.resources.max_gpu_gb * 1_000_000_000 / total_memory)
        torch.cuda.set_per_process_memory_fraction(fraction, device=device)
    hvg = adata.var["highly_variable"].to_numpy(dtype=bool)
    work = adata[:, hvg].copy()
    scvi.settings.seed = seed
    scvi.model.SCVI.setup_anndata(work, batch_key="sample_id")
    model = scvi.model.SCVI(
        work,
        n_latent=config.integration.scvi_latent,
        n_hidden=config.integration.scvi_hidden,
        n_layers=config.integration.scvi_layers,
        gene_likelihood="nb",
    )
    effective_batch_size = batch_size or config.integration.scvi_batch_size
    model.train(
        max_epochs=400,
        train_size=config.integration.scvi_train_fraction,
        batch_size=effective_batch_size,
        early_stopping=True,
        check_val_every_n_epoch=1,
        accelerator="gpu",
        devices=1,
        enable_progress_bar=False,
    )
    latent = np.asarray(model.get_latent_representation(), dtype=np.float32)
    history = model.history
    summary = {
        "seed": seed,
        "epochs": int(max(len(value) for value in history.values())) if history else None,
        "device": "gpu",
        "batch_size": effective_batch_size,
    }
    return latent, summary


def _is_oom_error(exc: BaseException) -> bool:
    text = f"{type(exc).__name__}: {exc}".lower()
    return isinstance(exc, MemoryError) or "out of memory" in text or "cuda error: memory" in text


def _scvi_embedding_with_retry(
    adata: ad.AnnData,
    config: CosraConfig,
    seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    try:
        return _scvi_embedding(adata, config, seed)
    except Exception as first:
        if not _is_oom_error(first):
            raise
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        reduced_batch = max(16, config.integration.scvi_batch_size // 2)
        try:
            latent, summary = _scvi_embedding(
                adata, config, seed, batch_size=reduced_batch
            )
            summary["oom_retry"] = True
            summary["first_error"] = f"{type(first).__name__}: {first}"
            return latent, summary
        except Exception as second:
            if _is_oom_error(second):
                raise RepeatedOOMError(
                    f"scVI OOM at batch {config.integration.scvi_batch_size} and retry batch "
                    f"{reduced_batch}: {second}"
                ) from second
            raise


def _harmony_embedding(adata: ad.AnnData, config: CosraConfig) -> np.ndarray:
    import harmonypy

    # Fresh Scanpy PCA output can retain a negatively strided view until the
    # AnnData is written and reopened.  harmonypy may forward this NumPy buffer
    # to torch, which rejects negative strides, so normalize the small PCA
    # matrix at the interface.
    pcs = np.ascontiguousarray(
        adata.obsm["X_pca"][:, : config.preprocessing.graph_pcs], dtype=np.float32
    )
    if pcs.shape[0] != len(adata.obs):
        raise ValueError("Harmony input must be cells x PCs")
    result = harmonypy.run_harmony(pcs, adata.obs, "sample_id", random_state=config.random_seed, verbose=False)
    raw = np.asarray(result.Z_corr, dtype=np.float32)
    if raw.ndim != 2:
        raise ValueError(f"Harmony returned non-matrix output {raw.shape}")
    if raw.shape[0] == adata.n_obs:
        embedding = raw
    elif raw.shape[1] == adata.n_obs:
        embedding = raw.T
    else:
        raise ValueError(f"Harmony returned unexpected shape {raw.shape}")
    # harmonypy may expose a transposed or otherwise strided view.  Downstream
    # sklearn/scib code can hand that buffer to torch, which rejects negative
    # strides.  Materialize one compact float32 view while the embedding is
    # still small instead of copying any expression matrix.
    return np.ascontiguousarray(embedding, dtype=np.float32)


def _quick_partition(embedding: np.ndarray, seed: int) -> np.ndarray:
    import scanpy as sc

    temp = ad.AnnData(X=np.zeros((len(embedding), 1), dtype=np.float32))
    temp.obsm["X_rep"] = embedding
    sc.pp.neighbors(temp, n_neighbors=_neighbors_k(len(embedding)), use_rep="X_rep", random_state=seed)
    sc.tl.leiden(
        temp,
        resolution=0.5,
        random_state=seed,
        key_added="cluster",
        flavor="igraph",
        n_iterations=2,
        directed=False,
    )
    return temp.obs["cluster"].astype(str).to_numpy()


def _adjusted_rand_score(left: np.ndarray, right: np.ndarray) -> float:
    from sklearn.metrics import adjusted_rand_score

    return float(adjusted_rand_score(left, right))


def preprocess_and_integrate(
    adata: ad.AnnData,
    config: CosraConfig,
    catalog: Catalog,
    cache_dir: Path,
) -> tuple[ad.AnnData, dict[str, Any]]:
    anchors, lineage_conflict = _pca_and_anchors(adata, config, catalog)
    scrublet = adata.obs["scrublet_predicted"].astype(bool).to_numpy()
    high_complexity = adata.obs["high_complexity"].astype(bool).to_numpy()
    confirmed_doublet = scrublet & (high_complexity | lineage_conflict)
    if confirmed_doublet.any():
        adata.obs["doublet_confirmed"] = confirmed_doublet
        adata = adata[~confirmed_doublet].copy()
        for key in list(adata.obsm.keys()):
            del adata.obsm[key]
        anchors, lineage_conflict = _pca_and_anchors(adata, config, catalog)
    else:
        adata.obs["doublet_confirmed"] = False
    adata.obs["lineage_conflict"] = lineage_conflict

    baseline_embedding = np.asarray(
        adata.obsm["X_pca"][:, : config.preprocessing.graph_pcs], dtype=np.float32
    )
    candidates: dict[str, dict[str, Any]] = {
        "baseline": {**_embedding_metrics(baseline_embedding, adata.obs), "eligible_numeric_gate": True}
    }
    integration_runs: dict[str, Any] = {}
    if adata.obs["sample_id"].nunique() > 1:
        try:
            scvi_seed0, run0 = _scvi_embedding_with_retry(
                adata, config, config.random_seed
            )
            adata.obsm["X_scVI_seed0"] = scvi_seed0
            scvi_metrics = _evaluate_candidate(
                _embedding_metrics(scvi_seed0, adata.obs), candidates["baseline"], config
            )
            integration_runs["scvi_seed0"] = run0
            if scvi_metrics["eligible_numeric_gate"]:
                scvi_seed1, run1 = _scvi_embedding_with_retry(
                    adata, config, config.random_seed + 1
                )
                adata.obsm["X_scVI_seed1"] = scvi_seed1
                ari = _adjusted_rand_score(
                    _quick_partition(scvi_seed0, 0), _quick_partition(scvi_seed1, 1)
                )
                scvi_metrics["second_seed_cluster_ari"] = float(ari)
                scvi_metrics["eligible_numeric_gate"] = bool(
                    ari >= config.integration.second_seed_cluster_ari_min
                )
                integration_runs["scvi_seed1"] = run1
            else:
                scvi_metrics["second_seed_cluster_ari"] = None
            candidates["scvi"] = scvi_metrics
        except RepeatedOOMError:
            raise
        except Exception as exc:
            candidates["scvi"] = {
                "eligible_numeric_gate": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
        if not candidates["scvi"].get("eligible_numeric_gate", False):
            try:
                harmony = _harmony_embedding(adata, config)
                adata.obsm["X_harmony"] = harmony
                candidates["harmony"] = _evaluate_candidate(
                    _embedding_metrics(harmony, adata.obs), candidates["baseline"], config
                )
            except Exception as exc:
                candidates["harmony"] = {
                    "eligible_numeric_gate": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
        else:
            candidates["harmony"] = {
                "eligible_numeric_gate": False,
                "reason": "not_evaluated_scvi_passed_numeric_and_reproducibility_gates",
            }
    else:
        candidates["scvi"] = {"eligible_numeric_gate": False, "reason": "single_sample_cohort"}
        candidates["harmony"] = {"eligible_numeric_gate": False, "reason": "single_sample_cohort"}

    adata.uns["cosra"]["doublets_confirmed_and_removed"] = int(confirmed_doublet.sum())
    adata.uns["cosra"]["integration_candidates"] = list(candidates)
    evidence = {
        "schema_version": 1,
        "created_at": utc_now(),
        "config_hash": config.digest,
        "catalog_version": catalog.version,
        "catalog_hash": catalog.digest,
        "n_cells": int(adata.n_obs),
        "n_samples": int(adata.obs["sample_id"].nunique()),
        "n_anchor_cells": int(adata.obs["anchor_high_confidence"].sum()),
        "n_doublets_confirmed_removed": int(confirmed_doublet.sum()),
        "candidates": candidates,
        "runs": integration_runs,
        "decision_required": True,
        "allowed_decisions": [name for name, result in candidates.items() if result.get("eligible_numeric_gate")],
        "marker_and_de_use_corrected_expression": False,
    }
    cache_dir.mkdir(parents=True, exist_ok=True)
    _write_h5ad_atomic(adata, cache_dir / "preprocessed_candidates.h5ad", config)
    write_json_atomic(cache_dir / "integration_evidence.json", evidence)
    with atomic_output(cache_dir / "anchor_evidence.parquet") as partial:
        anchors.to_parquet(partial, index=False, compression="zstd")
    return adata, evidence


def validate_integration_decision(decision: dict[str, Any], evidence: dict[str, Any]) -> str:
    choice = str(decision.get("selected_embedding", ""))
    if choice not in {"baseline", "scvi", "harmony"}:
        raise ValueError("selected_embedding must be baseline, scvi, or harmony")
    candidate = evidence["candidates"].get(choice, {})
    if not candidate.get("eligible_numeric_gate") and not decision.get("override_reason"):
        raise ValueError(f"integration choice {choice} did not pass numeric gate")
    for field in ("rationale", "supporting_metrics", "conflicting_metrics"):
        if field not in decision:
            raise ValueError(f"integration decision missing {field}")
    return choice


def chosen_representation(choice: str) -> str:
    return {"baseline": "X_pca", "scvi": "X_scVI_seed0", "harmony": "X_harmony"}[choice]


def _resolution_key(resolution: float, seed: int) -> str:
    return f"r{resolution:.1f}_s{seed}"


def _cluster_jaccard(reference: np.ndarray, comparison: np.ndarray) -> float:
    values: list[float] = []
    for label in np.unique(reference):
        left = reference == label
        best = 0.0
        for other in np.unique(comparison):
            right = comparison == other
            union = np.logical_or(left, right).sum()
            score = np.logical_and(left, right).sum() / union if union else 0.0
            best = max(best, float(score))
        values.append(best)
    return float(np.median(values)) if values else math.nan


def build_clustering_evidence(
    adata: ad.AnnData,
    integration_choice: str,
    config: CosraConfig,
    cache_dir: Path,
) -> dict[str, Any]:
    import scanpy as sc
    from sklearn.metrics import adjusted_rand_score

    rep = chosen_representation(integration_choice)
    if rep not in adata.obsm:
        raise KeyError(f"selected representation missing: {rep}")
    embedding = np.asarray(adata.obsm[rep], dtype=np.float32)
    if embedding.shape[1] > config.preprocessing.graph_pcs:
        embedding = embedding[:, : config.preprocessing.graph_pcs]
    adata.obsm["X_chosen"] = embedding
    n_neighbors = _neighbors_k(adata.n_obs)
    sc.pp.neighbors(adata, n_neighbors=n_neighbors, use_rep="X_chosen", random_state=config.random_seed)
    sc.tl.umap(
        adata,
        min_dist=config.clustering.umap_min_dist,
        spread=config.clustering.umap_spread,
        random_state=config.random_seed,
    )
    candidate_columns: dict[str, np.ndarray] = {"cell_id": adata.obs_names.astype(str).to_numpy()}
    resolution_reports: list[dict[str, Any]] = []
    for resolution in config.clustering.coarse_resolutions:
        partitions = []
        for seed in config.clustering.seeds:
            key = _resolution_key(resolution, seed)
            sc.tl.leiden(
                adata,
                resolution=resolution,
                random_state=seed,
                key_added=key,
                flavor="igraph",
                n_iterations=2,
                directed=False,
            )
            labels = adata.obs[key].astype(str).to_numpy()
            candidate_columns[key] = labels
            partitions.append(labels)
            del adata.obs[key]
        aris = [adjusted_rand_score(left, right) for left, right in combinations(partitions, 2)]
        jaccards = [_cluster_jaccard(partitions[0], other) for other in partitions[1:]]
        median_ari = float(np.median(aris))
        median_jaccard = float(np.median(jaccards))
        resolution_reports.append(
            {
                "resolution": resolution,
                "n_clusters_seed0": int(len(np.unique(partitions[0]))),
                "median_pairwise_ari": median_ari,
                "median_cluster_jaccard": median_jaccard,
                "stable_gate": bool(
                    median_ari >= config.clustering.median_seed_ari_min
                    and median_jaccard >= config.clustering.cluster_jaccard_min
                ),
            }
        )
    candidates = pd.DataFrame(candidate_columns)
    with atomic_output(cache_dir / "clustering_candidates.parquet") as partial:
        candidates.to_parquet(partial, index=False, compression="zstd")
    evidence = {
        "schema_version": 1,
        "created_at": utc_now(),
        "integration_choice": integration_choice,
        "representation": rep,
        "n_cells": int(adata.n_obs),
        "n_neighbors": n_neighbors,
        "resolutions": resolution_reports,
        "decision_required": True,
        "rare_type_rules": {
            "10_to_19_cells": "must replicate across at least two samples and have two core markers",
            "single_sample": "at least 20 cells and two core markers",
        },
    }
    _write_h5ad_atomic(adata, cache_dir / "cluster_candidates.h5ad", config)
    write_json_atomic(cache_dir / "clustering_evidence.json", evidence)
    return evidence


def apply_clustering_decision(
    adata: ad.AnnData,
    candidates: pd.DataFrame,
    evidence: dict[str, Any],
    decision: dict[str, Any],
    config: CosraConfig,
    cache_dir: Path,
) -> ad.AnnData:
    resolution, seed, key, _ = validate_clustering_decision(
        candidates, evidence, decision, config
    )
    if candidates["cell_id"].tolist() != adata.obs_names.astype(str).tolist():
        raise ValueError("clustering candidate cell order mismatch")
    labels = candidates[key].astype(str)
    merge_map = {str(k): str(v) for k, v in dict(decision.get("merge_map", {})).items()}
    if merge_map:
        labels = labels.map(lambda value: merge_map.get(value, value))
    adata.obs["cluster"] = pd.Categorical(labels.to_numpy())
    adata.uns["cosra"]["clustering_decision"] = {
        "resolution": resolution,
        "seed": seed,
        "merge_map": merge_map,
        "rationale": str(decision.get("rationale", "")),
        "stability_status": str(decision.get("stability_status", "accepted")),
    }
    _write_h5ad_atomic(adata, cache_dir / "clustered.h5ad", config)
    return adata


def validate_clustering_decision(
    candidates: pd.DataFrame,
    evidence: dict[str, Any],
    decision: dict[str, Any],
    config: CosraConfig,
) -> tuple[float, int, str, dict[str, Any]]:
    resolution = float(decision.get("resolution"))
    seed = int(decision.get("seed", config.random_seed))
    key = _resolution_key(resolution, seed)
    if key not in candidates.columns:
        raise ValueError(f"clustering candidate does not exist: {key}")
    report = next((item for item in evidence["resolutions"] if float(item["resolution"]) == resolution), None)
    if report is None:
        raise ValueError(f"resolution absent from evidence: {resolution}")
    if not report["stable_gate"] and not decision.get("override_reason"):
        raise ValueError("selected partition failed stability gate and has no override_reason")
    for field in ("rationale", "stability_status"):
        if field not in decision:
            raise ValueError(f"clustering decision missing {field}")
    return resolution, seed, key, report


def build_lineage_clustering_evidence(
    adata: ad.AnnData,
    config: CosraConfig,
    cache_dir: Path,
) -> dict[str, Any]:
    """Build stable Leiden grids within high-confidence L1 anchor lineages."""
    import scanpy as sc
    from sklearn.metrics import adjusted_rand_score

    if "cluster" not in adata.obs:
        raise ValueError("coarse cluster labels are required before lineage refinement")
    lineage_root = cache_dir / "lineage_clustering"
    lineage_root.mkdir(parents=True, exist_ok=True)
    anchor_lineage = adata.obs["anchor_lineage"].astype(str).to_numpy()
    anchor_high = adata.obs["anchor_high_confidence"].astype(bool).to_numpy()
    reports: list[dict[str, Any]] = []

    for lineage in sorted(set(anchor_lineage[anchor_high]) - {"Unassigned"}):
        mask = anchor_high & (anchor_lineage == lineage)
        cell_indices = np.flatnonzero(mask)
        report: dict[str, Any] = {
            "lineage": lineage,
            "lineage_slug": slugify(lineage),
            "n_cells": int(mask.sum()),
            "n_samples": int(adata.obs.loc[mask, "sample_id"].nunique()),
            "resolutions": [],
        }
        if mask.sum() < 30:
            report.update({"status": "not_applicable", "reason": "fewer_than_30_anchor_cells"})
            reports.append(report)
            continue

        work = adata[cell_indices].copy()
        batch_key = "sample_id" if work.obs["sample_id"].nunique() > 1 else None
        hvg_run = _compute_hvg_ranks(
            work,
            n_top_genes=min(config.preprocessing.lineage_hvg_count + 256, work.n_vars),
            batch_key=batch_key,
        )
        technical = technical_gene_mask(work.var)
        rank = (
            pd.to_numeric(work.var.get("highly_variable_rank", np.inf), errors="coerce")
            .fillna(np.inf)
            .to_numpy()
        )
        order = np.argsort(rank, kind="stable")
        eligible = order[~technical[order]]
        selected = eligible[: min(config.preprocessing.lineage_hvg_count, len(eligible))]
        if len(selected) < 2:
            report.update({"status": "not_applicable", "reason": "insufficient_lineage_hvgs"})
            reports.append(report)
            continue
        analysis = work[:, selected].copy()
        sc.pp.normalize_total(analysis, target_sum=config.preprocessing.target_sum)
        sc.pp.log1p(analysis)
        n_comps = min(config.preprocessing.n_pcs, analysis.n_obs - 1, analysis.n_vars - 1)
        if n_comps < 2:
            report.update({"status": "not_applicable", "reason": "insufficient_pca_dimensions"})
            reports.append(report)
            continue
        sc.pp.pca(
            analysis,
            n_comps=n_comps,
            zero_center=True,
            svd_solver="arpack",
            random_state=config.random_seed,
        )
        embedding = np.asarray(
            analysis.obsm["X_pca"][:, : config.preprocessing.graph_pcs], dtype=np.float32
        )
        work.obsm["X_lineage_pca"] = embedding
        sc.pp.neighbors(
            work,
            n_neighbors=_neighbors_k(work.n_obs),
            use_rep="X_lineage_pca",
            random_state=config.random_seed,
        )
        candidates: dict[str, np.ndarray] = {
            "cell_id": work.obs_names.astype(str).to_numpy()
        }
        resolution_reports = []
        for resolution in config.clustering.lineage_resolutions:
            partitions = []
            for seed in config.clustering.seeds:
                key = _resolution_key(resolution, seed)
                sc.tl.leiden(
                    work,
                    resolution=resolution,
                    random_state=seed,
                    key_added=key,
                    flavor="igraph",
                    n_iterations=2,
                    directed=False,
                )
                values = work.obs[key].astype(str).to_numpy()
                candidates[key] = values
                partitions.append(values)
                del work.obs[key]
            aris = [adjusted_rand_score(left, right) for left, right in combinations(partitions, 2)]
            jaccards = [_cluster_jaccard(partitions[0], other) for other in partitions[1:]]
            median_ari = float(np.median(aris))
            median_jaccard = float(np.median(jaccards))
            resolution_reports.append(
                {
                    "resolution": resolution,
                    "n_clusters_seed0": int(len(np.unique(partitions[0]))),
                    "median_pairwise_ari": median_ari,
                    "median_cluster_jaccard": median_jaccard,
                    "stable_gate": bool(
                        median_ari >= config.clustering.median_seed_ari_min
                        and median_jaccard >= config.clustering.cluster_jaccard_min
                    ),
                }
            )
        candidate_path = lineage_root / f"{slugify(lineage)}.candidates.parquet"
        with atomic_output(candidate_path) as partial:
            pd.DataFrame(candidates).to_parquet(partial, index=False, compression="zstd")
        report.update(
            {
                "status": "needs_review",
                "n_lineage_hvgs": int(len(selected)),
                "hvg_selection": hvg_run,
                "candidate_path": str(candidate_path.relative_to(cache_dir)).replace("\\", "/"),
                "resolutions": resolution_reports,
            }
        )
        reports.append(report)

    evidence = {
        "schema_version": 1,
        "created_at": utc_now(),
        "config_hash": config.digest,
        "phase": "lineage",
        "lineages": reports,
        "n_refinable_lineages": int(sum(item["status"] == "needs_review" for item in reports)),
        "decision_required": bool(any(item["status"] == "needs_review" for item in reports)),
    }
    write_json_atomic(cache_dir / "lineage_clustering_evidence.json", evidence)
    return evidence


def validate_lineage_clustering_decision(
    evidence: dict[str, Any],
    decision: dict[str, Any],
    cache_dir: Path,
    config: CosraConfig,
) -> dict[str, dict[str, Any]]:
    if decision.get("phase") != "lineage":
        raise ValueError("lineage clustering decision must declare phase=lineage")
    choices = decision.get("lineage_choices")
    if not isinstance(choices, dict):
        raise ValueError("lineage clustering decision requires lineage_choices")
    refinable = {
        item["lineage"]: item for item in evidence["lineages"] if item["status"] == "needs_review"
    }
    if set(choices) != set(refinable):
        raise ValueError(
            f"lineage choice mismatch; missing={sorted(set(refinable)-set(choices))}, "
            f"extra={sorted(set(choices)-set(refinable))}"
        )
    for lineage, choice in choices.items():
        if not isinstance(choice, dict) or "action" not in choice:
            raise ValueError(f"invalid lineage choice for {lineage}")
        if choice["action"] == "skip":
            if not choice.get("rationale"):
                raise ValueError(f"skipped lineage {lineage} requires rationale")
            continue
        if choice["action"] != "refine":
            raise ValueError(f"lineage action must be refine or skip: {lineage}")
        resolution = float(choice.get("resolution"))
        seed = int(choice.get("seed", config.random_seed))
        key = _resolution_key(resolution, seed)
        report = next(
            (item for item in refinable[lineage]["resolutions"] if float(item["resolution"]) == resolution),
            None,
        )
        if report is None:
            raise ValueError(f"lineage {lineage} resolution absent from evidence: {resolution}")
        if not report["stable_gate"] and not choice.get("override_reason"):
            raise ValueError(f"lineage {lineage} partition failed stability gate")
        candidate_path = cache_dir / refinable[lineage]["candidate_path"]
        candidates = pd.read_parquet(candidate_path)
        if key not in candidates:
            raise ValueError(f"lineage candidate does not exist: {lineage}/{key}")
    return choices


def apply_lineage_clustering_decision(
    adata: ad.AnnData,
    evidence: dict[str, Any],
    decision: dict[str, Any],
    config: CosraConfig,
    cache_dir: Path,
) -> ad.AnnData:
    choices = validate_lineage_clustering_decision(evidence, decision, cache_dir, config)
    labels = adata.obs["cluster"].astype(str).copy()
    evidence_by_lineage = {item["lineage"]: item for item in evidence["lineages"]}
    applied = {}
    for lineage, choice in choices.items():
        if choice["action"] == "skip":
            applied[lineage] = {"action": "skip", "rationale": choice["rationale"]}
            continue
        resolution = float(choice["resolution"])
        seed = int(choice.get("seed", config.random_seed))
        key = _resolution_key(resolution, seed)
        candidates = pd.read_parquet(cache_dir / evidence_by_lineage[lineage]["candidate_path"])
        cell_ids = candidates["cell_id"].astype(str)
        if not cell_ids.isin(adata.obs_names).all():
            raise ValueError(f"lineage candidate cell ids do not align: {lineage}")
        local = candidates[key].astype(str)
        merge_map = {str(k): str(v) for k, v in dict(choice.get("merge_map", {})).items()}
        if merge_map:
            local = local.map(lambda value: merge_map.get(value, value))
        suffix = slugify(lineage)
        # The lineage graph is fitted across all high-confidence cells in the
        # lineage.  Its labels therefore replace the coarse partition rather
        # than being crossed with it; crossing the two partitions can create
        # hundreds of tiny, biologically meaningless clusters.
        labels.loc[cell_ids] = [f"{suffix}_{subcluster}" for subcluster in local]
        applied[lineage] = {
            "action": "refine",
            "resolution": resolution,
            "seed": seed,
            "merge_map": merge_map,
            "rationale": str(choice.get("rationale", "")),
        }
    adata.obs["cluster"] = pd.Categorical(labels.to_numpy())
    adata.uns["cosra"]["lineage_clustering_decision"] = applied
    _write_h5ad_atomic(adata, cache_dir / "clustered_final.h5ad", config)
    return adata
