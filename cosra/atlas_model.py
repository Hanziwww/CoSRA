"""Streaming PCA, scVI/scANVI training, and atlas integration metrics."""

from __future__ import annotations

import gc
import json
import math
import os
import shutil
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any, Iterator

import anndata as ad
import numpy as np
import pandas as pd
from anndata.experimental import AnnCollection
from scipy import sparse

from .atlas_prepare import atlas_cache, atlas_root, load_hvg_ids
from .config import CosraConfig
from .utils import recorded_path, ResourceMonitor, atomic_output, safe_remove_generated, sha256_file, utc_now, write_json_atomic


def _write_npy_atomic(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_output(path) as partial:
        with partial.open("wb") as handle:
            np.save(handle, np.asarray(array))


def _write_parquet_atomic(path: Path, frame: pd.DataFrame, *, index: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_output(path) as partial:
        frame.to_parquet(partial, compression="zstd", index=index)


def _normalize_log1p(matrix: sparse.spmatrix, target_sum: float) -> sparse.csr_matrix:
    result = matrix.tocsr().astype(np.float32, copy=True)
    totals = np.asarray(result.sum(axis=1)).ravel().astype(np.float32)
    factors = np.divide(
        np.float32(target_sum),
        totals,
        out=np.zeros_like(totals, dtype=np.float32),
        where=totals > 0,
    )
    result = result.multiply(factors[:, None]).tocsr()
    np.log1p(result.data, out=result.data)
    return result


def _stratified_indices(
    obs: pd.DataFrame,
    *,
    maximum: int,
    group_columns: list[str],
    seed: int,
) -> np.ndarray:
    if len(obs) <= maximum:
        return np.arange(len(obs), dtype=np.int64)
    rng = np.random.default_rng(seed)
    groups = obs.reset_index(drop=True).groupby(group_columns, observed=True, sort=True).indices
    allocation = max(1, maximum // max(len(groups), 1))
    selected: list[int] = []
    for indices in groups.values():
        values = np.asarray(indices, dtype=np.int64)
        take = min(len(values), allocation)
        selected.extend(rng.choice(values, size=take, replace=False).tolist())
    selected_array = np.asarray(sorted(set(selected)), dtype=np.int64)
    if len(selected_array) < maximum:
        remaining = np.setdiff1d(np.arange(len(obs), dtype=np.int64), selected_array, assume_unique=True)
        extra = rng.choice(remaining, size=min(maximum - len(selected_array), len(remaining)), replace=False)
        selected_array = np.sort(np.concatenate([selected_array, extra]))
    elif len(selected_array) > maximum:
        selected_array = np.sort(rng.choice(selected_array, size=maximum, replace=False))
    return selected_array


class AtlasCollectionContext(AbstractContextManager):
    """Own backed handles while exposing a sparse counts layer to scvi-tools."""

    def __init__(
        self,
        config: CosraConfig,
        manifest: dict[str, Any],
        obs: pd.DataFrame,
        *,
        label_values: pd.Series | None = None,
    ) -> None:
        self.config = config
        self.manifest = manifest
        self.obs = obs
        self.label_values = label_values
        self.handles: list[ad.AnnData] = []
        self.adapter: Any | None = None

    def __enter__(self):
        from scvi.dataloaders import CollectionAdapter

        hvg_ids = load_hvg_ids(self.config)
        cache_manifest = ensure_hvg_backed_cache(
            self.config, self.manifest, self.obs
        )
        cache_paths = {
            str(item["cohort_id"]): recorded_path(item["path"])
            for item in cache_manifest["caches"]
        }
        estimated_csr_bytes = sum(
            int(item["nnz"]) * 8 + (int(item["shape"][0]) + 1) * 4
            for item in cache_manifest["caches"]
        )
        # Random 512-cell access to gzip-backed CSR was measured at ~97 s per
        # epoch on this Windows workstation.  When the entire *unmerged*,
        # per-cohort sparse cache is below one quarter of the RAM ceiling, load
        # those 15 CSR objects into memory while retaining AnnCollection.  This
        # removes repeated HDF5 decompression without creating a dense or merged
        # expression matrix; larger atlases automatically stay fully backed.
        materialize_sparse = estimated_csr_bytes <= int(
            self.config.resources.max_ram_gb * 1_000_000_000 * 0.25
        )
        wrappers: dict[str, ad.AnnData] = {}
        for item in self.manifest["inputs"]:
            cohort_id = str(item["cohort_id"])
            source = ad.read_h5ad(
                cache_paths[cohort_id], backed=None if materialize_sparse else "r"
            )
            self.handles.append(source)
            cohort_obs = self.obs.loc[source.obs_names].copy()
            if not cohort_obs.index.equals(source.obs_names):
                raise ValueError(f"prepared obs is not aligned to {cohort_id}")
            if self.label_values is not None:
                cohort_obs["atlas_l2_seed"] = self.label_values.loc[source.obs_names].astype(str).to_numpy()
            var = source.var.copy()
            if list(map(str, var.index)) != hvg_ids:
                raise ValueError(f"HVG cache gene order differs for {cohort_id}")
            wrapper = ad.AnnData(
                X=None,
                obs=cohort_obs,
                var=var,
                shape=(source.n_obs, len(hvg_ids)),
            )
            wrapper.layers["counts"] = source.X
            wrappers[cohort_id] = wrapper
        collection = AnnCollection(
            wrappers,
            join_vars="inner",
            join_obs="inner",
            index_unique=None,
            harmonize_dtypes=False,
        )
        if not collection.obs_names.equals(self.obs.index):
            raise ValueError("AnnCollection cell order differs from prepared atlas obs")
        self.adapter = CollectionAdapter(collection)
        # CollectionAdapter exposes a class-level placeholder; use a clean
        # instance registry for each independently configured model.
        self.adapter.uns = {}
        self.adapter.obsm = {}
        return self.adapter

    def __exit__(self, exc_type, exc, traceback) -> bool:
        self.adapter = None
        for source in self.handles:
            if source.isbacked:
                try:
                    source.file.close()
                except Exception:
                    pass
        self.handles.clear()
        gc.collect()
        return False


def iter_hvg_chunks(
    config: CosraConfig,
    manifest: dict[str, Any],
    *,
    chunk_cells: int = 2048,
) -> Iterator[tuple[int, sparse.csr_matrix]]:
    hvg_ids = load_hvg_ids(config)
    offset = 0
    for item in manifest["inputs"]:
        source = ad.read_h5ad(recorded_path(item["path"]), backed="r")
        try:
            positions = source.var_names.get_indexer(hvg_ids)
            if np.any(positions < 0):
                raise ValueError(f"HVG ids are absent from {item['path']}")
            for start in range(0, source.n_obs, chunk_cells):
                end = min(start + chunk_cells, source.n_obs)
                matrix = source.X[start:end]
                if hasattr(matrix, "to_memory"):
                    matrix = matrix.to_memory()
                yield offset + start, sparse.csr_matrix(matrix)[:, positions]
            offset += source.n_obs
        finally:
            source.file.close()


def ensure_hvg_backed_cache(
    config: CosraConfig,
    manifest: dict[str, Any],
    obs: pd.DataFrame,
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Build per-cohort HVG-only backed files without creating a merged matrix."""

    cache_root = atlas_cache(config) / "hvg_backed"
    cache_root.mkdir(parents=True, exist_ok=True)
    cache_manifest_path = cache_root / "cache_manifest.json"
    hvg_path = atlas_root(config) / "atlas_hvgs.csv.gz"
    hvg_hash = sha256_file(hvg_path)
    if cache_manifest_path.exists() and not force:
        existing = json.loads(cache_manifest_path.read_text(encoding="utf-8"))
        if (
            existing.get("input_manifest_hash") == manifest["input_manifest_hash"]
            and existing.get("hvg_sha256") == hvg_hash
            and all(recorded_path(item["path"]).exists() for item in existing.get("caches", []))
        ):
            if "estimated_in_memory_csr_bytes" not in existing:
                existing["total_nnz"] = int(
                    sum(item["nnz"] for item in existing["caches"])
                )
                existing["estimated_in_memory_csr_bytes"] = int(
                    sum(
                        int(item["nnz"]) * 8
                        + (int(item["shape"][0]) + 1) * 4
                        for item in existing["caches"]
                    )
                )
                write_json_atomic(cache_manifest_path, existing)
            return existing | {"reused": True}

    hvg_ids = load_hvg_ids(config)
    caches: list[dict[str, Any]] = []
    for item in manifest["inputs"]:
        cohort_id = str(item["cohort_id"])
        cache_path = cache_root / f"{cohort_id}.hvg.h5ad"
        sidecar_path = cache_root / f"{cohort_id}.hvg.json"
        reusable = False
        if cache_path.exists() and sidecar_path.exists() and not force:
            sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
            if (
                sidecar.get("source_sha256") == item["sha256"]
                and sidecar.get("hvg_sha256") == hvg_hash
                and sidecar.get("shape") == [int(item["n_cells"]), len(hvg_ids)]
            ):
                backed = ad.read_h5ad(cache_path, backed="r")
                try:
                    reusable = backed.shape == (int(item["n_cells"]), len(hvg_ids))
                finally:
                    backed.file.close()
        if not reusable:
            source = ad.read_h5ad(recorded_path(item["path"]), backed="r")
            try:
                positions = source.var_names.get_indexer(hvg_ids)
                if np.any(positions < 0):
                    raise ValueError(f"HVG ids are absent from {item['path']}")
                parts: list[sparse.csr_matrix] = []
                for start in range(0, source.n_obs, 8192):
                    end = min(start + 8192, source.n_obs)
                    block = source.X[start:end]
                    if hasattr(block, "to_memory"):
                        block = block.to_memory()
                    parts.append(sparse.csr_matrix(block)[:, positions])
                matrix = sparse.vstack(parts, format="csr").astype(np.int32, copy=False)
                cache_obs = pd.DataFrame(index=source.obs_names.copy())
                cache_var = source.var.iloc[positions].copy()
            finally:
                source.file.close()
            if matrix.shape != (int(item["n_cells"]), len(hvg_ids)):
                raise ValueError(f"HVG cache shape mismatch for {cohort_id}")
            with atomic_output(cache_path) as partial:
                ad.AnnData(X=matrix, obs=cache_obs, var=cache_var).write_h5ad(
                    partial,
                    compression="gzip",
                    compression_opts=config.output.compression_level,
                )
                reopened = ad.read_h5ad(partial, backed="r")
                try:
                    if reopened.shape != matrix.shape or not reopened.var_names.equals(
                        pd.Index(hvg_ids)
                    ):
                        raise ValueError(f"HVG cache readback failed for {cohort_id}")
                finally:
                    reopened.file.close()
            sidecar = {
                "schema_version": 1,
                "created_at": utc_now(),
                "cohort_id": cohort_id,
                "source_sha256": item["sha256"],
                "hvg_sha256": hvg_hash,
                "shape": [int(item["n_cells"]), len(hvg_ids)],
                "nnz": int(matrix.nnz),
                "path": str(cache_path.resolve()),
            }
            write_json_atomic(sidecar_path, sidecar)
            del matrix, parts
            gc.collect()
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        caches.append(
            sidecar
            | {
                "size_bytes": cache_path.stat().st_size,
                "sha256": sha256_file(cache_path),
            }
        )
    result = {
        "schema_version": 1,
        "created_at": utc_now(),
        "input_manifest_hash": manifest["input_manifest_hash"],
        "hvg_sha256": hvg_hash,
        "n_caches": len(caches),
        "total_size_bytes": int(sum(item["size_bytes"] for item in caches)),
        "total_nnz": int(sum(item["nnz"] for item in caches)),
        "estimated_in_memory_csr_bytes": int(
            sum(
                int(item["nnz"]) * 8 + (int(item["shape"][0]) + 1) * 4
                for item in caches
            )
        ),
        "caches": caches,
        "reused": False,
    }
    write_json_atomic(cache_manifest_path, result)
    return result


def remove_hvg_backed_cache(config: CosraConfig) -> bool:
    cache_root = atlas_cache(config) / "hvg_backed"
    if not cache_root.exists():
        return False
    safe_remove_generated(cache_root, atlas_cache(config))
    return True


def hvg_cache_access_mode(config: CosraConfig, cache_manifest: dict[str, Any]) -> str:
    estimated = int(cache_manifest["estimated_in_memory_csr_bytes"])
    threshold = int(config.resources.max_ram_gb * 1_000_000_000 * 0.25)
    return "per_cohort_in_memory_sparse_csr" if estimated <= threshold else "per_cohort_backed_sparse_csr"


def build_unintegrated_pca(
    config: CosraConfig,
    manifest: dict[str, Any],
    obs: pd.DataFrame,
    *,
    force: bool = False,
) -> dict[str, Any]:
    from sklearn.decomposition import IncrementalPCA

    root = atlas_root(config)
    pca_path = root / "X_pca_unintegrated.npy"
    meta_path = root / "pca_unintegrated.json"
    if pca_path.exists() and meta_path.exists() and not force:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("input_manifest_hash") == manifest["input_manifest_hash"]:
            return meta | {"reused": True}

    selected = _stratified_indices(
        obs,
        maximum=min(config.atlas.pca_fit_cells, len(obs)),
        group_columns=["cohort_id", "atlas_l2_seed"],
        seed=config.random_seed,
    )
    selected_set = set(selected.tolist())
    fit_parts: list[sparse.csr_matrix] = []
    for offset, matrix in iter_hvg_chunks(config, manifest, chunk_cells=2048):
        global_rows = np.arange(offset, offset + matrix.shape[0], dtype=np.int64)
        keep = np.fromiter((int(row) in selected_set for row in global_rows), dtype=bool)
        if keep.any():
            fit_parts.append(_normalize_log1p(matrix[keep], config.atlas.target_sum))
    fit_matrix = sparse.vstack(fit_parts, format="csr")
    if fit_matrix.shape[0] != len(selected):
        raise ValueError(f"PCA fit sample mismatch: {fit_matrix.shape[0]} != {len(selected)}")
    model = IncrementalPCA(n_components=config.atlas.pca_components, batch_size=2048)
    n_batches = max(1, math.ceil(fit_matrix.shape[0] / 2048))
    for batch_indices in np.array_split(np.arange(fit_matrix.shape[0]), n_batches):
        if len(batch_indices) < config.atlas.pca_components:
            raise ValueError("PCA fit batch is smaller than n_components")
        model.partial_fit(fit_matrix[batch_indices].toarray())
    del fit_parts, fit_matrix
    gc.collect()

    temporary = pca_path.with_name(pca_path.name + ".partial")
    if temporary.exists():
        temporary.unlink()
    output = np.lib.format.open_memmap(
        temporary,
        mode="w+",
        dtype=np.float32,
        shape=(len(obs), config.atlas.pca_components),
    )
    for offset, matrix in iter_hvg_chunks(config, manifest, chunk_cells=2048):
        transformed = model.transform(_normalize_log1p(matrix, config.atlas.target_sum).toarray())
        output[offset : offset + len(transformed)] = transformed.astype(np.float32)
    output.flush()
    del output
    os.replace(temporary, pca_path)
    components_path = root / "pca_unintegrated_components.npy"
    _write_npy_atomic(components_path, model.components_.astype(np.float32))
    meta = {
        "schema_version": 1,
        "created_at": utc_now(),
        "input_manifest_hash": manifest["input_manifest_hash"],
        "n_cells": len(obs),
        "n_hvgs": config.atlas.hvg_count,
        "n_components": config.atlas.pca_components,
        "fit_cells": int(len(selected)),
        "target_sum": config.atlas.target_sum,
        "method": "chunked_10k_log1p_incremental_pca",
        "pca_sha256": sha256_file(pca_path),
        "components_sha256": sha256_file(components_path),
        "reused": False,
    }
    write_json_atomic(meta_path, meta)
    return meta


def _is_oom(exc: BaseException) -> bool:
    return "out of memory" in str(exc).lower() or type(exc).__name__ == "OutOfMemoryError"


def _clear_torch(*, reset_peak: bool = False) -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if reset_peak:
                torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass
    gc.collect()


def _history_to_csv(model: Any, output_dir: Path, prefix: str) -> list[str]:
    paths: list[str] = []
    history = getattr(model, "history", None)
    if history is None:
        return paths
    for name, value in dict(history).items():
        path = output_dir / f"{prefix}_{name}.csv"
        frame = value if isinstance(value, pd.DataFrame) else pd.DataFrame(value)
        frame.to_csv(path, index=True, encoding="utf-8", lineterminator="\n")
        paths.append(str(path.resolve()))
    return paths


def _save_model_atomic(model: Any, final_dir: Path, allowed_root: Path) -> None:
    final_dir.parent.mkdir(parents=True, exist_ok=True)
    partial = final_dir.with_name(final_dir.name + ".partial")
    if partial.exists():
        safe_remove_generated(partial, allowed_root)
    model.save(partial, overwrite=True, save_anndata=False)
    if final_dir.exists():
        safe_remove_generated(final_dir, allowed_root)
    os.replace(partial, final_dir)


def _train_scvi_once(
    config: CosraConfig,
    adapter: Any,
    *,
    batch_key: str,
    seed: int,
    batch_size: int,
) -> Any:
    import scvi
    import torch

    scvi.settings.seed = seed
    torch.set_float32_matmul_precision("high")
    scvi.model.SCVI.setup_anndata(
        adapter,
        layer="counts",
        batch_key=batch_key,
        labels_key="atlas_l2_seed",
        categorical_covariate_keys=["assay_mode"],
    )
    model = scvi.model.SCVI(
        adapter,
        n_hidden=config.atlas.hidden_units,
        n_latent=config.atlas.latent_dimensions,
        n_layers=config.atlas.hidden_layers,
        dropout_rate=config.atlas.dropout_rate,
        dispersion="gene",
        gene_likelihood="nb",
        use_observed_lib_size=True,
    )
    model.train(
        max_epochs=config.atlas.scvi_max_epochs,
        batch_size=batch_size,
        train_size=config.atlas.train_fraction,
        validation_size=1.0 - config.atlas.train_fraction,
        early_stopping=True,
        early_stopping_patience=config.atlas.scvi_early_stopping_patience,
        check_val_every_n_epoch=1,
        accelerator="gpu",
        devices=1,
        enable_checkpointing=False,
        logger=False,
    )
    return model


def _train_scanvi_once(
    config: CosraConfig,
    scvi_model: Any,
    adapter: Any,
    *,
    seed: int,
    batch_size: int,
) -> Any:
    import scvi

    scvi.settings.seed = seed
    model = scvi.model.SCANVI.from_scvi_model(
        scvi_model,
        adata=adapter,
        labels_key="atlas_l2_seed",
        unlabeled_category="Unknown",
    )
    model.train(
        max_epochs=config.atlas.scanvi_max_epochs,
        n_samples_per_label=config.atlas.samples_per_label,
        batch_size=batch_size,
        train_size=config.atlas.train_fraction,
        validation_size=1.0 - config.atlas.train_fraction,
        accelerator="gpu",
        devices=1,
        enable_checkpointing=False,
        logger=False,
    )
    return model


def train_model_chain(
    config: CosraConfig,
    manifest: dict[str, Any],
    obs: pd.DataFrame,
    *,
    batch_key: str,
    seed: int,
    force: bool = False,
) -> dict[str, Any]:
    root = atlas_root(config)
    model_root = root / "models"
    run_name = f"{batch_key}_seed{seed}"
    run_dir = model_root / run_name
    scvi_dir = run_dir / "scvi"
    scanvi_dir = run_dir / "scanvi_l2"
    scvi_latent_path = root / f"X_scvi_{run_name}.npy"
    scanvi_latent_path = root / f"X_scanvi_{run_name}.npy"
    predictions_path = root / f"scanvi_predictions_{run_name}.parquet"
    manifest_path = run_dir / "model_manifest.json"
    if all(path.exists() for path in [scvi_dir, scanvi_dir, scvi_latent_path, scanvi_latent_path, predictions_path, manifest_path]) and not force:
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing.get("input_manifest_hash") == manifest["input_manifest_hash"]:
            if "hvg_cache_access_mode" not in existing:
                cache_manifest = ensure_hvg_backed_cache(config, manifest, obs)
                cache_access_mode = hvg_cache_access_mode(config, cache_manifest)
                existing["hvg_cache_access_mode"] = cache_access_mode
                existing["hvg_cache_size_bytes"] = cache_manifest["total_size_bytes"]
                existing["hvg_cache_estimated_csr_bytes"] = cache_manifest[
                    "estimated_in_memory_csr_bytes"
                ]
                write_json_atomic(manifest_path, existing)
            return existing | {"reused": True}

    cache_manifest = ensure_hvg_backed_cache(config, manifest, obs)
    cache_access_mode = hvg_cache_access_mode(config, cache_manifest)
    run_dir.mkdir(parents=True, exist_ok=True)
    resource_path = run_dir / "resource_usage.json"
    with ResourceMonitor(
        resource_path,
        config.paths.output_dir,
        max_ram_gb=config.resources.max_ram_gb,
        max_gpu_gb=config.resources.max_gpu_gb,
    ):
        with AtlasCollectionContext(config, manifest, obs) as adapter:
            batch_size = config.atlas.batch_size
            _clear_torch(reset_peak=True)
            try:
                scvi_model = _train_scvi_once(
                    config, adapter, batch_key=batch_key, seed=seed, batch_size=batch_size
                )
            except Exception as exc:
                if not _is_oom(exc) or batch_size == config.atlas.fallback_batch_size:
                    raise
                _clear_torch()
                adapter.uns = {}
                batch_size = config.atlas.fallback_batch_size
                scvi_model = _train_scvi_once(
                    config, adapter, batch_key=batch_key, seed=seed, batch_size=batch_size
                )
            scvi_latent = scvi_model.get_latent_representation(batch_size=max(batch_size, 512))
            _write_npy_atomic(scvi_latent_path, np.asarray(scvi_latent, dtype=np.float32))
            scvi_history = _history_to_csv(scvi_model, run_dir, "scvi")
            _save_model_atomic(scvi_model, scvi_dir, model_root)

            try:
                scanvi_model = _train_scanvi_once(
                    config, scvi_model, adapter, seed=seed, batch_size=batch_size
                )
            except Exception as exc:
                if not _is_oom(exc) or batch_size == config.atlas.fallback_batch_size:
                    raise
                _clear_torch()
                batch_size = config.atlas.fallback_batch_size
                scanvi_model = _train_scanvi_once(
                    config, scvi_model, adapter, seed=seed, batch_size=batch_size
                )
            scanvi_latent = scanvi_model.get_latent_representation(batch_size=max(batch_size, 512))
            probabilities = scanvi_model.predict(soft=True, batch_size=max(batch_size, 512))
            if not isinstance(probabilities, pd.DataFrame):
                probabilities = pd.DataFrame(probabilities, index=obs.index)
            probabilities.index = obs.index
            _write_npy_atomic(scanvi_latent_path, np.asarray(scanvi_latent, dtype=np.float32))
            _write_parquet_atomic(predictions_path, probabilities.astype(np.float32), index=True)
            scanvi_history = _history_to_csv(scanvi_model, run_dir, "scanvi")
            _save_model_atomic(scanvi_model, scanvi_dir, model_root)
            labels = list(map(str, probabilities.columns))
            del scanvi_model, scvi_model, scanvi_latent, scvi_latent, probabilities
            _clear_torch()

    result = {
        "schema_version": 1,
        "created_at": utc_now(),
        "input_manifest_hash": manifest["input_manifest_hash"],
        "batch_key": batch_key,
        "categorical_covariates": ["assay_mode"],
        "seed": seed,
        "batch_size_used": batch_size,
        "n_hidden": config.atlas.hidden_units,
        "n_layers": config.atlas.hidden_layers,
        "n_latent": config.atlas.latent_dimensions,
        "gene_likelihood": "nb",
        "dispersion": "gene",
        "hvg_cache_access_mode": cache_access_mode,
        "hvg_cache_size_bytes": cache_manifest["total_size_bytes"],
        "hvg_cache_estimated_csr_bytes": cache_manifest[
            "estimated_in_memory_csr_bytes"
        ],
        "labels": labels,
        "scvi_model": str(scvi_dir.resolve()),
        "scanvi_model": str(scanvi_dir.resolve()),
        "scvi_latent": str(scvi_latent_path.resolve()),
        "scanvi_latent": str(scanvi_latent_path.resolve()),
        "predictions": str(predictions_path.resolve()),
        "scvi_latent_sha256": sha256_file(scvi_latent_path),
        "scanvi_latent_sha256": sha256_file(scanvi_latent_path),
        "predictions_sha256": sha256_file(predictions_path),
        "scvi_history": scvi_history,
        "scanvi_history": scanvi_history,
        "resource_usage": str(resource_path.resolve()),
        "reused": False,
    }
    write_json_atomic(manifest_path, result)
    return result


def _knn_indices(embedding: np.ndarray, neighbors: int) -> np.ndarray:
    from sklearn.neighbors import NearestNeighbors

    model = NearestNeighbors(n_neighbors=min(neighbors + 1, len(embedding)), n_jobs=-1)
    model.fit(embedding)
    indices = model.kneighbors(return_distance=False)
    if indices.shape[1] > neighbors:
        indices = indices[:, 1 : neighbors + 1]
    return indices.astype(np.int32, copy=False)


def _normalized_lisi(labels: np.ndarray, neighbors: np.ndarray, *, mixing: bool) -> float:
    codes, uniques = pd.factorize(labels, sort=True)
    if len(uniques) <= 1:
        return 1.0
    values = np.empty(len(neighbors), dtype=np.float32)
    denominator = max(min(len(uniques), neighbors.shape[1]) - 1, 1)
    for index, row in enumerate(neighbors):
        counts = np.bincount(codes[row], minlength=len(uniques)).astype(np.float32)
        probabilities = counts[counts > 0] / max(float(counts.sum()), 1.0)
        lisi = 1.0 / max(float(np.square(probabilities).sum()), 1e-12)
        scaled = np.clip((lisi - 1.0) / denominator, 0.0, 1.0)
        values[index] = scaled if mixing else 1.0 - scaled
    return float(values.mean())


def _silhouette_scaled(
    embedding: np.ndarray,
    labels: np.ndarray,
    *,
    batch: bool,
    seed: int,
    maximum: int = 10_000,
) -> float:
    from sklearn.metrics import silhouette_score

    if len(np.unique(labels)) <= 1:
        return 1.0
    if len(embedding) > maximum:
        rng = np.random.default_rng(seed)
        selected = np.sort(rng.choice(len(embedding), size=maximum, replace=False))
        embedding = embedding[selected]
        labels = labels[selected]
    score = float(silhouette_score(embedding, labels, metric="euclidean"))
    return float(np.clip(1.0 - abs(score), 0.0, 1.0)) if batch else float(
        np.clip((score + 1.0) / 2.0, 0.0, 1.0)
    )


def _majority_macro_f1(labels: np.ndarray, neighbors: np.ndarray) -> float:
    from sklearn.metrics import f1_score

    codes, uniques = pd.factorize(labels, sort=True)
    predictions = np.empty(len(labels), dtype=np.int32)
    for index, row in enumerate(neighbors):
        predictions[index] = int(np.bincount(codes[row], minlength=len(uniques)).argmax())
    return float(f1_score(codes, predictions, average="macro", zero_division=0))


def _covariate_enrichment(
    frame: pd.DataFrame,
    embedding: np.ndarray,
    *,
    seed: int,
) -> float:
    rng = np.random.default_rng(seed)
    scores: list[float] = []
    for covariate in ("age_stage", "genotype", "treatment", "condition_role"):
        values = frame[covariate].fillna("").astype(str)
        usable = ~values.str.lower().isin({"", "unknown", "nan", "none", "unresolved"})
        usable_rows = np.flatnonzero(usable.to_numpy())
        local = frame.iloc[usable_rows].copy()
        local["_atlas_row"] = usable_rows
        for _, group in local.groupby(
            ["cohort_id", "cell_type_level_2"], observed=True, sort=True
        ):
            rows = group["_atlas_row"].to_numpy(dtype=np.int64)
            local_values = values.iloc[rows].to_numpy()
            counts = pd.Series(local_values).value_counts()
            if len(counts) < 2 or (counts < 20).any() or len(rows) < 50:
                continue
            if len(rows) > 2_000:
                rows = np.sort(rng.choice(rows, size=2_000, replace=False))
                local_values = values.iloc[rows].to_numpy()
            neighbors = _knn_indices(embedding[rows], min(15, len(rows) - 1))
            same = float(np.mean(local_values[neighbors] == local_values[:, None]))
            probabilities = pd.Series(local_values).value_counts(normalize=True).to_numpy()
            expected = float(np.square(probabilities).sum())
            enrichment = (same - expected) / max(1.0 - expected, 1e-6)
            scores.append(float(np.clip(enrichment, 0.0, 1.0)))
    return float(np.mean(scores)) if scores else 1.0


def representation_metrics(
    config: CosraConfig,
    obs: pd.DataFrame,
    baseline: np.ndarray,
    integrated: np.ndarray,
    *,
    batch_key: str,
    seed: int = 0,
    maximum_cells: int = 60_000,
) -> dict[str, Any]:
    selected = _stratified_indices(
        obs,
        maximum=min(maximum_cells, len(obs)),
        group_columns=["cohort_id", "cell_type_level_2"],
        seed=seed,
    )
    frame = obs.iloc[selected].reset_index(drop=True)
    base = np.asarray(baseline[selected], dtype=np.float32)
    integ = np.asarray(integrated[selected], dtype=np.float32)
    base_neighbors = _knn_indices(base, config.atlas.neighbors)
    integrated_neighbors = _knn_indices(integ, config.atlas.neighbors)
    batch_labels = frame[batch_key].astype(str).to_numpy()
    biology_labels = frame["atlas_l2_seed"].fillna("Unknown").astype(str).to_numpy()
    lineage_labels = frame["cell_type_level_1"].fillna("Unknown").astype(str).to_numpy()

    def metrics_for(embedding: np.ndarray, neighbors: np.ndarray) -> dict[str, Any]:
        batch_lisi = _normalized_lisi(batch_labels, neighbors, mixing=True)
        batch_asw = _silhouette_scaled(
            embedding, batch_labels, batch=True, seed=seed
        )
        batch_different = float(np.mean(batch_labels[neighbors] != batch_labels[:, None]))
        seeded = biology_labels != "Unknown"
        if seeded.sum() < 2:
            raise ValueError("integration metrics require at least two supervised atlas cells")
        bio_embedding = embedding[seeded]
        bio_labels = biology_labels[seeded]
        bio_neighbors = _knn_indices(
            bio_embedding, min(config.atlas.neighbors, len(bio_embedding) - 1)
        )
        bio_lisi = _normalized_lisi(bio_labels, bio_neighbors, mixing=False)
        bio_asw = _silhouette_scaled(
            bio_embedding, bio_labels, batch=False, seed=seed
        )
        bio_purity = float(np.mean(bio_labels[bio_neighbors] == bio_labels[:, None]))
        isolated_f1 = _majority_macro_f1(bio_labels, bio_neighbors)
        lineage_purity: dict[str, float] = {}
        for lineage in sorted(np.unique(lineage_labels)):
            rows = lineage_labels == lineage
            lineage_purity[lineage] = float(
                np.mean(lineage_labels[neighbors[rows]] == lineage)
            ) if rows.any() else math.nan
        return {
            "batch_lisi": batch_lisi,
            "batch_asw": batch_asw,
            "batch_neighbor_mixing": batch_different,
            "batch_composite": float(np.mean([batch_lisi, batch_asw, batch_different])),
            "biology_clisi": bio_lisi,
            "biology_asw": bio_asw,
            "biology_neighbor_purity": bio_purity,
            "isolated_label_macro_f1": isolated_f1,
            "biology_composite": float(np.mean([bio_lisi, bio_asw, bio_purity, isolated_f1])),
            "lineage_purity": lineage_purity,
            "biological_covariate_enrichment": _covariate_enrichment(
                frame, embedding, seed=seed
            ),
        }

    baseline_metrics = metrics_for(base, base_neighbors)
    integrated_metrics = metrics_for(integ, integrated_neighbors)
    batch_gain = integrated_metrics["batch_composite"] - baseline_metrics["batch_composite"]
    biology_retention = integrated_metrics["biology_composite"] / max(
        baseline_metrics["biology_composite"], 1e-6
    )
    covariate_retention = integrated_metrics["biological_covariate_enrichment"] / max(
        baseline_metrics["biological_covariate_enrichment"], 1e-6
    )
    lineage_drops = {
        lineage: baseline_metrics["lineage_purity"].get(lineage, 0.0)
        - integrated_metrics["lineage_purity"].get(lineage, 0.0)
        for lineage in baseline_metrics["lineage_purity"]
    }
    max_lineage_drop = max(lineage_drops.values(), default=0.0)
    gates = {
        "batch_gain": batch_gain >= config.atlas.batch_composite_min_gain,
        "biology_retention": biology_retention >= config.atlas.biology_retention_min,
        "biological_covariate_retention": covariate_retention
        >= config.atlas.biological_covariate_retention_min,
        "lineage_drop": max_lineage_drop <= config.atlas.lineage_drop_max,
    }
    return {
        "schema_version": 1,
        "created_at": utc_now(),
        "batch_key": batch_key,
        "n_metric_cells": int(len(selected)),
        "baseline": baseline_metrics,
        "integrated": integrated_metrics,
        "batch_composite_gain": batch_gain,
        "biology_retention": biology_retention,
        "biological_covariate_retention": covariate_retention,
        "lineage_drops": lineage_drops,
        "max_lineage_drop": max_lineage_drop,
        "gates": gates,
        "passed": all(gates.values()),
    }


def evaluate_model_chain(
    config: CosraConfig,
    obs: pd.DataFrame,
    chain: dict[str, Any],
) -> dict[str, Any]:
    baseline = np.load(atlas_root(config) / "X_pca_unintegrated.npy", mmap_mode="r")
    integrated = np.load(recorded_path(chain["scanvi_latent"]), mmap_mode="r")
    result = representation_metrics(
        config,
        obs,
        baseline,
        integrated,
        batch_key=str(chain["batch_key"]),
        seed=int(chain["seed"]),
    )
    path = recorded_path(chain["scanvi_latent"]).parent / f"integration_metrics_{chain['batch_key']}_seed{chain['seed']}.json"
    write_json_atomic(path, result)
    return result | {"path": str(path.resolve())}


def expected_calibration_error(
    truth: np.ndarray,
    prediction: np.ndarray,
    probability: np.ndarray,
    *,
    bins: int = 10,
) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = len(truth)
    value = 0.0
    for lower, upper in zip(edges[:-1], edges[1:], strict=True):
        selected = (probability >= lower) & (
            (probability < upper) if upper < 1 else (probability <= upper)
        )
        if not selected.any():
            continue
        accuracy = float(np.mean(truth[selected] == prediction[selected]))
        confidence = float(np.mean(probability[selected]))
        value += selected.sum() / max(total, 1) * abs(accuracy - confidence)
    return float(value)


def _cv_metrics(table: pd.DataFrame, config: CosraConfig) -> dict[str, Any]:
    from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score

    truth = table["truth"].astype(str).to_numpy()
    prediction = table["prediction"].astype(str).to_numpy()
    probability = table["probability"].to_numpy(float)
    labels = sorted(np.unique(truth))
    counts = pd.Series(truth).value_counts()
    recalls = recall_score(truth, prediction, labels=labels, average=None, zero_division=0)
    per_class = {
        label: {"n_cells": int(counts.get(label, 0)), "recall": float(recall)}
        for label, recall in zip(labels, recalls, strict=True)
    }
    eligible_recalls = [
        item["recall"]
        for item in per_class.values()
        if item["n_cells"] >= config.atlas.cv_recall_min_cells
    ]
    macro_f1 = float(f1_score(truth, prediction, average="macro", zero_division=0))
    balanced = float(balanced_accuracy_score(truth, prediction))
    ece = expected_calibration_error(truth, prediction, probability)
    minimum_recall = min(eligible_recalls, default=1.0)
    gates = {
        "macro_f1": macro_f1 >= config.atlas.cv_macro_f1_min,
        "balanced_accuracy": balanced >= config.atlas.cv_balanced_accuracy_min,
        "minimum_supported_class_recall": minimum_recall >= config.atlas.cv_class_recall_min,
        "expected_calibration_error": ece <= config.atlas.cv_ece_max,
    }
    return {
        "macro_f1": macro_f1,
        "balanced_accuracy": balanced,
        "expected_calibration_error": ece,
        "minimum_supported_class_recall": minimum_recall,
        "per_class": per_class,
        "gates": gates,
        "passed": all(gates.values()),
    }


def run_cross_validation(
    config: CosraConfig,
    manifest: dict[str, Any],
    obs: pd.DataFrame,
    *,
    batch_key: str,
    scvi_model_dir: Path,
    force: bool = False,
) -> dict[str, Any]:
    import scvi

    root = atlas_root(config)
    output_path = root / "cross_validation_metrics.json"
    predictions_path = root / "cross_validation_predictions.parquet"
    if output_path.exists() and predictions_path.exists() and not force:
        existing = json.loads(output_path.read_text(encoding="utf-8"))
        if existing.get("input_manifest_hash") == manifest["input_manifest_hash"] and existing.get("batch_key") == batch_key:
            return existing | {"reused": True}

    fold_table = pd.read_csv(root / "validation_folds.csv")
    original_seed = obs["atlas_l2_seed"].astype(str)
    fold_results: list[pd.DataFrame] = []
    fold_metrics: list[dict[str, Any]] = []
    resource_path = root / "cross_validation_resource_usage.json"
    _clear_torch(reset_peak=True)
    with ResourceMonitor(
        resource_path,
        config.paths.output_dir,
        max_ram_gb=config.resources.max_ram_gb,
        max_gpu_gb=config.resources.max_gpu_gb,
    ):
        for fold in sorted(fold_table["fold"].unique()):
            held_cohorts = set(
                fold_table.loc[fold_table["fold"].eq(fold), "cohort_id"].astype(str)
            )
            held = obs["cohort_id"].astype(str).isin(held_cohorts)
            labels = original_seed.copy()
            labels.loc[held] = "Unknown"
            with AtlasCollectionContext(config, manifest, obs, label_values=labels) as adapter:
                scvi.model.SCVI.setup_anndata(
                    adapter,
                    layer="counts",
                    batch_key=batch_key,
                    labels_key="atlas_l2_seed",
                    categorical_covariate_keys=["assay_mode"],
                )
                scvi_model = scvi.model.SCVI.load(scvi_model_dir, adata=adapter)
                scanvi_model = _train_scanvi_once(
                    config,
                    scvi_model,
                    adapter,
                    seed=config.random_seed,
                    batch_size=config.atlas.batch_size,
                )
                validation_rows = np.flatnonzero(
                    held.to_numpy() & original_seed.ne("Unknown").to_numpy()
                )
                probabilities = scanvi_model.predict(
                    indices=validation_rows,
                    soft=True,
                    batch_size=max(config.atlas.batch_size, 512),
                )
                if not isinstance(probabilities, pd.DataFrame):
                    probabilities = pd.DataFrame(probabilities)
                values = probabilities.to_numpy(float)
                top_indices = values.argmax(axis=1)
                prediction = np.asarray(probabilities.columns.astype(str))[top_indices]
                top_probability = values[np.arange(len(values)), top_indices]
                table = pd.DataFrame(
                    {
                        "cell_id": obs.index[validation_rows].astype(str),
                        "fold": int(fold),
                        "cohort_id": obs.iloc[validation_rows]["cohort_id"].astype(str).to_numpy(),
                        "truth": original_seed.iloc[validation_rows].to_numpy(),
                        "prediction": prediction,
                        "probability": top_probability.astype(np.float32),
                    }
                )
                fold_results.append(table)
                fold_metric = _cv_metrics(table, config)
                fold_metrics.append(
                    {
                        "fold": int(fold),
                        "held_cohorts": sorted(held_cohorts),
                        "n_validation_cells": int(len(table)),
                        **fold_metric,
                    }
                )
                del scanvi_model, scvi_model, probabilities
                _clear_torch()
    combined = pd.concat(fold_results, ignore_index=True)
    aggregate = _cv_metrics(combined, config)
    _write_parquet_atomic(predictions_path, combined, index=False)
    result = {
        "schema_version": 1,
        "created_at": utc_now(),
        "input_manifest_hash": manifest["input_manifest_hash"],
        "batch_key": batch_key,
        "folds": fold_metrics,
        "aggregate": aggregate,
        "passed": aggregate["passed"] and all(item["passed"] for item in fold_metrics),
        "predictions": str(predictions_path.resolve()),
        "predictions_sha256": sha256_file(predictions_path),
        "resource_usage": str(resource_path.resolve()),
        "reused": False,
    }
    write_json_atomic(output_path, result)
    return result
