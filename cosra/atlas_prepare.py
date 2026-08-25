"""Low-memory preparation for the global CoSRA mouse cochlea atlas."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import anndata as ad
import h5py
import numpy as np
import pandas as pd

from .catalog import Catalog
from .config import CosraConfig, ROOT
from .simple_repair import normalize_age_stage
from .utils import atomic_output, sha256_file, sha256_text, utc_now, write_json_atomic


ATLAS_ID = "mouse_cochlea"
EXPECTED_COHORTS = 15
EXPECTED_CELLS = 321_152
EXPECTED_GENES = 32_285
EXPECTED_NNZ = 826_289_153
EXPECTED_SAMPLES = 46
EXPECTED_ABUNDANCE_ELIGIBLE = 253_848


def atlas_root(config: CosraConfig) -> Path:
    return config.paths.output_dir / "atlas" / f"v{config.atlas.version}"


def atlas_cache(config: CosraConfig) -> Path:
    return config.paths.output_dir / "cache" / "atlas" / f"v{config.atlas.version}"


def locate_cohort_h5ads(config: CosraConfig) -> list[Path]:
    paths = sorted((config.paths.output_dir / "cohorts").glob("*/*.annotated.h5ad"))
    if not paths:
        raise FileNotFoundError("no formal cohort H5AD files were found")
    duplicated = [str(path.parent) for path in paths if len(list(path.parent.glob("*.annotated.h5ad"))) != 1]
    if duplicated:
        raise ValueError(f"cohort directories must contain exactly one formal H5AD: {duplicated}")
    return paths


def cohort_id_from_path(path: Path) -> str:
    return path.parent.name


def assay_mode_from_cohort(cohort_id: str) -> str:
    lowered = cohort_id.lower()
    if "__nucleus__" in lowered and "__10x_multiome_gex" in lowered:
        return "nucleus_multiome_rna"
    if "__nucleus__" in lowered:
        return "nucleus_10x_rna"
    if "__cell__" in lowered:
        return "cell_10x_rna"
    raise ValueError(f"cannot derive assay_mode from cohort id: {cohort_id}")


def build_l2_seed(obs: pd.DataFrame, active_l2: set[str]) -> tuple[pd.Series, pd.Series]:
    resolution = obs["annotation_resolution"].astype(str)
    confidence = obs["annotation_confidence"].astype(str)
    l2 = obs["cell_type_level_2"].fillna("").astype(str)
    seed = pd.Series("Unknown", index=obs.index, dtype="object")
    source = pd.Series("unlabeled", index=obs.index, dtype="object")

    confirmed = confidence.eq("Confirmed") & resolution.isin(["L2", "L3"]) & l2.isin(active_l2)
    probable_l3 = confidence.eq("Probable") & resolution.eq("L3") & l2.isin(active_l2)
    developmental = l2.eq("Developmental epithelial cell") & resolution.eq("L2")
    developmental &= l2.isin(active_l2)

    seed.loc[confirmed] = l2.loc[confirmed]
    source.loc[confirmed] = "confirmed_current_level"
    seed.loc[probable_l3] = l2.loc[probable_l3]
    source.loc[probable_l3] = "probable_l3_parent_l2"
    seed.loc[developmental] = l2.loc[developmental]
    source.loc[developmental] = "developmental_provisional_anchor"
    return seed.astype("category"), source.astype("category")


def _var_hash(var_names: pd.Index) -> str:
    return hashlib.sha256("\n".join(map(str, var_names)).encode("utf-8")).hexdigest()


def _safe_bool(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(bool)
    return series.fillna(False).astype(str).str.lower().isin({"true", "1", "yes"})


def _relative_project_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path.resolve())


def inspect_inputs(
    config: CosraConfig,
    catalog: Catalog,
    *,
    full_hash: bool = True,
    strict_expected: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    paths = locate_cohort_h5ads(config)
    active_l2_table = catalog.cell_types.loc[
        catalog.cell_types["status"].eq("active")
        & catalog.cell_types["annotation_level"].eq("L2")
    ]
    active_l2 = set(active_l2_table["display_name"].astype(str))
    if strict_expected and len(active_l2) != 16:
        raise ValueError(f"expected 16 active L2 labels, found {len(active_l2)}")

    obs_parts: list[pd.DataFrame] = []
    var_parts: list[pd.DataFrame] = []
    inputs: list[dict[str, Any]] = []
    seen_cells: set[str] = set()
    reference_var_names: pd.Index | None = None
    reference_var_hash = ""
    embedded_lock: dict[str, str] | None = None
    total_nnz = 0

    for path in paths:
        cohort_id = cohort_id_from_path(path)
        assay_mode = assay_mode_from_cohort(cohort_id)
        backed = ad.read_h5ad(path, backed="r")
        try:
            if not backed.obs_names.is_unique:
                raise ValueError(f"non-unique cell index in {path}")
            overlap = seen_cells.intersection(map(str, backed.obs_names))
            if overlap:
                raise ValueError(f"cell index overlaps between cohorts: {next(iter(overlap))}")
            seen_cells.update(map(str, backed.obs_names))
            current_hash = _var_hash(backed.var_names)
            if reference_var_names is None:
                reference_var_names = backed.var_names.copy()
                reference_var_hash = current_hash
            elif current_hash != reference_var_hash or not backed.var_names.equals(reference_var_names):
                raise ValueError(f"gene order differs in {path}")
            if not _safe_bool(backed.obs["qc_pass"]).all():
                raise ValueError(f"non-QC-pass cells remain in {path}")
            if _safe_bool(backed.obs["doublet_confirmed"]).any():
                raise ValueError(f"confirmed doublets remain in {path}")
            cosra_uns = dict(backed.uns.get("cosra", {}))
            current_lock = {
                "catalog_version": str(cosra_uns.get("catalog_version", "")),
                "catalog_hash": str(cosra_uns.get("catalog_hash", "")),
                "source_config_hash": str(cosra_uns.get("config_hash", "")),
                "preprocessing_config_hash": str(
                    cosra_uns.get("preprocessing_config_hash", "")
                ),
            }
            if not all(current_lock.values()):
                raise ValueError(f"missing embedded CoSRA provenance lock in {path}")
            if embedded_lock is None:
                embedded_lock = current_lock
            elif current_lock != embedded_lock:
                raise ValueError(
                    f"catalog/config provenance differs in {path}: "
                    f"{current_lock} != {embedded_lock}"
                )
            if current_lock["catalog_version"] != catalog.version:
                raise ValueError(
                    f"input catalog version differs from active vocabulary: "
                    f"{current_lock['catalog_version']} != {catalog.version}"
                )
            if current_lock["catalog_hash"] != catalog.digest:
                raise ValueError(
                    "input catalog hash differs from active cell-type vocabulary"
                )

            obs = backed.obs.copy()
            seed, seed_source = build_l2_seed(obs, active_l2)
            obs["cohort_id"] = cohort_id
            obs["assay_mode"] = assay_mode
            obs["age_stage"] = obs.get("age", pd.Series("", index=obs.index)).map(normalize_age_stage)
            obs["atlas_l2_seed"] = seed
            obs["atlas_seed_source"] = seed_source
            obs["atlas_source_h5ad"] = _relative_project_path(path)
            obs["atlas_source_row"] = np.arange(backed.n_obs, dtype=np.int32)
            obs_parts.append(obs)

            var = backed.var.copy()
            rank = pd.to_numeric(var.get("highly_variable_rank"), errors="coerce")
            hvg = _safe_bool(var.get("highly_variable", pd.Series(False, index=var.index)))
            excluded = _safe_bool(
                var.get("technical_graph_excluded", pd.Series(False, index=var.index))
            )
            denominator = max(float(np.nanmax(rank.to_numpy())) if rank.notna().any() else 1.0, 1.0)
            var_parts.append(
                pd.DataFrame(
                    {
                        "gene_id": var.index.astype(str),
                        "gene_symbol": var.get(
                            "gene_symbol", var.get("gene_symbols", pd.Series("", index=var.index))
                        ).astype(str).to_numpy(),
                        "cohort_id": cohort_id,
                        "highly_variable": hvg.to_numpy(),
                        "rank": rank.to_numpy(dtype=float),
                        "rank_percentile": (rank / denominator).to_numpy(dtype=float),
                        "technical_graph_excluded": excluded.to_numpy(),
                    },
                    index=var.index,
                )
            )
            n_obs, n_vars = int(backed.n_obs), int(backed.n_vars)
        finally:
            backed.file.close()

        with h5py.File(path, "r") as handle:
            x = handle["X"]
            encoding = str(x.attrs.get("encoding-type", ""))
            if "csr" not in encoding:
                raise ValueError(f"atlas requires CSR X in {path}: {encoding}")
            shape = tuple(int(value) for value in x.attrs["shape"])
            nnz = int(x["data"].shape[0])
            if shape != (n_obs, n_vars):
                raise ValueError(f"X shape mismatch in {path}: {shape} != {(n_obs, n_vars)}")
            if not np.issubdtype(x["data"].dtype, np.integer):
                raise ValueError(f"atlas requires integer counts in {path}: {x['data'].dtype}")
            for start in range(0, nnz, 8_000_000):
                values = x["data"][start : min(start + 8_000_000, nnz)]
                if values.size and np.min(values) < 0:
                    raise ValueError(f"negative count detected in {path}")
            total_nnz += nnz
        stat = path.stat()
        inputs.append(
            {
                "cohort_id": cohort_id,
                "path": str(path.resolve()),
                "relative_path": _relative_project_path(path),
                "size_bytes": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
                "sha256": sha256_file(path) if full_hash else "",
                "n_cells": n_obs,
                "n_genes": n_vars,
                "nnz": nnz,
                "var_hash": current_hash,
                "assay_mode": assay_mode,
                **current_lock,
            }
        )

    all_obs = pd.concat(obs_parts, axis=0, copy=False)
    all_var = pd.concat(var_parts, axis=0, ignore_index=True)
    if not all_obs.index.is_unique:
        raise ValueError("global atlas cell index is not unique")
    if strict_expected:
        actual = {
            "cohorts": len(paths),
            "cells": len(all_obs),
            "genes": len(reference_var_names) if reference_var_names is not None else 0,
            "nnz": total_nnz,
            "samples": int(all_obs["sample_id"].astype(str).nunique()),
            "abundance_eligible": int(_safe_bool(all_obs["abundance_eligible"]).sum()),
        }
        expected = {
            "cohorts": EXPECTED_COHORTS,
            "cells": EXPECTED_CELLS,
            "genes": EXPECTED_GENES,
            "nnz": EXPECTED_NNZ,
            "samples": EXPECTED_SAMPLES,
            "abundance_eligible": EXPECTED_ABUNDANCE_ELIGIBLE,
        }
        if actual != expected:
            raise ValueError(f"atlas input lock mismatch: actual={actual}, expected={expected}")
    return all_obs, all_var, inputs


def build_consensus_hvgs(
    var_long: pd.DataFrame,
    *,
    hvg_count: int,
    mandatory_per_cohort: int,
) -> pd.DataFrame:
    grouped = var_long.groupby("gene_id", sort=False)
    summary = grouped.agg(
        gene_symbol=("gene_symbol", "first"),
        technical_graph_excluded=("technical_graph_excluded", "max"),
        hvg_cohort_count=("highly_variable", "sum"),
        median_rank_percentile=("rank_percentile", "median"),
        median_hvg_rank=("rank", "median"),
    )
    summary["mandatory"] = False
    eligible = ~summary["technical_graph_excluded"].astype(bool)
    mandatory: set[str] = set()
    for _, cohort in var_long.loc[~var_long["technical_graph_excluded"]].groupby(
        "cohort_id", sort=True
    ):
        ranked = cohort.loc[cohort["rank"].notna()].sort_values(
            ["rank", "gene_id"], kind="mergesort"
        )
        mandatory.update(ranked.head(mandatory_per_cohort)["gene_id"].astype(str))
    if len(mandatory) > hvg_count:
        raise ValueError(
            f"mandatory HVG union exceeds atlas hvg_count: {len(mandatory)} > {hvg_count}"
        )
    summary.loc[summary.index.isin(mandatory), "mandatory"] = True
    candidates = summary.loc[eligible].copy()
    candidates["median_rank_percentile"] = candidates["median_rank_percentile"].fillna(np.inf)
    candidates["median_hvg_rank"] = candidates["median_hvg_rank"].fillna(np.inf)
    candidates["gene_id_sort"] = candidates.index.astype(str)
    candidates = candidates.sort_values(
        ["mandatory", "hvg_cohort_count", "median_rank_percentile", "median_hvg_rank", "gene_id_sort"],
        ascending=[False, False, True, True, True],
        kind="mergesort",
    )
    selected = set(candidates.head(hvg_count).index.astype(str))
    if not mandatory.issubset(selected):
        raise AssertionError("mandatory consensus HVGs were not retained")
    if len(selected) != hvg_count:
        raise ValueError(f"only {len(selected)} eligible genes available for {hvg_count} HVGs")
    summary["atlas_hvg"] = summary.index.astype(str).isin(selected)
    summary["atlas_hvg_rank"] = np.nan
    ordered_selected = candidates.loc[candidates.index.astype(str).isin(selected)].index.astype(str)
    summary.loc[ordered_selected, "atlas_hvg_rank"] = np.arange(1, len(ordered_selected) + 1)
    summary.index.name = "gene_id"
    return summary.reset_index()


def assign_cohort_folds(
    obs: pd.DataFrame,
    *,
    n_folds: int,
    seed: int = 0,
    attempts: int = 20_000,
) -> pd.DataFrame:
    cohorts = sorted(obs["cohort_id"].astype(str).unique())
    if len(cohorts) % n_folds != 0:
        raise ValueError("cohort count must be divisible by validation fold count")
    fold_size = len(cohorts) // n_folds
    labeled = obs.loc[obs["atlas_l2_seed"].astype(str).ne("Unknown")]
    classes = sorted(labeled["atlas_l2_seed"].astype(str).unique())
    cell_counts = obs["cohort_id"].astype(str).value_counts().reindex(cohorts).to_numpy(float)
    class_counts = pd.crosstab(
        labeled["cohort_id"].astype(str), labeled["atlas_l2_seed"].astype(str)
    ).reindex(index=cohorts, columns=classes, fill_value=0).to_numpy(float)
    support = class_counts > 0
    total_class = class_counts.sum(axis=0)
    assay = pd.crosstab(obs["cohort_id"].astype(str), obs["assay_mode"].astype(str)).reindex(
        index=cohorts, fill_value=0
    ).to_numpy(float)
    features = np.column_stack(
        [
            cell_counts / max(cell_counts.sum(), 1),
            class_counts / np.maximum(total_class, 1),
            assay / np.maximum(assay.sum(axis=0), 1),
        ]
    )
    target = features.sum(axis=0) / n_folds
    rng = np.random.default_rng(seed)
    best: tuple[float, np.ndarray] | None = None
    for _ in range(attempts):
        permutation = rng.permutation(len(cohorts))
        allocation = np.empty(len(cohorts), dtype=np.int8)
        for fold in range(n_folds):
            allocation[permutation[fold * fold_size : (fold + 1) * fold_size]] = fold
        valid = True
        for fold in range(n_folds):
            held = allocation == fold
            # Every class must retain at least one labeled cohort in training.
            if np.any((support[~held].sum(axis=0) == 0) & (support.sum(axis=0) > 0)):
                valid = False
                break
        if not valid:
            continue
        fold_features = np.vstack([features[allocation == fold].sum(axis=0) for fold in range(n_folds)])
        score = float(np.mean(((fold_features - target) / np.maximum(target, 1e-9)) ** 2))
        if best is None or score < best[0]:
            best = (score, allocation.copy())
    if best is None:
        raise RuntimeError("could not construct a valid cohort-masked validation split")
    allocation = best[1]
    result = pd.DataFrame(
        {
            "cohort_id": cohorts,
            "fold": allocation.astype(int),
            "n_cells": cell_counts.astype(int),
        }
    ).sort_values(["fold", "cohort_id"], kind="mergesort")
    result["split_objective"] = best[0]
    return result.reset_index(drop=True)


def _source_stats_match(manifest: dict[str, Any], paths: list[Path]) -> bool:
    recorded = {str(item.get("path")): item for item in manifest.get("inputs", [])}
    if len(recorded) != len(paths):
        return False
    for path in paths:
        item = recorded.get(str(path.resolve()))
        if item is None:
            return False
        stat = path.stat()
        if int(item.get("size_bytes", -1)) != stat.st_size or int(item.get("mtime_ns", -1)) != stat.st_mtime_ns:
            return False
    return True


def prepare_atlas(
    config: CosraConfig,
    catalog: Catalog,
    *,
    force: bool = False,
    strict_expected: bool = True,
) -> dict[str, Any]:
    root = atlas_root(config)
    root.mkdir(parents=True, exist_ok=True)
    cache = atlas_cache(config)
    cache.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "input_manifest.json"
    paths = locate_cohort_h5ads(config)
    if manifest_path.exists() and not force:
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            existing.get("config_hash") == config.digest
            and existing.get("catalog_version") == catalog.version
            and existing.get("catalog_hash") == catalog.digest
            and _source_stats_match(existing, paths)
            and (root / "atlas_obs.parquet").exists()
            and (root / "atlas_hvgs.csv.gz").exists()
            and (root / "validation_folds.csv").exists()
        ):
            return existing | {"reused": True}

    obs, var_long, inputs = inspect_inputs(
        config, catalog, full_hash=True, strict_expected=strict_expected
    )
    hvg = build_consensus_hvgs(
        var_long,
        hvg_count=config.atlas.hvg_count,
        mandatory_per_cohort=config.atlas.mandatory_hvgs_per_cohort,
    )
    folds = assign_cohort_folds(
        obs, n_folds=config.atlas.validation_folds, seed=config.random_seed
    )
    obs_path = root / "atlas_obs.parquet"
    hvg_path = root / "atlas_hvgs.csv.gz"
    folds_path = root / "validation_folds.csv"
    with atomic_output(obs_path) as partial:
        obs.to_parquet(partial, compression="zstd", index=True)
    with atomic_output(hvg_path) as partial:
        hvg.to_csv(partial, index=False, compression="gzip", encoding="utf-8")
    with atomic_output(folds_path) as partial:
        folds.to_csv(partial, index=False, encoding="utf-8", lineterminator="\n")

    seed_counts = obs["atlas_l2_seed"].astype(str).value_counts().sort_index().to_dict()
    manifest_core = {
        "schema_version": 1,
        "atlas_id": ATLAS_ID,
        "atlas_version": config.atlas.version,
        "config_hash": config.digest,
        "catalog_version": catalog.version,
        "catalog_hash": catalog.digest,
        "source_catalog_version": inputs[0]["catalog_version"],
        "source_catalog_hash": inputs[0]["catalog_hash"],
        "source_config_hash": inputs[0]["source_config_hash"],
        "preprocessing_config_hash": inputs[0]["preprocessing_config_hash"],
        "inputs": inputs,
        "var_hash": inputs[0]["var_hash"],
        "n_cohorts": len(inputs),
        "n_cells": int(len(obs)),
        "n_genes": int(inputs[0]["n_genes"]),
        "n_samples": int(obs["sample_id"].astype(str).nunique()),
        "nnz": int(sum(int(item["nnz"]) for item in inputs)),
        "n_hvgs": int(hvg["atlas_hvg"].sum()),
        "hvg_sha256": sha256_file(hvg_path),
        "obs_sha256": sha256_file(obs_path),
        "folds_sha256": sha256_file(folds_path),
        "seed_counts": seed_counts,
        "seeded_cells": int(obs["atlas_l2_seed"].astype(str).ne("Unknown").sum()),
        "unlabeled_cells": int(obs["atlas_l2_seed"].astype(str).eq("Unknown").sum()),
        "abundance_eligible_cells": int(_safe_bool(obs["abundance_eligible"]).sum()),
        "assay_mode_counts": obs["assay_mode"].astype(str).value_counts().to_dict(),
        "artifacts": {
            "obs": str(obs_path.resolve()),
            "hvgs": str(hvg_path.resolve()),
            "folds": str(folds_path.resolve()),
        },
    }
    manifest_hash = sha256_text(manifest_core)
    manifest = manifest_core | {
        "created_at": utc_now(),
        "input_manifest_hash": manifest_hash,
        "reused": False,
    }
    write_json_atomic(manifest_path, manifest)
    return manifest


def load_prepared_obs(config: CosraConfig) -> pd.DataFrame:
    path = atlas_root(config) / "atlas_obs.parquet"
    if not path.exists():
        raise FileNotFoundError("run `cosra atlas prepare` first")
    obs = pd.read_parquet(path)
    if not obs.index.is_unique:
        raise ValueError("prepared atlas obs index is not unique")
    return obs


def load_hvg_ids(config: CosraConfig) -> list[str]:
    path = atlas_root(config) / "atlas_hvgs.csv.gz"
    table = pd.read_csv(path, compression="gzip", dtype={"gene_id": str})
    selected = table.loc[table["atlas_hvg"].astype(bool)].sort_values("atlas_hvg_rank")
    result = selected["gene_id"].astype(str).tolist()
    if len(result) != config.atlas.hvg_count:
        raise ValueError(f"prepared HVG count mismatch: {len(result)}")
    return result
