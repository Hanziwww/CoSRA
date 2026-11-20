"""End-to-end validation for the formally promoted CoSRA repair release."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import anndata as ad
import h5py
import pandas as pd
from PIL import Image

from .catalog import Catalog
from .config import CosraConfig
from .repair_commit import FORMAL_ANNOTATION_COLUMNS
from .utils import recorded_path, directory_size_bytes, sha256_file, utc_now, write_json_atomic


OBSOLETE_OBS_COLUMNS = {
    "anchor_type_candidate",
    "anchor_lineage",
    "anchor_score",
    "anchor_lineage_margin",
    "anchor_positive_markers_detected",
    "anchor_high_confidence",
    "lineage_conflict",
    "cell_state",
    "state_confidence",
    "cluster_repair",
}


def _expected_repair_config_hash(output_root: Path, current_hash: str) -> tuple[str, str]:
    """Resolve the frozen repair-stage hash after later atlas config extensions.

    The atlas input manifest is the signed hand-off from the cohort repair
    stage.  Its ``source_config_hash`` remains authoritative for the 15 frozen
    cohort artifacts even when the same YAML later gains atlas-only settings.
    """

    atlas_input = output_root / "atlas" / "v1.0.0" / "input_manifest.json"
    if atlas_input.exists():
        payload = json.loads(atlas_input.read_text(encoding="utf-8"))
        locked = str(payload.get("source_config_hash", "")).strip()
        if locked:
            return locked, "atlas_v1.0.0_input_manifest.source_config_hash"
    return current_hash, "current_config_digest"


def audit_final_release(config: CosraConfig, catalog: Catalog) -> dict[str, Any]:
    output_root = config.paths.output_dir
    repair_root = output_root / "repair"
    cohort_root = output_root / "cohorts"
    rows: list[dict[str, Any]] = []
    total_cells = 0
    formal_hashes: set[str] = set()
    config_hashes: set[str] = set()
    catalog_versions: set[str] = set()
    catalog_hashes: set[str] = set()
    peak_rss_gb = 0.0
    peak_gpu_gb = 0.0

    for repair_dir in sorted(path for path in repair_root.glob("*") if path.is_dir()):
        manifest_path = repair_dir / "repair_manifest.json"
        if not manifest_path.exists():
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("status") != "committed":
            continue
        cohort_id = str(manifest["cohort_id"])
        formal = json.loads((repair_dir / "formal_commit.json").read_text(encoding="utf-8"))
        qa = json.loads((repair_dir / "annotation_qa.json").read_text(encoding="utf-8"))
        h5ad_candidates = sorted((cohort_root / cohort_id).glob("*.annotated.h5ad"))
        if len(h5ad_candidates) != 1:
            raise ValueError(f"expected one formal H5AD for {cohort_id}")
        h5ad_path = h5ad_candidates[0]
        h5ad_hash = sha256_file(h5ad_path)
        formal_hashes.add(h5ad_hash)
        config_hashes.add(str(manifest.get("config_hash", "")))
        catalog_versions.add(str(manifest.get("catalog_version", "")))
        catalog_hashes.add(str(manifest.get("catalog_hash", "")))

        backed = ad.read_h5ad(h5ad_path, backed="r")
        try:
            obs = backed.obs
            missing_formal = sorted(set(FORMAL_ANNOTATION_COLUMNS) - set(obs.columns))
            obsolete_present = sorted(OBSOLETE_OBS_COLUMNS & set(obs.columns))
            selected = obs["cell_type"].astype(str)
            confidence = obs["annotation_confidence"].astype(str)
            catalog_values = sorted(obs["catalog_version"].astype(str).unique())
            one_label_per_cluster = bool(
                obs.groupby("cluster", observed=True)["cosra_cell_type_id"].nunique().le(1).all()
            )
            shape = [int(backed.n_obs), int(backed.n_vars)]
            total_cells += int(backed.n_obs)
            has_raw = backed.raw is not None
        finally:
            backed.file.close()
        with h5py.File(h5ad_path, "r") as handle:
            layer_keys = sorted(handle["layers"].keys()) if "layers" in handle else []

        figure_dir = cohort_root / cohort_id / "figures"
        figure_manifest = json.loads(
            (figure_dir / "figure_manifest.json").read_text(encoding="utf-8")
        )
        figure_entries = figure_manifest.get("figures", [])
        figure_files_valid = True
        figure_dpi_valid = True
        for entry in figure_entries:
            image_path = figure_dir / str(entry["figure"])
            source_path = figure_dir / str(entry["source"])
            figure_files_valid &= image_path.exists() and source_path.exists()
            if image_path.exists():
                with Image.open(image_path) as image:
                    dpi = image.info.get("dpi", (0.0, 0.0))
                figure_dpi_valid &= all(abs(float(value) - config.output.figure_dpi) < 1 for value in dpi)

        resource_path = repair_dir / "resource_usage.json"
        if resource_path.exists():
            resource = json.loads(resource_path.read_text(encoding="utf-8"))
            for run in resource.get("runs", []):
                peak_rss_gb = max(peak_rss_gb, float(run.get("peak_process_tree_rss_gb", 0)))
                peak_gpu_gb = max(peak_gpu_gb, float(run.get("peak_torch_gpu_reserved_gb", 0)))

        row_valid = all(
            [
                h5ad_hash == formal.get("post_commit_h5ad_sha256"),
                not missing_formal,
                not obsolete_present,
                not has_raw,
                not layer_keys,
                "Unknown" not in set(selected),
                "Ambiguous" not in set(selected),
                "Unknown" not in set(confidence),
                catalog_values == [catalog.version],
                one_label_per_cluster,
                float(qa.get("l1_coverage", 0)) >= 0.95,
                float(qa.get("l2_coverage", 0)) >= 0.85,
                int(qa.get("known_age_conflicts", 1)) == 0,
                int(qa.get("ambiguous_count", 1)) == 0,
                float(qa.get("unknown_fraction", 1)) <= 0.05,
                float(qa.get("l1_edge_discordance", 1)) <= 0.10,
                int(figure_manifest.get("n_figures", 0)) == 15,
                figure_manifest.get("language") == "English",
                figure_files_valid,
                figure_dpi_valid,
            ]
        )
        rows.append(
            {
                "cohort_id": cohort_id,
                "valid": row_valid,
                "shape": shape,
                "n_clusters": int(obs["cluster"].nunique()),
                "n_cell_types": int(obs["cell_type"].nunique()),
                "l1_coverage": float(qa["l1_coverage"]),
                "l2_coverage": float(qa["l2_coverage"]),
                "unknown_fraction": float(qa["unknown_fraction"]),
                "l1_edge_discordance": float(qa["l1_edge_discordance"]),
                "known_age_conflicts": int(qa["known_age_conflicts"]),
                "h5ad_hash_matches": h5ad_hash == formal.get("post_commit_h5ad_sha256"),
                "missing_formal_obs": missing_formal,
                "obsolete_obs_present": obsolete_present,
                "has_raw": has_raw,
                "layers": layer_keys,
                "figure_count": len(figure_entries),
                "figure_dpi_valid": figure_dpi_valid,
            }
        )

    cleanup_path = repair_root / "legacy_annotation_cleanup.json"
    cleanup = json.loads(cleanup_path.read_text(encoding="utf-8")) if cleanup_path.exists() else {}
    old_targets = []
    for pattern in (
        "cohorts/*/evidence/markers_cell_level.parquet",
        "cohorts/*/evidence/markers_pseudobulk.parquet",
        "cohorts/*/evidence/annotation_evidence.json",
        "reviews/*.annotation.*",
        "reviews/*.clustering.*",
        "reviews/*annotation_review.md",
        "cohorts/*/evidence/anchor_evidence.parquet",
        "cohorts/*/evidence/signature_scores.parquet",
        "cohorts/*/evidence/clustering_candidates.parquet",
        "cohorts/*/evidence/clustering_evidence.json",
        "cohorts/*/evidence/lineage_clustering_evidence.json",
        "cohorts/*/evidence/lineage_clustering/*",
    ):
        old_targets.extend(str(path) for path in output_root.glob(pattern))
    partials = sorted(
        str(path)
        for path in output_root.rglob("*")
        if path.is_file() and (".partial" in path.name or ".repair.partial" in path.name)
    )

    source_audit = pd.read_csv(output_root / "audit" / "input_audit_all.csv", keep_default_na=False)
    source_missing: list[str] = []
    source_hash_mismatches: list[str] = []
    for source in source_audit.itertuples(index=False):
        path = recorded_path(str(source.path))
        if not path.exists():
            source_missing.append(str(path))
        elif str(source.sha256) and sha256_file(path) != str(source.sha256):
            source_hash_mismatches.append(str(path))

    summary = json.loads(
        (output_root / "summary" / "cross_cohort_manifest.json").read_text(encoding="utf-8")
    )
    output_bytes = directory_size_bytes(output_root)
    expected_repair_config_hash, repair_config_hash_source = _expected_repair_config_hash(
        output_root, config.digest
    )
    repair_config_hash_matches = config_hashes == {expected_repair_config_hash}
    global_valid = all(
        [
            len(rows) == 15,
            all(row["valid"] for row in rows),
            catalog_versions == {catalog.version},
            catalog_hashes == {catalog.digest},
            repair_config_hash_matches,
            cleanup.get("status") == "completed",
            not cleanup.get("remaining_targets", ["missing"]),
            not old_targets,
            not partials,
            not source_missing,
            not source_hash_mismatches,
            int(summary.get("n_cohorts", 0)) == 15,
            int(summary.get("n_cells", 0)) == total_cells,
            summary.get("catalog_versions") == [catalog.version],
            output_bytes <= int(config.resources.persistent_hard_stop_gb * 1_000_000_000),
            peak_rss_gb <= config.repair.max_ram_gb,
            peak_gpu_gb == 0,
        ]
    )
    report = {
        "schema_version": 1,
        "created_at": utc_now(),
        "valid": global_valid,
        "n_cohorts": len(rows),
        "n_cells": total_cells,
        "catalog_versions": sorted(catalog_versions),
        "catalog_hashes": sorted(catalog_hashes),
        "config_hashes": sorted(config_hashes),
        "current_config_hash": config.digest,
        "expected_repair_config_hash": expected_repair_config_hash,
        "repair_config_hash_source": repair_config_hash_source,
        "repair_config_hash_matches_stage_lock": repair_config_hash_matches,
        "all_h5ad_hashes_unique": len(formal_hashes) == len(rows),
        "source_files_checked": int(len(source_audit)),
        "source_files_missing": source_missing,
        "source_hash_mismatches": source_hash_mismatches,
        "obsolete_artifacts_remaining": old_targets,
        "partial_files_remaining": partials,
        "cleanup_targets_removed": int(cleanup.get("n_targets", 0)),
        "cleanup_bytes_removed": int(cleanup.get("total_bytes", 0)),
        "output_tree_bytes": output_bytes,
        "output_tree_gb": output_bytes / 1_000_000_000,
        "persistent_hard_stop_gb": config.resources.persistent_hard_stop_gb,
        "peak_repair_rss_gb": peak_rss_gb,
        "peak_repair_gpu_gb": peak_gpu_gb,
        "summary": summary,
        "cohorts": rows,
    }
    write_json_atomic(repair_root / "final_validation.json", report)
    write_json_atomic(output_root / "validation" / "release_validation.json", report)
    return report
