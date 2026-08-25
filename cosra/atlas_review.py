"""Closed-vocabulary GPT review interface for atlas conflict clusters."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .atlas_prepare import atlas_root
from .catalog import Catalog
from .config import CosraConfig
from .utils import atomic_output, sha256_file, sha256_text, utc_now, write_json_atomic


def active_l2_table(catalog: Catalog) -> pd.DataFrame:
    table = catalog.cell_types.loc[
        catalog.cell_types["status"].eq("active")
        & catalog.cell_types["annotation_level"].eq("L2")
    ].copy()
    if len(table) != 16:
        raise ValueError(f"atlas requires exactly 16 active L2 labels, found {len(table)}")
    return table


def export_atlas_review(
    config: CosraConfig,
    catalog: Catalog,
    *,
    force: bool = False,
) -> dict[str, Any]:
    root = atlas_root(config)
    dossier_path = root / "atlas_review_dossier.json"
    template_path = root / "atlas_review_template.json"
    if dossier_path.exists() and template_path.exists() and not force:
        return {
            "dossier": str(dossier_path.resolve()),
            "template": str(template_path.resolve()),
            "reused": True,
        }
    graph = json.loads((root / "graph_manifest.json").read_text(encoding="utf-8"))
    input_manifest = json.loads((root / "input_manifest.json").read_text(encoding="utf-8"))
    conflicts = pd.read_csv(root / "cluster_conflict_evidence.csv", dtype={"atlas_cluster": str})
    conflicts = conflicts.loc[conflicts["conflict"].astype(bool)].copy()
    markers = pd.read_parquet(root / "atlas_cluster_markers_top100.parquet")
    markers["atlas_cluster"] = markers["atlas_cluster"].astype(str)
    vocabulary = active_l2_table(catalog)[
        ["cosra_id", "parent_cosra_id", "level_1", "display_name", "allowed_age_stages"]
    ].to_dict(orient="records")
    evidence: list[dict[str, Any]] = []
    for row in conflicts.itertuples(index=False):
        cluster_markers = markers.loc[markers["atlas_cluster"].eq(str(row.atlas_cluster))]
        compact_markers = []
        for marker in cluster_markers.head(config.atlas.marker_n_genes).itertuples(index=False):
            compact_markers.append(
                {
                    "rank": int(marker.rank),
                    "gene_id": str(marker.gene_id),
                    "gene_symbol": str(marker.gene_symbol),
                    "score": None if pd.isna(marker.scores) else float(marker.scores),
                    "logfoldchange": None
                    if pd.isna(marker.logfoldchanges)
                    else float(marker.logfoldchanges),
                    "pvalue_adjusted": None
                    if pd.isna(marker.pvals_adj)
                    else float(marker.pvals_adj),
                }
            )
        evidence.append(
            {
                "atlas_cluster": str(row.atlas_cluster),
                "n_cells": int(row.n_cells),
                "n_samples": int(row.n_samples),
                "current_dominant_l2": str(row.current_dominant_l2),
                "current_l2_purity": float(row.current_l2_purity),
                "prediction_dominant_l2": str(row.prediction_dominant_l2),
                "prediction_l2_purity": float(row.prediction_l2_purity),
                "high_confidence_conflict_fraction": float(
                    row.high_confidence_conflict_fraction
                ),
                "mean_prediction_probability": float(row.mean_prediction_probability),
                "prediction_seed_agreement": float(row.prediction_seed_agreement),
                "reason_codes": str(row.reason_codes),
                "top_markers": compact_markers,
            }
        )
    dossier = {
        "schema_version": 1,
        "created_at": utc_now(),
        "atlas_version": config.atlas.version,
        "catalog_version": catalog.version,
        "catalog_hash": catalog.digest,
        "config_hash": config.digest,
        "input_manifest_hash": input_manifest["input_manifest_hash"],
        "selected_batch_key": graph["selected_batch_key"],
        "rules": {
            "closed_vocabulary": True,
            "l2_only": True,
            "local_marker_catalog_used": False,
            "marker_evidence": "Scanpy t-test rankings on full-gene raw counts",
            "allowed_actions": [
                "retain_current",
                "assign_cluster_l2",
                "use_high_confidence_scanvi",
            ],
            "l3_policy": "retain source L3 only when its source L2 is unchanged",
        },
        "active_l2_vocabulary": vocabulary,
        "conflict_clusters": evidence,
    }
    template = {
        "schema_version": 1,
        "atlas_version": config.atlas.version,
        "catalog_version": catalog.version,
        "catalog_hash": catalog.digest,
        "config_hash": config.digest,
        "input_manifest_hash": input_manifest["input_manifest_hash"],
        "reviewer": "GPT",
        "decisions": [
            {
                "atlas_cluster": item["atlas_cluster"],
                "action": "retain_current",
                "atlas_l2": item["current_dominant_l2"]
                if item["current_dominant_l2"] != "Unknown"
                else item["prediction_dominant_l2"],
                "reason": "REPLACE_WITH_MARKER_BASED_REASON",
            }
            for item in evidence
        ],
    }
    write_json_atomic(dossier_path, dossier)
    write_json_atomic(template_path, template)
    return {
        "dossier": str(dossier_path.resolve()),
        "template": str(template_path.resolve()),
        "n_conflict_clusters": len(evidence),
        "reused": False,
    }


def _load_and_validate_decision(
    config: CosraConfig,
    catalog: Catalog,
    decision_path: Path,
) -> tuple[dict[str, Any], str]:
    root = atlas_root(config)
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    manifest = json.loads((root / "input_manifest.json").read_text(encoding="utf-8"))
    expected = {
        "atlas_version": config.atlas.version,
        "catalog_version": catalog.version,
        "catalog_hash": catalog.digest,
        "config_hash": config.digest,
        "input_manifest_hash": manifest["input_manifest_hash"],
    }
    for key, value in expected.items():
        if str(decision.get(key, "")) != str(value):
            raise ValueError(f"review decision {key} is stale: {decision.get(key)!r} != {value!r}")
    active = set(active_l2_table(catalog)["display_name"].astype(str))
    conflicts = pd.read_csv(root / "cluster_conflict_evidence.csv", dtype={"atlas_cluster": str})
    expected_clusters = set(
        conflicts.loc[conflicts["conflict"].astype(bool), "atlas_cluster"].astype(str)
    )
    rows = decision.get("decisions")
    if not isinstance(rows, list):
        raise ValueError("review decision must contain a decisions list")
    found = [str(item.get("atlas_cluster", "")) for item in rows]
    if len(found) != len(set(found)):
        raise ValueError("review decision contains duplicate clusters")
    if set(found) != expected_clusters:
        raise ValueError(
            f"review decision cluster coverage mismatch: missing={sorted(expected_clusters-set(found))}, "
            f"extra={sorted(set(found)-expected_clusters)}"
        )
    actions = {"retain_current", "assign_cluster_l2", "use_high_confidence_scanvi"}
    for item in rows:
        action = str(item.get("action", ""))
        label = str(item.get("atlas_l2", ""))
        reason = str(item.get("reason", "")).strip()
        if action not in actions:
            raise ValueError(f"unsupported atlas review action: {action}")
        if label not in active:
            raise ValueError(f"atlas review label is not an active L2: {label}")
        if not reason or reason == "REPLACE_WITH_MARKER_BASED_REASON":
            raise ValueError(f"cluster {item.get('atlas_cluster')} lacks a substantive reason")
    decision_hash = sha256_text(decision)
    return decision, decision_hash


def apply_atlas_review(
    config: CosraConfig,
    catalog: Catalog,
    decision_path: Path,
) -> dict[str, Any]:
    root = atlas_root(config)
    decision, decision_hash = _load_and_validate_decision(config, catalog, decision_path)
    assignments = pd.read_parquet(root / "atlas_assignments.pre_review.parquet")
    active = set(active_l2_table(catalog)["display_name"].astype(str))
    for item in decision["decisions"]:
        cluster = str(item["atlas_cluster"])
        action = str(item["action"])
        label = str(item["atlas_l2"])
        selected = assignments["atlas_cluster"].astype(str).eq(cluster)
        if not selected.any():
            raise ValueError(f"decision cluster has no cells: {cluster}")
        if action == "retain_current":
            assignments.loc[selected, "atlas_review_status"] = "reviewed_retain_current"
        elif action == "assign_cluster_l2":
            assignments.loc[selected, "atlas_cell_type_level_2"] = label
            assignments.loc[selected, "atlas_review_status"] = "reviewed_cluster_assignment"
        else:
            predicted = selected & assignments["atlas_prediction_high_confidence"].astype(bool)
            invalid = set(assignments.loc[predicted, "atlas_l2_prediction"].astype(str)) - active
            if invalid:
                raise ValueError(f"scANVI emitted labels outside the active L2 vocabulary: {invalid}")
            assignments.loc[predicted, "atlas_cell_type_level_2"] = assignments.loc[
                predicted, "atlas_l2_prediction"
            ]
            assignments.loc[selected, "atlas_review_status"] = "reviewed_scanvi_cellwise"
    assignments["atlas_review_decision_hash"] = decision_hash
    high_support = (
        assignments["atlas_prediction_high_confidence"].astype(bool)
        & assignments["atlas_prediction_seed_agreement"].astype(bool)
        & assignments["atlas_cell_type_level_2"].eq(assignments["atlas_l2_prediction"])
    )
    reviewed = assignments["atlas_review_status"].astype(str).str.startswith("reviewed_")
    assignments["atlas_annotation_confidence"] = np.select(
        [assignments["atlas_cell_type_level_2"].eq("Unknown"), high_support | reviewed],
        ["Low", "High"],
        default="Moderate",
    )
    output_path = root / "atlas_assignments.parquet"
    with atomic_output(output_path) as partial:
        assignments.to_parquet(partial, compression="zstd", index=True)
    applied_path = root / "atlas_review_decision.applied.json"
    applied = decision | {
        "decision_hash": decision_hash,
        "applied_at": utc_now(),
        "assignments_sha256": sha256_file(output_path),
    }
    write_json_atomic(applied_path, applied)
    return {
        "decision_hash": decision_hash,
        "assignments": str(output_path.resolve()),
        "assignments_sha256": sha256_file(output_path),
        "applied_decision": str(applied_path.resolve()),
        "n_reviewed_clusters": len(decision["decisions"]),
    }


def finalize_without_conflicts(config: CosraConfig) -> dict[str, Any]:
    root = atlas_root(config)
    graph = json.loads((root / "graph_manifest.json").read_text(encoding="utf-8"))
    if int(graph["n_conflict_clusters"]) != 0:
        raise RuntimeError("atlas conflicts require a review decision")
    assignments = pd.read_parquet(root / "atlas_assignments.pre_review.parquet")
    assignments["atlas_review_decision_hash"] = ""
    high_support = (
        assignments["atlas_prediction_high_confidence"].astype(bool)
        & assignments["atlas_prediction_seed_agreement"].astype(bool)
        & assignments["atlas_cell_type_level_2"].eq(assignments["atlas_l2_prediction"])
    )
    assignments["atlas_annotation_confidence"] = np.select(
        [assignments["atlas_cell_type_level_2"].eq("Unknown"), high_support],
        ["Low", "High"],
        default="Moderate",
    )
    output_path = root / "atlas_assignments.parquet"
    with atomic_output(output_path) as partial:
        assignments.to_parquet(partial, compression="zstd", index=True)
    return {
        "decision_hash": "",
        "assignments": str(output_path.resolve()),
        "assignments_sha256": sha256_file(output_path),
        "n_reviewed_clusters": 0,
    }


def export_cross_validation_review(config: CosraConfig) -> dict[str, Any]:
    """Export compact evidence for a failed whole-cohort transfer gate."""

    root = atlas_root(config)
    metrics = json.loads((root / "cross_validation_metrics.json").read_text(encoding="utf-8"))
    predictions = pd.read_parquet(root / "cross_validation_predictions.parquet")
    predictions["truth"] = predictions["truth"].astype(str)
    predictions["prediction"] = predictions["prediction"].astype(str)
    confusion_counts = pd.crosstab(predictions["truth"], predictions["prediction"])
    confusion_fraction = confusion_counts.div(confusion_counts.sum(axis=1), axis=0).fillna(0)
    confusion = confusion_counts.stack(future_stack=True).rename("n_cells").reset_index()
    fraction_long = confusion_fraction.stack(future_stack=True).rename("row_fraction").reset_index()
    confusion = confusion.merge(fraction_long, on=["truth", "prediction"], how="left")
    predictions["correct"] = predictions["truth"].eq(predictions["prediction"])
    cohort_recall = (
        predictions.groupby(["truth", "cohort_id"], observed=True, sort=True)
        .agg(
            n_cells=("correct", "size"),
            recall=("correct", "mean"),
            mean_top_probability=("probability", "mean"),
        )
        .reset_index()
    )
    confusion_path = root / "cross_validation_confusion_source.csv.gz"
    cohort_path = root / "cross_validation_cohort_recall.csv.gz"
    with atomic_output(confusion_path) as partial:
        confusion.to_csv(
            partial,
            index=False,
            compression="gzip",
            encoding="utf-8",
            lineterminator="\n",
        )
    with atomic_output(cohort_path) as partial:
        cohort_recall.to_csv(
            partial,
            index=False,
            compression="gzip",
            encoding="utf-8",
            lineterminator="\n",
        )
    failed_classes = [
        {"label": label, **evidence}
        for label, evidence in metrics["aggregate"]["per_class"].items()
        if evidence["n_cells"] >= config.atlas.cv_recall_min_cells
        and evidence["recall"] < config.atlas.cv_class_recall_min
    ]
    dossier = {
        "schema_version": 1,
        "created_at": utc_now(),
        "stage": "cross_validation",
        "status": "needs_review",
        "formal_atlas_committed": False,
        "aggregate": metrics["aggregate"],
        "folds": metrics["folds"],
        "failed_supported_classes": failed_classes,
        "interpretation_boundary": (
            "High-confidence cohort-specific disagreements may reflect source-label "
            "heterogeneity or true biological shifts; the CV target labels are not treated "
            "as infallible truth, but the formal acceptance gate remains failed."
        ),
        "source_data": {
            "confusion": str(confusion_path.resolve()),
            "cohort_recall": str(cohort_path.resolve()),
            "predictions": metrics["predictions"],
        },
    }
    dossier_path = root / "cross_validation_review_dossier.json"
    write_json_atomic(dossier_path, dossier)
    input_manifest = json.loads((root / "input_manifest.json").read_text(encoding="utf-8"))
    template = {
        "schema_version": 1,
        "stage": "cross_validation",
        "atlas_version": config.atlas.version,
        "catalog_version": input_manifest["catalog_version"],
        "catalog_hash": input_manifest["catalog_hash"],
        "config_hash": config.digest,
        "input_manifest_hash": input_manifest["input_manifest_hash"],
        "reviewer": "USER",
        "accept_failed_cross_validation": False,
        "acknowledge_formal_thresholds_failed": False,
        "reason": "REPLACE_WITH_USER_AUTHORIZED_REASON",
        "failed_gates": [
            key for key, passed in metrics["aggregate"]["gates"].items() if not passed
        ],
        "aggregate_metrics": metrics["aggregate"],
    }
    template_path = root / "cross_validation_review_template.json"
    write_json_atomic(template_path, template)
    return {
        "stage": "cross_validation",
        "dossier": str(dossier_path.resolve()),
        "confusion_source": str(confusion_path.resolve()),
        "cohort_recall_source": str(cohort_path.resolve()),
        "decision_template": str(template_path.resolve()),
        "formal_atlas_committed": False,
    }
