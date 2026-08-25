"""Review packet templates and decision persistence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .analysis import (
    validate_clustering_decision,
    validate_integration_decision,
    validate_lineage_clustering_decision,
)
from .catalog import Catalog, validate_annotation_decision
from .config import CosraConfig
from .queue import Job, QueueDB
from .utils import sha256_text, utc_now, write_json_atomic


def build_review_template(job: Job, stage: str, cache_dir: Path) -> dict[str, Any]:
    base = {
        "schema_version": 1,
        "cohort_id": job.cohort_id,
        "review_stage": stage,
        "catalog_version": job.catalog_version,
        "catalog_hash": job.catalog_hash,
        "config_hash": job.config_hash,
        "reviewer": "Codex/GPT",
    }
    if stage == "integration":
        evidence = json.loads((cache_dir / "integration_evidence.json").read_text(encoding="utf-8"))
        return base | {
            "selected_embedding": "",
            "eligible_candidates": evidence["allowed_decisions"],
            "supporting_metrics": [],
            "conflicting_metrics": [],
            "rationale": "",
            "override_reason": "",
        }
    if stage == "clustering":
        lineage_path = cache_dir / "lineage_clustering_evidence.json"
        if job.stage == "lineage_clustering_review" and lineage_path.exists():
            evidence = json.loads(lineage_path.read_text(encoding="utf-8"))
            choices = {}
            for item in evidence["lineages"]:
                if item["status"] != "needs_review":
                    continue
                stable = [value for value in item["resolutions"] if value["stable_gate"]]
                if stable:
                    choices[item["lineage"]] = {
                        "action": "refine",
                        "resolution": stable[0]["resolution"],
                        "seed": 0,
                        "merge_map": {},
                        "rationale": "",
                        "override_reason": "",
                    }
                else:
                    choices[item["lineage"]] = {
                        "action": "skip",
                        "rationale": "No candidate partition passed the stability gate.",
                    }
            return base | {
                "phase": "lineage",
                "lineage_choices": choices,
                "candidate_summary": evidence["lineages"],
            }
        evidence = json.loads((cache_dir / "clustering_evidence.json").read_text(encoding="utf-8"))
        stable = [item for item in evidence["resolutions"] if item["stable_gate"]]
        return base | {
            "phase": "coarse",
            "resolution": stable[0]["resolution"] if stable else None,
            "seed": 0,
            "merge_map": {},
            "stability_status": "accepted" if stable else "unstable",
            "rationale": "",
            "override_reason": "",
            "candidate_summary": evidence["resolutions"],
        }
    if stage == "annotation":
        evidence = json.loads((cache_dir / "annotation_evidence.json").read_text(encoding="utf-8"))
        labels = {}
        for packet in evidence["cluster_packets"]:
            labels[str(packet["cluster"])] = {
                "cosra_id": "",
                "confidence": "Unknown",
                "state": "Unassigned",
                "candidate_labels": [],
                "supporting_markers": packet["top_50_overall"][:10],
                "conflicting_markers": [],
                "excluded_candidates": [],
                "age_applicability": "not_assessed",
                "rationale": "",
                "sources": [],
            }
        return base | {"labels": labels, "cluster_packets": evidence["cluster_packets"]}
    raise ValueError(f"invalid review stage: {stage}")


def apply_review_decision(
    queue: QueueDB,
    job: Job,
    stage: str,
    decision_path: Path,
    catalog: Catalog,
    config: CosraConfig,
    review_dir: Path,
) -> dict[str, Any]:
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    if str(decision.get("cohort_id", job.cohort_id)) != job.cohort_id:
        raise ValueError("decision cohort_id mismatch")
    cache_dir = config.paths.output_dir / "cache" / job.cohort_id
    if stage == "integration":
        evidence = json.loads((cache_dir / "integration_evidence.json").read_text(encoding="utf-8"))
        validate_integration_decision(decision, evidence)
    elif stage == "clustering":
        if decision.get("phase", "coarse") == "lineage":
            evidence = json.loads(
                (cache_dir / "lineage_clustering_evidence.json").read_text(encoding="utf-8")
            )
            validate_lineage_clustering_decision(evidence, decision, cache_dir, config)
        else:
            evidence = json.loads((cache_dir / "clustering_evidence.json").read_text(encoding="utf-8"))
            candidates = pd.read_parquet(cache_dir / "clustering_candidates.parquet")
            validate_clustering_decision(candidates, evidence, decision, config)
    elif stage == "annotation":
        validate_annotation_decision(catalog, decision)
    decision["cohort_id"] = job.cohort_id
    decision["review_stage"] = stage
    decision["catalog_version"] = catalog.version
    decision["catalog_hash"] = catalog.digest
    decision["config_hash"] = job.config_hash
    decision["reviewed_at"] = utc_now()
    decision["decision_hash"] = sha256_text(decision)
    queue.record_decision(job, stage, decision, reviewer=str(decision.get("reviewer", "Codex/GPT")))
    review_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(review_dir / f"{job.cohort_id}.{stage}.decision.json", decision)
    return decision
