"""Materialize compact GPT cluster calls into auditable repair decisions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .config import CosraConfig
from .utils import write_json_atomic


def materialize_annotation_decisions(
    config: CosraConfig,
    spec_path: Path,
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Expand compact GPT calls using each cohort's immutable t-test evidence.

    The specification intentionally contains no marker rules.  It records only
    the GPT-selected closed-vocabulary ID and confidence for each Leiden
    cluster.  Supporting genes are copied from that cluster's Scanpy t-test
    ranking so every generated decision is directly tied to its evidence hash.
    """

    spec_path = Path(spec_path).resolve()
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    if int(spec.get("schema_version", 0)) != 1:
        raise ValueError("unsupported compact decision schema")
    reviewer = str(spec.get("reviewer", "Codex/GPT")).strip() or "Codex/GPT"
    cohorts = spec.get("cohorts")
    if not isinstance(cohorts, dict) or not cohorts:
        raise ValueError("compact decision spec must contain cohorts")

    generated: list[dict[str, Any]] = []
    repair_root = config.paths.output_dir / "repair"
    for cohort_id, calls in cohorts.items():
        if not isinstance(calls, dict):
            raise ValueError(f"cohort {cohort_id} calls must be a mapping")
        cohort_dir = repair_root / str(cohort_id)
        template_path = cohort_dir / "annotation_decision.template.json"
        marker_path = cohort_dir / "markers_ttest_top100.parquet"
        if not template_path.exists() or not marker_path.exists():
            raise FileNotFoundError(f"missing repair evidence for {cohort_id}")
        template = json.loads(template_path.read_text(encoding="utf-8"))
        expected = set(template.get("labels", {}))
        if set(calls) != expected:
            raise ValueError(
                f"cluster mismatch for {cohort_id}; "
                f"missing={sorted(expected-set(calls))}, extra={sorted(set(calls)-expected)}"
            )
        allowed = {
            str(item["cosra_id"]): item
            for item in template.get("allowed_cell_types", [])
            if str(item.get("cosra_id", ""))
        }
        markers = pd.read_parquet(marker_path, columns=["cluster", "gene_symbol", "marker_rank"])
        markers["cluster"] = markers["cluster"].astype(str)
        markers = markers.sort_values(["cluster", "marker_rank"], kind="stable")

        labels: dict[str, dict[str, Any]] = {}
        for cluster in sorted(expected, key=lambda value: int(value)):
            call = calls[cluster]
            if not isinstance(call, list) or len(call) != 2:
                raise ValueError(f"{cohort_id} cluster {cluster} must be [cosra_id, confidence]")
            cosra_id, confidence = str(call[0]), str(call[1])
            if cosra_id not in allowed:
                raise ValueError(f"{cohort_id} cluster {cluster} uses unknown ID {cosra_id}")
            if confidence not in {"Confirmed", "Probable"}:
                raise ValueError(f"{cohort_id} cluster {cluster} has invalid confidence {confidence}")
            top = (
                markers.loc[markers["cluster"].eq(cluster), "gene_symbol"]
                .dropna()
                .astype(str)
            )
            supporting = list(dict.fromkeys(gene for gene in top if gene and gene != "nan"))[:5]
            cell_type = str(allowed[cosra_id]["display_name"])
            level = str(allowed[cosra_id]["annotation_level"])
            evidence = "/".join(supporting[:3]) if supporting else "the ranked genes"
            if confidence == "Confirmed":
                rationale = (
                    f"GPT review of the Scanpy t-test ranking ({evidence}) supports "
                    f"{cell_type} at {level}."
                )
            else:
                rationale = (
                    f"GPT review of the Scanpy t-test ranking ({evidence}) supports "
                    f"{cell_type}; the conservative {level} call avoids an unsupported finer label."
                )
            labels[cluster] = {
                "cosra_id": cosra_id,
                "confidence": confidence,
                "supporting_markers": supporting,
                "conflicting_markers": [],
                "rationale": rationale,
            }

        decision = {
            "schema_version": 1,
            "cohort_id": template["cohort_id"],
            "catalog_version": template["catalog_version"],
            "catalog_hash": template["catalog_hash"],
            "marker_manifest_hash": template["marker_manifest_hash"],
            "reviewer": reviewer,
            "labels": labels,
            "compact_spec": str(spec_path),
        }
        output_path = cohort_dir / "annotation_decision.gpt.json"
        if output_path.exists() and not overwrite:
            raise FileExistsError(f"decision already exists: {output_path}")
        write_json_atomic(output_path, decision)
        generated.append(
            {
                "cohort_id": cohort_id,
                "n_clusters": len(labels),
                "output": str(output_path.resolve()),
            }
        )
    return {"valid": True, "spec": str(spec_path), "generated": generated}
