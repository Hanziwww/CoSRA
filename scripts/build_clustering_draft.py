"""Build (but never apply) deterministic coarse or lineage clustering review drafts.

The helper deliberately reads only the compact clustering evidence and the
selected seed-0 label columns.  It never opens an expression matrix and never
changes queue state, which keeps the review step inexpensive and auditable.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from cosra.catalog import load_catalog
from cosra.config import load_config
from cosra.utils import write_json_atomic


def _candidate_key(resolution: float) -> str:
    return f"r{float(resolution):.1f}_s0"


def _size_summary(path: Path, resolution: float) -> dict[str, int]:
    key = _candidate_key(resolution)
    labels = pd.read_parquet(path, columns=[key])[key]
    sizes = labels.value_counts(dropna=False)
    return {
        "n_clusters": int(len(sizes)),
        "min_cells": int(sizes.min()),
        "under_10": int((sizes < 10).sum()),
        "under_20": int((sizes < 20).sum()),
        "under_30": int((sizes < 30).sum()),
    }


def _report_with_sizes(path: Path, report: dict[str, Any]) -> dict[str, Any]:
    return dict(report) | _size_summary(path, float(report["resolution"]))


def _base(cohort_id: str) -> tuple[Any, Any, dict[str, Any]]:
    config = load_config()
    catalog = load_catalog(config.paths.catalog_dir)
    base = {
        "schema_version": 1,
        "cohort_id": cohort_id,
        "review_stage": "clustering",
        "catalog_version": catalog.version,
        "catalog_hash": catalog.digest,
        "config_hash": config.digest,
        "reviewer": "Codex/GPT evidence-based draft",
    }
    return config, catalog, base


def build_coarse(cohort_id: str, output: Path | None = None) -> Path:
    config, _, base = _base(cohort_id)
    cache = config.paths.output_dir / "cache" / cohort_id
    evidence = json.loads((cache / "clustering_evidence.json").read_text(encoding="utf-8"))
    candidate_path = cache / "clustering_candidates.parquet"
    reports = [_report_with_sizes(candidate_path, item) for item in evidence["resolutions"]]
    stable = [item for item in reports if bool(item["stable_gate"])]

    # A resolution near 0.8 is a useful coarse-grained starting point, but a
    # solution without sub-20-cell groups is preferred over nominal granularity.
    if stable:
        without_tiny = [item for item in stable if item["under_20"] == 0]
        pool = without_tiny or stable
        chosen = min(
            pool,
            key=lambda item: (
                int(item["under_20"]),
                abs(float(item["resolution"]) - 0.8),
                float(item["resolution"]),
            ),
        )
        stability_status = "accepted"
        override_reason = ""
        gate_text = "passes both declared stability gates"
    else:
        # If no candidate passes both gates, select the strongest conservative
        # partition by the joint observed stability, with lower resolution as
        # the final tie-break.  Applying it still requires an explicit override.
        chosen = max(
            reports,
            key=lambda item: (
                (
                    float(item["median_pairwise_ari"])
                    + float(item["median_cluster_jaccard"])
                )
                / 2.0,
                -float(item["resolution"]),
            ),
        )
        stability_status = "accepted_with_override"
        override_reason = (
            "No tested coarse partition passed both preset stability gates. "
            "This candidate has the strongest joint ARI/Jaccard evidence and is "
            "retained under the user-approved relaxed review policy; downstream "
            "lineage refinement and marker evidence remain mandatory."
        )
        gate_text = "is the strongest available near-gate partition"

    resolution = float(chosen["resolution"])
    rationale = (
        f"Resolution {resolution:.1f} {gate_text}: "
        f"{chosen['n_clusters']} seed-0 clusters, median pairwise ARI "
        f"{float(chosen['median_pairwise_ari']):.4f}, median cluster Jaccard "
        f"{float(chosen['median_cluster_jaccard']):.4f}, minimum cluster size "
        f"{chosen['min_cells']} cells, and {chosen['under_20']} clusters below 20 cells. "
        "The partition is used only as a coarse scaffold before lineage-specific "
        "review and marker-gated annotation."
    )
    decision = base | {
        "phase": "coarse",
        "resolution": resolution,
        "seed": 0,
        "merge_map": {},
        "stability_status": stability_status,
        "rationale": rationale,
        "override_reason": override_reason,
    }
    output = output or (
        config.paths.output_dir / "reviews" / f"{cohort_id}.clustering.coarse.draft.json"
    )
    write_json_atomic(output, decision)
    return output


def _lineage_choice(
    cache: Path,
    item: dict[str, Any],
) -> dict[str, Any]:
    lineage = str(item["lineage"])
    n_cells = int(item["n_cells"])
    n_samples = int(item["n_samples"])
    stable = [value for value in item["resolutions"] if bool(value["stable_gate"])]
    if not stable:
        return {
            "action": "skip",
            "rationale": (
                f"Skip {lineage} refinement because none of the tested partitions "
                "passed both stability gates; retain the reviewed coarse labels."
            ),
        }

    candidate_path = cache / str(item["candidate_path"])
    reports = [_report_with_sizes(candidate_path, value) for value in stable]
    no_sub10 = [value for value in reports if value["under_10"] == 0]
    chosen = min(no_sub10 or reports, key=lambda value: float(value["resolution"]))

    # For 30-99 anchor cells, a stable numerical split can still be too sparse
    # to support biological annotation.  Do not manufacture subtypes from a
    # partition that necessarily contains a sub-10-cell group.
    if n_cells < 100 and int(chosen["under_10"]) > 0:
        return {
            "action": "skip",
            "rationale": (
                f"Skip {lineage} refinement: only {n_cells} high-confidence anchor "
                f"cells are available and the most conservative stable solution "
                f"contains {chosen['under_10']} sub-10-cell group(s). Retain the "
                "coarse labels until marker evidence supports a larger cohort."
            ),
        }

    resolution = float(chosen["resolution"])
    rare_note = ""
    if int(chosen["under_20"]) > 0:
        rare_note = (
            f" {chosen['under_20']} subcluster(s) contain fewer than 20 cells and "
            "remain subject to the cross-sample/core-marker rare-type rules."
        )
    rationale = (
        f"Use the lowest conservative stable {lineage} solution at resolution "
        f"{resolution:.1f}: {chosen['n_clusters']} subclusters across {n_cells} cells "
        f"and {n_samples} sample(s), median pairwise ARI "
        f"{float(chosen['median_pairwise_ari']):.4f}, median cluster Jaccard "
        f"{float(chosen['median_cluster_jaccard']):.4f}, and minimum size "
        f"{chosen['min_cells']} cells.{rare_note}"
    )
    return {
        "action": "refine",
        "resolution": resolution,
        "seed": 0,
        "merge_map": {},
        "rationale": rationale,
        "override_reason": "",
    }


def build_lineage(cohort_id: str, output: Path | None = None) -> Path:
    config, _, base = _base(cohort_id)
    cache = config.paths.output_dir / "cache" / cohort_id
    evidence = json.loads(
        (cache / "lineage_clustering_evidence.json").read_text(encoding="utf-8")
    )
    choices = {
        str(item["lineage"]): _lineage_choice(cache, item)
        for item in evidence["lineages"]
        if item["status"] == "needs_review"
    }
    decision = base | {"phase": "lineage", "lineage_choices": choices}
    output = output or (
        config.paths.output_dir / "reviews" / f"{cohort_id}.clustering.lineage.draft.json"
    )
    write_json_atomic(output, decision)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", required=True)
    parser.add_argument("--phase", required=True, choices=("coarse", "lineage"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.phase == "coarse":
        path = build_coarse(args.cohort, args.output)
    else:
        path = build_lineage(args.cohort, args.output)
    print(json.dumps({"draft": str(path.resolve())}, indent=2))


if __name__ == "__main__":
    main()
