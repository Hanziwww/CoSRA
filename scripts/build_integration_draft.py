"""Build (but never apply) a deterministic integration review draft."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from cosra.catalog import load_catalog
from cosra.config import load_config
from cosra.utils import write_json_atomic


def _metric(candidate: dict[str, Any], key: str) -> str:
    value = candidate.get(key)
    return f"{key}={float(value):.4f}" if value is not None else f"{key}=not_applicable"


def build(cohort_id: str, output: Path | None = None) -> Path:
    config = load_config()
    catalog = load_catalog(config.paths.catalog_dir)
    evidence_path = config.paths.output_dir / "cache" / cohort_id / "integration_evidence.json"
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    allowed = list(evidence["allowed_decisions"])
    candidates = evidence["candidates"]
    n_samples = int(evidence.get("n_samples", 1))
    if allowed == ["baseline"] and n_samples == 1:
        selected = "baseline"
        rationale = (
            "Use the uncorrected PCA baseline because this is a single-sample cohort; "
            "sample-level batch correction is neither identifiable nor permitted."
        )
        supporting = ["n_samples=1", "scvi=not_applicable", "harmony=not_applicable"]
        conflicting: list[str] = []
        override_reason = ""
    elif allowed == ["baseline"]:
        # The reviewer-approved relaxed policy permits a correction with a
        # modest batch-gain shortfall or modest scVI seed instability when
        # biology retention and lineage preservation are clearly safe.  Keep a
        # floor of 0.70 for the scVI second-seed ARI so a materially unstable
        # latent space is never accepted by this helper.  Every such choice is
        # still an explicit override rather than a silent gate change.
        near_gate = []
        for name in ("scvi", "harmony"):
            candidate = candidates.get(name, {})
            seed_ari = candidate.get("second_seed_cluster_ari")
            seed_is_safe = name != "scvi" or (
                seed_ari is not None and float(seed_ari) >= 0.70
            )
            if (
                candidate.get("batch_gain_vs_baseline") is not None
                and float(candidate["batch_gain_vs_baseline"]) >= 0.035
                and float(candidate.get("biology_ratio_vs_baseline", 0.0)) >= 0.90
                and float(candidate.get("max_lineage_drop_vs_baseline", 1.0)) <= 0.10
                and seed_is_safe
            ):
                near_gate.append(name)
        if near_gate:
            selected = max(
                near_gate,
                key=lambda name: float(candidates[name].get("batch_composite", float("-inf"))),
            )
            chosen = candidates[selected]
            supporting = [
                _metric(chosen, "batch_composite"),
                _metric(chosen, "batch_gain_vs_baseline"),
                _metric(chosen, "biology_ratio_vs_baseline"),
                _metric(chosen, "max_lineage_drop_vs_baseline"),
            ]
            if chosen.get("second_seed_cluster_ari") is not None:
                supporting.append(_metric(chosen, "second_seed_cluster_ari"))
            conflicting = [
                f"{name}: batch_composite={candidate.get('batch_composite')}; "
                f"biology_composite={candidate.get('biology_composite')}"
                for name, candidate in candidates.items()
                if name != selected
            ]
            missed_gates = []
            if float(chosen["batch_gain_vs_baseline"]) < 0.05:
                missed_gates.append(
                    f"batch gain {float(chosen['batch_gain_vs_baseline']):.4f} < 0.0500"
                )
            seed_ari = chosen.get("second_seed_cluster_ari")
            if seed_ari is not None and float(seed_ari) < 0.80:
                missed_gates.append(
                    f"second-seed cluster ARI {float(seed_ari):.4f} < 0.8000"
                )
            miss_text = "; ".join(missed_gates) or "the configured eligibility flag"
            rationale = (
                f"Select {selected} under the reviewer-approved near-gate policy: "
                f"the only configured miss is {miss_text}, while batch improvement, "
                "biology retention, and every reviewed lineage remain within the "
                "reviewer-approved safety bounds."
            )
            override_reason = (
                f"The correction is explicitly accepted despite {miss_text} under the "
                "user-approved relaxed integration policy; the exact metrics are "
                "retained and marker/DE remain based on uncorrected expression."
            )
        else:
            selected = "baseline"
            chosen = candidates["baseline"]
            supporting = [
                _metric(chosen, "batch_composite"),
                _metric(chosen, "biology_composite"),
            ]
            conflicting = [
                f"{name}: batch_gain_vs_baseline={candidate.get('batch_gain_vs_baseline')}; "
                f"biology_ratio_vs_baseline={candidate.get('biology_ratio_vs_baseline')}"
                for name, candidate in candidates.items()
                if name != "baseline"
            ]
            rationale = (
                "Use the uncorrected PCA baseline because every tested correction "
                "failed both the configured gate and the reviewer-approved near-gate "
                "safety policy."
            )
            override_reason = ""
    else:
        eligible = [name for name in allowed if name in candidates]
        selected = max(
            eligible,
            key=lambda name: float(candidates[name].get("batch_composite", float("-inf"))),
        )
        chosen = candidates[selected]
        supporting = [
            _metric(chosen, "batch_composite"),
            _metric(chosen, "batch_gain_vs_baseline"),
            _metric(chosen, "biology_ratio_vs_baseline"),
            _metric(chosen, "max_lineage_drop_vs_baseline"),
        ]
        if chosen.get("second_seed_cluster_ari") is not None:
            supporting.append(_metric(chosen, "second_seed_cluster_ari"))
        conflicting = []
        for name in allowed:
            if name == selected or name not in candidates:
                continue
            other = candidates[name]
            conflicting.append(
                f"{name}: batch_composite={other.get('batch_composite')}; "
                f"biology_composite={other.get('biology_composite')}"
            )
        rationale = (
            f"Select {selected} because it has the strongest batch composite among the "
            "numerically eligible embeddings while retaining at least 90% of baseline "
            "biology and keeping every reviewed L1 lineage within the 0.10 safety margin."
        )
        override_reason = ""
    decision = {
        "schema_version": 1,
        "cohort_id": cohort_id,
        "review_stage": "integration",
        "catalog_version": catalog.version,
        "catalog_hash": catalog.digest,
        "config_hash": config.digest,
        "reviewer": "Codex/GPT evidence-based draft",
        "selected_embedding": selected,
        "eligible_candidates": allowed,
        "supporting_metrics": supporting,
        "conflicting_metrics": conflicting,
        "rationale": rationale,
        "override_reason": override_reason,
    }
    output = output or (
        config.paths.output_dir / "reviews" / f"{cohort_id}.integration.draft.json"
    )
    write_json_atomic(output, decision)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    path = build(args.cohort, args.output)
    print(json.dumps({"draft": str(path.resolve())}, indent=2))


if __name__ == "__main__":
    main()
