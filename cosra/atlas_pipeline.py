"""Resumable orchestration for the global CoSRA mouse cochlea atlas."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .atlas_export import build_final_obs, export_final_atlas, validate_final_atlas
from .atlas_figures import build_atlas_figures
from .atlas_graph import build_final_graph, rank_cluster_markers
from .atlas_model import (
    build_unintegrated_pca,
    evaluate_model_chain,
    remove_hvg_backed_cache,
    run_cross_validation,
    train_model_chain,
)
from .atlas_prepare import ATLAS_ID, atlas_root, load_prepared_obs, prepare_atlas
from .atlas_review import (
    apply_atlas_review,
    export_atlas_review,
    export_cross_validation_review,
    finalize_without_conflicts,
)
from .atlas_state import AtlasStateDB
from .catalog import Catalog
from .config import CosraConfig
from .utils import (
    recorded_path,
    assert_resource_budget,
    safe_remove_generated,
    sha256_file,
    sha256_text,
    utc_now,
    write_json_atomic,
)


class AtlasRunner:
    def __init__(self, config: CosraConfig, catalog: Catalog) -> None:
        self.config = config
        self.catalog = catalog
        self.state = AtlasStateDB(config.paths.queue_db)

    def ensure_job(self):
        self.state.recover_orphaned()
        return self.state.ensure_job(
            atlas_id=ATLAS_ID,
            atlas_version=self.config.atlas.version,
            config_hash=self.config.digest,
            catalog_version=self.catalog.version,
            catalog_hash=self.catalog.digest,
        )

    def prepare(self, *, force: bool = False) -> dict[str, Any]:
        job = self.ensure_job()
        self.state.set_state(job.id, stage="prepare", status="preparing", error=None)
        try:
            resource = assert_resource_budget(
                self.config.paths.output_dir,
                self.config.resources.persistent_hard_stop_gb,
                self.config.resources.minimum_free_disk_gb,
                self.config.resources.persistent_warning_gb,
            )
            manifest = prepare_atlas(
                self.config, self.catalog, force=force, strict_expected=True
            )
            self.state.set_state(
                job.id,
                stage="prepare",
                status="prepared",
                payload={"input_manifest": manifest, "resource_preflight": resource},
                input_manifest_hash=manifest["input_manifest_hash"],
                error=None,
            )
            for kind, path in manifest["artifacts"].items():
                artifact = Path(path)
                self.state.add_artifact(
                    job.id, kind=f"prepare_{kind}", path=artifact, sha256=sha256_file(artifact)
                )
            return manifest | {"status": "prepared"}
        except Exception as exc:
            self.state.set_state(
                job.id, stage="prepare", status="failed", error=f"{type(exc).__name__}: {exc}"
            )
            raise

    def _load_manifest(self) -> dict[str, Any]:
        path = atlas_root(self.config) / "input_manifest.json"
        if not path.exists():
            self.prepare()
        return json.loads(path.read_text(encoding="utf-8"))

    def _remove_rejected_model(self, batch_key: str, seed: int) -> list[str]:
        root = atlas_root(self.config)
        removed: list[str] = []
        run_name = f"{batch_key}_seed{seed}"
        targets = [
            root / "models" / run_name,
            root / f"X_scvi_{run_name}.npy",
            root / f"X_scanvi_{run_name}.npy",
            root / f"scanvi_predictions_{run_name}.parquet",
        ]
        for target in targets:
            if target.exists():
                safe_remove_generated(target, root)
                removed.append(str(target.resolve()))
        return removed

    def run(self, *, force: bool = False) -> dict[str, Any]:
        job = self.ensure_job()
        root = atlas_root(self.config)
        model_override_path = root / "atlas_model_selection_review.applied.json"
        model_selection_override = (
            json.loads(model_override_path.read_text(encoding="utf-8"))
            if model_override_path.exists()
            else job.payload.get("model_selection_override")
        )
        cv_override_path = root / "cross_validation_review.applied.json"
        cross_validation_override = (
            json.loads(cv_override_path.read_text(encoding="utf-8"))
            if cv_override_path.exists()
            else job.payload.get("cross_validation_override")
        )
        graph_override_path = root / "graph_stability_review.applied.json"
        graph_stability_override = (
            json.loads(graph_override_path.read_text(encoding="utf-8"))
            if graph_override_path.exists()
            else job.payload.get("graph_stability_override")
        )
        try:
            manifest = self._load_manifest()
            if manifest["config_hash"] != self.config.digest or manifest["catalog_hash"] != self.catalog.digest:
                manifest = self.prepare(force=True)
            obs = load_prepared_obs(self.config)
            self.state.set_state(
                job.id,
                stage="training",
                status="training",
                input_manifest_hash=manifest["input_manifest_hash"],
                error=None,
            )
            pca = build_unintegrated_pca(
                self.config, manifest, obs, force=force
            )
            primary_seed = self.config.atlas.seeds[0]
            candidates: dict[str, dict[str, Any]] = {}
            removed_rejected: list[str] = []
            override_batch_key = (
                str(model_selection_override.get("selected_batch_key"))
                if isinstance(model_selection_override, dict)
                and model_selection_override.get("accept_below_threshold") is True
                else ""
            )
            if override_batch_key in {"sample_id", "cohort_id"}:
                # A reviewed model-selection decision is a resumability checkpoint.
                # Do not recreate a rejected model before continuing the selected
                # chain; rejected weights may have been intentionally removed.
                selected_batch_key = override_batch_key
                selected_chain = train_model_chain(
                    self.config,
                    manifest,
                    obs,
                    batch_key=selected_batch_key,
                    seed=primary_seed,
                    force=force,
                )
                selected_metrics = evaluate_model_chain(
                    self.config, obs, selected_chain
                )
                candidates[selected_batch_key] = {
                    "chain": selected_chain,
                    "metrics": selected_metrics,
                    "selected_by_review": True,
                }
            else:
                sample_chain = train_model_chain(
                    self.config,
                    manifest,
                    obs,
                    batch_key="sample_id",
                    seed=primary_seed,
                    force=force,
                )
                sample_metrics = evaluate_model_chain(self.config, obs, sample_chain)
                candidates["sample_id"] = {
                    "chain": sample_chain,
                    "metrics": sample_metrics,
                }
                selected_batch_key = "sample_id"
                if not sample_metrics["passed"]:
                    cohort_chain = train_model_chain(
                        self.config,
                        manifest,
                        obs,
                        batch_key="cohort_id",
                        seed=primary_seed,
                        force=force,
                    )
                    cohort_metrics = evaluate_model_chain(
                        self.config, obs, cohort_chain
                    )
                    candidates["cohort_id"] = {
                        "chain": cohort_chain,
                        "metrics": cohort_metrics,
                    }
                    if not cohort_metrics["passed"]:
                        payload = {
                            "reason": "both integration batch-key candidates failed prespecified gates",
                            "pca": pca,
                            "candidates": candidates,
                        }
                        self.state.set_state(
                            job.id,
                            stage="model_selection",
                            status="needs_review",
                            payload=payload,
                            error=None,
                        )
                        return {
                            "status": "needs_review",
                            "stage": "model_selection",
                            **payload,
                        }
                    selected_batch_key = "cohort_id"
                    removed_rejected = self._remove_rejected_model(
                        "sample_id", primary_seed
                    )

            unselected_batch_key = "cohort_id" if selected_batch_key == "sample_id" else "sample_id"
            for rejected_seed in self.config.atlas.seeds:
                removed_rejected.extend(
                    self._remove_rejected_model(unselected_batch_key, rejected_seed)
                )

            selected = candidates[selected_batch_key]["chain"]
            self.state.set_state(
                job.id,
                stage="cross_validation",
                status="cross_validating",
                selected_batch_key=selected_batch_key,
                payload={
                    "pca": pca,
                    "integration_candidates": candidates,
                    "selected_batch_key": selected_batch_key,
                    "removed_rejected_artifacts": removed_rejected,
                },
                error=None,
            )
            cv = run_cross_validation(
                self.config,
                manifest,
                obs,
                batch_key=selected_batch_key,
                scvi_model_dir=recorded_path(selected["scvi_model"]),
                force=force,
            )
            if not cv["passed"]:
                override_accepted = (
                    isinstance(cross_validation_override, dict)
                    and cross_validation_override.get("accept_failed_cross_validation") is True
                    and cross_validation_override.get("acknowledge_formal_thresholds_failed")
                    is True
                )
                if override_accepted:
                    pass
                else:
                    payload = {
                        "reason": "whole-cohort masked cross-validation failed",
                        "selected_batch_key": selected_batch_key,
                        "cross_validation": cv,
                        "model_selection_override": model_selection_override,
                    }
                    self.state.set_state(
                        job.id,
                        stage="cross_validation",
                        status="needs_review",
                        payload=payload,
                        error=None,
                    )
                    return {"status": "needs_review", "stage": "cross_validation", **payload}

            second_seed = self.config.atlas.seeds[1]
            self.state.set_state(
                job.id,
                stage="second_seed_training",
                status="training",
                selected_batch_key=selected_batch_key,
                payload={
                    "cross_validation": cv,
                    "cross_validation_override": cross_validation_override,
                    "model_selection_override": model_selection_override,
                },
                error=None,
            )
            second_chain = train_model_chain(
                self.config,
                manifest,
                obs,
                batch_key=selected_batch_key,
                seed=second_seed,
                force=force,
            )
            hvg_cache_removed = remove_hvg_backed_cache(self.config)
            self.state.set_state(
                job.id,
                stage="graph",
                status="building_graph",
                selected_batch_key=selected_batch_key,
                payload={
                    "second_seed_chain": second_chain,
                    "cross_validation": cv,
                    "hvg_backed_cache_removed": hvg_cache_removed,
                },
                error=None,
            )
            graph = build_final_graph(
                self.config,
                obs,
                selected_batch_key=selected_batch_key,
                force=force,
            )
            markers = rank_cluster_markers(
                self.config, manifest, obs, force=force
            )
            graph_manifest_path = root / "graph_manifest.json"
            graph_override_accepted = (
                isinstance(graph_stability_override, dict)
                and graph_stability_override.get("accept_failed_graph_stability")
                is True
                and graph_stability_override.get(
                    "acknowledge_cell_level_neighborhood_instability"
                )
                is True
                and graph_stability_override.get("graph_manifest_sha256")
                == sha256_file(graph_manifest_path)
            )
            if not graph["passed"] and not graph_override_accepted:
                payload = {
                    "reason": "double-seed graph stability failed",
                    "graph": graph,
                    "markers": markers,
                }
                self.state.set_state(
                    job.id,
                    stage="graph_stability",
                    status="needs_review",
                    payload=payload,
                    error=None,
                )
                return {"status": "needs_review", "stage": "graph_stability", **payload}
            review = export_atlas_review(self.config, self.catalog, force=force)
            if int(review.get("n_conflict_clusters", graph["n_conflict_clusters"])) > 0:
                payload = {
                    "selected_batch_key": selected_batch_key,
                    "graph": graph,
                    "markers": markers,
                    "review": review,
                }
                self.state.set_state(
                    job.id,
                    stage="annotation_review",
                    status="needs_review",
                    payload=payload,
                    error=None,
                )
                return {"status": "needs_review", "stage": "annotation_review", **payload}
            finalize_without_conflicts(self.config)
            return self.finalize(selected_batch_key=selected_batch_key, force=force)
        except Exception as exc:
            self.state.set_state(
                job.id,
                stage="failed",
                status="failed",
                error=f"{type(exc).__name__}: {exc}",
            )
            raise

    def review_export(self) -> dict[str, Any]:
        job = self.ensure_job()
        if job.status != "needs_review":
            raise RuntimeError(f"atlas job is not awaiting review: {job.status}")
        if job.stage == "annotation_review":
            return export_atlas_review(self.config, self.catalog)
        if job.stage == "model_selection":
            manifest = self._load_manifest()
            template = {
                "schema_version": 1,
                "stage": "model_selection",
                "atlas_version": self.config.atlas.version,
                "catalog_version": self.catalog.version,
                "catalog_hash": self.catalog.digest,
                "config_hash": self.config.digest,
                "input_manifest_hash": manifest["input_manifest_hash"],
                "reviewer": "GPT",
                "selected_batch_key": "cohort_id",
                "accept_below_threshold": True,
                "reason": "REPLACE_WITH_EVIDENCE_BASED_REASON",
                "candidate_metrics": {
                    key: value["metrics"]
                    for key, value in job.payload.get("candidates", {}).items()
                },
            }
            path = atlas_root(self.config) / "atlas_model_selection_review_template.json"
            write_json_atomic(path, template)
            return {"stage": job.stage, "template": str(path.resolve())}
        if job.stage == "cross_validation":
            return export_cross_validation_review(self.config)
        if job.stage == "graph_stability":
            manifest = self._load_manifest()
            graph_path = atlas_root(self.config) / "graph_manifest.json"
            graph = json.loads(graph_path.read_text(encoding="utf-8"))
            template = {
                "schema_version": 1,
                "stage": "graph_stability",
                "atlas_version": self.config.atlas.version,
                "catalog_version": self.catalog.version,
                "catalog_hash": self.catalog.digest,
                "config_hash": self.config.digest,
                "input_manifest_hash": manifest["input_manifest_hash"],
                "graph_manifest_sha256": sha256_file(graph_path),
                "reviewer": "USER",
                "accept_failed_graph_stability": False,
                "acknowledge_cell_level_neighborhood_instability": False,
                "reason": "REPLACE_WITH_USER_AUTHORIZED_REASON",
                "failed_gates": [
                    key for key, passed in graph["gates"].items() if not passed
                ],
                "graph_metrics": {
                    "chosen_resolution": graph["chosen_resolution"],
                    "prediction_agreement": graph["prediction_agreement"],
                    "leiden_cross_seed_ari": graph["leiden_cross_seed_ari"],
                    "median_30nn_jaccard": graph["median_30nn_jaccard"],
                    "within_seed_resolution_evidence": graph[
                        "resolution_evidence"
                    ],
                    "n_clusters": graph["n_clusters"],
                    "n_conflict_clusters": graph["n_conflict_clusters"],
                    "formal_gate_passed": graph["passed"],
                },
            }
            path = atlas_root(self.config) / "graph_stability_review_template.json"
            write_json_atomic(path, template)
            return {"stage": job.stage, "template": str(path.resolve())}
        return {
            "stage": job.stage,
            "status": job.status,
            "payload": job.payload,
            "note": "This gate requires an explicit scientific override; no formal atlas is committed.",
        }

    def review_apply(self, decision_path: Path) -> dict[str, Any]:
        job = self.ensure_job()
        if job.status != "needs_review":
            raise RuntimeError(
                f"atlas decision cannot be applied from {job.stage}/{job.status}"
            )
        if job.stage == "model_selection":
            decision = json.loads(decision_path.read_text(encoding="utf-8"))
            manifest = self._load_manifest()
            expected = {
                "stage": "model_selection",
                "atlas_version": self.config.atlas.version,
                "catalog_version": self.catalog.version,
                "catalog_hash": self.catalog.digest,
                "config_hash": self.config.digest,
                "input_manifest_hash": manifest["input_manifest_hash"],
            }
            for key, value in expected.items():
                if str(decision.get(key, "")) != str(value):
                    raise ValueError(f"model-selection decision {key} is stale")
            selected = str(decision.get("selected_batch_key", ""))
            if selected not in {"sample_id", "cohort_id"}:
                raise ValueError("selected_batch_key must be sample_id or cohort_id")
            if decision.get("accept_below_threshold") is not True:
                raise ValueError("model-selection override must explicitly accept the failed gate")
            reason = str(decision.get("reason", "")).strip()
            if not reason or reason == "REPLACE_WITH_EVIDENCE_BASED_REASON":
                raise ValueError("model-selection override requires an evidence-based reason")
            decision_hash = sha256_text(decision)
            self.state.record_decision(
                job,
                decision_hash=decision_hash,
                decision=decision,
                reviewer=str(decision.get("reviewer", "GPT")),
            )
            applied = decision | {"decision_hash": decision_hash, "applied_at": utc_now()}
            applied_path = atlas_root(self.config) / "atlas_model_selection_review.applied.json"
            write_json_atomic(applied_path, applied)
            self.state.set_state(
                job.id,
                stage="model_selection_reviewed",
                status="prepared",
                selected_batch_key=selected,
                payload={"model_selection_override": applied},
                error=None,
            )
            return self.run(force=False) | {
                "model_selection_review": {
                    "decision_hash": decision_hash,
                    "path": str(applied_path.resolve()),
                }
            }
        if job.stage == "cross_validation":
            decision = json.loads(decision_path.read_text(encoding="utf-8"))
            manifest = self._load_manifest()
            expected = {
                "stage": "cross_validation",
                "atlas_version": self.config.atlas.version,
                "catalog_version": self.catalog.version,
                "catalog_hash": self.catalog.digest,
                "config_hash": self.config.digest,
                "input_manifest_hash": manifest["input_manifest_hash"],
            }
            for key, value in expected.items():
                if str(decision.get(key, "")) != str(value):
                    raise ValueError(f"cross-validation decision {key} is stale")
            if decision.get("accept_failed_cross_validation") is not True:
                raise ValueError("cross-validation failure was not explicitly accepted")
            if decision.get("acknowledge_formal_thresholds_failed") is not True:
                raise ValueError("failed formal CV thresholds were not acknowledged")
            reason = str(decision.get("reason", "")).strip()
            if not reason or reason == "REPLACE_WITH_USER_AUTHORIZED_REASON":
                raise ValueError("cross-validation override requires a user-authorized reason")
            decision_hash = sha256_text(decision)
            self.state.record_decision(
                job,
                decision_hash=decision_hash,
                decision=decision,
                reviewer=str(decision.get("reviewer", "USER")),
            )
            applied = decision | {"decision_hash": decision_hash, "applied_at": utc_now()}
            applied_path = atlas_root(self.config) / "cross_validation_review.applied.json"
            write_json_atomic(applied_path, applied)
            self.state.set_state(
                job.id,
                stage="cross_validation_reviewed",
                status="prepared",
                selected_batch_key=str(job.selected_batch_key),
                payload={
                    "cross_validation_override": applied,
                    "model_selection_override": job.payload.get("model_selection_override"),
                },
                error=None,
            )
            return self.run(force=False) | {
                "cross_validation_review": {
                    "decision_hash": decision_hash,
                    "path": str(applied_path.resolve()),
                }
            }
        if job.stage == "graph_stability":
            decision = json.loads(decision_path.read_text(encoding="utf-8"))
            manifest = self._load_manifest()
            graph_path = atlas_root(self.config) / "graph_manifest.json"
            expected = {
                "stage": "graph_stability",
                "atlas_version": self.config.atlas.version,
                "catalog_version": self.catalog.version,
                "catalog_hash": self.catalog.digest,
                "config_hash": self.config.digest,
                "input_manifest_hash": manifest["input_manifest_hash"],
                "graph_manifest_sha256": sha256_file(graph_path),
            }
            for key, value in expected.items():
                if str(decision.get(key, "")) != str(value):
                    raise ValueError(f"graph-stability decision {key} is stale")
            if decision.get("accept_failed_graph_stability") is not True:
                raise ValueError("graph-stability failure was not explicitly accepted")
            if (
                decision.get("acknowledge_cell_level_neighborhood_instability")
                is not True
            ):
                raise ValueError(
                    "cell-level neighborhood instability was not acknowledged"
                )
            reason = str(decision.get("reason", "")).strip()
            if not reason or reason == "REPLACE_WITH_USER_AUTHORIZED_REASON":
                raise ValueError(
                    "graph-stability override requires a user-authorized reason"
                )
            decision_hash = sha256_text(decision)
            self.state.record_decision(
                job,
                decision_hash=decision_hash,
                decision=decision,
                reviewer=str(decision.get("reviewer", "USER")),
            )
            applied = decision | {
                "decision_hash": decision_hash,
                "applied_at": utc_now(),
            }
            applied_path = (
                atlas_root(self.config) / "graph_stability_review.applied.json"
            )
            write_json_atomic(applied_path, applied)
            self.state.set_state(
                job.id,
                stage="graph_stability_reviewed",
                status="prepared",
                selected_batch_key=str(job.selected_batch_key),
                payload={"graph_stability_override": applied},
                error=None,
            )
            return self.run(force=False) | {
                "graph_stability_review": {
                    "decision_hash": decision_hash,
                    "path": str(applied_path.resolve()),
                }
            }
        if job.stage != "annotation_review":
            raise RuntimeError(f"unsupported atlas review stage: {job.stage}")
        result = apply_atlas_review(self.config, self.catalog, decision_path)
        decision = json.loads(recorded_path(result["applied_decision"]).read_text(encoding="utf-8"))
        self.state.record_decision(
            job,
            decision_hash=result["decision_hash"],
            decision=decision,
            reviewer=str(decision.get("reviewer", "GPT")),
        )
        return self.finalize(
            selected_batch_key=str(job.selected_batch_key),
            force=False,
        ) | {"review": result}

    def finalize(self, *, selected_batch_key: str, force: bool) -> dict[str, Any]:
        job = self.ensure_job()
        self.state.set_state(
            job.id,
            stage="finalize",
            status="finalizing",
            selected_batch_key=selected_batch_key,
            error=None,
        )
        export = export_final_atlas(
            self.config,
            self.catalog,
            selected_batch_key=selected_batch_key,
            force=force,
        )
        final_obs = build_final_obs(self.config, self.catalog)
        figures = build_atlas_figures(
            self.config,
            final_obs,
            selected_batch_key=selected_batch_key,
            force=force,
        )
        validation = validate_final_atlas(
            self.config, self.catalog, verify_all_source_hashes=True
        )
        payload = {
            "export": export,
            "figures": figures,
            "validation": validation,
            "completed_at": utc_now(),
        }
        status = "succeeded" if validation["valid"] else "failed"
        self.state.set_state(
            job.id,
            stage="complete" if validation["valid"] else "validation",
            status=status,
            payload=payload,
            selected_batch_key=selected_batch_key,
            error=None if validation["valid"] else "final atlas validation failed",
        )
        if not validation["valid"]:
            return {"status": "failed", **payload}
        return {"status": "succeeded", **payload}

    def validate(self, *, verify_all_source_hashes: bool = True) -> dict[str, Any]:
        return validate_final_atlas(
            self.config,
            self.catalog,
            verify_all_source_hashes=verify_all_source_hashes,
        )

    def status(self) -> list[dict[str, Any]]:
        self.state.recover_orphaned()
        rows = self.state.list()
        return [
            {
                "atlas_id": row["atlas_id"],
                "atlas_version": row["atlas_version"],
                "stage": row["stage"],
                "status": row["status"],
                "selected_batch_key": row["selected_batch_key"],
                "input_manifest_hash": row["input_manifest_hash"],
                "error": row["error"],
                "updated_at": row["updated_at"],
                "payload": row["payload"],
            }
            for row in rows
        ]
