"""Stage-resumable sequential cohort runner."""

from __future__ import annotations

import json
import shutil
import traceback
from pathlib import Path
from typing import Any

import anndata as ad
import pandas as pd

from .analysis import (
    aggregate_cohort,
    apply_clustering_decision,
    apply_lineage_clustering_decision,
    build_clustering_evidence,
    build_lineage_clustering_evidence,
    preprocess_and_integrate,
    validate_integration_decision,
)
from .catalog import Catalog, load_catalog, validate_annotation_decision
from .config import CosraConfig
from .export import apply_annotations, export_cohort
from .markers import build_annotation_evidence
from .qc import run_sample_qc
from .queue import Job, QueueDB
from .reporting import build_cross_cohort_summary, render_cohort_figures
from .utils import (
    ResourceMonitor,
    atomic_output,
    assert_resource_budget,
    safe_remove_generated,
    sha256_file,
    utc_now,
    write_json_atomic,
)


class CohortRunner:
    def __init__(self, config: CosraConfig, queue: QueueDB, catalog: Catalog):
        self.config = config
        self.queue = queue
        self.catalog = catalog

    @property
    def source_audit_path(self) -> Path:
        return self.config.paths.output_dir / "audit" / "source_audit.csv"

    def _cache_dir(self, cohort_id: str) -> Path:
        return self.config.paths.output_dir / "cache" / cohort_id

    def _cohort_output(self, cohort_id: str) -> Path:
        return self.config.paths.output_dir / "cohorts" / cohort_id

    def _next_stage(self, job: Job, stage: str) -> Job:
        self.queue.set_stage(job.id, stage, status="running")
        return self.queue.get_job(job.cohort_id)

    def _run_qc(self, job: Job, cache: Path, source_audit: pd.DataFrame) -> Job:
        samples = [item for item in str(job.payload["sample_ids"]).split(";") if item]
        audit = source_audit.set_index("srx_accession", drop=False)
        qc_dir = cache / "qc"
        summaries = []
        project_root = Path(__file__).resolve().parents[1]
        for sample_id in samples:
            source = Path(audit.at[sample_id, "local_h5ad_relative_path"])
            if not source.is_absolute():
                source = project_root / source
            result = run_sample_qc(sample_id, source.resolve(), qc_dir, self.config)
            summaries.append(
                {
                    "sample_id": result.sample_id,
                    "sample_status": result.sample_status,
                    "n_source": result.n_source,
                    "n_pass": result.n_pass,
                    "retention": result.retention,
                }
            )
        write_json_atomic(
            cache / "cohort_qc.json",
            {"created_at": utc_now(), "cohort_id": job.cohort_id, "samples": summaries},
        )
        return self._next_stage(job, "aggregation")

    def _run_aggregation(self, job: Job, cache: Path, source_audit: pd.DataFrame) -> Job:
        aggregate_cohort(job.payload, source_audit, self.config, cache)
        return self._next_stage(job, "preprocess")

    def _run_preprocess(self, job: Job, cache: Path) -> None:
        source = ad.read_h5ad(cache / "aggregated_counts.h5ad")
        preprocess_and_integrate(source, self.config, self.catalog, cache)
        self.queue.set_stage(job.id, "integration_review", status="running")
        self.queue.require_review(job.id, "integration")

    def _run_integration_review(self, job: Job, cache: Path) -> None:
        decision = self.queue.latest_decision(job.id, "integration")
        if decision is None:
            self.queue.require_review(job.id, "integration")
            return
        evidence = json.loads((cache / "integration_evidence.json").read_text(encoding="utf-8"))
        choice = validate_integration_decision(decision, evidence)
        adata = ad.read_h5ad(cache / "preprocessed_candidates.h5ad")
        build_clustering_evidence(adata, choice, self.config, cache)
        self.queue.set_stage(job.id, "clustering_review", status="running")
        self.queue.require_review(job.id, "clustering")

    def _run_clustering_review(self, job: Job, cache: Path) -> None:
        decision = self.queue.latest_decision(job.id, "clustering")
        if decision is None:
            self.queue.require_review(job.id, "clustering")
            return
        adata = ad.read_h5ad(cache / "cluster_candidates.h5ad")
        candidates = pd.read_parquet(cache / "clustering_candidates.parquet")
        evidence = json.loads((cache / "clustering_evidence.json").read_text(encoding="utf-8"))
        adata = apply_clustering_decision(adata, candidates, evidence, decision, self.config, cache)
        lineage_evidence = build_lineage_clustering_evidence(adata, self.config, cache)
        if lineage_evidence["decision_required"]:
            self.queue.set_stage(job.id, "lineage_clustering_review", status="running")
            self.queue.require_review(job.id, "clustering")
        else:
            build_annotation_evidence(adata, self.catalog, self.config, cache)
            self.queue.set_stage(job.id, "annotation_review", status="running")
            self.queue.require_review(job.id, "annotation")

    def _run_lineage_clustering_review(self, job: Job, cache: Path) -> None:
        decision = self.queue.latest_decision(job.id, "clustering")
        if decision is None or decision.get("phase") != "lineage":
            self.queue.require_review(job.id, "clustering")
            return
        adata = ad.read_h5ad(cache / "clustered.h5ad")
        evidence = json.loads(
            (cache / "lineage_clustering_evidence.json").read_text(encoding="utf-8")
        )
        adata = apply_lineage_clustering_decision(
            adata, evidence, decision, self.config, cache
        )
        build_annotation_evidence(adata, self.catalog, self.config, cache)
        self.queue.set_stage(job.id, "annotation_review", status="running")
        self.queue.require_review(job.id, "annotation")

    def _copy_evidence(self, cache: Path, output: Path) -> None:
        evidence_dir = output / "evidence"
        evidence_dir.mkdir(parents=True, exist_ok=True)
        for name in [
            "cohort_qc.json",
            "aggregation.json",
            "integration_evidence.json",
            "anchor_evidence.parquet",
            "clustering_evidence.json",
            "clustering_candidates.parquet",
            "lineage_clustering_evidence.json",
            "markers_cell_level.parquet",
            "markers_pseudobulk.parquet",
            "signature_scores.parquet",
            "annotation_evidence.json",
        ]:
            source = cache / name
            if source.exists():
                with atomic_output(evidence_dir / name) as partial:
                    shutil.copy2(source, partial)
        qc_out = evidence_dir / "qc"
        qc_out.mkdir(exist_ok=True)
        for source in (cache / "qc").glob("*.json"):
            with atomic_output(qc_out / source.name) as partial:
                shutil.copy2(source, partial)
        lineage_out = evidence_dir / "lineage_clustering"
        lineage_out.mkdir(exist_ok=True)
        for source in (cache / "lineage_clustering").glob("*.parquet"):
            with atomic_output(lineage_out / source.name) as partial:
                shutil.copy2(source, partial)

    def _run_annotation_review(self, job: Job, cache: Path) -> None:
        decision = self.queue.latest_decision(job.id, "annotation")
        if decision is None:
            self.queue.require_review(job.id, "annotation")
            return
        validate_annotation_decision(self.catalog, decision)
        integration_decision = self.queue.latest_decision(job.id, "integration")
        if integration_decision is None:
            raise RuntimeError("integration decision disappeared")
        choice = str(integration_decision["selected_embedding"])
        clustered_path = (
            cache / "clustered_final.h5ad"
            if (cache / "clustered_final.h5ad").exists()
            else cache / "clustered.h5ad"
        )
        adata = ad.read_h5ad(clustered_path)
        annotated = apply_annotations(adata, self.catalog, decision)
        output = self._cohort_output(job.cohort_id)
        output.mkdir(parents=True, exist_ok=True)
        self._copy_evidence(cache, output)
        figures = render_cohort_figures(
            annotated,
            self.catalog,
            self.config,
            job.cohort_id,
            cache,
            output / "figures",
        )
        h5ad_path, manifest = export_cohort(
            adata,
            job.cohort_id,
            choice,
            self.catalog,
            decision,
            self.config,
            output,
        )
        self.queue.add_artifact(job.id, "annotated_h5ad", h5ad_path, sha256=manifest["h5ad_sha256"])
        self.queue.add_artifact(job.id, "figure_manifest", output / "figures" / "figure_manifest.json")
        build_cross_cohort_summary(self.config)
        self.queue.succeed(job.id)
        safe_remove_generated(cache, self.config.paths.output_dir / "cache")

    def run_until_review_or_complete(self, job: Job) -> str:
        budget = assert_resource_budget(
            self.config.paths.output_dir,
            self.config.resources.persistent_hard_stop_gb,
            self.config.resources.minimum_free_disk_gb,
            self.config.resources.persistent_warning_gb,
        )
        write_json_atomic(self.config.paths.output_dir / "resource_budget.json", budget)
        cache = self._cache_dir(job.cohort_id)
        cache.mkdir(parents=True, exist_ok=True)
        source_audit = pd.read_csv(self.source_audit_path, keep_default_na=False)
        try:
            with ResourceMonitor(
                self.config.paths.output_dir / "resources" / f"{job.cohort_id}.json",
                self.config.paths.output_dir,
                max_ram_gb=self.config.resources.max_ram_gb,
                max_gpu_gb=self.config.resources.max_gpu_gb,
            ):
                current = job
                while True:
                    if current.stage == "qc":
                        current = self._run_qc(current, cache, source_audit)
                    elif current.stage == "aggregation":
                        current = self._run_aggregation(current, cache, source_audit)
                    elif current.stage == "preprocess":
                        self._run_preprocess(current, cache)
                        return "needs_review:integration"
                    elif current.stage == "integration_review":
                        self._run_integration_review(current, cache)
                        return "needs_review:clustering"
                    elif current.stage == "clustering_review":
                        self._run_clustering_review(current, cache)
                        refreshed = self.queue.get_job(current.cohort_id)
                        return f"needs_review:{refreshed.review_stage}"
                    elif current.stage == "lineage_clustering_review":
                        self._run_lineage_clustering_review(current, cache)
                        return "needs_review:annotation"
                    elif current.stage == "annotation_review":
                        self._run_annotation_review(current, cache)
                        return "succeeded"
                    else:
                        raise ValueError(f"unsupported job stage: {current.stage}")
        except Exception:
            error = traceback.format_exc()
            self.queue.fail(self.queue.get_job(job.cohort_id), error)
            raise
