"""Command-line interface for CoSRA's auditable local workflow."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

# These must be set before pandas/numpy import their BLAS backends.  The value
# can be reduced for a run with COSRA_MAX_CPU_THREADS, but never exceeds the
# local-workstation ceiling defined for CoSRA v1.
_thread_limit = str(min(8, max(1, int(os.environ.get("COSRA_MAX_CPU_THREADS", "8")))))
for _variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_variable] = _thread_limit
os.environ["OMP_DYNAMIC"] = "FALSE"

import pandas as pd

from .atlas_pipeline import AtlasRunner
from .catalog import load_catalog, load_cell_type_vocabulary, validate_catalog
from .config import ROOT, load_config
from .decision_materializer import materialize_annotation_decisions
from .final_validation import audit_final_release
from .input_audit import audit_inputs
from .pipeline import CohortRunner
from .publication_figures import build_publication_figures
from .publication_composite import compose_publication_figures
from .publication_release import (
    AUTHOR_PLACEHOLDER,
    build_code_release_bundle,
    build_publication_documents,
    build_publication_release,
    cleanup_v1_atlas_after_doi,
    validate_publication_package,
    verify_downloaded_release,
    write_release_manifest,
)
from .queue import QueueDB
from .reporting import build_cross_cohort_summary, render_global_audit_figures
from .repair_commit import (
    audit_committed_repairs,
    cleanup_legacy_annotation_artifacts,
    commit_annotation_patch,
)
from .review import apply_review_decision, build_review_template
from .simple_repair import (
    apply_annotation_decision,
    list_repair_status,
    run_leiden_marker_repair,
)
from .smoke import run_environment_smoke
from .source_audit import audit_sources, load_cohort_records
from .utils import write_json_atomic


def _json(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, default=str))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cosra", description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "cosra.yaml")
    commands = parser.add_subparsers(dest="command", required=True)

    audit = commands.add_parser("audit")
    audit_commands = audit.add_subparsers(dest="audit_command", required=True)
    audit_commands.add_parser("sources")
    inputs = audit_commands.add_parser("inputs")
    inputs.add_argument("--scope", choices=["all", "v1"], default="all")
    inputs.add_argument("--full-hash", action="store_true")
    inputs.add_argument("--scan-counts", action="store_true")

    catalog = commands.add_parser("catalog")
    catalog_commands = catalog.add_subparsers(dest="catalog_command", required=True)
    validate = catalog_commands.add_parser("validate")
    validate.add_argument("--representative-h5ad", type=Path)
    validate.add_argument("--resolve-ids", action="store_true")

    queue = commands.add_parser("queue")
    queue_commands = queue.add_subparsers(dest="queue_command", required=True)
    queue_commands.add_parser("build")
    queue_commands.add_parser("status")
    run = queue_commands.add_parser("run")
    run.add_argument("--cohort")

    review = commands.add_parser("review")
    review_commands = review.add_subparsers(dest="review_command", required=True)
    export = review_commands.add_parser("export")
    export.add_argument("--cohort", required=True)
    export.add_argument("--stage", choices=["integration", "clustering", "annotation"], required=True)
    export.add_argument("--output", type=Path)
    apply = review_commands.add_parser("apply")
    apply.add_argument("--cohort", required=True)
    apply.add_argument("--stage", choices=["integration", "clustering", "annotation"], required=True)
    apply.add_argument("--decision", type=Path, required=True)

    report = commands.add_parser("report")
    report_commands = report.add_subparsers(dest="report_command", required=True)
    build = report_commands.add_parser("build")
    build.add_argument("--global-only", action="store_true")

    repair = commands.add_parser("repair")
    repair_commands = repair.add_subparsers(dest="repair_command", required=True)
    repair_run = repair_commands.add_parser("run")
    repair_run.add_argument("--cohort", required=True)
    repair_run.add_argument("--force", action="store_true")
    repair_commands.add_parser("status")
    repair_apply = repair_commands.add_parser("apply")
    repair_apply.add_argument("--cohort", required=True)
    repair_apply.add_argument("--decision", type=Path, required=True)
    repair_materialize = repair_commands.add_parser("materialize")
    repair_materialize.add_argument("--spec", type=Path, required=True)
    repair_materialize.add_argument("--overwrite", action="store_true")
    repair_commit = repair_commands.add_parser("commit")
    repair_commit.add_argument("--cohort", required=True)
    repair_commands.add_parser("validate")
    repair_commands.add_parser("final-validate")
    repair_commands.add_parser("cleanup")

    atlas = commands.add_parser("atlas")
    atlas_commands = atlas.add_subparsers(dest="atlas_command", required=True)
    atlas_prepare = atlas_commands.add_parser("prepare")
    atlas_prepare.add_argument("--force", action="store_true")
    atlas_run = atlas_commands.add_parser("run")
    atlas_run.add_argument("--force", action="store_true")
    atlas_commands.add_parser("status")
    atlas_review = atlas_commands.add_parser("review")
    atlas_review_commands = atlas_review.add_subparsers(
        dest="atlas_review_command", required=True
    )
    atlas_review_commands.add_parser("export")
    atlas_review_apply = atlas_review_commands.add_parser("apply")
    atlas_review_apply.add_argument("--decision", type=Path, required=True)
    atlas_validate = atlas_commands.add_parser("validate")
    atlas_validate.add_argument(
        "--skip-full-source-hash",
        action="store_true",
        help="Use only the locked hashes for a quick engineering recheck.",
    )

    publication = commands.add_parser("publication")
    publication_commands = publication.add_subparsers(
        dest="publication_command", required=True
    )
    publication_build = publication_commands.add_parser("build")
    publication_build.add_argument(
        "--reviewer-name",
        default=os.environ.get("COSRA_EXPERT_REVIEWER_NAME", AUTHOR_PLACEHOLDER),
    )
    publication_build.add_argument(
        "--reviewer-orcid",
        default=os.environ.get("COSRA_EXPERT_REVIEWER_ORCID", ""),
    )
    publication_build.add_argument(
        "--reviewer-affiliation",
        default=os.environ.get("COSRA_EXPERT_REVIEWER_AFFILIATION", ""),
    )
    publication_build.add_argument("--force", action="store_true")
    publication_figures = publication_commands.add_parser("figures")
    publication_figures.add_argument("--force", action="store_true")
    publication_compose = publication_commands.add_parser("compose")
    publication_compose.add_argument("--force", action="store_true")
    publication_documents = publication_commands.add_parser("documents")
    publication_documents.add_argument("--force", action="store_true")
    publication_bundle = publication_commands.add_parser("code-bundle")
    publication_bundle.add_argument("--force", action="store_true")
    publication_verify = publication_commands.add_parser("verify-download")
    publication_verify.add_argument("--directory", type=Path, required=True)
    publication_verify.add_argument("--doi", required=True)
    publication_cleanup = publication_commands.add_parser("cleanup-v1")
    publication_cleanup.add_argument("--confirm-doi", required=True)
    publication_commands.add_parser("validate")
    publication_commands.add_parser("manifest")

    env = commands.add_parser("env")
    env_commands = env.add_subparsers(dest="env_command", required=True)
    env_commands.add_parser("smoke")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    config.paths.output_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("OMP_NUM_THREADS", str(config.resources.max_cpu_threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(config.resources.max_cpu_threads))

    if args.command == "audit" and args.audit_command == "sources":
        audit, cohorts = audit_sources(config)
        _json(
            {
                "n_samples": len(audit),
                "n_v1_included": int((audit["v1_status"] == "include").sum()),
                "n_needs_source_review": int((audit["v1_status"] == "needs_source_review").sum()),
                "n_cohorts": len(cohorts),
                "output": str((config.paths.output_dir / "audit").resolve()),
            }
        )
        return
    if args.command == "audit" and args.audit_command == "inputs":
        _, report = audit_inputs(
            config,
            scope=args.scope,
            full_hash=args.full_hash,
            scan_counts=args.scan_counts,
        )
        _json(report)
        return

    if args.command == "repair" and args.repair_command == "status":
        _json(list_repair_status(config))
        return
    if args.command == "repair":
        # The lightweight repair path deliberately loads only the closed
        # cell-type vocabulary.  marker_evidence.csv is neither read nor
        # required for Leiden, t-test ranking, or GPT annotation.
        vocabulary = load_cell_type_vocabulary(config.paths.catalog_dir)
        if args.repair_command == "run":
            result = run_leiden_marker_repair(
                config,
                vocabulary,
                args.cohort,
                force=args.force,
            )
            _json(result)
            return
        if args.repair_command == "apply":
            result = apply_annotation_decision(
                config,
                vocabulary,
                args.cohort,
                args.decision,
            )
            _json(result)
            return
        if args.repair_command == "materialize":
            _json(
                materialize_annotation_decisions(
                    config,
                    args.spec,
                    overwrite=args.overwrite,
                )
            )
            return
        if args.repair_command == "commit":
            _json(commit_annotation_patch(config, vocabulary, args.cohort))
            return
        if args.repair_command == "validate":
            result = audit_committed_repairs(config, vocabulary)
            _json(result)
            if not result["valid"]:
                raise SystemExit(2)
            return
        if args.repair_command == "final-validate":
            result = audit_final_release(config, vocabulary)
            _json(result)
            if not result["valid"]:
                raise SystemExit(2)
            return
        if args.repair_command == "cleanup":
            _json(cleanup_legacy_annotation_artifacts(config, vocabulary))
            return

    if args.command == "atlas":
        # Atlas supervision and GPT review use only the versioned active cell-
        # type vocabulary. No local marker-evidence table enters the model.
        vocabulary = load_cell_type_vocabulary(config.paths.catalog_dir)
        runner = AtlasRunner(config, vocabulary)
        if args.atlas_command == "prepare":
            _json(runner.prepare(force=args.force))
            return
        if args.atlas_command == "run":
            _json(runner.run(force=args.force))
            return
        if args.atlas_command == "status":
            _json(runner.status())
            return
        if args.atlas_command == "review":
            if args.atlas_review_command == "export":
                _json(runner.review_export())
                return
            _json(runner.review_apply(args.decision))
            return
        if args.atlas_command == "validate":
            result = runner.validate(
                verify_all_source_hashes=not args.skip_full_source_hash
            )
            _json(result)
            if not result["valid"]:
                raise SystemExit(2)
            return

    if args.command == "publication":
        if args.publication_command == "build":
            result = build_publication_release(
                config,
                reviewer_name=args.reviewer_name,
                reviewer_orcid=args.reviewer_orcid,
                reviewer_affiliation=args.reviewer_affiliation,
                force=args.force,
            )
            _json(result)
            if not result["publication_ready"]:
                raise SystemExit(2)
            return
        if args.publication_command == "figures":
            _json(build_publication_figures(config, force=args.force))
            return
        if args.publication_command == "compose":
            _json(compose_publication_figures(config, force=args.force))
            return
        if args.publication_command == "documents":
            _json(build_publication_documents(config, force=args.force))
            return
        if args.publication_command == "code-bundle":
            _json(build_code_release_bundle(config, force=args.force))
            return
        if args.publication_command == "verify-download":
            result = verify_downloaded_release(
                config,
                args.directory,
                doi=args.doi,
            )
            _json(result)
            if not result["verified"]:
                raise SystemExit(2)
            return
        if args.publication_command == "cleanup-v1":
            _json(cleanup_v1_atlas_after_doi(config, confirm_doi=args.confirm_doi))
            return
        if args.publication_command == "validate":
            result = validate_publication_package(config)
            _json(result)
            if not result["publication_ready"]:
                raise SystemExit(2)
            return
        if args.publication_command == "manifest":
            _json(write_release_manifest(config))
            return

    catalog = load_catalog(config.paths.catalog_dir)
    if args.command == "catalog" and args.catalog_command == "validate":
        representative = args.representative_h5ad
        if representative is None:
            candidates = sorted(config.paths.h5ad_dir.glob("*.h5ad"))
            representative = candidates[0] if candidates else None
        report = validate_catalog(catalog, representative_h5ad=representative, resolve_ids=args.resolve_ids)
        _json(report)
        if not report["valid"]:
            raise SystemExit(2)
        return

    queue = QueueDB(config.paths.queue_db)
    recovered = queue.recover_orphaned_running()
    if args.command == "queue" and args.queue_command == "build":
        audit_path = config.paths.output_dir / "audit" / "cohort_manifest.csv"
        if not audit_path.exists():
            audit_sources(config)
        validation = validate_catalog(catalog)
        if not validation["valid"]:
            raise RuntimeError("catalog validation failed")
        stale = queue.mark_stale_for_version(config.digest, catalog.version, catalog.digest)
        cohorts = load_cohort_records(audit_path)
        skipped = queue.skip_missing_cohorts({str(item["cohort_id"]) for item in cohorts})
        added = queue.add_jobs(
            cohorts,
            config_hash=config.digest,
            catalog_version=catalog.version,
            catalog_hash=catalog.digest,
            output_root=config.paths.output_dir,
            max_attempts=config.resources.max_retries,
        )
        _json(
            {
                "jobs_added": added,
                "jobs_marked_stale": stale,
                "jobs_skipped_outside_manifest": skipped,
                "orphaned_jobs_recovered": recovered,
                "queue": str(config.paths.queue_db),
            }
        )
        return
    if args.command == "queue" and args.queue_command == "status":
        jobs = queue.list_jobs()
        _json(
            [
                {
                    "cohort_id": job["cohort_id"],
                    "stage": job["stage"],
                    "status": job["status"],
                    "attempts": job["attempts"],
                    "review_stage": job["review_stage"],
                    "error": job["error"],
                }
                for job in jobs
            ]
        )
        return
    if args.command == "queue" and args.queue_command == "run":
        if args.cohort:
            requested = queue.get_job(args.cohort)
            if requested.status not in {"pending", "stale"}:
                raise RuntimeError(f"cohort cannot be run from status {requested.status}")
            claimed = queue.claim_next(args.cohort)
        else:
            claimed = queue.claim_next()
        if claimed is None:
            _json({"status": "idle", "reason": "no runnable job or review gate blocks the queue"})
            return
        runner = CohortRunner(config, queue, catalog)
        status = runner.run_until_review_or_complete(claimed)
        _json({"cohort_id": claimed.cohort_id, "status": status})
        return

    if args.command == "review":
        job = queue.get_job(args.cohort)
        if (
            job.config_hash != config.digest
            or job.catalog_version != catalog.version
            or job.catalog_hash != catalog.digest
        ):
            raise RuntimeError(
                "job evidence is stale relative to the current configuration or catalog; rebuild the queue"
            )
        cache = config.paths.output_dir / "cache" / job.cohort_id
        review_dir = config.paths.output_dir / "reviews"
        if args.review_command == "export":
            if job.status != "needs_review" or job.review_stage != args.stage:
                raise RuntimeError(f"job is not awaiting {args.stage} review")
            template = build_review_template(job, args.stage, cache)
            output = args.output or review_dir / f"{job.cohort_id}.{args.stage}.template.json"
            write_json_atomic(output, template)
            _json({"template": str(output.resolve())})
            return
        decision = apply_review_decision(
            queue, job, args.stage, args.decision, catalog, config, review_dir
        )
        _json({"decision_hash": decision["decision_hash"], "cohort_id": job.cohort_id, "stage": args.stage})
        return

    if args.command == "report" and args.report_command == "build":
        if not (config.paths.output_dir / "audit" / "source_audit.csv").exists():
            audit_sources(config)
        global_report = render_global_audit_figures(config)
        summary = build_cross_cohort_summary(config) if not args.global_only else None
        _json({"global": global_report, "cross_cohort": summary})
        return

    if args.command == "env" and args.env_command == "smoke":
        report = run_environment_smoke(config)
        _json(report)
        if not report["passed"]:
            raise SystemExit(2)
        return
    raise AssertionError("unreachable command")


if __name__ == "__main__":
    main()
