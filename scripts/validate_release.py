"""Low-memory, cross-artifact acceptance validation for a CoSRA release."""

from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from cosra.catalog import load_catalog
from cosra.config import load_config
from cosra.utils import directory_size_bytes, utc_now, write_json_atomic


EXPECTED_NUMERIC_OBS = {
    "gene_count_Unique",
    "umi_count_Unique",
    "gene_count_UniqueAndMult-EM",
    "umi_count_UniqueAndMult-EM",
    "gene_count_UniqueAndMult-Uniform",
    "umi_count_UniqueAndMult-Uniform",
}
ALLOWED_CONFIDENCE = {"Confirmed", "Probable", "Ambiguous", "Unknown"}
TRUE_VALUES = {"true", "1", "yes"}
FALSE_VALUES = {"false", "0", "no"}


class Recorder:
    def __init__(self) -> None:
        self.checks: list[dict[str, Any]] = []
        self.failures: list[str] = []
        self.warnings: list[str] = []

    def add(self, name: str, passed: bool, **details: Any) -> None:
        self.checks.append({"name": name, "passed": bool(passed), **details})
        if not passed:
            self.failures.append(name)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _all_boolean(values: pd.Series, expected: bool) -> bool:
    normalized = values.astype(str).str.strip().str.lower()
    allowed = TRUE_VALUES if expected else FALSE_VALUES
    return bool(normalized.isin(allowed).all())


def _boolean_series(values: pd.Series) -> pd.Series:
    normalized = values.astype(str).str.strip().str.lower()
    unknown = ~normalized.isin(TRUE_VALUES | FALSE_VALUES)
    if bool(unknown.any()):
        examples = sorted(set(normalized.loc[unknown].tolist()))[:5]
        raise ValueError(f"unrecognized Boolean values: {examples}")
    return normalized.isin(TRUE_VALUES)


def _valid_dpi(path: Path, expected: float = 600.0) -> bool:
    with Image.open(path) as image:
        dpi = tuple(float(value) for value in image.info.get("dpi", ()))
    return len(dpi) == 2 and all(abs(value - expected) <= 1.0 for value in dpi)


def _validate_tabular_audits(recorder: Recorder, output_root: Path, obs_root: Path) -> None:
    audit_root = output_root / "audit"
    source = pd.read_csv(
        audit_root / "source_audit.csv", dtype=str, keep_default_na=False, low_memory=False
    )
    source_counts = source["v1_status"].value_counts().to_dict()
    eligible_source = source["source_category"].eq("native_mouse_cochlea")
    source_ok = (
        len(source) == 141
        and source["srx_accession"].nunique() == 141
        and set(source["v1_status"]) <= {"include", "exclude"}
        and source_counts.get("include", 0) == 47
        and source_counts.get("exclude", 0) == 94
        and source["source_evidence_status"].ne("").all()
        and source["source_evidence_urls"].ne("").all()
        and source.loc[eligible_source, "source_review_decision"]
        .isin({"include", "exclude"})
        .all()
        and source.loc[~eligible_source, "v1_status"].eq("exclude").all()
        and source["source_review_reason"].ne("").all()
        and source["v1_reason"].ne("").all()
    )
    included = source.loc[source["v1_status"] == "include"]
    source_ok = bool(
        source_ok
        and included["source_category"].eq("native_mouse_cochlea").all()
        and included["source_evidence_status"].eq("publication_confirmed").all()
    )
    recorder.add(
        "source_audit_141_explicit_decisions",
        source_ok,
        n_samples=int(len(source)),
        status_counts={str(key): int(value) for key, value in source_counts.items()},
        n_needs_source_review=int((source["v1_status"] == "needs_source_review").sum()),
    )

    input_audit = pd.read_csv(audit_root / "input_audit_all.csv", low_memory=False)
    audit_flags = [
        "readable",
        "shape_consistent",
        "source_cell_type_audit_only",
        "obs_names_unique",
        "var_names_unique",
        "counts_nonnegative",
        "counts_finite",
        "counts_integer_valued",
        "obs_count_matches",
    ]
    input_ok = (
        len(input_audit) == 141
        and input_audit["srx_accession"].nunique() == 141
        and all(_all_boolean(input_audit[column], True) for column in audit_flags)
        and input_audit["errors"].astype(str).eq("[]").all()
    )
    recorder.add(
        "input_h5ad_audit_141",
        bool(input_ok),
        n_files=int(len(input_audit)),
        n_cells=int(input_audit["n_obs"].sum()),
        n_genes_unique=sorted(int(value) for value in input_audit["n_vars"].unique()),
    )

    master = pd.read_csv(
        audit_root / "cosra_sample_master.csv", dtype=str, keep_default_na=False, low_memory=False
    )
    master_ok = (
        len(master) == 141
        and master["srx_accession"].nunique() == 141
        and _all_boolean(master["imputation_performed"], False)
        and _all_boolean(master["source_cell_type_used_as_truth"], False)
    )
    recorder.add(
        "sample_master_provenance_boundaries",
        bool(master_ok),
        n_samples=int(len(master)),
        imputation_performed=False,
        source_cell_type_used_as_truth=False,
    )

    numeric = pd.read_csv(
        obs_root / "obs_numeric_summary.csv",
        usecols=["srx_accession", "column"],
        dtype=str,
        keep_default_na=False,
    )
    per_sample_complete = numeric.groupby("srx_accession")["column"].agg(
        lambda values: set(values) == EXPECTED_NUMERIC_OBS
    )
    numeric_ok = (
        len(numeric) == 141 * len(EXPECTED_NUMERIC_OBS)
        and numeric["srx_accession"].nunique() == 141
        and set(numeric["column"]) == EXPECTED_NUMERIC_OBS
        and bool(per_sample_complete.all())
    )
    recorder.add(
        "obs_six_numeric_fields_141_files",
        bool(numeric_ok),
        n_rows=int(len(numeric)),
        n_samples=int(numeric["srx_accession"].nunique()),
        fields=sorted(EXPECTED_NUMERIC_OBS),
    )


def _validate_queue_and_environment(
    recorder: Recorder, output_root: Path, queue_path: Path, expected_cohorts: set[str]
) -> None:
    connection = sqlite3.connect(str(queue_path))
    connection.row_factory = sqlite3.Row
    try:
        rows = [dict(row) for row in connection.execute("SELECT * FROM jobs ORDER BY priority, id")]
    finally:
        connection.close()
    queue_ids = {str(row["cohort_id"]) for row in rows}
    queue_ok = (
        len(rows) == 15
        and queue_ids == expected_cohorts
        and all(row["stage"] == "complete" for row in rows)
        and all(row["status"] == "succeeded" for row in rows)
        and all(row["review_stage"] is None for row in rows)
        and all(row["error"] is None for row in rows)
    )
    recorder.add(
        "queue_all_cohorts_succeeded",
        bool(queue_ok),
        n_jobs=int(len(rows)),
        status_counts=pd.Series([row["status"] for row in rows]).value_counts().to_dict(),
    )

    smoke = _read_json(output_root / "environment_smoke.json")
    smoke_tests = smoke.get("tests", {})
    smoke_ok = bool(smoke.get("passed")) and all(
        payload.get("status") == "passed" for payload in smoke_tests.values()
    )
    recorder.add(
        "environment_smoke_tests",
        smoke_ok,
        tests={name: payload.get("status") for name, payload in smoke_tests.items()},
        packages=smoke.get("packages", {}),
    )


def _validate_cohorts(
    recorder: Recorder,
    output_root: Path,
    cohort_manifest: pd.DataFrame,
    catalog_version: str,
    catalog_hash: str,
    active_ids: set[str],
) -> dict[str, Any]:
    cohort_root = output_root / "cohorts"
    expected_ids = set(cohort_manifest["cohort_id"].astype(str))
    observed_dirs = {path.name for path in cohort_root.iterdir() if path.is_dir()}
    recorder.add(
        "cohort_directory_set",
        observed_dirs == expected_ids,
        n_expected=int(len(expected_ids)),
        n_observed=int(len(observed_dirs)),
    )

    manifest_by_id = cohort_manifest.set_index("cohort_id")
    cohort_failures: dict[str, list[str]] = {}
    total_cells = 0
    sample_ids: set[str] = set()
    catalog_versions: set[str] = set()
    total_figures = 0
    for cohort_id in sorted(expected_ids):
        failures: list[str] = []
        cohort_dir = cohort_root / cohort_id
        manifest_path = cohort_dir / f"{cohort_id}.manifest.json"
        validation_path = cohort_dir / f"{cohort_id}.validation.json"
        h5ad_path = cohort_dir / f"{cohort_id}.annotated.h5ad"
        index_path = cohort_dir / f"{cohort_id}.cell_index.csv.gz"
        required = [manifest_path, validation_path, h5ad_path, index_path]
        if not all(path.is_file() for path in required):
            failures.append("missing required final artifact")
            cohort_failures[cohort_id] = failures
            continue

        manifest = _read_json(manifest_path)
        validation = _read_json(validation_path)
        if not validation.get("passed") or validation.get("failures"):
            failures.append("persisted backed H5AD validation did not pass")
        if validation.get("h5ad_sha256") != manifest.get("h5ad_sha256"):
            failures.append("validation and manifest hashes disagree")
        if h5ad_path.stat().st_size != int(manifest.get("h5ad_size_bytes", -1)):
            failures.append("H5AD byte size disagrees with manifest")
        if int(manifest.get("n_genes", -1)) != 32285:
            failures.append("gene count is not 32,285")
        if manifest.get("x_dtype") != "int32":
            failures.append("X dtype is not int32")
        if manifest.get("has_raw") is not False or manifest.get("layers") != []:
            failures.append("unexpected raw or layers in compact H5AD")
        if manifest.get("catalog_version") != catalog_version:
            failures.append("catalog version mismatch")
        if manifest.get("catalog_hash") != catalog_hash:
            failures.append("catalog hash mismatch")

        figure_dir = cohort_dir / "figures"
        figure_manifest_path = figure_dir / "figure_manifest.json"
        if not figure_manifest_path.is_file():
            failures.append("figure manifest missing")
        else:
            figure_manifest = _read_json(figure_manifest_path)
            figures = figure_manifest.get("figures", [])
            if (
                figure_manifest.get("n_figures") != 15
                or len(figures) != 15
                or figure_manifest.get("figure_dpi") != 600
                or figure_manifest.get("language") != "English"
            ):
                failures.append("figure manifest metadata is invalid")
            for item in figures:
                image_path = figure_dir / str(item.get("figure", ""))
                source_path = figure_dir / str(item.get("source", ""))
                if not image_path.is_file() or not source_path.is_file():
                    failures.append("figure/source pair is missing")
                    break
                if not _valid_dpi(image_path):
                    failures.append(f"incorrect figure DPI: {image_path.name}")
                    break
                if item.get("status") not in {"complete", "not_applicable"}:
                    failures.append(f"invalid figure status: {item.get('status')}")
                    break
            total_figures += len(figures)

        index = pd.read_csv(
            index_path,
            usecols=[
                "cell_id",
                "sample_id",
                "cosra_cell_type_id",
                "annotation_confidence",
                "catalog_version",
            ],
            dtype=str,
            keep_default_na=False,
        )
        n_cells = int(manifest.get("n_cells", -1))
        if len(index) != n_cells or index["cell_id"].duplicated().any():
            failures.append("cell index count or uniqueness mismatch")
        if not set(index["annotation_confidence"]) <= ALLOWED_CONFIDENCE:
            failures.append("invalid annotation confidence")
        nonblank_ids = set(index.loc[index["cosra_cell_type_id"].ne(""), "cosra_cell_type_id"])
        if not nonblank_ids <= active_ids:
            failures.append("cell index contains a non-active catalog label")
        inferred = index["annotation_confidence"].isin({"Confirmed", "Probable"})
        unresolved = index["annotation_confidence"].isin({"Ambiguous", "Unknown"})
        if not index.loc[inferred, "cosra_cell_type_id"].ne("").all():
            failures.append("confirmed/probable cell lacks a catalog label")
        if not index.loc[unresolved, "cosra_cell_type_id"].eq("").all():
            failures.append("ambiguous/unknown cell was assigned a catalog label")
        versions = set(index["catalog_version"])
        if versions != {catalog_version}:
            failures.append("cell index catalog version mismatch")

        expected_samples = {
            value
            for value in str(manifest_by_id.loc[cohort_id, "sample_ids"]).split(";")
            if value
        }
        observed_samples = set(index["sample_id"])
        if not observed_samples <= expected_samples:
            failures.append("cell index contains an unexpected sample")
        missing_samples = expected_samples - observed_samples
        if missing_samples:
            retention_path = figure_dir / "02-retention-reasons.source.csv.gz"
            retention = pd.read_csv(retention_path, dtype={"sample_id": str})
            zero_pass = set(
                retention.loc[retention["qc_pass_sum"].eq(0), "sample_id"].astype(str)
            )
            if not missing_samples <= zero_pass:
                failures.append("missing sample lacks explicit zero-QC-pass evidence")

        total_cells += len(index)
        sample_ids.update(observed_samples)
        catalog_versions.update(versions)
        if failures:
            cohort_failures[cohort_id] = failures

    recorder.add(
        "cohort_artifacts_and_annotations",
        not cohort_failures,
        n_cohorts=int(len(expected_ids)),
        n_cells=int(total_cells),
        n_samples_with_qc_pass_cells=int(len(sample_ids)),
        n_figures=int(total_figures),
        catalog_versions=sorted(catalog_versions),
        cohort_failures=cohort_failures,
    )
    return {
        "n_cohorts": len(expected_ids),
        "n_cells": total_cells,
        "n_samples": len(sample_ids),
        "n_figures": total_figures,
        "catalog_versions": sorted(catalog_versions),
    }


def _validate_global_reports(
    recorder: Recorder, output_root: Path, cohort_totals: dict[str, Any]
) -> None:
    figure_root = output_root / "figures" / "global"
    figure_manifest = _read_json(figure_root / "figure_manifest.json")
    figures = figure_manifest.get("figures", [])
    figure_failures: list[str] = []
    if (
        figure_manifest.get("n_figures") != 5
        or len(figures) != 5
        or figure_manifest.get("figure_dpi") != 600
        or figure_manifest.get("language") != "English"
    ):
        figure_failures.append("global figure manifest metadata is invalid")
    for item in figures:
        image_path = figure_root / str(item.get("figure", ""))
        source_path = figure_root / str(item.get("source", ""))
        if not image_path.is_file() or not source_path.is_file():
            figure_failures.append(f"missing global figure/source: {item}")
            continue
        if not _valid_dpi(image_path):
            figure_failures.append(f"incorrect global figure DPI: {image_path.name}")
        if item.get("status") != "complete":
            figure_failures.append(f"global figure is incomplete: {item}")
    recorder.add(
        "global_figures",
        not figure_failures,
        n_figures=int(len(figures)),
        failures=figure_failures,
    )

    summary_root = output_root / "summary"
    summary_manifest = _read_json(summary_root / "cross_cohort_manifest.json")
    all_counts = pd.read_csv(summary_root / summary_manifest["all_counts_artifact"])
    eligible = pd.read_csv(summary_root / summary_manifest["abundance_eligible_artifact"])
    all_target = _boolean_series(all_counts["target_enriched"])
    all_eligible = _boolean_series(all_counts["abundance_eligible"])
    eligible_target = _boolean_series(eligible["target_enriched"])
    eligible_flag = _boolean_series(eligible["abundance_eligible"])
    all_fraction_sums = all_counts.groupby(["cohort_id", "sample_id"])[
        "fraction_within_sample"
    ].sum()
    eligible_fraction_sums = eligible.groupby(["cohort_id", "sample_id"])[
        "fraction_within_sample"
    ].sum()
    summary_ok = (
        int(all_counts["cells"].sum()) == int(cohort_totals["n_cells"])
        and int(summary_manifest["n_cells"]) == int(cohort_totals["n_cells"])
        and int(summary_manifest["n_cohorts"]) == int(cohort_totals["n_cohorts"])
        and int(summary_manifest["n_samples"]) == int(cohort_totals["n_samples"])
        and all_counts["cohort_id"].nunique() == int(cohort_totals["n_cohorts"])
        and all_counts["sample_id"].nunique() == int(cohort_totals["n_samples"])
        and np.allclose(all_fraction_sums.to_numpy(), 1.0, atol=1e-8)
        and bool((~all_target | ~all_eligible).all())
        and bool(eligible_flag.all())
        and bool((~eligible_target).all())
        and np.allclose(eligible_fraction_sums.to_numpy(), 1.0, atol=1e-8)
        and int(eligible["cells"].sum()) == int(summary_manifest["n_abundance_eligible_cells"])
        and eligible["sample_id"].nunique()
        == int(summary_manifest["n_abundance_eligible_samples"])
        and sorted(summary_manifest["catalog_versions"])
        == sorted(cohort_totals["catalog_versions"])
    )
    recorder.add(
        "cross_cohort_summary",
        bool(summary_ok),
        n_cells=int(all_counts["cells"].sum()),
        n_samples=int(all_counts["sample_id"].nunique()),
        n_cohorts=int(all_counts["cohort_id"].nunique()),
        n_abundance_eligible_cells=int(eligible["cells"].sum()),
        n_abundance_eligible_samples=int(eligible["sample_id"].nunique()),
    )


def _validate_resources(recorder: Recorder, output_root: Path, config: Any) -> None:
    resource_paths = sorted((output_root / "resources").glob("*.json"))
    peaks_ram: list[float] = []
    peaks_gpu: list[float] = []
    limits_exceeded = False
    for path in resource_paths:
        payload = _read_json(path)
        peaks_ram.append(float(payload.get("aggregate_peak_process_tree_rss_bytes", 0)) / 1e9)
        peaks_gpu.append(float(payload.get("aggregate_peak_torch_gpu_reserved_bytes", 0)) / 1e9)
        for run in payload.get("runs", []):
            limits_exceeded = limits_exceeded or bool(run.get("ram_limit_exceeded"))
            limits_exceeded = limits_exceeded or bool(run.get("gpu_limit_exceeded"))
    max_ram = max(peaks_ram, default=0.0)
    max_gpu = max(peaks_gpu, default=0.0)
    resource_ok = (
        len(resource_paths) == 15
        and not limits_exceeded
        and max_ram <= float(config.resources.max_ram_gb)
        and max_gpu <= float(config.resources.max_gpu_gb)
    )
    recorder.add(
        "runtime_resource_limits",
        bool(resource_ok),
        n_cohort_resource_reports=int(len(resource_paths)),
        peak_ram_gb=round(max_ram, 3),
        peak_gpu_reserved_gb=round(max_gpu, 3),
        ram_limit_gb=float(config.resources.max_ram_gb),
        gpu_limit_gb=float(config.resources.max_gpu_gb),
    )

    partials = [str(path) for path in output_root.rglob("*.partial")]
    cache_files = [str(path) for path in (output_root / "cache").rglob("*") if path.is_file()]
    recorder.add(
        "no_rebuildable_or_partial_artifacts",
        not partials and not cache_files,
        n_partials=int(len(partials)),
        n_cache_files=int(len(cache_files)),
    )

    persistent_bytes = directory_size_bytes(output_root, exclude_top_level={"cache"})
    persistent_gb = persistent_bytes / 1e9
    free_gb = shutil.disk_usage(output_root).free / 1e9
    storage_ok = (
        persistent_gb < float(config.resources.persistent_hard_stop_gb)
        and free_gb >= float(config.resources.minimum_free_disk_gb)
    )
    if persistent_gb >= float(config.resources.persistent_warning_gb):
        recorder.warnings.append(
            "persistent output is above the configured warning threshold"
        )
    recorder.add(
        "storage_budget",
        bool(storage_ok),
        persistent_output_bytes=int(persistent_bytes),
        persistent_output_gb=round(persistent_gb, 3),
        warning_gb=float(config.resources.persistent_warning_gb),
        hard_stop_gb=float(config.resources.persistent_hard_stop_gb),
        free_disk_gb=round(free_gb, 3),
        minimum_free_disk_gb=float(config.resources.minimum_free_disk_gb),
    )


def validate_release() -> dict[str, Any]:
    config = load_config()
    output_root = config.paths.output_dir
    recorder = Recorder()
    catalog = load_catalog(config.paths.catalog_dir)

    _validate_tabular_audits(recorder, output_root, config.paths.obs_profile)
    cohort_manifest = pd.read_csv(
        output_root / "audit" / "cohort_manifest.csv",
        dtype=str,
        keep_default_na=False,
    )
    cohort_manifest_ok = (
        len(cohort_manifest) == 15
        and cohort_manifest["cohort_id"].nunique() == 15
        and int(pd.to_numeric(cohort_manifest["n_samples"]).sum()) == 47
    )
    recorder.add(
        "cohort_manifest",
        bool(cohort_manifest_ok),
        n_cohorts=int(len(cohort_manifest)),
        n_source_samples=int(pd.to_numeric(cohort_manifest["n_samples"]).sum()),
    )
    expected_cohorts = set(cohort_manifest["cohort_id"])
    _validate_queue_and_environment(
        recorder, output_root, config.paths.queue_db, expected_cohorts
    )
    cohort_totals = _validate_cohorts(
        recorder,
        output_root,
        cohort_manifest,
        catalog.version,
        catalog.digest,
        catalog.active_ids,
    )
    _validate_global_reports(recorder, output_root, cohort_totals)
    _validate_resources(recorder, output_root, config)

    return {
        "schema_version": 1,
        "created_at": utc_now(),
        "passed": not recorder.failures,
        "failures": recorder.failures,
        "warnings": recorder.warnings,
        "summary": {
            "n_source_files": 141,
            "n_v1_source_samples": 47,
            "n_cohorts": int(cohort_totals["n_cohorts"]),
            "n_annotated_cells": int(cohort_totals["n_cells"]),
            "n_samples_with_qc_pass_cells": int(cohort_totals["n_samples"]),
            "n_cohort_figures": int(cohort_totals["n_figures"]),
            "n_global_figures": 5,
            "catalog_version": catalog.version,
            "catalog_hash": catalog.digest,
        },
        "checks": recorder.checks,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/cosra/validation/release_validation.json"),
    )
    args = parser.parse_args()
    report = validate_release()
    write_json_atomic(args.output.resolve(), report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
