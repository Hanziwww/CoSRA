"""Build a source-aware sample master table and processing-focused view.

This step combines the existing 236-column public-metadata table with the
read-only H5AD obs audit from ``09_profile_h5ad_obs.py``.  It does not impute
missing biology or collapse unlike concepts: source fields remain intact, while
new convenience columns explicitly list the evidence fields they summarize.

Outputs (under ``data/processed/sample_master`` by default)
  inner_ear_sample_master.csv             comprehensive 141-row table
  inner_ear_sample_processing.csv         compact processing/treatment view
  sample_master_column_dictionary.csv     source, definition, coverage, example
  sample_master_manifest.json             one-to-one joins and QC checks
  docs/reports/sample_master.md                concise report
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Iterable

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FULL = ROOT / "data" / "processed" / "inner_ear_samples_full.csv"
DEFAULT_FULL_XLSX = ROOT / "data" / "processed" / "inner_ear_samples_full.xlsx"
DEFAULT_OBS_DIR = ROOT / "data" / "processed" / "obs_profile"
DEFAULT_OUT_DIR = ROOT / "data" / "processed" / "sample_master"
DEFAULT_REPORT = ROOT / "docs" / "reports" / "sample_master.md"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples-full", type=Path, default=DEFAULT_FULL)
    parser.add_argument("--samples-full-xlsx", type=Path, default=DEFAULT_FULL_XLSX)
    parser.add_argument("--obs-profile-dir", type=Path, default=DEFAULT_OBS_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    return parser.parse_args()


def clean(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    text = str(value).strip()
    return "" if text.lower() in {"", "nan", "none", "null"} else text


def filled_series(series: pd.Series) -> pd.Series:
    return series.map(clean).ne("")


def join_unique(values: Iterable[Any], sep: str = " | ") -> str:
    seen: list[str] = []
    for value in values:
        text = clean(value)
        if text and text not in seen:
            seen.append(text)
    return sep.join(seen)


def labelled_summary(row: pd.Series, fields: list[tuple[str, str]]) -> str:
    parts = []
    for column, label in fields:
        value = clean(row.get(column))
        if value:
            parts.append(f"{label}={value}")
    return " | ".join(parts)


def source_list(row: pd.Series, fields: list[tuple[str, str]]) -> str:
    return "; ".join(label for column, label in fields if clean(row.get(column)))


def field_group(column: str) -> str:
    if column.startswith("obs_") or column.startswith("local_h5ad_"):
        return "local_h5ad_obs_audit"
    if column.startswith("prep_") or column.startswith("tenx_") or column.startswith("pipeline_"):
        return "processing_derived"
    if column.startswith("geo_"):
        return "geo"
    if column.startswith("sra_"):
        return "sra"
    if column.startswith("biosample_"):
        return "biosample"
    if column.startswith("study_"):
        return "study_publication"
    if column.startswith("attr_"):
        return "harmonized_sample_attribute"
    if column in {
        "sample_metadata_qc_status",
        "treatment_metadata_available",
        "treatment_evidence_sources",
        "treatment_evidence_summary",
        "processing_protocol_available",
        "processing_protocol_sources",
        "processing_evidence_summary",
    }:
        return "convenience_summary"
    return "base_scbasecount_and_selection"


BASE_DESCRIPTIONS = {
    "srx_accession": "SRA experiment accession; primary sample key",
    "organism": "Scientific organism name",
    "evidence_tier": "Strength tier of the inner-ear inclusion evidence",
    "review_decision": "Automated or manual inclusion decision",
    "mapped_region": "Normalized inner-ear region assigned by the selection pipeline",
    "all_regions": "All normalized inner-ear regions supported by the source labels",
    "sample_kind": "Normalized material type such as primary tissue, explant, or organoid",
    "tissue": "scBaseCount tissue label",
    "tissue_ontology_term_id": "Source tissue ontology accession",
    "disease": "scBaseCount disease label",
    "disease_ontology_term_id": "Source disease ontology accession",
    "single_disease_confidence": "Pipeline confidence that the disease label applies to this sample",
    "perturbation": "scBaseCount perturbation label; retained verbatim",
    "cell_line": "scBaseCount cell-line or material description",
    "obs_count": "Cell/obs count reported by scBaseCount metadata",
    "tech_10x": "scBaseCount sequencing assay family",
    "cell_prep": "scBaseCount cell preparation type",
    "antibody_derived_tag": "Whether antibody-derived tags are available",
    "feature_types_available": "Available scBaseCount feature-count variants",
    "czi_collection_name": "CZI collection label when supplied",
    "study_accession": "SRA study accession",
    "study_title": "SRA study title",
    "gse_accession": "GEO Series accession",
    "gse_title": "GEO Series title",
    "bioproject": "NCBI BioProject accession",
    "biosample": "NCBI BioSample accession",
    "gsm_accession": "GEO sample accession",
    "release_date": "Public release date from the source metadata",
    "n_runs": "Number of SRA runs linked to the experiment",
    "spots": "Total SRA spots linked to the experiment",
    "instrument": "Sequencing instrument reported by SRA",
    "h5ad_primary_gs_uri": "GCS URI for the selected primary H5AD feature type",
    "h5ad_primary_https_url": "Anonymous HTTPS download URL for the selected H5AD",
    "h5ad_primary_mb": "Remote object size in decimal MB for the primary H5AD",
    "h5ad_all_feature_types_mb": "Combined remote size in decimal MB across available feature types",
    "entrez_id": "NCBI internal record identifier used during metadata retrieval",
    "match_fields": "Source fields that supported inner-ear matching",
    "match_rules": "Normalized matching rules triggered for this sample",
    "match_evidence": "Auditable source snippets behind the inner-ear match",
    "review_reason": "Reason a weak-evidence sample entered manual review",
    "review_note": "Human review note",
    "context_veto": "Context-veto evidence used to suppress anatomical false positives",
    "source": "How the sample entered the confirmed set",
}


def humanize(column: str) -> str:
    return column.replace("_", " ").strip()


def default_description(column: str) -> str:
    if column in BASE_DESCRIPTIONS:
        return BASE_DESCRIPTIONS[column]
    if column.startswith("biosample_attr_"):
        return f"Raw BioSample submitter attribute: {humanize(column.removeprefix('biosample_attr_'))}"
    if column.startswith("geo_char_"):
        return f"Raw GEO sample characteristic: {humanize(column.removeprefix('geo_char_'))}"
    if column.startswith("attr_"):
        return f"Harmonized sample attribute: {humanize(column.removeprefix('attr_'))}"
    if column.startswith("sra_"):
        return f"SRA record field: {humanize(column.removeprefix('sra_'))}"
    if column.startswith("biosample_"):
        return f"BioSample record field: {humanize(column.removeprefix('biosample_'))}"
    if column.startswith("geo_"):
        return f"GEO record or protocol field: {humanize(column.removeprefix('geo_'))}"
    if column.startswith("study_"):
        return f"Study or publication field: {humanize(column.removeprefix('study_'))}"
    if column.startswith("prep_"):
        return f"Protocol-text extraction result: {humanize(column.removeprefix('prep_'))}"
    if column.startswith("tenx_"):
        return f"10x protocol-text extraction result: {humanize(column.removeprefix('tenx_'))}"
    if column.startswith("pipeline_"):
        return f"Data-processing text extraction result: {humanize(column.removeprefix('pipeline_'))}"
    if column.startswith("protocol_") or column.startswith("processing_"):
        return f"Protocol/processing coverage metric: {humanize(column)}"
    return humanize(column).capitalize()


def load_existing_dictionary(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["column", "source", "description"])
    frame = pd.read_excel(path, sheet_name="column_dictionary")
    keep = [column for column in ["column", "source", "description"] if column in frame.columns]
    return frame[keep].copy()


NEW_COLUMN_INFO: dict[str, tuple[str, str]] = {
    "local_h5ad_file_name": ("local H5AD file inventory", "Local H5AD file name"),
    "local_h5ad_relative_path": ("local H5AD file inventory", "Repository-relative H5AD path"),
    "local_h5ad_file_size_bytes": ("local H5AD file inventory", "Actual local file size in bytes"),
    "local_h5ad_file_size_mb": ("local H5AD file inventory", "Actual local file size in decimal MB"),
    "local_h5ad_read_status": ("h5py read-only audit", "Whether the H5AD opened and its obs was profiled"),
    "local_h5ad_n_obs": ("h5py read-only audit", "Actual number of obs/cells in the local H5AD"),
    "local_h5ad_n_vars": ("h5py read-only audit", "Actual number of variables/genes in the local H5AD"),
    "local_h5ad_shape_consistent": ("h5py read-only audit", "Whether obs/var lengths match the stored X shape"),
    "local_h5ad_obs_column_count": ("h5py read-only audit", "Number of obs columns excluding the index"),
    "local_h5ad_obs_columns": ("h5py read-only audit", "Ordered obs column names"),
    "local_h5ad_srx_accession_consistent": (
        "h5py read-only audit",
        "Whether every nonmissing obs SRX_accession value equals the file stem",
    ),
    "local_h5ad_obs_count_matches_metadata": (
        "h5py read-only audit + sample metadata",
        "Whether actual H5AD n_obs equals the sample table obs_count",
    ),
    "local_h5ad_cell_type_nonmissing_cells": (
        "H5AD obs source annotation",
        "Cells with a nonblank cell_type source annotation",
    ),
    "local_h5ad_cell_type_annotation_rate": (
        "H5AD obs source annotation",
        "Fraction of cells with a nonblank cell_type source annotation",
    ),
    "local_h5ad_cell_type_n_unique": (
        "H5AD obs source annotation",
        "Distinct nonblank cell_type source annotations in the file",
    ),
    "local_h5ad_cell_type_top_values": (
        "H5AD obs source annotation",
        "Up to eight most frequent source cell_type annotations with counts",
    ),
    "sample_metadata_qc_status": (
        "derived by scripts/10_build_sample_master.py",
        "passed only when file read, shape, SRX identity, and obs-count checks all pass",
    ),
    "treatment_metadata_available": (
        "derived availability flag; no imputation",
        "yes when at least one direct treatment/condition/time/protocol field is populated",
    ),
    "treatment_evidence_sources": (
        "derived source index; no imputation",
        "Populated source fields contributing treatment, condition, dose, or time evidence",
    ),
    "treatment_evidence_summary": (
        "derived labelled concatenation; source values unchanged",
        "Compact labelled view of treatment, condition, dose, and time evidence",
    ),
    "processing_protocol_available": (
        "derived availability flag; no imputation",
        "yes when at least one GEO/SRA preparation or processing protocol is present",
    ),
    "processing_protocol_sources": (
        "derived source index; no imputation",
        "Populated public protocol fields",
    ),
    "processing_evidence_summary": (
        "derived labelled concatenation; source values unchanged",
        "Compact view of dissociation, nuclei/sorting/multiplexing/fixation, chemistry and pipeline evidence",
    ),
}


FILE_COLUMN_MAP = {
    "file_name": "local_h5ad_file_name",
    "relative_path": "local_h5ad_relative_path",
    "file_size_bytes": "local_h5ad_file_size_bytes",
    "file_size_mb": "local_h5ad_file_size_mb",
    "file_read_status": "local_h5ad_read_status",
    "h5ad_n_obs": "local_h5ad_n_obs",
    "h5ad_n_vars": "local_h5ad_n_vars",
    "shape_consistent": "local_h5ad_shape_consistent",
    "obs_column_count": "local_h5ad_obs_column_count",
    "obs_columns": "local_h5ad_obs_columns",
    "srx_accession_consistent": "local_h5ad_srx_accession_consistent",
    "obs_count_matches_metadata": "local_h5ad_obs_count_matches_metadata",
    "cell_type_nonmissing_cells": "local_h5ad_cell_type_nonmissing_cells",
    "cell_type_annotation_rate": "local_h5ad_cell_type_annotation_rate",
    "cell_type_n_unique": "local_h5ad_cell_type_n_unique",
    "cell_type_top_values": "local_h5ad_cell_type_top_values",
}


TREATMENT_FIELDS = [
    ("perturbation", "scBaseCount_perturbation"),
    ("attr_treatment", "harmonized_treatment"),
    ("attr_condition", "harmonized_condition"),
    ("attr_dose", "harmonized_dose"),
    ("attr_time_point", "harmonized_time_point"),
    ("attr_induction_day", "harmonized_induction_day"),
    ("attr_days_of_differentiation", "harmonized_days_of_differentiation"),
    ("attr_days_in_vitro", "harmonized_days_in_vitro"),
    ("geo_treatment_protocol", "GEO_treatment_protocol"),
]

PROCESSING_PROTOCOL_FIELDS = [
    ("geo_growth_protocol", "GEO_growth_protocol"),
    ("geo_treatment_protocol", "GEO_treatment_protocol"),
    ("geo_extract_protocol", "GEO_extract_protocol"),
    ("geo_library_construction_protocol", "GEO_library_construction_protocol"),
    ("geo_data_processing", "GEO_data_processing"),
    ("sra_library_construction_protocol", "SRA_library_construction_protocol"),
    ("sra_design_description", "SRA_design_description"),
]

PROCESSING_EVIDENCE_FIELDS = [
    ("prep_dissociation_agents", "dissociation_agents"),
    ("prep_nuclei_keyword_hit", "single_nucleus_keyword"),
    ("prep_cell_sorting_keyword_hit", "cell_sorting_keyword"),
    ("prep_multiplexing_keyword_hit", "multiplexing_keyword"),
    ("prep_fixation_keyword_hit", "fixation_keyword"),
    ("tenx_chemistry_version_text", "10x_chemistry"),
    ("tenx_kit_mentions", "10x_kit"),
    ("pipeline_aligners", "aligner"),
    ("pipeline_aligner_versions", "aligner_version"),
    ("pipeline_downstream_tools", "downstream_tools"),
    ("pipeline_downstream_versions", "downstream_versions"),
    ("pipeline_reference_genome_mentions", "reference_genome"),
]


def build_dictionary(master: pd.DataFrame, existing: pd.DataFrame) -> pd.DataFrame:
    existing_map = existing.set_index("column").to_dict("index") if not existing.empty else {}
    rows = []
    for position, column in enumerate(master.columns, start=1):
        series = master[column]
        filled = filled_series(series)
        prior = existing_map.get(column, {})
        source, description = NEW_COLUMN_INFO.get(
            column,
            (
                clean(prior.get("source")) or "inner_ear_samples_full.csv",
                clean(prior.get("description")),
            ),
        )
        if column.startswith("obs_") and column not in NEW_COLUMN_INFO:
            source = "H5AD obs numeric profile"
            description = "Per-sample exact obs numeric statistic; field and statistic are encoded in the column name"
        if not clean(description):
            description = default_description(column)
        example = next((clean(value) for value in series if clean(value)), "")
        rows.append(
            {
                "position": position,
                "column": column,
                "field_group": field_group(column),
                "source": source,
                "description": description,
                "dtype": str(series.dtype),
                "n_filled": int(filled.sum()),
                "n_missing": int((~filled).sum()),
                "fill_rate": float(filled.mean()),
                "n_unique_filled": int(series[filled].astype(str).nunique()),
                "example_value": example[:500],
            }
        )
    return pd.DataFrame(rows)


def report_text(master: pd.DataFrame, processing: pd.DataFrame, dictionary: pd.DataFrame, sizes: dict[str, int]) -> str:
    n = len(master)
    passed = int((master["sample_metadata_qc_status"] == "passed").sum())
    treatment = int((master["treatment_metadata_available"] == "yes").sum())
    protocols = int((master["processing_protocol_available"] == "yes").sum())
    annotated = int((master["local_h5ad_cell_type_nonmissing_cells"] > 0).sum())
    total_cells = int(pd.to_numeric(master["local_h5ad_n_obs"], errors="coerce").sum())
    total_mb = sum(sizes.values()) / 1_000_000
    return f"""# Inner-ear sample master

| File | Contents |
| --- | --- |
| `inner_ear_sample_master.csv` | {n} SRA experiments and {master.shape[1]} fields from scBaseCount, SRA, BioSample, GEO, PubMed, protocols and the local observation audit |
| `inner_ear_sample_processing.csv` | {processing.shape[1]} treatment and processing fields, one row per experiment |
| `sample_master_column_dictionary.csv` | Source, meaning, type, completeness and examples for {len(dictionary)} fields |

The three tables occupy {total_mb:.2f} MB. File readability, shape, accession identity and observation counts passed for {passed}/{n} samples, with {total_cells:,} observations in total. Treatment, condition or timing information is available for {treatment}/{n} samples. A public preparation or processing protocol is available for {protocols}/{n}. Source cell-type annotations are present in {annotated}/{n} files.

Missing biological metadata remain missing. The treatment and processing summaries retain the original source labels and values. Matches for dissociation reagents, nuclei, sorting, multiplexing, fixation, 10x chemistry and processing pipelines identify text evidence. Source cell-type labels retain their original provenance.
"""


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)

    full = pd.read_csv(args.samples_full, encoding="utf-8-sig", low_memory=False)
    if len(full) != 141 or full["srx_accession"].duplicated().any():
        raise ValueError("samples_full must contain 141 unique srx_accession rows")
    file_summary = pd.read_csv(
        args.obs_profile_dir / "obs_file_summary.csv", encoding="utf-8-sig", low_memory=False
    )
    numeric = pd.read_csv(
        args.obs_profile_dir / "obs_numeric_summary.csv", encoding="utf-8-sig", low_memory=False
    )
    if file_summary["srx_accession"].duplicated().any():
        raise ValueError("obs_file_summary has duplicate SRX rows")

    keep = ["srx_accession", *FILE_COLUMN_MAP]
    local = file_summary[keep].rename(columns=FILE_COLUMN_MAP)
    master = full.merge(local, on="srx_accession", how="left", validate="one_to_one")

    # Wide per-sample numeric summaries: four decision-useful statistics for each
    # of the six source count fields.  The full quantiles remain in obs_profile.
    wide_parts = []
    for metric in ("mean", "median", "p95", "max"):
        pivot = numeric.pivot(index="srx_accession", columns="column", values=metric)
        pivot.columns = [f"obs_{column}__{metric}" for column in pivot.columns]
        wide_parts.append(pivot)
    numeric_wide = pd.concat(wide_parts, axis=1).reset_index()
    master = master.merge(numeric_wide, on="srx_accession", how="left", validate="one_to_one")

    qc_pass = (
        master["local_h5ad_read_status"].eq("ok")
        & master["local_h5ad_shape_consistent"].eq(True)
        & master["local_h5ad_srx_accession_consistent"].eq(True)
        & master["local_h5ad_obs_count_matches_metadata"].eq(True)
    )
    master["sample_metadata_qc_status"] = qc_pass.map({True: "passed", False: "warning"})
    master["treatment_evidence_sources"] = master.apply(
        lambda row: source_list(row, TREATMENT_FIELDS), axis=1
    )
    master["treatment_metadata_available"] = master["treatment_evidence_sources"].map(
        lambda value: "yes" if clean(value) else "no"
    )
    master["treatment_evidence_summary"] = master.apply(
        lambda row: labelled_summary(row, TREATMENT_FIELDS), axis=1
    )
    master["processing_protocol_sources"] = master.apply(
        lambda row: source_list(row, PROCESSING_PROTOCOL_FIELDS), axis=1
    )
    master["processing_protocol_available"] = master["processing_protocol_sources"].map(
        lambda value: "yes" if clean(value) else "no"
    )
    master["processing_evidence_summary"] = master.apply(
        lambda row: labelled_summary(row, PROCESSING_EVIDENCE_FIELDS), axis=1
    )

    preferred_front = [
        "srx_accession",
        "organism",
        "study_accession",
        "gse_accession",
        "biosample",
        "gsm_accession",
        "mapped_region",
        "sample_kind",
        "tissue",
        "disease",
        "perturbation",
        "obs_count",
        "sample_metadata_qc_status",
        "treatment_metadata_available",
        "treatment_evidence_sources",
        "treatment_evidence_summary",
        "processing_protocol_available",
        "processing_protocol_sources",
        "processing_evidence_summary",
    ]
    ordered = preferred_front + [column for column in master.columns if column not in preferred_front]
    master = master[ordered].sort_values(["study_accession", "srx_accession"], na_position="last")

    processing_columns = [
        "srx_accession",
        "organism",
        "study_accession",
        "study_title",
        "gse_accession",
        "gse_title",
        "biosample",
        "gsm_accession",
        "mapped_region",
        "sample_kind",
        "tissue",
        "disease",
        "perturbation",
        "attr_age",
        "attr_dev_stage",
        "attr_age_or_dev_stage",
        "attr_sex",
        "attr_strain",
        "attr_genotype",
        "attr_tissue",
        "attr_compartment",
        "attr_cell_type",
        "attr_cell_line",
        "attr_source_name",
        "attr_treatment",
        "attr_dose",
        "attr_condition",
        "attr_facs_isolation_strategy",
        "attr_time_point",
        "attr_days_of_differentiation",
        "attr_induction_day",
        "attr_days_in_vitro",
        "attr_culture_medium",
        "treatment_metadata_available",
        "treatment_evidence_sources",
        "treatment_evidence_summary",
        "processing_protocol_available",
        "processing_protocol_sources",
        "geo_growth_protocol",
        "geo_treatment_protocol",
        "geo_extract_protocol",
        "geo_library_construction_protocol",
        "sra_library_construction_protocol",
        "sra_design_description",
        "geo_data_processing",
        "prep_dissociation_agents",
        "prep_dissociation_agents_evidence",
        "prep_nuclei_keyword_hit",
        "prep_nuclei_evidence",
        "prep_cell_sorting_keyword_hit",
        "prep_cell_sorting_evidence",
        "prep_multiplexing_keyword_hit",
        "prep_multiplexing_evidence",
        "prep_fixation_keyword_hit",
        "prep_fixation_evidence",
        "tenx_chemistry_version_text",
        "tenx_chemistry_evidence",
        "tenx_kit_mentions",
        "pipeline_aligners",
        "pipeline_aligner_versions",
        "pipeline_downstream_tools",
        "pipeline_downstream_versions",
        "pipeline_reference_genome_mentions",
        "processing_evidence_summary",
        "protocol_text_chars",
        "processing_text_chars",
        "local_h5ad_n_obs",
        "local_h5ad_n_vars",
        "local_h5ad_cell_type_annotation_rate",
        "local_h5ad_cell_type_n_unique",
        "sample_metadata_qc_status",
    ]
    processing = master[[column for column in processing_columns if column in master.columns]].copy()

    existing_dictionary = load_existing_dictionary(args.samples_full_xlsx)
    dictionary = build_dictionary(master, existing_dictionary)

    outputs = {
        "inner_ear_sample_master.csv": master,
        "inner_ear_sample_processing.csv": processing,
        "sample_master_column_dictionary.csv": dictionary,
    }
    sizes: dict[str, int] = {}
    for name, frame in outputs.items():
        path = args.out_dir / name
        frame.to_csv(path, index=False, encoding="utf-8-sig")
        sizes[name] = path.stat().st_size

    manifest = {
        "schema_version": 1,
        "n_samples": len(master),
        "n_master_columns": master.shape[1],
        "n_processing_columns": processing.shape[1],
        "n_dictionary_rows": len(dictionary),
        "unique_srx": int(master["srx_accession"].nunique()),
        "n_qc_passed": int((master["sample_metadata_qc_status"] == "passed").sum()),
        "n_treatment_metadata_available": int((master["treatment_metadata_available"] == "yes").sum()),
        "n_processing_protocol_available": int((master["processing_protocol_available"] == "yes").sum()),
        "n_cell_type_annotated_files": int(
            (master["local_h5ad_cell_type_nonmissing_cells"] > 0).sum()
        ),
        "total_h5ad_obs": int(pd.to_numeric(master["local_h5ad_n_obs"], errors="coerce").sum()),
        "missing_obs_profile_rows": int(master["local_h5ad_read_status"].isna().sum()),
        "output_sizes_bytes": sizes,
        "imputation_performed": False,
    }
    manifest_path = args.out_dir / "sample_master_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    sizes[manifest_path.name] = manifest_path.stat().st_size
    args.report.write_text(report_text(master, processing, dictionary, sizes), encoding="utf-8")

    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"wrote {args.report}")


if __name__ == "__main__":
    main()
