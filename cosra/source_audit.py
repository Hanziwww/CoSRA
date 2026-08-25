"""Evidence-bounded source classification and queue construction."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from .config import CosraConfig
from .utils import atomic_output, sha256_text, slugify, utc_now, write_json_atomic


AUDIT_COLUMNS = [
    "srx_accession",
    "study_accession",
    "gse_accession",
    "organism",
    "mapped_region",
    "sample_kind",
    "material_class",
    "cell_or_nucleus",
    "technology",
    "source_category",
    "source_evidence_status",
    "source_evidence_urls",
    "source_review_decision",
    "source_review_reason",
    "source_reviewed_by",
    "source_reviewed_at",
    "v1_status",
    "v1_reason",
    "condition_role",
    "target_enriched",
    "abundance_eligible",
    "biological_unit_id",
    "biological_unit_status",
    "cohort_id",
    "obs_count",
    "local_h5ad_relative_path",
    "local_h5ad_file_size_bytes",
]

DECISION_COLUMNS = {
    "study_accession",
    "decision",
    "evidence_level",
    "evidence_url",
    "reason",
    "reviewed_by",
    "reviewed_at",
}


def load_source_decisions(path: Path) -> dict[str, dict[str, str]]:
    """Load explicit study-level evidence decisions; absence never implies inclusion."""
    if not path.exists():
        raise FileNotFoundError(f"source decision table is required: {path}")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = DECISION_COLUMNS.difference(frame.columns)
    if missing:
        raise ValueError(f"source decision table missing columns: {sorted(missing)}")
    if frame["study_accession"].duplicated().any():
        duplicates = frame.loc[frame["study_accession"].duplicated(), "study_accession"].tolist()
        raise ValueError(f"duplicate study source decisions: {duplicates}")
    allowed_decisions = {"include", "exclude", "needs_source_review"}
    invalid = sorted(set(frame["decision"]) - allowed_decisions)
    if invalid:
        raise ValueError(f"invalid source decisions: {invalid}")
    include_without_publication = frame.loc[
        (frame["decision"] == "include") & (frame["evidence_level"] != "publication_confirmed")
    ]
    if not include_without_publication.empty:
        studies = include_without_publication["study_accession"].tolist()
        raise ValueError(f"v1 inclusion requires publication_confirmed evidence: {studies}")
    return frame.set_index("study_accession").to_dict(orient="index")


def _text(row: pd.Series, fields: list[str]) -> str:
    values = []
    for field in fields:
        value = row.get(field, "")
        if pd.notna(value) and str(value).strip():
            values.append(str(value).strip())
    return " | ".join(values)


def _truthy(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def classify_material(row: pd.Series) -> str:
    sample_kind = str(row.get("sample_kind", "")).lower()
    context = _text(
        row,
        [
            "sra_sample_title",
            "sra_experiment_title",
            "geo_source_name",
            "geo_description",
            "study_title",
            "sra_design_description",
        ],
    ).lower()
    if "organoid" in sample_kind or "organoid" in context:
        return "organoid"
    if "explant" in sample_kind or re.search(r"\bexplant(?:s|ed)?\b", context):
        return "explant_culture"
    if sample_kind == "primary_tissue":
        return "native_primary_tissue"
    if sample_kind == "cell_line" or re.search(r"\bestablished cell line\b", context):
        return "cell_line"
    return slugify(sample_kind or "unclear_material")


def classify_cell_or_nucleus(row: pd.Series) -> str:
    context = _text(
        row,
        ["prep_nuclei_evidence", "geo_description", "geo_extract_protocol", "sra_library_construction_protocol"],
    ).lower()
    if _truthy(row.get("prep_nuclei_keyword_hit")) or re.search(r"\b(sn[- ]?rna|nuclei|single[- ]nucleus)\b", context):
        return "nucleus"
    return "cell"


def classify_technology(row: pd.Series) -> str:
    tech = str(row.get("tech_10x", "")).strip().lower()
    context = _text(row, ["sra_library_construction_protocol", "geo_extract_protocol"]).lower()
    if tech == "multiome" or "multiome" in context:
        return "10x_multiome_gex"
    if tech == "3_prime_gex" or "10x" in context or "chromium" in context:
        return "10x_3prime_gex"
    return "10x_gex_repository_confirmed" if "transcriptomic single cell" in str(row.get("sra_library_source", "")).lower() else "other"


def classify_source(row: pd.Series, material: str) -> str:
    organism = str(row.get("organism", ""))
    region = str(row.get("mapped_region", ""))
    context = _text(row, ["tissue", "geo_source_name", "sra_sample_title", "attr_age_or_dev_stage"]).lower()
    if material == "organoid":
        return "organoid"
    if material == "explant_culture":
        return "explant"
    if material == "cell_line":
        return "cell_line"
    if region == "vestibular":
        return "vestibular_primary"
    if organism == "Homo sapiens" and region in {"inner_ear_unspecified", "otic_development"} and re.search(
        r"fetal|foetal|gestation|embry", context
    ):
        return "fetal_mixed_inner_ear"
    if organism == "Homo sapiens" and region in {"cochlea", "organ_of_Corti", "stria_vascularis"}:
        return "human_primary_cochlea"
    if organism == "Mus musculus" and material == "native_primary_tissue" and region in {
        "cochlea",
        "organ_of_Corti",
        "stria_vascularis",
    }:
        return "native_mouse_cochlea"
    return "unclear_or_out_of_scope"


def source_evidence(row: pd.Series) -> tuple[str, str]:
    urls = []
    for field in ("study_pubmed_url", "study_pubmed_doi", "h5ad_primary_https_url"):
        value = str(row.get(field, "")).strip()
        if value and value.lower() != "nan":
            if field == "study_pubmed_doi" and not value.startswith("http"):
                value = f"https://doi.org/{value}"
            urls.append(value)
    gse = str(row.get("gse_accession", "")).strip()
    if gse and gse.lower() != "nan":
        urls.append(f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={gse}")
    if str(row.get("study_pubmed_id", "")).strip() or str(row.get("study_pubmed_doi", "")).strip():
        status = "publication_confirmed"
    elif gse and str(row.get("processing_protocol_available", "")).lower() == "yes":
        status = "repository_protocol_confirmed"
    else:
        status = "needs_source_review"
    return status, "; ".join(dict.fromkeys(urls))


def classify_condition_role(row: pd.Series) -> str:
    context = _text(
        row,
        ["attr_genotype", "attr_treatment", "attr_condition", "perturbation", "sra_sample_title", "geo_description"],
    ).lower()
    perturbed = re.search(
        r"knockout|\bko\b|mutant|homozygous|noise|cisplatin|treated|treatment|induced|infection|sle|nihl|hhl|reprogram",
        context,
    )
    reference = re.search(r"wildtype|wild type|\bwt\b|control|vehicle|untreated|uninjected|uninduced", context)
    if perturbed and not reference:
        return "perturbation"
    if reference and not perturbed:
        return "core_reference"
    if reference and perturbed:
        return "matched_control"
    return "unresolved_reference_role"


def classify_enrichment(row: pd.Series) -> bool:
    context = _text(
        row,
        [
            "attr_facs_isolation_strategy",
            "geo_char_facs_isolation_strategy",
            "sra_library_construction_protocol",
            "geo_extract_protocol",
            "sra_sample_title",
            "study_title",
        ],
    ).lower()
    return bool(re.search(r"facs|flow sort|sorted|cd45\+|gfp\+|tdtomato|reporter|immune cells", context))


def biological_unit(row: pd.Series) -> tuple[str, str]:
    for field in ("attr_individual", "attr_replicate", "biosample", "sra_sample_accession"):
        value = str(row.get(field, "")).strip()
        if value and value.lower() != "nan":
            return value, "repository_identifier"
    title = _text(row, ["sra_sample_title", "geo_sample_title"])
    replicate = re.search(r"(?:rep(?:licate)?\s*|[, _-])([0-9]+)(?:st|nd|rd|th)?(?:\s+sequencing)?", title, re.I)
    if replicate:
        base = re.sub(r"(?:,?\s*)?(?:[12](?:st|nd)\s+sequencing)$", "", title, flags=re.I)
        return f"{slugify(base)}-rep{replicate.group(1)}", "title_derived_needs_confirmation"
    return str(row.get("srx_accession", "")), "srx_proxy_not_confirmed_independent"


def audit_sources(config: CosraConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    source = pd.read_csv(config.paths.sample_master, dtype=str, keep_default_na=False, low_memory=False)
    decisions = load_source_decisions(config.paths.source_decisions)
    if source["srx_accession"].duplicated().any():
        raise ValueError("sample master contains duplicate srx_accession")

    rows: list[dict[str, Any]] = []
    for _, raw in source.iterrows():
        material = classify_material(raw)
        cell_or_nucleus = classify_cell_or_nucleus(raw)
        technology = classify_technology(raw)
        category = classify_source(raw, material)
        evidence_status, evidence_urls = source_evidence(raw)
        review = decisions.get(str(raw.get("study_accession", "")), {})
        review_decision = review.get("decision", "needs_source_review")
        review_evidence_level = review.get("evidence_level", "not_reviewed")
        review_url = review.get("evidence_url", "")
        if review_url:
            evidence_urls = "; ".join(dict.fromkeys([*evidence_urls.split("; "), review_url]))
        if review_evidence_level == "publication_confirmed":
            evidence_status = "publication_confirmed"
        enriched = classify_enrichment(raw)
        unit_id, unit_status = biological_unit(raw)
        eligible_source = category == "native_mouse_cochlea"
        included = eligible_source and review_decision == "include" and evidence_status == "publication_confirmed"
        if included:
            v1_status = "include"
        elif eligible_source and review_decision == "needs_source_review":
            v1_status = "needs_source_review"
        else:
            v1_status = "exclude"
        reason = review.get("reason", "") or f"source_category={category}; evidence={evidence_status}"
        queue_values = [
            str(raw.get("study_accession", "")),
            str(raw.get("organism", "")),
            material,
            cell_or_nucleus,
            technology,
        ]
        cohort_id = slugify("__".join(queue_values))
        rows.append(
            {
                "srx_accession": raw.get("srx_accession", ""),
                "study_accession": raw.get("study_accession", ""),
                "gse_accession": raw.get("gse_accession", ""),
                "organism": raw.get("organism", ""),
                "mapped_region": raw.get("mapped_region", ""),
                "sample_kind": raw.get("sample_kind", ""),
                "material_class": material,
                "cell_or_nucleus": cell_or_nucleus,
                "technology": technology,
                "source_category": category,
                "source_evidence_status": evidence_status,
                "source_evidence_urls": evidence_urls,
                "source_review_decision": review_decision,
                "source_review_reason": review.get("reason", "not explicitly reviewed"),
                "source_reviewed_by": review.get("reviewed_by", ""),
                "source_reviewed_at": review.get("reviewed_at", ""),
                "v1_status": v1_status,
                "v1_reason": reason,
                "condition_role": classify_condition_role(raw),
                "target_enriched": enriched,
                "abundance_eligible": bool(included and not enriched),
                "biological_unit_id": unit_id,
                "biological_unit_status": unit_status,
                "cohort_id": cohort_id,
                "obs_count": int(float(raw.get("obs_count", 0) or 0)),
                "local_h5ad_relative_path": raw.get("local_h5ad_relative_path", ""),
                "local_h5ad_file_size_bytes": int(float(raw.get("local_h5ad_file_size_bytes", 0) or 0)),
            }
        )
    audit = pd.DataFrame(rows, columns=AUDIT_COLUMNS).sort_values("srx_accession")

    included = audit.loc[audit["v1_status"] == "include"].copy()
    cohort_rows: list[dict[str, Any]] = []
    for cohort_id, group in included.groupby("cohort_id", sort=True):
        cohort_rows.append(
            {
                "cohort_id": cohort_id,
                "study_accession": ";".join(sorted(group["study_accession"].unique())),
                "organism": ";".join(sorted(group["organism"].unique())),
                "material_class": ";".join(sorted(group["material_class"].unique())),
                "cell_or_nucleus": ";".join(sorted(group["cell_or_nucleus"].unique())),
                "technology": ";".join(sorted(group["technology"].unique())),
                "n_samples": int(len(group)),
                "n_biological_units": int(group["biological_unit_id"].nunique()),
                "n_cells_source": int(group["obs_count"].sum()),
                "source_bytes": int(group["local_h5ad_file_size_bytes"].sum()),
                "has_core_reference": bool((group["condition_role"] == "core_reference").any()),
                "has_perturbation": bool((group["condition_role"] == "perturbation").any()),
                "target_enriched": bool(group["target_enriched"].any()),
                "sample_ids": ";".join(group["srx_accession"].tolist()),
                "manifest_hash": sha256_text(group[AUDIT_COLUMNS].to_dict(orient="records")),
            }
        )
    cohorts = pd.DataFrame(cohort_rows).sort_values(
        ["has_core_reference", "target_enriched", "n_cells_source", "cohort_id"],
        ascending=[False, True, False, True],
    ) if cohort_rows else pd.DataFrame()

    out = config.paths.output_dir / "audit"
    out.mkdir(parents=True, exist_ok=True)
    with atomic_output(out / "source_audit.csv") as partial:
        audit.to_csv(partial, index=False, encoding="utf-8")
    with atomic_output(out / "cohort_manifest.csv") as partial:
        cohorts.to_csv(partial, index=False, encoding="utf-8")
    master = source.copy()
    audit_lookup = audit.set_index("srx_accession")
    for column in AUDIT_COLUMNS:
        if column == "srx_accession" or column in master.columns:
            continue
        master[column] = master["srx_accession"].map(audit_lookup[column])
    master["imputation_performed"] = False
    master["source_cell_type_used_as_truth"] = False
    master["cosra_sample_master_schema_version"] = 1
    with atomic_output(out / "cosra_sample_master.csv") as partial:
        master.to_csv(partial, index=False, encoding="utf-8")
    write_json_atomic(
        out / "source_audit_manifest.json",
        {
            "schema_version": 1,
            "created_at": utc_now(),
            "config_hash": config.digest,
            "n_samples": int(len(audit)),
            "n_v1_included": int((audit["v1_status"] == "include").sum()),
            "n_needs_source_review": int((audit["v1_status"] == "needs_source_review").sum()),
            "n_cohorts": int(len(cohorts)),
            "sample_master_rows": int(len(master)),
            "sample_master_columns": int(len(master.columns)),
            "sample_master_sha256": sha256_text(master.to_dict(orient="records")),
            "imputation_performed": False,
            "source_cell_type_used_as_truth": False,
        },
    )
    return audit, cohorts


def load_cohort_records(path: Path) -> list[dict[str, Any]]:
    frame = pd.read_csv(path, keep_default_na=False)
    return frame.to_dict(orient="records")
