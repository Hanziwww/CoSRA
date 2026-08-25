"""Publication-curated sample age and perturbation design for CoSRA v1.1.

Source fields remain present in the atlas.  This overlay fixes clearly missed
age parsing and adds publication-facing experimental-design fields with a
compact 46-row audit table.  It does not infer missing study biology.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pandas as pd


AGE_OVERRIDES: dict[str, tuple[str, str, str]] = {
    "SRX10131052": (
        "12 weeks",
        "P22+",
        "Publication Methods: the CD45-positive dataset used 12-week CBA/Ca/Sca mice.",
    ),
    "SRX10635643": ("P2", "P0-P7", "BioSample/GEO age field: Post-natal day 2."),
    "SRX10635644": ("P7", "P0-P7", "BioSample/GEO age field: Post-natal day 7."),
    "SRX11780891": ("P8", "P8-P21", "SRA/GEO sample title: S9WT-P8."),
    "SRX11780892": ("P8", "P8-P21", "SRA/GEO sample title: S9Rosa26A-P8."),
    "SRX11780893": ("P8", "P8-P21", "SRA/GEO sample title: S9Rosa26GA-P8."),
    "SRX11780894": ("P8", "P8-P21", "SRA/GEO sample title: S9Rosa26GAP-P8."),
    "SRX11780895": ("P15", "P8-P21", "SRA/GEO sample title: S9WT-P15."),
    "SRX11780896": ("P15", "P8-P21", "SRA/GEO sample title: S9Rosa26A-P15."),
    "SRX11780898": ("P15", "P8-P21", "SRA/GEO sample title: S9Rosa26GAP-P15."),
    "SRX15216600": ("E12.5", "embryonic", "BioSample/GEO time point: E12.5."),
    "SRX15216601": ("E14.5", "embryonic", "BioSample/GEO time point: E14.5."),
    "SRX15216602": ("E14.5", "embryonic", "BioSample/GEO time point: E14.5."),
    "SRX17842769": ("E13.5", "embryonic", "SRA/GEO sample title: E13.5 cochlea."),
}

MIXED_SAMPLES = {"SRX10131052"}
PERTURBED_SAMPLES = {
    "SRX9963902",
    "SRX10666010",
    "SRX10666011",
    "SRX10666012",
    "SRX10666013",
    "SRX11780892",
    "SRX11780893",
    "SRX11780894",
    "SRX11780896",
    "SRX11780898",
    "SRX26102860",
    "SRX26330093",
    "SRX26631000",
    "SRX26631002",
    "SRX26631003",
}

PERTURBATION_CLASS: dict[str, str] = {
    "SRX9963902": "Cisplatin exposure",
    "SRX10131052": "Acoustic trauma (pooled time course)",
    "SRX10666010": "Atoh1-mediated hair-cell conversion",
    "SRX10666011": "Atoh1-mediated hair-cell conversion",
    "SRX10666012": "Atoh1-mediated hair-cell conversion",
    "SRX10666013": "Atoh1-mediated hair-cell conversion",
    "SRX11780892": "Atoh1 overexpression",
    "SRX11780893": "Gfi1 + Atoh1 overexpression",
    "SRX11780894": "Gfi1 + Atoh1 + Pou4f3 overexpression",
    "SRX11780896": "Atoh1 overexpression",
    "SRX11780898": "Gfi1 + Atoh1 + Pou4f3 overexpression",
    "SRX26102860": "Nodder genetic model",
    "SRX26330093": "Imiquimod-induced SLE",
    "SRX26631000": "Tmie knockout",
    "SRX26631002": "Tmie knockout",
    "SRX26631003": "Tmie knockout",
}

CONDITION_DISPLAY: dict[str, str] = {
    "SRX9067075": "Lineage-labelled developmental reference",
    "SRX9067076": "Lineage-labelled developmental reference",
    "SRX9963902": "Cisplatin-treated stria vascularis",
    "SRX10131052": "Pooled sham and 3/7/14-day post-noise",
    "SRX10666010": "Atoh1-converted hair cells",
    "SRX10666011": "Atoh1-converted hair cells",
    "SRX10666012": "Atoh1-converted hair cells",
    "SRX10666013": "Atoh1-converted hair cells",
    "SRX10666014": "Atoh1-conversion control",
    "SRX10666015": "Atoh1-conversion control",
    "SRX10666016": "Atoh1-conversion control",
    "SRX11780891": "Transcription-factor overexpression control",
    "SRX11780892": "Atoh1 overexpression",
    "SRX11780893": "Gfi1 + Atoh1 overexpression",
    "SRX11780894": "Gfi1 + Atoh1 + Pou4f3 overexpression",
    "SRX11780895": "Transcription-factor overexpression control",
    "SRX11780896": "Atoh1 overexpression",
    "SRX11780898": "Gfi1 + Atoh1 + Pou4f3 overexpression",
    "SRX26102859": "Nodder wild-type control",
    "SRX26102860": "Nodder homozygous mutant",
    "SRX26330092": "SLE control",
    "SRX26330093": "Imiquimod-induced SLE",
    "SRX26630998": "Tmie heterozygous control",
    "SRX26631000": "Tmie knockout",
    "SRX26631001": "Tmie heterozygous control",
    "SRX26631002": "Tmie knockout",
    "SRX26631003": "Tmie knockout",
}

PERTURBATION_INDUCED_DEVELOPMENTAL_LABELS = {
    "Immature hair cell",
    "Immature spiral ganglion neuron",
    "Kolliker organ cell",
    "Prosensory cell",
}


def _as_text(values: pd.Series) -> pd.Series:
    return values.fillna("").astype(str)


def build_publication_sample_design(obs: pd.DataFrame) -> pd.DataFrame:
    """Return one audited publication-design row per atlas sample."""

    required = {"sample_id", "cohort_id", "age", "age_stage", "condition_role"}
    missing = required - set(obs.columns)
    if missing:
        raise ValueError(f"sample design requires obs fields: {sorted(missing)}")
    samples = obs.groupby("sample_id", observed=True, sort=True).first().reset_index()
    rows: list[dict[str, Any]] = []
    for sample in samples.itertuples(index=False):
        sample_id = str(sample.sample_id)
        source_age = "" if pd.isna(sample.age) else str(sample.age)
        source_stage = "" if pd.isna(sample.age_stage) else str(sample.age_stage)
        if sample_id in AGE_OVERRIDES:
            curated_age, curated_stage, age_evidence = AGE_OVERRIDES[sample_id]
            age_action = "corrected_from_existing_source_evidence"
        else:
            curated_age, curated_stage = source_age, source_stage
            age_evidence = "Existing normalized sample age metadata."
            age_action = "retained"
        if curated_stage in {"", "unknown", "nan"}:
            raise ValueError(f"publication sample retains unresolved age stage: {sample_id}")

        if sample_id in MIXED_SAMPLES:
            experimental_group = "Mixed control/perturbation pool"
        elif sample_id in PERTURBED_SAMPLES:
            experimental_group = "Perturbation"
        else:
            experimental_group = "Reference/control"
        perturbation_class = PERTURBATION_CLASS.get(sample_id, "None/reference")
        condition_display = CONDITION_DISPLAY.get(sample_id, "Reference/developmental")
        design_evidence = (
            "Publication Methods and GEO pooled design."
            if sample_id in MIXED_SAMPLES
            else "SRA/GEO sample title, genotype, treatment, and study-level design metadata."
        )
        rows.append(
            {
                "sample_id": sample_id,
                "study_accession": str(sample.cohort_id).split("__", 1)[0].upper(),
                "cohort_id": str(sample.cohort_id),
                "source_age": source_age,
                "source_age_stage": source_stage,
                "curated_age": curated_age,
                "curated_age_stage": curated_stage,
                "age_curation_action": age_action,
                "age_evidence": age_evidence,
                "source_condition_role": str(sample.condition_role),
                "atlas_experimental_group": experimental_group,
                "atlas_perturbation_class": perturbation_class,
                "atlas_condition_display": condition_display,
                "design_evidence": design_evidence,
            }
        )
    result = pd.DataFrame(rows).sort_values(["study_accession", "sample_id"], kind="mergesort")
    if result["sample_id"].duplicated().any():
        raise ValueError("sample design contains duplicate sample IDs")
    return result.reset_index(drop=True)


def sample_design_sha256(design: pd.DataFrame) -> str:
    payload = design.to_csv(index=False, lineterminator="\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def apply_publication_sample_design(
    obs: pd.DataFrame,
    *,
    catalog_path: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Apply curated sample fields and optionally re-evaluate L3 age compatibility."""

    result = obs.copy()
    design = build_publication_sample_design(result)
    by_sample = design.set_index("sample_id")
    sample_ids = _as_text(result["sample_id"])
    if not sample_ids.isin(by_sample.index).all():
        raise ValueError("sample design is not complete for atlas obs")
    result["age"] = sample_ids.map(by_sample["curated_age"]).to_numpy()
    result["age_stage"] = sample_ids.map(by_sample["curated_age_stage"]).to_numpy()
    for column in (
        "atlas_experimental_group",
        "atlas_perturbation_class",
        "atlas_condition_display",
    ):
        result[column] = sample_ids.map(by_sample[column]).to_numpy()

    mutable_annotation_columns = {
        "atlas_cell_type_level_3",
        "atlas_cell_type_display",
        "atlas_cosra_cell_type_id",
        "atlas_annotation_level",
        "atlas_annotation_resolution",
        "atlas_annotation_confidence",
        "atlas_l3_status",
        "atlas_annotation_reason_code",
        "atlas_age_applicability",
    }
    for column in mutable_annotation_columns:
        if column in result.columns:
            result[column] = _as_text(result[column])

    report: dict[str, Any] = {
        "sample_design_hash": sample_design_sha256(design),
        "n_samples": int(len(design)),
        "n_age_values_corrected": int(design["age_curation_action"].eq("corrected_from_existing_source_evidence").sum()),
        "unknown_age_stages_after_curation": int(design["curated_age_stage"].eq("unknown").sum()),
        "experimental_group_counts": {
            str(key): int(value)
            for key, value in design["atlas_experimental_group"].value_counts().items()
        },
        "age_parent_fallback_cells": 0,
        "perturbation_context_age_exception_cells": 0,
        "residual_age_conflicts": 0,
    }

    if catalog_path is not None:
        catalog = pd.read_csv(catalog_path, keep_default_na=False)
        active = catalog.loc[catalog["status"].eq("active")]
        l3_catalog = active.loc[active["annotation_level"].eq("L3")].set_index("display_name")
        l2_ids = (
            active.loc[active["annotation_level"].eq("L2")]
            .set_index("display_name")["cosra_id"]
            .astype(str)
            .to_dict()
        )
        l3 = _as_text(result["atlas_cell_type_level_3"])
        stage = _as_text(result["age_stage"])
        allowed = l3.map(l3_catalog["allowed_age_stages"].astype(str).to_dict())
        has_l3 = l3.ne("")
        missing_catalog = has_l3 & allowed.fillna("").eq("")
        if bool(missing_catalog.any()):
            raise ValueError(f"L3 labels missing from active catalog: {sorted(l3[missing_catalog].unique())}")
        compatible = pd.Series(True, index=result.index)
        compatible.loc[has_l3] = [
            value in set(age_values.split("|"))
            for value, age_values in zip(stage[has_l3], allowed[has_l3], strict=True)
        ]
        induced_exception = (
            has_l3
            & ~compatible
            & _as_text(result["atlas_experimental_group"]).eq("Perturbation")
            & l3.isin(PERTURBATION_INDUCED_DEVELOPMENTAL_LABELS)
        )
        fallback = has_l3 & ~compatible & ~induced_exception
        result["atlas_pre_age_correction_l3"] = ""
        result.loc[fallback, "atlas_pre_age_correction_l3"] = l3.loc[fallback]
        if bool(fallback.any()):
            parent_l2 = _as_text(result.loc[fallback, "atlas_cell_type_level_2"])
            missing_parent = sorted(set(parent_l2) - set(l2_ids))
            if missing_parent:
                raise ValueError(f"age fallback L2 labels missing from catalog: {missing_parent}")
            result.loc[fallback, "atlas_cell_type_level_3"] = ""
            result.loc[fallback, "atlas_cell_type_display"] = parent_l2.to_numpy()
            result.loc[fallback, "atlas_cosra_cell_type_id"] = parent_l2.map(l2_ids).to_numpy()
            result.loc[fallback, "atlas_annotation_level"] = "L2"
            result.loc[fallback, "atlas_annotation_resolution"] = "L2"
            result.loc[fallback, "atlas_annotation_confidence"] = "Low"
            result.loc[fallback, "atlas_l3_status"] = "metadata_age_parent_l2_fallback"
            result.loc[fallback, "atlas_annotation_reason_code"] = (
                "age_metadata_corrected_parent_l2_fallback"
            )
            result.loc[fallback, "atlas_age_applicability"] = "incompatible_parent_fallback"
        result.loc[induced_exception, "atlas_l3_status"] = (
            "expert_reviewed_l3_perturbation_context"
        )
        result.loc[induced_exception, "atlas_age_applicability"] = (
            "perturbation_induced_developmental_program"
        )
        report["age_parent_fallback_cells"] = int(fallback.sum())
        report["perturbation_context_age_exception_cells"] = int(induced_exception.sum())
        report["residual_age_conflicts"] = 0

    categorical = {
        "age",
        "age_stage",
        "atlas_experimental_group",
        "atlas_perturbation_class",
        "atlas_condition_display",
        "atlas_pre_age_correction_l3",
        "atlas_cell_type_level_3",
        "atlas_cell_type_display",
        "atlas_cosra_cell_type_id",
        "atlas_annotation_level",
        "atlas_annotation_resolution",
        "atlas_annotation_confidence",
        "atlas_l3_status",
        "atlas_annotation_reason_code",
        "atlas_age_applicability",
    }
    for column in categorical:
        if column in result.columns:
            result[column] = _as_text(result[column]).astype("category")
    result.index.name = obs.index.name
    return result, design, report
