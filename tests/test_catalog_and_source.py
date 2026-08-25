from __future__ import annotations

import pandas as pd
import pytest

from cosra.catalog import (
    load_catalog,
    load_cell_type_vocabulary,
    validate_annotation_decision,
    validate_catalog,
)
from cosra.config import ROOT
from cosra.source_audit import audit_sources, classify_material


def _annotation(cosra_id: str, state: str = "Homeostatic") -> dict:
    return {
        "labels": {
            "0": {
                "cosra_id": cosra_id,
                "confidence": "Confirmed",
                "state": state,
                "candidate_labels": [cosra_id],
                "supporting_markers": ["A", "B"],
                "conflicting_markers": [],
                "excluded_candidates": [],
                "age_applicability": "compatible",
                "rationale": "Two core markers and a sibling marker support this label.",
                "sources": ["https://example.org/evidence"],
            }
        }
    }


def test_primary_explant_is_not_native() -> None:
    row = pd.Series(
        {
            "sample_kind": "primary_tissue",
            "sra_sample_title": "adult cochlear explant after 7 days culture",
        }
    )
    assert classify_material(row) == "explant_culture"


def test_source_audit_is_strict_and_complete(config) -> None:
    audit, cohorts = audit_sources(config)
    assert len(audit) == 141
    assert audit["srx_accession"].is_unique
    assert (audit["v1_status"] == "include").sum() == 47
    assert (audit["v1_status"] == "exclude").sum() == 94
    assert (audit["v1_status"] == "needs_source_review").sum() == 0
    repository_only = audit.loc[
        audit["srx_accession"].isin(
            {"SRX18307770", "SRX23063846", "SRX23063847", "SRX23063848"}
        )
    ]
    assert len(repository_only) == 4
    assert repository_only["source_review_decision"].eq("exclude").all()
    assert repository_only["v1_status"].eq("exclude").all()
    assert len(cohorts) == 15
    included = audit.loc[audit["v1_status"] == "include"]
    assert set(included["source_evidence_status"]) == {"publication_confirmed"}
    assert not included["source_review_reason"].str.contains("imput", case=False).any()


def test_catalog_hierarchy_ensembl_and_closed_vocabulary() -> None:
    catalog = load_catalog(ROOT / "catalog")
    report = validate_catalog(
        catalog,
        representative_h5ad=ROOT / "data" / "h5ad" / "SRX10131052.h5ad",
    )
    assert report["valid"]
    assert catalog.marker_evidence["gene_id"].str.startswith("ENSMUSG").all()
    active_row = catalog.cell_types.loc[catalog.cell_types["status"] == "active"].iloc[0]
    active = active_row["cosra_id"]
    allowed_state = next(
        value.strip() for value in active_row["allowed_states"].split("|") if value.strip()
    )
    validate_annotation_decision(catalog, _annotation(active, allowed_state))
    provisional = catalog.cell_types.loc[catalog.cell_types["status"] == "provisional", "cosra_id"].iloc[0]
    with pytest.raises(ValueError, match="non-active"):
        validate_annotation_decision(catalog, _annotation(provisional))
    invalid_state = _annotation(active, allowed_state)
    invalid_state["labels"]["0"]["state"] = "not-a-catalog-state"
    with pytest.raises(ValueError, match="state is not allowed"):
        validate_annotation_decision(catalog, invalid_state)


def test_lightweight_vocabulary_does_not_require_marker_file(tmp_path) -> None:
    source = ROOT / "catalog"
    (tmp_path / "VERSION").write_bytes((source / "VERSION").read_bytes())
    (tmp_path / "cell_types.csv").write_bytes((source / "cell_types.csv").read_bytes())

    vocabulary = load_cell_type_vocabulary(tmp_path)

    assert len(vocabulary.cell_types) > 0
    assert vocabulary.marker_evidence.empty
    assert not (tmp_path / "marker_evidence.csv").exists()
