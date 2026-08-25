"""Versioned cochlear cell-type vocabulary and marker-evidence validation."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import pandas as pd

from .h5ad_io import read_encoded_array
from .utils import sha256_file, sha256_text, write_json_atomic


CELL_TYPE_COLUMNS = [
    "cosra_id",
    "parent_cosra_id",
    "annotation_level",
    "level_1",
    "level_2",
    "level_3",
    "display_name",
    "synonyms",
    "species",
    "tissue",
    "developmental_window",
    "allowed_age_stages",
    "cl_id",
    "allowed_states",
    "status",
    "notes",
]

MARKER_COLUMNS = [
    "cosra_id",
    "gene_id",
    "gene_symbol",
    "direction",
    "marker_role",
    "species",
    "age_context",
    "evidence_tier",
    "source_url",
    "source_note",
]


@dataclass(frozen=True)
class Catalog:
    root: Path
    version: str
    cell_types: pd.DataFrame
    marker_evidence: pd.DataFrame
    digest: str

    @property
    def active_ids(self) -> set[str]:
        return set(self.cell_types.loc[self.cell_types["status"] == "active", "cosra_id"])

    def signatures(self) -> dict[str, dict[str, list[str]]]:
        result: dict[str, dict[str, list[str]]] = {}
        for cosra_id, group in self.marker_evidence.groupby("cosra_id", sort=False):
            result[cosra_id] = {
                "positive": group.loc[group["direction"] == "positive", "gene_symbol"].tolist(),
                "negative": group.loc[group["direction"] == "negative", "gene_symbol"].tolist(),
            }
        return result


def load_catalog(root: Path) -> Catalog:
    version_path = root / "VERSION"
    version = version_path.read_text(encoding="utf-8").strip()
    cell_path = root / "cell_types.csv"
    marker_path = root / "marker_evidence.csv"
    cell_types = pd.read_csv(cell_path, dtype=str, keep_default_na=False)
    markers = pd.read_csv(marker_path, dtype=str, keep_default_na=False)
    digest = sha256_text(
        {
            "version": version,
            "cell_types_sha256": sha256_file(cell_path),
            "marker_evidence_sha256": sha256_file(marker_path),
        }
    )
    return Catalog(root, version, cell_types, markers, digest)


def load_cell_type_vocabulary(root: Path) -> Catalog:
    """Load the closed cell-type vocabulary without reading marker evidence.

    The lightweight Leiden/GPT workflow treats cluster-level Scanpy rankings as
    its only marker evidence.  Its catalog hash therefore tracks the versioned
    cell-type table alone and remains usable even when no marker-evidence file is
    present.
    """

    version_path = root / "VERSION"
    version = version_path.read_text(encoding="utf-8").strip()
    cell_path = root / "cell_types.csv"
    cell_types = pd.read_csv(cell_path, dtype=str, keep_default_na=False)
    digest = sha256_text(
        {
            "version": version,
            "cell_types_sha256": sha256_file(cell_path),
            "annotation_evidence": "scanpy_ttest_cluster_markers_reviewed_by_gpt",
        }
    )
    empty_markers = pd.DataFrame(columns=MARKER_COLUMNS)
    return Catalog(root, version, cell_types, empty_markers, digest)


def read_gene_map(h5ad_path: Path) -> tuple[dict[str, str], set[str]]:
    """Return unique symbol->Ensembl mapping and the set of ambiguous symbols."""
    with h5py.File(h5ad_path, "r") as handle:
        gene_ids = [
            "" if value is None else str(value)
            for value in read_encoded_array(handle["var"]["_index"])
        ]
        symbols = [
            "" if value is None else str(value)
            for value in read_encoded_array(handle["var"]["gene_symbols"])
        ]
    candidates: dict[str, list[str]] = {}
    for gene_id, symbol in zip(gene_ids, symbols, strict=True):
        if symbol:
            candidates.setdefault(symbol, []).append(gene_id)
    ambiguous = {symbol for symbol, ids in candidates.items() if len(set(ids)) != 1}
    unique = {symbol: ids[0] for symbol, ids in candidates.items() if symbol not in ambiguous}
    return unique, ambiguous


def validate_catalog(
    catalog: Catalog,
    *,
    representative_h5ad: Path | None = None,
    resolve_ids: bool = False,
) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    if list(catalog.cell_types.columns) != CELL_TYPE_COLUMNS:
        errors.append(f"cell_types.csv columns must be exactly {CELL_TYPE_COLUMNS}")
    if list(catalog.marker_evidence.columns) != MARKER_COLUMNS:
        errors.append(f"marker_evidence.csv columns must be exactly {MARKER_COLUMNS}")
    cells = catalog.cell_types
    markers = catalog.marker_evidence.copy()
    if cells["cosra_id"].duplicated().any():
        errors.append("duplicate cosra_id in cell_types.csv")
    if not cells["status"].isin({"active", "provisional"}).all():
        errors.append("cell type status must be active or provisional")
    if not cells["annotation_level"].isin({"L1", "L2", "L3"}).all():
        errors.append("annotation_level must be L1, L2, or L3")
    if cells[["cosra_id", "level_1", "display_name", "species", "tissue"]].eq("").any().any():
        errors.append("required cell type fields contain blanks")
    allowed_age_values = {"embryonic", "P0-P7", "P8-P21", "P22+", "unknown"}
    bad_age_stages = []
    for row in cells.itertuples():
        values = {value.strip() for value in row.allowed_age_stages.split("|") if value.strip()}
        if not values or not values.issubset(allowed_age_values):
            bad_age_stages.append(row.cosra_id)
    if bad_age_stages:
        errors.append(f"invalid allowed_age_stages: {bad_age_stages[:10]}")

    lookup = cells.set_index("cosra_id", drop=False)
    hierarchy_errors: list[str] = []
    for row in cells.itertuples():
        if row.annotation_level == "L1":
            if row.parent_cosra_id or row.level_2 or row.level_3:
                hierarchy_errors.append(f"{row.cosra_id}: malformed L1 node")
            numeric = int(row.cosra_id.split(":", 1)[1]) if row.cosra_id.startswith("COSRA:") else -1
            if not 200 <= numeric <= 299:
                hierarchy_errors.append(f"{row.cosra_id}: parent id outside COSRA:0200-0299")
        elif row.annotation_level == "L2":
            if not row.parent_cosra_id or not row.level_2 or row.level_3:
                hierarchy_errors.append(f"{row.cosra_id}: malformed L2 node")
            elif row.parent_cosra_id not in lookup.index or lookup.loc[row.parent_cosra_id, "annotation_level"] != "L1":
                hierarchy_errors.append(f"{row.cosra_id}: L2 parent is not an L1 node")
        else:
            if not row.parent_cosra_id or not row.level_2 or not row.level_3:
                hierarchy_errors.append(f"{row.cosra_id}: malformed L3 leaf")
            elif row.parent_cosra_id not in lookup.index or lookup.loc[row.parent_cosra_id, "annotation_level"] != "L2":
                hierarchy_errors.append(f"{row.cosra_id}: L3 parent is not an L2 node")
    if hierarchy_errors:
        errors.append(f"catalog hierarchy errors: {hierarchy_errors[:10]}")
    marker_unknown = sorted(set(markers["cosra_id"]) - set(cells["cosra_id"]))
    if marker_unknown:
        errors.append(f"marker evidence references unknown ids: {marker_unknown[:10]}")
    if not markers["direction"].isin({"positive", "negative"}).all():
        errors.append("marker direction must be positive or negative")
    if markers[["cosra_id", "gene_symbol", "direction", "marker_role", "evidence_tier", "source_url"]].eq("").any().any():
        errors.append("required marker evidence fields contain blanks")

    active = set(cells.loc[cells["status"] == "active", "cosra_id"])
    positive = markers.loc[markers["direction"] == "positive"]
    positive_counts = positive.groupby("cosra_id").size()
    active_parents = set(
        cells.loc[
            cells["status"].eq("active") & cells["annotation_level"].isin({"L1", "L2"}),
            "cosra_id",
        ]
    )
    weak_parents = sorted(
        cosra_id for cosra_id in active_parents if int(positive_counts.get(cosra_id, 0)) < 3
    )
    if weak_parents:
        errors.append(f"active parent nodes need at least three positive markers: {weak_parents}")
    active_l3 = set(
        cells.loc[
            cells["status"].eq("active") & cells["annotation_level"].eq("L3"), "cosra_id"
        ]
    )
    core_counts = positive.loc[positive["marker_role"].eq("core")].groupby("cosra_id").size()
    sibling_counts = positive.loc[positive["marker_role"].eq("sibling")].groupby("cosra_id").size()
    under_supported_l3 = sorted(
        cosra_id
        for cosra_id in active_l3
        if int(core_counts.get(cosra_id, 0)) < 2 or int(sibling_counts.get(cosra_id, 0)) < 1
    )
    if under_supported_l3:
        errors.append(
            "active L3 leaves need at least two core and one sibling marker: "
            f"{under_supported_l3}"
        )
    unique_panel_genes = int(markers["gene_symbol"].nunique())
    if not 250 <= unique_panel_genes <= 400:
        errors.append(f"catalog panel must contain 250-400 unique genes: {unique_panel_genes}")
    erythroid = markers.loc[markers["cosra_id"].eq("COSRA:0110")]
    globin = erythroid["gene_symbol"].str.match(r"^Hb[ab]-|^Hbb")
    if not erythroid.loc[globin, "marker_role"].eq("supporting").all():
        errors.append("globin genes may only be supporting erythroid markers")
    non_globin_panel = {"Alas2", "Gypa", "Slc4a1", "Epb42", "Klf1"}
    supported_non_globin = set(
        erythroid.loc[
            erythroid["direction"].eq("positive") & erythroid["gene_symbol"].isin(non_globin_panel),
            "gene_symbol",
        ]
    )
    if len(supported_non_globin) < 2:
        errors.append("erythroid catalog requires at least two non-globin markers")

    if representative_h5ad is not None:
        symbol_to_id, ambiguous_symbols = read_gene_map(representative_h5ad)
        missing_symbols = sorted(set(markers["gene_symbol"]) - set(symbol_to_id) - ambiguous_symbols)
        used_ambiguous = sorted(set(markers["gene_symbol"]) & ambiguous_symbols)
        if missing_symbols:
            errors.append(f"marker symbols missing from representative mouse var: {missing_symbols}")
        if used_ambiguous:
            errors.append(f"ambiguous marker symbols require explicit Ensembl ids: {used_ambiguous}")
        mismatches = []
        for index, row in markers.iterrows():
            expected = symbol_to_id.get(row["gene_symbol"])
            current = row["gene_id"]
            if expected and current and current != expected:
                mismatches.append(f"{row['gene_symbol']}:{current}!={expected}")
            if expected and not current:
                markers.at[index, "gene_id"] = expected
        if mismatches:
            errors.append(f"marker Ensembl mismatches: {mismatches[:10]}")
        unresolved = markers.loc[markers["gene_id"] == "", "gene_symbol"].tolist()
        if unresolved:
            errors.append(f"unresolved marker Ensembl ids: {unresolved}")
        if resolve_ids and not errors:
            target = catalog.root / "marker_evidence.csv"
            partial = target.with_suffix(".csv.partial")
            markers.to_csv(partial, index=False, encoding="utf-8", lineterminator="\n")
            os.replace(partial, target)

    report = {
        "catalog_version": catalog.version,
        "catalog_hash": catalog.digest,
        "n_cell_types": int(len(cells)),
        "n_active": int((cells["status"] == "active").sum()),
        "n_provisional": int((cells["status"] == "provisional").sum()),
        "n_marker_rows": int(len(markers)),
        "n_positive_markers": int((markers["direction"] == "positive").sum()),
        "n_negative_markers": int((markers["direction"] == "negative").sum()),
        "n_unique_panel_genes": unique_panel_genes,
        "errors": errors,
        "warnings": warnings,
        "valid": not errors,
    }
    write_json_atomic(catalog.root / "catalog_validation.json", report)
    return report


def validate_annotation_decision(catalog: Catalog, decision: dict[str, Any]) -> None:
    labels = decision.get("labels")
    if not isinstance(labels, dict) or not labels:
        raise ValueError("annotation decision requires non-empty labels mapping")
    allowed_confidence = {"Confirmed", "Probable", "Ambiguous", "Unknown"}
    cell_type_lookup = catalog.cell_types.set_index("cosra_id")
    for cluster, payload in labels.items():
        if not isinstance(payload, dict):
            raise ValueError(f"cluster {cluster} annotation must be an object")
        cosra_id = str(payload.get("cosra_id", ""))
        confidence = str(payload.get("confidence", ""))
        if confidence not in allowed_confidence:
            raise ValueError(f"invalid confidence for cluster {cluster}: {confidence}")
        if confidence not in {"Ambiguous", "Unknown"} and cosra_id not in catalog.active_ids:
            raise ValueError(f"cluster {cluster} uses non-active catalog id: {cosra_id}")
        if confidence in {"Ambiguous", "Unknown"} and cosra_id and cosra_id not in catalog.active_ids:
            raise ValueError(f"cluster {cluster} exception label is not an active id: {cosra_id}")
        if cosra_id:
            row = cell_type_lookup.loc[cosra_id]
            allowed_states = {
                value.strip().lower()
                for value in str(row["allowed_states"]).split("|")
                if value.strip()
            }
            state = str(payload.get("state", "")).strip().lower()
            if state not in allowed_states:
                raise ValueError(
                    f"cluster {cluster} state is not allowed for {cosra_id}: "
                    f"{payload.get('state', '')}"
                )
        for field in (
            "candidate_labels",
            "supporting_markers",
            "conflicting_markers",
            "excluded_candidates",
            "age_applicability",
            "rationale",
            "sources",
        ):
            if field not in payload:
                raise ValueError(f"cluster {cluster} decision missing {field}")
