"""Materialize GPT-reviewed hierarchical atlas annotations as light sidecars.

The validated atlas H5AD is deliberately read-only for this stage.  Fine
labels, evidence, and figures are written beside it so the review can be
inspected before any future H5AD commit.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .atlas_graph import _write_parquet_atomic
from .atlas_prepare import atlas_root
from .catalog import Catalog, load_cell_type_vocabulary
from .config import CosraConfig
from .plot_defaults import (
    PLOT_STYLE_NAME,
    PLOT_STYLE_VERSION,
    configure_scanpy_plotting,
    umap_adata,
)
from .utils import recorded_path, atomic_output, sha256_file, utc_now, write_json_atomic


FINE_ANNOTATION_SCHEMA_VERSION = 1


def _catalog_lookups(catalog: Catalog) -> tuple[dict[str, Any], dict[str, Any]]:
    active = catalog.cell_types.loc[catalog.cell_types["status"].eq("active")]
    l2_rows = active.loc[active["annotation_level"].eq("L2")]
    l3_rows = active.loc[active["annotation_level"].eq("L3")]
    for level, rows in (("L2", l2_rows), ("L3", l3_rows)):
        if rows["display_name"].duplicated().any():
            duplicated = rows.loc[
                rows["display_name"].duplicated(keep=False), "display_name"
            ].tolist()
            raise ValueError(f"active {level} display names are not unique: {duplicated}")
    return (
        {str(row.display_name): row for row in l2_rows.itertuples(index=False)},
        {str(row.display_name): row for row in l3_rows.itertuples(index=False)},
    )


def validate_fine_decision(
    decision: dict[str, Any],
    fine_summary: pd.DataFrame,
    catalog: Catalog,
) -> dict[str, dict[str, Any]]:
    """Validate complete closed-vocabulary coverage of fine subclusters."""

    if str(decision.get("catalog_version", "")) != catalog.version:
        raise ValueError(
            "fine decision catalog version does not match the current catalog: "
            f"{decision.get('catalog_version')!r} != {catalog.version!r}"
        )
    required_summary = {"fine_subcluster", "coarse_l2"}
    if not required_summary.issubset(fine_summary.columns):
        raise ValueError(f"fine summary lacks columns: {sorted(required_summary - set(fine_summary))}")
    if fine_summary["fine_subcluster"].astype(str).duplicated().any():
        raise ValueError("fine summary contains duplicate fine_subcluster values")

    assignments = decision.get("assignments", [])
    if not isinstance(assignments, list) or not assignments:
        raise ValueError("fine decision assignments must be a non-empty list")
    by_id = {str(item["fine_subcluster"]): item for item in assignments}
    if len(by_id) != len(assignments):
        raise ValueError("fine decision contains duplicate fine_subcluster values")

    expected = set(fine_summary["fine_subcluster"].astype(str))
    if set(by_id) != expected:
        raise ValueError(
            "fine decision coverage mismatch: "
            f"missing={sorted(expected - set(by_id))}, extra={sorted(set(by_id) - expected)}"
        )
    coarse_by_id = fine_summary.set_index("fine_subcluster")["coarse_l2"].astype(str)
    l2_lookup, l3_lookup = _catalog_lookups(catalog)
    for fine_id, item in by_id.items():
        l2 = str(item.get("l2", ""))
        if l2 != str(coarse_by_id.loc[fine_id]):
            raise ValueError(
                f"{fine_id}: decision L2 {l2!r} differs from locked branch "
                f"{str(coarse_by_id.loc[fine_id])!r}"
            )
        if l2 not in l2_lookup:
            raise ValueError(f"{fine_id}: inactive or unknown L2 label {l2!r}")
        l3 = item.get("l3")
        if l3:
            l3 = str(l3)
            if l3 not in l3_lookup:
                raise ValueError(f"{fine_id}: inactive or unknown L3 label {l3!r}")
            if str(l3_lookup[l3].level_2) != l2:
                raise ValueError(f"{fine_id}: L3 label {l3!r} does not descend from {l2!r}")
        if str(item.get("confidence", "")) not in {"High", "Medium", "Low"}:
            raise ValueError(f"{fine_id}: invalid confidence")
        evidence = item.get("evidence_markers", [])
        if not isinstance(evidence, list) or not evidence or any(not str(gene) for gene in evidence):
            raise ValueError(f"{fine_id}: evidence_markers must be a non-empty list")
        if not str(item.get("reason_code", "")) or not str(item.get("rationale", "")):
            raise ValueError(f"{fine_id}: reason_code and rationale are required")
    return by_id


def _age_summary(values: pd.Series) -> str:
    counts = values.fillna("unknown").astype(str).value_counts(normalize=True)
    return ";".join(f"{name}:{fraction:.3f}" for name, fraction in counts.items())


def _marker_evidence_table(
    by_id: dict[str, dict[str, Any]],
    fine: pd.DataFrame,
    fine_markers: pd.DataFrame,
    coarse_markers: pd.DataFrame,
) -> pd.DataFrame:
    """Locate each reviewed marker in compact fine or coarse top-100 tables."""

    fine_groups = {
        str(key): group.sort_values("rank", kind="mergesort")
        for key, group in fine_markers.groupby(fine_markers["fine_subcluster"].astype(str))
    }
    coarse_groups = {
        str(key): group.sort_values("rank", kind="mergesort")
        for key, group in coarse_markers.groupby(coarse_markers["atlas_cluster"].astype(str))
    }
    contributing = (
        fine.groupby("fine_subcluster")["coarse_cluster"]
        .agg(lambda values: sorted(set(values.astype(str)), key=int))
        .to_dict()
    )
    rows: list[dict[str, Any]] = []
    for fine_id, item in by_id.items():
        fine_group = fine_groups.get(fine_id, pd.DataFrame())
        coarse_ids = contributing[fine_id]
        coarse_group = pd.concat(
            [coarse_groups[cluster] for cluster in coarse_ids if cluster in coarse_groups],
            ignore_index=True,
        ) if any(cluster in coarse_groups for cluster in coarse_ids) else pd.DataFrame()
        for marker in map(str, item["evidence_markers"]):
            match = (
                fine_group.loc[fine_group["gene_symbol"].astype(str).eq(marker)]
                if not fine_group.empty
                else pd.DataFrame()
            )
            source = "fine_sibling_top100"
            source_cluster = fine_id
            if match.empty:
                match = (
                    coarse_group.loc[coarse_group["gene_symbol"].astype(str).eq(marker)]
                    if not coarse_group.empty
                    else pd.DataFrame()
                )
                source = "coarse_one_vs_rest_top100"
                source_cluster = ""
            if match.empty:
                rows.append(
                    {
                        "fine_subcluster": fine_id,
                        "coarse_l2": str(item["l2"]),
                        "candidate_l3": str(item.get("l3") or ""),
                        "gene_symbol": marker,
                        "ranked_source": "canonical_context_not_in_top100",
                        "source_cluster": "",
                        "rank": pd.NA,
                        "score": np.nan,
                        "logfoldchange": np.nan,
                        "adjusted_p_value": np.nan,
                        "target_detection": np.nan,
                        "reference_detection": np.nan,
                    }
                )
                continue
            selected = match.sort_values("rank", kind="mergesort").iloc[0]
            if source == "coarse_one_vs_rest_top100":
                source_cluster = str(selected["atlas_cluster"])
            rows.append(
                {
                    "fine_subcluster": fine_id,
                    "coarse_l2": str(item["l2"]),
                    "candidate_l3": str(item.get("l3") or ""),
                    "gene_symbol": marker,
                    "ranked_source": source,
                    "source_cluster": source_cluster,
                    "rank": int(selected["rank"]),
                    "score": float(selected["scores"]),
                    "logfoldchange": float(selected["logfoldchanges"]),
                    "adjusted_p_value": float(selected["pvals_adj"]),
                    "target_detection": float(selected["pct_nz_group"]),
                    "reference_detection": (
                        float(selected["pct_nz_reference"])
                        if "pct_nz_reference" in selected.index
                        and pd.notna(selected["pct_nz_reference"])
                        else np.nan
                    ),
                }
            )
    return pd.DataFrame(rows)


def _top_markers_by_fine_subcluster(
    fine: pd.DataFrame,
    fine_markers: pd.DataFrame,
    coarse_markers: pd.DataFrame,
) -> dict[str, str]:
    fine_groups = {
        str(key): group.sort_values("rank", kind="mergesort")
        for key, group in fine_markers.groupby(fine_markers["fine_subcluster"].astype(str))
    }
    coarse_groups = {
        str(key): group.sort_values("rank", kind="mergesort")
        for key, group in coarse_markers.groupby(coarse_markers["atlas_cluster"].astype(str))
    }
    result: dict[str, str] = {}
    for fine_id, group in fine.groupby("fine_subcluster"):
        fine_id = str(fine_id)
        if fine_id in fine_groups:
            symbols = fine_groups[fine_id]["gene_symbol"].dropna().astype(str).tolist()
        else:
            pieces = [
                coarse_groups[cluster]
                for cluster in sorted(set(group["coarse_cluster"].astype(str)), key=int)
                if cluster in coarse_groups
            ]
            symbols = (
                pd.concat(pieces, ignore_index=True)
                .sort_values("rank", kind="mergesort")["gene_symbol"]
                .dropna()
                .astype(str)
                .tolist()
                if pieces
                else []
            )
        result[fine_id] = ";".join(dict.fromkeys(symbols[:30]).keys())
    return result


def _build_fine_umap(
    coordinates: np.ndarray,
    patch: pd.DataFrame,
    catalog: Catalog,
    output_path: Path,
    *,
    dpi: int,
    compress_level: int,
) -> None:
    sc = configure_scanpy_plotting(dpi_save=dpi)
    import matplotlib.pyplot as plt

    present = set(patch["atlas_fine_display_name"].astype(str))
    ordered = [
        str(value)
        for value in catalog.cell_types.loc[
            catalog.cell_types["status"].eq("active")
            & catalog.cell_types["annotation_level"].isin(["L2", "L3"]),
            "display_name",
        ]
        if str(value) in present
    ]
    missing = sorted(present - set(ordered))
    if missing:
        raise ValueError(f"fine UMAP contains labels outside the active catalog: {missing}")
    plot_obs = pd.DataFrame(
        {
            "Fine cell type": pd.Categorical(
                patch["atlas_fine_display_name"].astype(str), categories=ordered
            )
        },
        index=patch.index,
    )
    adata = umap_adata(coordinates, plot_obs)
    fig = sc.pl.umap(
        adata,
        color="Fine cell type",
        title="CoSRA fine cell types",
        show=False,
        return_fig=True,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_output(output_path) as partial:
        fig.savefig(
            partial,
            format="png",
            dpi=dpi,
            bbox_inches="tight",
            facecolor="white",
            pil_kwargs={"compress_level": compress_level},
        )
    plt.close(fig)


def materialize_fine_annotation(
    config: CosraConfig,
    *,
    decision_path: Path | None = None,
) -> dict[str, Any]:
    """Validate and materialize the reviewed fine annotation without H5AD writes."""

    root = atlas_root(config)
    decision_path = decision_path or root / "atlas_fine_annotation.decision.json"
    fine_path = root / "atlas_fine_subclusters.parquet"
    fine_summary_path = root / "atlas_fine_subcluster_summary.csv"
    fine_marker_path = root / "atlas_fine_subcluster_markers_top100.parquet"
    coarse_marker_path = root / "atlas_cluster_markers_top100.parquet"
    obs_path = root / "atlas_obs.parquet"
    umap_path = root / "X_umap.npy"
    export_manifest_path = root / "final_export_manifest.json"
    required_paths = [
        decision_path,
        fine_path,
        fine_summary_path,
        fine_marker_path,
        coarse_marker_path,
        obs_path,
        umap_path,
        export_manifest_path,
    ]
    missing_paths = [str(path) for path in required_paths if not path.exists()]
    if missing_paths:
        raise FileNotFoundError(f"fine annotation inputs are missing: {missing_paths}")

    catalog = load_cell_type_vocabulary(config.paths.catalog_dir)
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    fine = pd.read_parquet(fine_path)
    fine_summary = pd.read_csv(fine_summary_path)
    fine_markers = pd.read_parquet(fine_marker_path)
    coarse_markers = pd.read_parquet(coarse_marker_path)
    obs = pd.read_parquet(obs_path, columns=["sample_id", "cohort_id", "age_stage"])
    coordinates = np.load(umap_path, mmap_mode="r")
    if not fine.index.equals(obs.index) or len(fine) != coordinates.shape[0]:
        raise ValueError("fine subclusters, atlas obs, and UMAP are not row-aligned")
    if not fine.index.is_unique:
        raise ValueError("fine subcluster cell index is not unique")

    by_id = validate_fine_decision(decision, fine_summary, catalog)
    decision_hash = sha256_file(decision_path)
    l2_lookup, l3_lookup = _catalog_lookups(catalog)
    assignment = fine["fine_subcluster"].astype(str).map(by_id)
    if assignment.isna().any():
        raise ValueError("fine decision failed to map every cell")

    l2 = assignment.map(lambda item: str(item["l2"]))
    candidate_l3 = assignment.map(lambda item: str(item.get("l3") or ""))
    confidence = assignment.map(lambda item: str(item["confidence"]))
    state = assignment.map(lambda item: str(item.get("state", "")))
    reason = assignment.map(lambda item: str(item["reason_code"]))
    age = obs["age_stage"].fillna("unknown").astype(str)
    allowed_age = candidate_l3.map(
        lambda label: set(str(l3_lookup[label].allowed_age_stages).split("|"))
        if label
        else set()
    )
    has_l3 = candidate_l3.ne("")
    age_compatible = pd.Series(
        [bool(label) and stage in allowed for label, stage, allowed in zip(candidate_l3, age, allowed_age, strict=True)],
        index=fine.index,
        dtype=bool,
    )
    applied_l3 = candidate_l3.where(age_compatible, "")
    age_applicability = pd.Series("not_applicable_parent_fallback", index=fine.index)
    age_applicability.loc[has_l3 & age_compatible] = "compatible"
    age_applicability.loc[has_l3 & ~age_compatible] = "incompatible_parent_fallback"
    applied_reason = reason.copy()
    applied_reason.loc[has_l3 & ~age_compatible] = "age_incompatible_parent_fallback"
    applied_confidence = confidence.copy()
    applied_confidence.loc[has_l3 & ~age_compatible] = "Low"

    l1 = l2.map(lambda label: str(l2_lookup[label].level_1))
    display = applied_l3.where(applied_l3.ne(""), l2)
    annotation_level = pd.Series(np.where(applied_l3.ne(""), "L3", "L2"), index=fine.index)
    cosra_id = pd.Series(
        [
            str(l3_lookup[l3_label].cosra_id) if l3_label else str(l2_lookup[l2_label].cosra_id)
            for l2_label, l3_label in zip(l2, applied_l3, strict=True)
        ],
        index=fine.index,
    )
    patch = pd.DataFrame(
        {
            "fine_subcluster": fine["fine_subcluster"].astype(str),
            "atlas_fine_coarse_cluster": fine["coarse_cluster"].astype(str),
            "atlas_fine_l1": l1,
            "atlas_fine_l2": l2,
            "atlas_fine_l3_candidate": candidate_l3,
            "atlas_fine_l3": applied_l3,
            "atlas_fine_display_name": display,
            "atlas_fine_cosra_id": cosra_id,
            "atlas_fine_annotation_level": annotation_level,
            "atlas_fine_annotation_confidence": applied_confidence,
            "atlas_fine_state": state,
            "atlas_fine_reason_code": applied_reason,
            "atlas_fine_age_applicability": age_applicability,
            "atlas_fine_catalog_version": catalog.version,
            "atlas_fine_decision_hash": decision_hash,
        },
        index=fine.index,
    )
    patch.index.name = "cell_id"
    for column in patch.columns:
        if column not in {"fine_subcluster"}:
            patch[column] = patch[column].astype("category")

    # The post-fallback label must have no known or unknown age outside its
    # catalog contract.  This check is cell-level rather than inferred from a
    # cluster majority.
    residual_age_conflicts = 0
    for l3_label, group_index in patch.loc[patch["atlas_fine_l3"].astype(str).ne("")].groupby(
        patch["atlas_fine_l3"].astype(str), observed=True
    ).groups.items():
        allowed = set(str(l3_lookup[str(l3_label)].allowed_age_stages).split("|"))
        residual_age_conflicts += int((~age.loc[group_index].isin(allowed)).sum())
    if residual_age_conflicts:
        raise ValueError(f"fine annotation retained {residual_age_conflicts} age conflicts")

    evidence = _marker_evidence_table(by_id, fine, fine_markers, coarse_markers)
    top_markers = _top_markers_by_fine_subcluster(fine, fine_markers, coarse_markers)
    cluster_rows: list[dict[str, Any]] = []
    for fine_id, group in fine.groupby("fine_subcluster", sort=False):
        fine_id = str(fine_id)
        item = by_id[fine_id]
        cells = group.index
        candidate = str(item.get("l3") or "")
        evidence_group = evidence.loc[evidence["fine_subcluster"].eq(fine_id)]
        cluster_rows.append(
            {
                "coarse_l2": str(item["l2"]),
                "fine_subcluster": fine_id,
                "n_cells": int(len(cells)),
                "n_samples": int(obs.loc[cells, "sample_id"].nunique()),
                "n_cohorts": int(obs.loc[cells, "cohort_id"].nunique()),
                "age_composition": _age_summary(obs.loc[cells, "age_stage"]),
                "candidate_l3": candidate,
                "candidate_cosra_id": (
                    str(l3_lookup[candidate].cosra_id)
                    if candidate
                    else str(l2_lookup[str(item["l2"])].cosra_id)
                ),
                "cluster_annotation_level": "L3" if candidate else "L2",
                "confidence": str(item["confidence"]),
                "state": str(item.get("state", "")),
                "reason_code": str(item["reason_code"]),
                "evidence_markers": ";".join(map(str, item["evidence_markers"])),
                "evidence_markers_in_ranked_top100": int(
                    evidence_group["ranked_source"].ne("canonical_context_not_in_top100").sum()
                ),
                "top30_sibling_or_coarse_markers": top_markers[fine_id],
                "rationale": str(item["rationale"]),
                "n_age_incompatible_parent_fallback": int(
                    patch.loc[cells, "atlas_fine_age_applicability"]
                    .astype(str)
                    .eq("incompatible_parent_fallback")
                    .sum()
                ),
                "n_l3_applied": int(patch.loc[cells, "atlas_fine_annotation_level"].astype(str).eq("L3").sum()),
                "decision_sha256": decision_hash,
            }
        )
    cluster_table = pd.DataFrame(cluster_rows)
    catalog_order = {
        str(name): ordinal
        for ordinal, name in enumerate(
            catalog.cell_types.loc[
                catalog.cell_types["status"].eq("active")
                & catalog.cell_types["annotation_level"].eq("L2"),
                "display_name",
            ]
        )
    }
    cluster_table["_catalog_order"] = cluster_table["coarse_l2"].map(catalog_order)
    cluster_table = cluster_table.sort_values(
        ["_catalog_order", "fine_subcluster"], kind="mergesort"
    ).drop(columns="_catalog_order")

    patch_path = root / "atlas_fine_annotation_patch.parquet"
    table_path = root / "atlas_fine_annotations.csv"
    evidence_path = root / "atlas_fine_annotation_evidence.csv"
    figure_path = root / "figures" / "14_umap_by_fine_cell_type.png"
    source_data_path = root / "figures" / "14_umap_by_fine_cell_type_source_data.csv"
    report_path = root / "atlas_fine_annotation_summary.json"
    _write_parquet_atomic(patch_path, patch, index=True)
    with atomic_output(table_path) as partial:
        cluster_table.to_csv(partial, index=False, encoding="utf-8", lineterminator="\n")
    with atomic_output(evidence_path) as partial:
        evidence.to_csv(partial, index=False, encoding="utf-8", lineterminator="\n")
    source_data = (
        patch.reset_index()
        .groupby(
            [
                "atlas_fine_l1",
                "atlas_fine_l2",
                "atlas_fine_display_name",
                "atlas_fine_annotation_level",
                "atlas_fine_annotation_confidence",
            ],
            observed=True,
        )
        .size()
        .rename("n_cells")
        .reset_index()
    )
    with atomic_output(source_data_path) as partial:
        source_data.to_csv(partial, index=False, encoding="utf-8", lineterminator="\n")
    _build_fine_umap(
        coordinates,
        patch,
        catalog,
        figure_path,
        dpi=config.output.figure_dpi,
        compress_level=config.output.png_compress_level,
    )

    export_manifest = json.loads(export_manifest_path.read_text(encoding="utf-8"))
    h5ad_path = recorded_path(export_manifest["path"])
    if not h5ad_path.exists() or h5ad_path.stat().st_size != int(export_manifest["size_bytes"]):
        raise ValueError("validated atlas H5AD is missing or its size changed")
    partials = sorted(str(path.resolve()) for path in root.rglob("*.partial"))
    l3_cells = int(patch["atlas_fine_annotation_level"].astype(str).eq("L3").sum())
    age_fallback_cells = int(
        patch["atlas_fine_age_applicability"]
        .astype(str)
        .eq("incompatible_parent_fallback")
        .sum()
    )
    report = {
        "schema_version": FINE_ANNOTATION_SCHEMA_VERSION,
        "created_at": utc_now(),
        "atlas_version": str(decision["atlas_version"]),
        "catalog_version": catalog.version,
        "method": str(decision["method"]),
        "cell_count": int(len(patch)),
        "coarse_l2_count": int(patch["atlas_fine_l2"].nunique()),
        "fine_subcluster_count": int(patch["fine_subcluster"].nunique()),
        "fine_display_type_count": int(patch["atlas_fine_display_name"].nunique()),
        "l1_coverage": 1.0,
        "l2_coverage": 1.0,
        "l3_coverage": float(l3_cells / len(patch)),
        "l3_cells": l3_cells,
        "parent_fallback_cells": int(len(patch) - l3_cells),
        "age_incompatible_parent_fallback_cells": age_fallback_cells,
        "known_age_conflicts_after_fallback": residual_age_conflicts,
        "confidence_cell_counts": {
            str(key): int(value)
            for key, value in patch["atlas_fine_annotation_confidence"].astype(str).value_counts().items()
        },
        "annotation_level_cell_counts": {
            str(key): int(value)
            for key, value in patch["atlas_fine_annotation_level"].astype(str).value_counts().items()
        },
        "plot_style_version": PLOT_STYLE_VERSION,
        "plot_style": PLOT_STYLE_NAME,
        "umap_api": "scanpy.pl.umap",
        "umap_base_figsize_inches": [4.0, 4.0],
        "decision_sha256": decision_hash,
        "source_artifacts": {
            "fine_subclusters": {"path": str(fine_path.resolve()), "sha256": sha256_file(fine_path)},
            "fine_markers": {"path": str(fine_marker_path.resolve()), "sha256": sha256_file(fine_marker_path)},
            "coarse_markers": {"path": str(coarse_marker_path.resolve()), "sha256": sha256_file(coarse_marker_path)},
            "catalog": {"path": str((config.paths.catalog_dir / "cell_types.csv").resolve()), "sha256": sha256_file(config.paths.catalog_dir / "cell_types.csv")},
            "umap": {"path": str(umap_path.resolve()), "sha256": sha256_file(umap_path)},
            "validated_atlas_h5ad": {
                "path": str(h5ad_path.resolve()),
                "expected_sha256": str(export_manifest["sha256"]),
                "size_bytes": int(export_manifest["size_bytes"]),
                "modified_by_stage": False,
            },
        },
        "outputs": {
            "patch": {"path": str(patch_path.resolve()), "sha256": sha256_file(patch_path)},
            "cluster_table": {"path": str(table_path.resolve()), "sha256": sha256_file(table_path)},
            "evidence_table": {"path": str(evidence_path.resolve()), "sha256": sha256_file(evidence_path)},
            "figure": {"path": str(figure_path.resolve()), "sha256": sha256_file(figure_path)},
            "figure_source_data": {"path": str(source_data_path.resolve()), "sha256": sha256_file(source_data_path)},
        },
        "validated": {
            "all_cells_covered_once": len(patch) == len(fine) and patch.index.is_unique,
            "all_68_subclusters_covered_once": len(by_id) == 68,
            "closed_active_catalog_only": True,
            "hierarchy_consistent": True,
            "known_age_conflicts_zero_after_fallback": residual_age_conflicts == 0,
            "source_h5ad_modified": False,
            "validated_atlas_h5ad_modified": False,
            "partial_artifacts": partials,
        },
        "references": decision.get("references", []),
    }
    write_json_atomic(report_path, report)
    return report | {
        "report_path": str(report_path.resolve()),
        "report_sha256": sha256_file(report_path),
    }
