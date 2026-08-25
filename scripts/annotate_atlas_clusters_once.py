"""Build a one-pass, marker-led annotation for every atlas Leiden cluster.

This is deliberately a sidecar operation.  It creates a cluster annotation
table and an annotated version of figure 07 without changing the validated
cell-level atlas or its H5AD file.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cosra.config import ROOT, load_config
from cosra.plot_defaults import (
    PLOT_STYLE_NAME,
    PLOT_STYLE_VERSION,
    configure_scanpy_plotting,
    umap_adata,
)
from cosra.utils import atomic_output, sha256_file, utc_now, write_json_atomic


DEFAULT_ATLAS_ROOT = ROOT / "outputs" / "cosra" / "atlas" / "v1.0.0"


def _dominant(values: pd.Series) -> tuple[str, float]:
    counts = values.fillna("Unknown").astype(str).value_counts()
    if counts.empty:
        return "Unknown", 0.0
    return str(counts.index[0]), float(counts.iloc[0] / counts.sum())


def _age_summary(values: pd.Series) -> str:
    counts = values.fillna("unknown").astype(str).value_counts(normalize=True)
    return ";".join(f"{name}:{fraction:.3f}" for name, fraction in counts.items())


def _catalog_lookup(catalog: pd.DataFrame) -> tuple[dict[str, pd.Series], dict[str, pd.Series]]:
    active = catalog.loc[catalog["status"].eq("active")].copy()
    l2_rows = active.loc[active["annotation_level"].eq("L2")]
    l3_rows = active.loc[active["annotation_level"].eq("L3")]
    l2 = {str(row["display_name"]): row for _, row in l2_rows.iterrows()}
    l3 = {str(row["display_name"]): row for _, row in l3_rows.iterrows()}
    return l2, l3


def _load_and_validate_decision(
    decision_path: Path,
    cluster_ids: set[str],
    marker_table: pd.DataFrame,
    catalog: pd.DataFrame,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    assignments = decision.get("assignments", [])
    by_cluster = {str(item["cluster"]): item for item in assignments}
    if len(by_cluster) != len(assignments):
        raise ValueError("decision contains duplicate cluster identifiers")
    if set(by_cluster) != cluster_ids:
        missing = sorted(cluster_ids - set(by_cluster), key=int)
        extra = sorted(set(by_cluster) - cluster_ids, key=int)
        raise ValueError(f"decision cluster coverage mismatch: missing={missing}, extra={extra}")

    l2_lookup, l3_lookup = _catalog_lookup(catalog)
    top_markers = {
        str(cluster): set(group["gene_symbol"].dropna().astype(str))
        for cluster, group in marker_table.groupby(marker_table["atlas_cluster"].astype(str))
    }
    for cluster, item in by_cluster.items():
        l2_name = str(item["l2"])
        if l2_name not in l2_lookup:
            raise ValueError(f"cluster {cluster}: inactive or unknown L2 label {l2_name!r}")
        l3_name = item.get("l3")
        if l3_name:
            if str(l3_name) not in l3_lookup:
                raise ValueError(f"cluster {cluster}: inactive or unknown L3 label {l3_name!r}")
            if str(l3_lookup[str(l3_name)]["level_2"]) != l2_name:
                raise ValueError(
                    f"cluster {cluster}: L3 label {l3_name!r} does not descend from {l2_name!r}"
                )
        evidence = {str(gene) for gene in item.get("evidence_markers", [])}
        absent = sorted(evidence - top_markers.get(cluster, set()))
        if absent:
            raise ValueError(f"cluster {cluster}: evidence markers absent from top100: {absent}")
        if item.get("confidence") not in {"High", "Medium", "Low"}:
            raise ValueError(f"cluster {cluster}: invalid confidence")
    return decision, by_cluster


def _cluster_centroid_on_data(coordinates: np.ndarray, selected: np.ndarray) -> np.ndarray:
    points = np.asarray(coordinates[selected], dtype=np.float32)
    median = np.median(points, axis=0)
    nearest = int(np.argmin(np.square(points - median).sum(axis=1)))
    return points[nearest]


def _build_figure(
    coordinates: np.ndarray,
    cell_clusters: np.ndarray,
    annotation_table: pd.DataFrame,
    output: Path,
    dpi: int,
    compress_level: int,
) -> None:
    sc = configure_scanpy_plotting(dpi_save=dpi)
    import matplotlib.pyplot as plt

    annotation_by_cluster = annotation_table.set_index("cluster")["l2"].astype(str)
    cell_labels = pd.Series(cell_clusters).map(annotation_by_cluster)
    if cell_labels.isna().any():
        raise ValueError("one-pass annotations do not cover every plotted cell")
    categories = sorted(cell_labels.unique())
    plot_obs = pd.DataFrame(
        {
            "one_pass_l2": pd.Categorical(cell_labels, categories=categories),
        }
    )
    adata = umap_adata(coordinates, plot_obs)
    fig = sc.pl.umap(
        adata,
        color="one_pass_l2",
        title="Atlas UMAP with one-pass Leiden cluster annotations",
        show=False,
        return_fig=True,
    )
    ax = fig.axes[0]

    for row in annotation_table.itertuples(index=False):
        selected = np.flatnonzero(cell_clusters == str(row.cluster))
        center = _cluster_centroid_on_data(coordinates, selected)
        suffix = "*" if bool(row.mixed_region) else ""
        ax.text(
            float(center[0]),
            float(center[1]),
            f"{row.cluster}{suffix}",
            ha="center",
            va="center",
            fontsize=5.2,
            fontweight="bold",
            color="black",
            zorder=5,
            bbox={
                "boxstyle": "circle,pad=0.17",
                "facecolor": "white",
                "edgecolor": "#C62828" if bool(row.mixed_region) else "#555555",
                "linewidth": 0.55,
                "alpha": 0.88,
            },
        )

    mixed = ", ".join(
        f"C{cluster}"
        for cluster in annotation_table.loc[annotation_table["mixed_region"], "cluster"].astype(str)
    )
    ax.text(
        0.0,
        -0.16,
        f"* Mixed or cross-lineage evidence; see sidecar table. Cell-level atlas labels were not overwritten. Mixed: {mixed}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=5.4,
        color="#444444",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with atomic_output(output) as partial:
        fig.savefig(
            partial,
            format="png",
            dpi=dpi,
            bbox_inches="tight",
            facecolor="white",
            pil_kwargs={"compress_level": compress_level},
        )
    plt.close(fig)


def build_onepass_annotation(atlas_root: Path, decision_path: Path) -> dict[str, Any]:
    config = load_config()
    cluster_path = atlas_root / "atlas_clusters.parquet"
    assignment_path = atlas_root / "atlas_assignments.parquet"
    obs_path = atlas_root / "atlas_obs.parquet"
    marker_path = atlas_root / "atlas_cluster_markers_top100.parquet"
    umap_path = atlas_root / "X_umap.npy"
    catalog_path = ROOT / "catalog" / "cell_types.csv"

    cell_clusters = pd.read_parquet(cluster_path, columns=["atlas_cluster"])[
        "atlas_cluster"
    ].astype(str)
    assignments = pd.read_parquet(
        assignment_path,
        columns=["atlas_cell_type_level_2", "atlas_l2_prediction", "atlas_l2_probability"],
    )
    obs = pd.read_parquet(
        obs_path,
        columns=["cohort_id", "sample_id", "age_stage"],
    )
    markers = pd.read_parquet(marker_path)
    catalog = pd.read_csv(catalog_path)
    coordinates = np.load(umap_path, mmap_mode="r")
    if not (len(cell_clusters) == len(assignments) == len(obs) == coordinates.shape[0]):
        raise ValueError("atlas sidecars and UMAP are not row-aligned")

    cluster_ids = set(cell_clusters.unique())
    decision, by_cluster = _load_and_validate_decision(
        decision_path, cluster_ids, markers, catalog
    )
    decision_hash = sha256_file(decision_path)
    l2_lookup, l3_lookup = _catalog_lookup(catalog)
    marker_groups = {
        str(cluster): group.sort_values("rank")
        for cluster, group in markers.groupby(markers["atlas_cluster"].astype(str))
    }

    joined = pd.concat(
        [cell_clusters.rename("cluster"), assignments, obs], axis=1
    )
    rows: list[dict[str, Any]] = []
    for cluster in sorted(cluster_ids, key=int):
        item = by_cluster[cluster]
        selected = joined.loc[joined["cluster"].eq(cluster)]
        current_name, current_purity = _dominant(selected["atlas_cell_type_level_2"])
        predicted_name, predicted_purity = _dominant(selected["atlas_l2_prediction"])
        l2_row = l2_lookup[str(item["l2"])]
        l3_name = item.get("l3") or ""
        deepest = l3_lookup[l3_name] if l3_name else l2_row
        top_genes = marker_groups[cluster].head(10)["gene_symbol"].astype(str).tolist()
        rows.append(
            {
                "cluster": cluster,
                "n_cells": int(len(selected)),
                "fraction_of_atlas": float(len(selected) / len(joined)),
                "l1": str(l2_row["level_1"]),
                "l2": str(item["l2"]),
                "l3": l3_name,
                "annotation_level": "L3" if l3_name else "L2",
                "cosra_id": str(deepest["cosra_id"]),
                "display_name": l3_name or str(item["l2"]),
                "confidence": str(item["confidence"]),
                "mixed_region": bool(item.get("mixed_region", False)),
                "evidence_markers": ";".join(map(str, item["evidence_markers"])),
                "top10_markers": ";".join(top_genes),
                "rationale": str(item["rationale"]),
                "current_dominant_l2": current_name,
                "current_dominant_l2_purity": current_purity,
                "scanvi_dominant_l2": predicted_name,
                "scanvi_dominant_l2_purity": predicted_purity,
                "median_scanvi_probability": float(
                    pd.to_numeric(selected["atlas_l2_probability"], errors="coerce").median()
                ),
                "n_cohorts": int(selected["cohort_id"].nunique()),
                "n_samples": int(selected["sample_id"].nunique()),
                "age_composition": _age_summary(selected["age_stage"]),
                "decision_sha256": decision_hash,
            }
        )
    table = pd.DataFrame(rows)
    catalog_order = {
        name: index for index, name in enumerate(l2_lookup)
    }
    table["_l2_order"] = table["l2"].map(catalog_order)
    table = table.sort_values(["_l2_order", "cluster"], key=lambda col: col.map(int) if col.name == "cluster" else col).drop(columns="_l2_order")

    csv_path = atlas_root / "atlas_cluster_annotations_onepass.csv"
    with atomic_output(csv_path) as partial:
        table.to_csv(partial, index=False, encoding="utf-8")

    figure_path = atlas_root / "figures" / "07_umap_by_cluster_annotated.png"
    _build_figure(
        coordinates,
        cell_clusters.to_numpy(),
        table,
        figure_path,
        dpi=config.output.figure_dpi,
        compress_level=config.output.png_compress_level,
    )

    report_path = atlas_root / "atlas_cluster_annotations_onepass.json"
    report = {
        "schema_version": 1,
        "created_at": utc_now(),
        "atlas_version": decision["atlas_version"],
        "catalog_version": decision["catalog_version"],
        "scope": decision["scope"],
        "method": decision["method"],
        "plot_style_version": PLOT_STYLE_VERSION,
        "plot_style": PLOT_STYLE_NAME,
        "umap_api": "scanpy.pl.umap",
        "umap_base_figsize_inches": [4.0, 4.0],
        "decision_sha256": decision_hash,
        "cluster_count": int(len(table)),
        "cell_count": int(table["n_cells"].sum()),
        "mixed_cluster_count": int(table["mixed_region"].sum()),
        "confidence_counts": table["confidence"].value_counts().to_dict(),
        "l2_cluster_counts": table["l2"].value_counts().to_dict(),
        "source_artifacts": {
            "clusters": {"path": str(cluster_path.resolve()), "sha256": sha256_file(cluster_path)},
            "markers": {"path": str(marker_path.resolve()), "sha256": sha256_file(marker_path)},
            "assignments": {"path": str(assignment_path.resolve()), "sha256": sha256_file(assignment_path)},
            "umap": {"path": str(umap_path.resolve()), "sha256": sha256_file(umap_path)},
            "catalog": {"path": str(catalog_path.resolve()), "sha256": sha256_file(catalog_path)},
        },
        "outputs": {
            "table": {"path": str(csv_path.resolve()), "sha256": sha256_file(csv_path)},
            "figure": {"path": str(figure_path.resolve()), "sha256": sha256_file(figure_path)},
        },
        "validated": {
            "all_clusters_covered_once": len(table) == len(cluster_ids) == 56,
            "all_labels_active_in_catalog": True,
            "evidence_markers_in_top100": True,
            "cell_level_atlas_modified": False,
            "source_h5ad_modified": False,
        },
        "references": decision.get("references", []),
    }
    write_json_atomic(report_path, report)
    report["report_path"] = str(report_path.resolve())
    report["report_sha256"] = sha256_file(report_path)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas-root", type=Path, default=DEFAULT_ATLAS_ROOT)
    parser.add_argument("--decision", type=Path, default=None)
    args = parser.parse_args()
    atlas_root = args.atlas_root.resolve()
    decision_path = (
        args.decision.resolve()
        if args.decision
        else atlas_root / "atlas_cluster_annotation_onepass.decision.json"
    )
    report = build_onepass_annotation(atlas_root, decision_path)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
