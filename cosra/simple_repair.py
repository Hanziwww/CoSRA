"""Lightweight cohort re-clustering and GPT-review artifacts.

The repair path deliberately does not consult ``marker_evidence.csv``.  It uses
the existing cohort graph for one Leiden partition, Scanpy's t-test ranking on a
transient 10k-log1p matrix, and the versioned cell-type table only as a closed
output vocabulary.
"""

from __future__ import annotations

import json
import math
import os
import re
import warnings
from pathlib import Path
from typing import Any

import anndata as ad
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .catalog import Catalog
from .config import CosraConfig
from .utils import ResourceMonitor, atomic_output, sha256_file, sha256_text, utc_now, write_json_atomic


def resolve_cohort_dir(config: CosraConfig, query: str) -> Path:
    root = config.paths.output_dir / "cohorts"
    normalized = query.strip().lower()
    matches = [
        path
        for path in root.iterdir()
        if path.is_dir()
        and (path.name.lower() == normalized or path.name.lower().startswith(normalized + "__"))
    ]
    if not matches:
        raise KeyError(f"unknown cohort: {query}")
    if len(matches) != 1:
        raise ValueError(f"ambiguous cohort prefix {query}: {[path.name for path in matches]}")
    return matches[0]


def _cohort_h5ad(cohort_dir: Path) -> Path:
    paths = sorted(cohort_dir.glob("*.annotated.h5ad"))
    if len(paths) != 1:
        raise ValueError(f"expected one annotated H5AD in {cohort_dir}, found {len(paths)}")
    return paths[0]


def _source_fingerprint(cohort_dir: Path, h5ad_path: Path) -> dict[str, Any]:
    manifest_paths = sorted(cohort_dir.glob("*.manifest.json"))
    manifest = json.loads(manifest_paths[0].read_text(encoding="utf-8")) if manifest_paths else {}
    recorded = str(manifest.get("h5ad_sha256", ""))
    return {
        "h5ad_path": str(h5ad_path.resolve()),
        "h5ad_size_bytes": h5ad_path.stat().st_size,
        "h5ad_sha256": recorded or sha256_file(h5ad_path),
        "manifest_path": str(manifest_paths[0].resolve()) if manifest_paths else "",
    }


def _save_figure(fig: plt.Figure, path: Path, config: CosraConfig) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_output(path) as partial:
        fig.savefig(
            partial,
            dpi=config.output.figure_dpi,
            bbox_inches="tight",
            facecolor="white",
            pil_kwargs={"compress_level": config.output.png_compress_level},
            format="png",
        )
    plt.close(fig)


def _cluster_palette(labels: np.ndarray) -> dict[str, Any]:
    unique = sorted(np.unique(labels), key=lambda value: int(value) if str(value).isdigit() else str(value))
    cmap = plt.get_cmap("turbo")
    denominator = max(len(unique) - 1, 1)
    return {label: cmap(index / denominator) for index, label in enumerate(unique)}


def render_cluster_preview(
    umap: np.ndarray,
    clusters: np.ndarray,
    cluster_summary: pd.DataFrame,
    output_dir: Path,
    config: CosraConfig,
) -> list[str]:
    palette = _cluster_palette(clusters)
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    for cluster in sorted(np.unique(clusters), key=lambda value: int(value)):
        rows = clusters == cluster
        ax.scatter(
            umap[rows, 0],
            umap[rows, 1],
            s=1.2,
            c=[palette[cluster]],
            linewidths=0,
            alpha=0.75,
            rasterized=True,
            label=str(cluster),
        )
    ax.set_title("Leiden clusters (repair preview)")
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(
        title="Cluster",
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        markerscale=4,
        fontsize=6,
        ncol=2 if len(palette) > 20 else 1,
        frameon=False,
    )
    cluster_path = output_dir / "figures" / "leiden-clusters.png"
    _save_figure(fig, cluster_path, config)

    ordered = cluster_summary.sort_values("n_cells", ascending=True)
    fig_height = max(3.2, min(8.0, 0.20 * len(ordered) + 1.5))
    fig, ax = plt.subplots(figsize=(5.2, fig_height))
    ax.barh(
        ordered["cluster"].astype(str),
        ordered["n_cells"],
        color=[palette[str(value)] for value in ordered["cluster"]],
    )
    ax.set_title("Cells per Leiden cluster")
    ax.set_xlabel("Cells")
    ax.set_ylabel("Cluster")
    ax.grid(axis="x", alpha=0.2)
    size_path = output_dir / "figures" / "cluster-sizes.png"
    _save_figure(fig, size_path, config)
    return [str(cluster_path.resolve()), str(size_path.resolve())]


def _rank_markers(adata: ad.AnnData, config: CosraConfig) -> pd.DataFrame:
    import scanpy as sc

    sc.pp.normalize_total(adata, target_sum=config.repair.target_sum)
    sc.pp.log1p(adata)
    # Scanpy adds one result column at a time for wide cluster tables, which can
    # trigger pandas fragmentation warnings without affecting the result.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
        sc.tl.rank_genes_groups(
            adata,
            groupby="cluster_repair",
            method=config.repair.marker_method,
            n_genes=min(config.repair.marker_n_genes, adata.n_vars),
            use_raw=False,
            pts=True,
            key_added="repair_rank_genes_groups",
        )
    symbol_map = adata.var["gene_symbol"].astype(str).to_dict()
    frames: list[pd.DataFrame] = []
    for cluster in adata.obs["cluster_repair"].cat.categories.astype(str):
        frame = sc.get.rank_genes_groups_df(
            adata,
            group=cluster,
            key="repair_rank_genes_groups",
        )
        frame.insert(0, "cluster", cluster)
        frame = frame.rename(
            columns={
                "names": "gene_id",
                "pvals": "p_value_descriptive",
                "pvals_adj": "p_adj_descriptive",
                "logfoldchanges": "log2fc_scanpy",
                "pct_nz_group": "detection_cluster",
                "pct_nz_reference": "detection_rest",
            }
        )
        frame.insert(2, "gene_symbol", frame["gene_id"].astype(str).map(symbol_map).fillna(""))
        frame["marker_rank"] = np.arange(1, len(frame) + 1, dtype=np.int16)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def _cluster_summary(obs: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for cluster, group in obs.groupby("cluster_repair", observed=True, sort=True):
        old_l1 = group.get("cell_type_level_1", pd.Series("", index=group.index)).astype(str)
        resolved_old = old_l1.loc[~old_l1.isin(["", "Ambiguous", "Unknown"])]
        old_counts = resolved_old.value_counts()
        ages = sorted(value for value in group.get("age", pd.Series("", index=group.index)).astype(str).unique() if value)
        sample_counts = group["sample_id"].astype(str).value_counts()
        rows.append(
            {
                "cluster": str(cluster),
                "n_cells": int(len(group)),
                "n_samples": int(group["sample_id"].astype(str).nunique()),
                "top_sample": str(sample_counts.index[0]) if len(sample_counts) else "",
                "top_sample_fraction": float(sample_counts.iloc[0] / len(group)) if len(sample_counts) else math.nan,
                "ages": " | ".join(ages),
                "old_l1_top_audit_only": str(old_counts.index[0]) if len(old_counts) else "",
                "old_l1_purity_audit_only": float(old_counts.iloc[0] / old_counts.sum()) if len(old_counts) else math.nan,
                "old_unresolved_fraction_audit_only": float(old_l1.isin(["", "Ambiguous", "Unknown"]).mean()),
                "scrublet_predicted_fraction": float(
                    group.get("scrublet_predicted", pd.Series(False, index=group.index)).fillna(False).astype(bool).mean()
                ),
                "hb_fraction_median": float(
                    pd.to_numeric(group.get("hb_fraction", pd.Series(0.0, index=group.index)), errors="coerce").median()
                ),
            }
        )
    return pd.DataFrame(rows).sort_values("cluster", key=lambda series: series.astype(int))


def _write_review_dossier(
    cohort_id: str,
    summary: pd.DataFrame,
    markers: pd.DataFrame,
    path: Path,
) -> None:
    lines = [
        f"# {cohort_id} marker review",
        "",
        "Markers are Scanpy t-test rankings on a transient 10k-log1p matrix. P-values are descriptive cell-level values.",
        "Existing annotations shown in the summary are audit-only and must not determine the new label.",
        "",
    ]
    for row in summary.itertuples(index=False):
        current = markers.loc[markers["cluster"].astype(str).eq(str(row.cluster))].head(20)
        genes = ", ".join(
            f"{item.gene_symbol} ({item.log2fc_scanpy:.2f})"
            for item in current.itertuples(index=False)
            if item.gene_symbol
        )
        lines.extend(
            [
                f"## Cluster {row.cluster}",
                "",
                f"Cells: {row.n_cells}; samples: {row.n_samples}; ages: {row.ages or 'unknown'}.",
                "",
                f"Top markers: {genes}",
                "",
            ]
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_output(path) as partial:
        partial.write_text("\n".join(lines), encoding="utf-8")


def build_decision_template(
    cohort_id: str,
    clusters: list[str],
    catalog: Catalog,
    marker_manifest_hash: str,
) -> dict[str, Any]:
    allowed = catalog.cell_types.loc[
        catalog.cell_types["status"].eq("active"),
        ["cosra_id", "annotation_level", "level_1", "level_2", "level_3", "display_name"],
    ].to_dict("records")
    return {
        "schema_version": 1,
        "cohort_id": cohort_id,
        "catalog_version": catalog.version,
        "catalog_hash": catalog.digest,
        "marker_manifest_hash": marker_manifest_hash,
        "reviewer": "Codex/GPT",
        "labels": {
            cluster: {
                "cosra_id": "",
                "confidence": "",
                "supporting_markers": [],
                "conflicting_markers": [],
                "rationale": "",
            }
            for cluster in clusters
        },
        "allowed_cell_types": allowed,
    }


def run_leiden_marker_repair(
    config: CosraConfig,
    catalog: Catalog,
    cohort_query: str,
    *,
    force: bool = False,
) -> dict[str, Any]:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    cohort_dir = resolve_cohort_dir(config, cohort_query)
    cohort_id = cohort_dir.name
    h5ad_path = _cohort_h5ad(cohort_dir)
    output_dir = config.paths.output_dir / "repair" / cohort_id
    manifest_path = output_dir / "repair_manifest.json"
    source = _source_fingerprint(cohort_dir, h5ad_path)
    run_hash = sha256_text(
        {
            "source_h5ad_sha256": source["h5ad_sha256"],
            "config_hash": config.digest,
            "leiden_resolution": config.repair.leiden_resolution,
            "marker_method": config.repair.marker_method,
            "marker_n_genes": config.repair.marker_n_genes,
        }
    )
    if manifest_path.exists() and not force:
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing.get("run_hash") == run_hash and existing.get("status") in {"needs_annotation", "annotated"}:
            if (
                existing.get("catalog_version") != catalog.version
                or existing.get("catalog_hash") != catalog.digest
            ):
                summary = pd.read_csv(output_dir / "cluster_summary.csv", dtype={"cluster": str})
                template = build_decision_template(
                    cohort_id,
                    summary["cluster"].astype(str).tolist(),
                    catalog,
                    str(existing["marker_manifest_hash"]),
                )
                write_json_atomic(output_dir / "annotation_decision.template.json", template)
                existing["catalog_version"] = catalog.version
                existing["catalog_hash"] = catalog.digest
                existing["status"] = "needs_annotation"
                existing["updated_at"] = utc_now()
                for stale_field in ("annotation_decision_hash", "annotation_patch", "annotation_qa"):
                    existing.pop(stale_field, None)
                write_json_atomic(manifest_path, existing)
            return existing | {"reused": True}
    output_dir.mkdir(parents=True, exist_ok=True)
    resource_path = output_dir / "resource_usage.json"
    with ResourceMonitor(
        resource_path,
        config.paths.output_dir,
        max_ram_gb=config.repair.max_ram_gb,
        max_gpu_gb=0.0,
    ):
        adata = ad.read_h5ad(h5ad_path)
        if "connectivities" not in adata.obsp or "X_umap" not in adata.obsm:
            raise ValueError("repair requires existing connectivities and X_umap")
        import scanpy as sc

        adata.obs["cluster_original"] = adata.obs["cluster"].astype(str)
        sc.tl.leiden(
            adata,
            adjacency=adata.obsp["connectivities"],
            resolution=config.repair.leiden_resolution,
            random_state=config.repair.leiden_random_state,
            n_iterations=config.repair.leiden_n_iterations,
            directed=False,
            flavor="igraph",
            key_added="cluster_repair",
        )
        clusters = adata.obs["cluster_repair"].astype(str).to_numpy()
        umap = np.asarray(adata.obsm["X_umap"], dtype=np.float32).copy()
        summary = _cluster_summary(adata.obs)
        markers = _rank_markers(adata, config)
        cell_clusters = adata.obs[["cluster_original", "cluster_repair"]].copy()
        cell_clusters.index.name = "cell_id"
        del adata

    cell_path = output_dir / "cell_clusters.parquet"
    marker_path = output_dir / "markers_ttest_top100.parquet"
    summary_path = output_dir / "cluster_summary.csv"
    cell_clusters.to_parquet(cell_path, compression="zstd", index=True)
    markers.to_parquet(marker_path, compression="zstd", index=False)
    summary.to_csv(summary_path, index=False, encoding="utf-8", lineterminator="\n")
    top_path = output_dir / "markers_ttest_top20.csv.gz"
    markers.loc[markers["marker_rank"] <= 20].to_csv(
        top_path, index=False, compression="gzip", encoding="utf-8"
    )
    dossier_path = output_dir / "marker_review.md"
    _write_review_dossier(cohort_id, summary, markers, dossier_path)
    figures = render_cluster_preview(umap, clusters, summary, output_dir, config)
    marker_manifest_hash = sha256_text(
        {
            "cell_clusters_sha256": sha256_file(cell_path),
            "markers_sha256": sha256_file(marker_path),
            "cluster_summary_sha256": sha256_file(summary_path),
        }
    )
    template = build_decision_template(
        cohort_id, summary["cluster"].astype(str).tolist(), catalog, marker_manifest_hash
    )
    decision_template_path = output_dir / "annotation_decision.template.json"
    write_json_atomic(decision_template_path, template)
    manifest = {
        "schema_version": 1,
        "created_at": utc_now(),
        "status": "needs_annotation",
        "cohort_id": cohort_id,
        "run_hash": run_hash,
        "config_hash": config.digest,
        "catalog_version": catalog.version,
        "catalog_hash": catalog.digest,
        "source": source,
        "leiden_resolution": config.repair.leiden_resolution,
        "leiden_random_state": config.repair.leiden_random_state,
        "leiden_n_iterations": config.repair.leiden_n_iterations,
        "marker_method": config.repair.marker_method,
        "marker_n_genes": config.repair.marker_n_genes,
        "n_cells": int(len(cell_clusters)),
        "n_clusters": int(summary["cluster"].nunique()),
        "min_cluster_cells": int(summary["n_cells"].min()),
        "clusters_below_minimum": summary.loc[
            summary["n_cells"] < config.repair.min_cluster_cells, "cluster"
        ].astype(str).tolist(),
        "marker_manifest_hash": marker_manifest_hash,
        "artifacts": {
            "cell_clusters": str(cell_path.resolve()),
            "markers": str(marker_path.resolve()),
            "markers_top20": str(top_path.resolve()),
            "cluster_summary": str(summary_path.resolve()),
            "marker_review": str(dossier_path.resolve()),
            "decision_template": str(decision_template_path.resolve()),
            "figures": figures,
            "resource_usage": str(resource_path.resolve()),
        },
        "marker_catalog_used": False,
        "source_annotation_used_as_truth": False,
    }
    write_json_atomic(manifest_path, manifest)
    return manifest


def list_repair_status(config: CosraConfig) -> list[dict[str, Any]]:
    root = config.paths.output_dir / "repair"
    rows: list[dict[str, Any]] = []
    for manifest_path in sorted(root.glob("*/repair_manifest.json")) if root.exists() else []:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        rows.append(
            {
                "cohort_id": manifest.get("cohort_id"),
                "status": manifest.get("status"),
                "n_cells": manifest.get("n_cells"),
                "n_clusters": manifest.get("n_clusters"),
                "marker_method": manifest.get("marker_method"),
                "marker_catalog_used": manifest.get("marker_catalog_used"),
            }
        )
    return rows


def normalize_age_stage(value: Any) -> str:
    text = "" if value is None else str(value).strip().lower()
    if not text or text in {"na", "nan", "none", "unknown", "not reported", "unresolved"}:
        return "unknown"
    if re.search(r"\b(e|embry|gestat)", text):
        return "embryonic"
    match = re.search(r"(?:\bp\s*|post\s*natal\s*(?:day)?\s*)(\d+(?:\.\d+)?)", text)
    if match:
        day = float(match.group(1))
        return "P0-P7" if day <= 7 else ("P8-P21" if day <= 21 else "P22+")
    if any(term in text for term in ("newborn", "neonatal")):
        return "P0-P7"
    if any(term in text for term in ("adult", "mature", "month", "year", "week")):
        return "P22+"
    return "unknown"


def apply_annotation_decision(
    config: CosraConfig,
    catalog: Catalog,
    cohort_query: str,
    decision_path: Path,
) -> dict[str, Any]:
    cohort_dir = resolve_cohort_dir(config, cohort_query)
    cohort_id = cohort_dir.name
    output_dir = config.paths.output_dir / "repair" / cohort_id
    manifest_path = output_dir / "repair_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError("run repair marker export before applying annotations")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    if decision.get("cohort_id") != cohort_id:
        raise ValueError("annotation decision cohort mismatch")
    if decision.get("catalog_version") != catalog.version or decision.get("catalog_hash") != catalog.digest:
        raise ValueError("annotation decision catalog is stale")
    if decision.get("marker_manifest_hash") != manifest.get("marker_manifest_hash"):
        raise ValueError("annotation decision marker evidence is stale")
    clusters = pd.read_parquet(output_dir / "cell_clusters.parquet")
    expected = set(clusters["cluster_repair"].astype(str).unique())
    labels = decision.get("labels", {})
    if set(labels) != expected:
        raise ValueError(
            f"decision cluster mismatch; missing={sorted(expected-set(labels))}, extra={sorted(set(labels)-expected)}"
        )
    active = catalog.cell_types.loc[catalog.cell_types["status"].eq("active")].set_index("cosra_id")
    allowed_confidence = {"Confirmed", "Probable", "Unknown"}
    for cluster, payload in labels.items():
        cosra_id = str(payload.get("cosra_id", ""))
        confidence = str(payload.get("confidence", ""))
        if confidence not in allowed_confidence:
            raise ValueError(f"invalid confidence for cluster {cluster}: {confidence}")
        if confidence == "Unknown":
            if cosra_id:
                raise ValueError(f"Unknown cluster {cluster} must not carry a catalog ID")
        elif cosra_id not in active.index:
            raise ValueError(f"cluster {cluster} uses non-active catalog ID: {cosra_id}")
        if not str(payload.get("rationale", "")).strip():
            raise ValueError(f"cluster {cluster} lacks rationale")
        if not isinstance(payload.get("supporting_markers"), list):
            raise ValueError(f"cluster {cluster} supporting_markers must be a list")

    decision_hash = sha256_text(decision)
    patch = clusters.copy()
    patch.index.name = "cell_id"
    patch["cosra_cell_type_id"] = patch["cluster_repair"].astype(str).map(
        {cluster: str(payload.get("cosra_id", "")) for cluster, payload in labels.items()}
    )
    patch["annotation_confidence"] = patch["cluster_repair"].astype(str).map(
        {cluster: str(payload["confidence"]) for cluster, payload in labels.items()}
    )
    patch["annotation_resolution"] = "Unknown"
    patch["cell_type_level_1"] = "Unknown"
    patch["cell_type_level_2"] = "Unknown"
    patch["cell_type_level_3"] = "Unknown"
    patch["cell_type"] = "Unknown"
    for cosra_id, row in active.iterrows():
        selected = patch["cosra_cell_type_id"].eq(cosra_id)
        if not selected.any():
            continue
        patch.loc[selected, "annotation_resolution"] = row["annotation_level"]
        patch.loc[selected, "cell_type_level_1"] = row["level_1"]
        patch.loc[selected, "cell_type_level_2"] = row["level_2"]
        patch.loc[selected, "cell_type_level_3"] = row["level_3"]
        patch.loc[selected, "cell_type"] = row["display_name"]
    patch["catalog_version"] = catalog.version
    patch["repair_decision_hash"] = decision_hash

    h5ad_path = _cohort_h5ad(cohort_dir)
    backed = ad.read_h5ad(h5ad_path, backed="r")
    try:
        if not patch.index.equals(backed.obs_names):
            patch = patch.reindex(backed.obs_names)
            if patch.isna().any().any():
                raise ValueError("annotation patch cannot align to H5AD cell index")
        ages = backed.obs.get("age", pd.Series("", index=backed.obs_names)).astype(str)
        umap = np.asarray(backed.obsm["X_umap"], dtype=np.float32)
        graph = backed.obsp["connectivities"].tocoo()
        l1_labels = patch["cell_type_level_1"].astype(str).to_numpy()
        l1_edge_discordance = float(
            np.mean(l1_labels[graph.row] != l1_labels[graph.col])
        ) if graph.nnz else math.nan
        graph_edges = int(graph.nnz)
    finally:
        backed.file.close()
    age_stage = ages.map(normalize_age_stage)
    prosensory = patch["cell_type"].eq("Prosensory cell")
    age_conflicts = int((prosensory & ~age_stage.eq("embryonic")).sum())
    patch_path = output_dir / "annotation_patch.parquet"
    patch.to_parquet(patch_path, compression="zstd", index=True)
    accepted_path = output_dir / "annotation_decision.accepted.json"
    write_json_atomic(accepted_path, decision | {"decision_hash": decision_hash, "applied_at": utc_now()})
    annotation_summary = (
        patch.groupby(
            ["cluster_repair", "cosra_cell_type_id", "cell_type", "annotation_resolution", "annotation_confidence"],
            observed=True,
            dropna=False,
        )
        .size()
        .reset_index(name="n_cells")
    )
    annotation_summary.to_csv(
        output_dir / "annotation_summary.csv", index=False, encoding="utf-8", lineterminator="\n"
    )
    figures = render_annotation_preview(umap, patch, output_dir, config)
    qa = {
        "schema_version": 1,
        "created_at": utc_now(),
        "cohort_id": cohort_id,
        "n_cells": int(len(patch)),
        "n_clusters": int(patch["cluster_repair"].nunique()),
        "l1_coverage": float((~patch["cell_type_level_1"].eq("Unknown")).mean()),
        "l2_coverage": float((~patch["cell_type_level_2"].isin(["", "Unknown"])).mean()),
        "l3_coverage": float((~patch["cell_type_level_3"].isin(["", "Unknown"])).mean()),
        "unknown_fraction": float(patch["annotation_confidence"].eq("Unknown").mean()),
        "ambiguous_count": 0,
        "known_age_conflicts": age_conflicts,
        "one_label_per_cluster": bool(
            patch.groupby("cluster_repair", observed=True)["cosra_cell_type_id"].nunique(dropna=False).max() == 1
        ),
        "graph_edges": graph_edges,
        "l1_edge_discordance": l1_edge_discordance,
        "decision_hash": decision_hash,
        "marker_catalog_used": False,
        "figures": figures,
    }
    write_json_atomic(output_dir / "annotation_qa.json", qa)
    manifest["status"] = "annotated"
    manifest["annotation_decision_hash"] = decision_hash
    manifest["annotation_patch"] = str(patch_path.resolve())
    manifest["annotation_qa"] = str((output_dir / "annotation_qa.json").resolve())
    manifest["updated_at"] = utc_now()
    write_json_atomic(manifest_path, manifest)
    return qa


def render_annotation_preview(
    umap: np.ndarray,
    patch: pd.DataFrame,
    output_dir: Path,
    config: CosraConfig,
) -> list[str]:
    paths: list[str] = []
    for column, title, name in (
        ("cell_type_level_1", "GPT annotation: Level 1", "annotation-level-1.png"),
        ("cell_type_level_2", "GPT annotation: Level 2", "annotation-level-2.png"),
        ("cell_type", "GPT annotation: selected resolution", "annotation-selected.png"),
    ):
        labels = patch[column].fillna("Unknown").astype(str).to_numpy()
        unique = sorted(np.unique(labels))
        cmap = plt.get_cmap("tab20")
        palette = {label: cmap(index % 20) for index, label in enumerate(unique)}
        fig, ax = plt.subplots(figsize=(6.4, 5.4))
        for label in unique:
            rows = labels == label
            ax.scatter(
                umap[rows, 0],
                umap[rows, 1],
                s=1.2,
                c=[palette[label]],
                linewidths=0,
                alpha=0.75,
                rasterized=True,
                label=label or "Parent-level fallback",
            )
        ax.set_title(title)
        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.legend(
            bbox_to_anchor=(1.02, 1),
            loc="upper left",
            fontsize=6,
            markerscale=4,
            frameon=False,
        )
        path = output_dir / "figures" / name
        _save_figure(fig, path, config)
        paths.append(str(path.resolve()))
    return paths
