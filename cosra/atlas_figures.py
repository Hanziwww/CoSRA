"""Compact English, 600-dpi atlas figures using rasterized cell layers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .atlas_export import FINAL_OBS_CONTRACT_VERSION
from .atlas_prepare import atlas_root
from .config import CosraConfig
from .plot_defaults import (
    PLOT_PANEL_SIZE_INCHES,
    PLOT_STYLE_NAME,
    PLOT_STYLE_VERSION,
    configure_scanpy_plotting,
    embedding_adata,
    panel_figure_size,
    umap_adata,
)
from .utils import (
    recorded_path,
    atomic_output,
    safe_remove_generated,
    sha256_file,
    utc_now,
    write_json_atomic,
)


def _save_figure(fig: Any, path: Path, config: CosraConfig) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_output(path) as partial:
        fig.savefig(
            partial,
            format="png",
            dpi=config.output.figure_dpi,
            bbox_inches="tight",
            facecolor="white",
            pil_kwargs={"compress_level": config.output.png_compress_level},
        )


def _scanpy_umap(
    adata: Any,
    color: str,
    *,
    title: str,
    output: Path,
    config: CosraConfig,
) -> None:
    import matplotlib.pyplot as plt

    import scanpy as sc

    # Keep Scanpy defaults for point size, alpha, palette, legend, axes and
    # layout.  The title and output format are the only plot-level overrides.
    fig = sc.pl.umap(
        adata,
        color=color,
        title=title,
        show=False,
        return_fig=True,
    )
    _save_figure(fig, output, config)
    plt.close(fig)


def _scanpy_embedding(
    adata: Any,
    basis: str,
    color: str,
    *,
    title: str,
    output: Path,
    config: CosraConfig,
) -> None:
    import matplotlib.pyplot as plt
    import scanpy as sc

    fig = sc.pl.embedding(
        adata,
        basis=basis,
        color=color,
        title=title,
        show=False,
        return_fig=True,
    )
    _save_figure(fig, output, config)
    plt.close(fig)


def _compact_l2_label(label: str) -> str:
    mapping = {
        "Developmental epithelial cell": "Developmental epi.",
        "Endothelial lineage": "Endothelial",
        "Erythroid cell": "Erythroid",
        "Fibroblast lineage": "Fibroblast",
        "Lymphoid cell": "Lymphoid",
        "Mural cell": "Mural",
        "Myeloid cell": "Myeloid",
        "Nonsensory epithelial cell": "Nonsensory epi.",
        "Peripheral glial cell": "Peripheral glia",
        "Sensory hair cell": "Hair cell",
        "Skeletal lineage": "Skeletal",
        "Spiral ganglion neuron": "SGN",
        "Stria vascularis cell": "Stria",
        "Supporting cell": "Supporting",
    }
    return mapping.get(str(label), str(label))


def _style_heatmap_x_ticks(ax: Any, *, labelsize: float) -> None:
    """Use readable, anchored x tick labels on compact heatmaps."""
    ax.tick_params(axis="x", labelrotation=45, labelsize=labelsize)
    for label in ax.get_xticklabels():
        label.set_horizontalalignment("right")
        label.set_rotation_mode("anchor")


def build_atlas_figures(
    config: CosraConfig,
    final_obs: pd.DataFrame,
    *,
    selected_batch_key: str,
    force: bool = False,
) -> dict[str, Any]:
    configure_scanpy_plotting(dpi_save=config.output.figure_dpi)
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix

    root = atlas_root(config)
    figure_dir = root / "figures"
    manifest_path = root / "figure_manifest.json"
    if manifest_path.exists() and not force:
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            existing.get("final_obs_contract_version")
            == FINAL_OBS_CONTRACT_VERSION
            and existing.get("plot_style_version") == PLOT_STYLE_VERSION
            and all(
                recorded_path(item["path"]).exists()
                for item in existing.get("figures", [])
            )
        ):
            return existing | {"reused": True}
    coordinates = np.load(root / "X_umap.npy", mmap_mode="r")
    figures: list[dict[str, Any]] = []

    categorical = [
        ("01_umap_by_cohort.png", "cohort_id", "Atlas UMAP by cohort"),
        ("02_umap_by_sample.png", "sample_id", "Atlas UMAP by sample"),
        ("03_umap_by_assay.png", "assay_mode", "Atlas UMAP by assay mode"),
        ("04_umap_by_age.png", "age_stage", "Atlas UMAP by age stage"),
        ("05_umap_by_l1.png", "atlas_cell_type_level_1", "Atlas UMAP by L1 cell type"),
        ("06_umap_by_l2.png", "atlas_cell_type_level_2", "Atlas UMAP by L2 cell type"),
        ("07_umap_by_cluster.png", "atlas_cluster", "Atlas UMAP by Leiden cluster"),
        ("08_umap_by_review_status.png", "atlas_review_status", "Atlas UMAP by review status"),
    ]
    plot_obs = pd.DataFrame(index=final_obs.index)
    for _, column, _ in categorical:
        labels = final_obs[column].fillna("Unknown").astype(str)
        if column == "cohort_id":
            # The stored cohort key intentionally includes the full queue
            # definition.  Use its accession as the compact display label.
            labels = labels.str.split("__", n=1).str[0].str.upper()
        categories = (
            sorted(labels.unique(), key=int)
            if column == "atlas_cluster"
            else sorted(labels.unique())
        )
        plot_obs[column] = pd.Categorical(labels, categories=categories)
    plot_obs["atlas_l2_probability"] = pd.to_numeric(
        final_obs["atlas_l2_probability"], errors="coerce"
    ).fillna(0.0)
    plot_adata = umap_adata(coordinates, plot_obs)
    for filename, column, title in categorical:
        path = figure_dir / filename
        _scanpy_umap(
            plot_adata,
            column,
            title=title,
            output=path,
            config=config,
        )
        figures.append({"name": filename, "path": str(path.resolve()), "source": column})

    confidence_path = figure_dir / "09_umap_prediction_confidence.png"
    _scanpy_umap(
        plot_adata,
        "atlas_l2_probability",
        title="Atlas UMAP by scANVI prediction confidence",
        output=confidence_path,
        config=config,
    )
    figures.append(
        {"name": confidence_path.name, "path": str(confidence_path.resolve()), "source": "atlas_l2_probability"}
    )

    pca = np.load(root / "X_pca_unintegrated.npy", mmap_mode="r")[:, :2]
    scvi = np.load(
        root / f"X_scvi_{selected_batch_key}_seed{config.atlas.seeds[0]}.npy", mmap_mode="r"
    )[:, :2]
    embedding_obs = plot_obs[["assay_mode"]].copy()
    embedding_view = embedding_adata(
        {"pca": pca, "scvi": scvi, "umap": coordinates},
        embedding_obs,
    )
    if "assay_mode_colors" in plot_adata.uns:
        embedding_view.uns["assay_mode_colors"] = list(
            plot_adata.uns["assay_mode_colors"]
        )
    embedding_specs = [
        (
            "10a_unintegrated_pca_by_assay.png",
            "pca",
            "Unintegrated PCA by assay mode",
            "scanpy.pl.embedding",
        ),
        (
            "10b_scvi_latent_by_assay.png",
            "scvi",
            "scVI latent by assay mode",
            "scanpy.pl.embedding",
        ),
        (
            "10c_scanvi_umap_by_assay.png",
            "umap",
            "scANVI UMAP by assay mode",
            "scanpy.pl.umap",
        ),
    ]
    for filename, basis, title, api in embedding_specs:
        output = figure_dir / filename
        if basis == "umap":
            _scanpy_umap(
                embedding_view,
                "assay_mode",
                title=title,
                output=output,
                config=config,
            )
        else:
            _scanpy_embedding(
                embedding_view,
                basis,
                "assay_mode",
                title=title,
                output=output,
                config=config,
            )
        figures.append(
            {
                "name": output.name,
                "path": str(output.resolve()),
                "source": f"{basis}_embedding_and_assay_mode",
                "plot_api": api,
            }
        )
    legacy_comparison_path = figure_dir / "10_embedding_comparison.png"
    legacy_removed = legacy_comparison_path.exists()
    if legacy_removed:
        safe_remove_generated(legacy_comparison_path, figure_dir)

    cv_path = root / "cross_validation_predictions.parquet"
    confusion_path = figure_dir / "11_cross_validation_confusion.png"
    cv = pd.read_parquet(cv_path)
    labels = sorted(set(cv["truth"].astype(str)) | set(cv["prediction"].astype(str)))
    matrix = confusion_matrix(cv["truth"].astype(str), cv["prediction"].astype(str), labels=labels, normalize="true")
    compact_labels = [_compact_l2_label(label) for label in labels]
    annotations = np.full(matrix.shape, "", dtype=object)
    visible = matrix >= 0.10
    annotations[visible] = np.vectorize(lambda value: f"{value:.1f}")(matrix[visible])
    fig, ax = plt.subplots(figsize=panel_figure_size())
    import seaborn as sns

    sns.heatmap(
        matrix,
        ax=ax,
        cmap="Blues",
        vmin=0,
        vmax=1,
        square=True,
        linewidths=0.25,
        linecolor="white",
        annot=annotations,
        fmt="",
        annot_kws={"fontsize": 4.5},
        xticklabels=compact_labels,
        yticklabels=compact_labels,
        cbar_kws={"label": "Row-normalized fraction", "shrink": 0.72},
    )
    ax.grid(False)
    _style_heatmap_x_ticks(ax, labelsize=5.5)
    ax.tick_params(axis="y", labelrotation=0, labelsize=5.5)
    ax.set_xlabel("Predicted L2")
    ax.set_ylabel("Held-out cohort L2")
    ax.set_title("Cross-cohort validation")
    _save_figure(fig, confusion_path, config)
    plt.close(fig)
    figures.append({"name": confusion_path.name, "path": str(confusion_path.resolve()), "source": str(cv_path.resolve())})

    metrics_path = root / f"integration_metrics_{selected_batch_key}_seed{config.atlas.seeds[0]}.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics_figure = figure_dir / "12_integration_metrics.png"
    metric_names = ["batch_composite", "biology_composite", "biological_covariate_enrichment"]
    baseline = [float(metrics["baseline"][name]) for name in metric_names]
    integrated = [float(metrics["integrated"][name]) for name in metric_names]
    x = np.arange(len(metric_names))
    fig, ax = plt.subplots(figsize=panel_figure_size())
    default_colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    ax.bar(x - 0.18, baseline, width=0.36, label="Unintegrated PCA", color=default_colors[0])
    ax.bar(x + 0.18, integrated, width=0.36, label="scANVI", color=default_colors[1])
    ax.set_xticks(x, ["Batch\nremoval", "Biology\nconservation", "Covariate\nstructure"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Composite score")
    ax.set_title("Integration metrics")
    ax.legend(
        frameon=False,
        loc="center left",
        bbox_to_anchor=(1.0, 0.5),
    )
    _save_figure(fig, metrics_figure, config)
    plt.close(fig)
    figures.append({"name": metrics_figure.name, "path": str(metrics_figure.resolve()), "source": str(metrics_path.resolve())})

    composition_path = figure_dir / "13_abundance_safe_composition.png"
    eligible = final_obs.loc[final_obs["atlas_abundance_eligible"].astype(bool)]
    counts = pd.crosstab(eligible["cohort_id"], eligible["atlas_cell_type_level_2"])
    fractions = counts.div(counts.sum(axis=1), axis=0).fillna(0)
    compact_cohorts = fractions.index.astype(str).str.split("__", n=1).str[0].str.upper()
    compact_types = [_compact_l2_label(label) for label in fractions.columns]
    display_fractions = pd.DataFrame(
        fractions.to_numpy().T,
        index=compact_types,
        columns=compact_cohorts,
    )
    fig, ax = plt.subplots(figsize=panel_figure_size())
    from matplotlib.colors import PowerNorm

    sns.heatmap(
        display_fractions,
        ax=ax,
        cmap="viridis",
        norm=PowerNorm(
            gamma=0.5,
            vmin=0,
            vmax=max(float(fractions.to_numpy().max()), 0.01),
        ),
        linewidths=0.20,
        linecolor="white",
        cbar_kws={"label": "Within-cohort fraction", "shrink": 0.72},
    )
    ax.grid(False)
    ax.set_xticks(
        np.arange(len(compact_cohorts), dtype=float) + 0.5,
        labels=compact_cohorts,
    )
    ax.set_yticks(
        np.arange(len(compact_types), dtype=float) + 0.5,
        labels=compact_types,
    )
    _style_heatmap_x_ticks(ax, labelsize=6)
    ax.tick_params(axis="y", labelrotation=0, labelsize=5.5)
    ax.set_xlabel("Cohort")
    ax.set_ylabel("Atlas L2 cell type")
    ax.set_title(f"Abundance-safe composition\n(n = {len(eligible):,} cells)")
    _save_figure(fig, composition_path, config)
    plt.close(fig)
    figures.append({"name": composition_path.name, "path": str(composition_path.resolve()), "source": "atlas_abundance_eligible"})

    for item in figures:
        path = recorded_path(item["path"])
        from PIL import Image

        with Image.open(path) as image_file:
            item["pixel_dimensions"] = [int(image_file.width), int(image_file.height)]
        item["sha256"] = sha256_file(path)
        item["size_bytes"] = path.stat().st_size
        item["dpi"] = config.output.figure_dpi
        item["language"] = "English"
        item["cell_layer_rasterized"] = item["name"].startswith("0") or item[
            "name"
        ].startswith(("10a_", "10b_", "10c_"))
    result = {
        "schema_version": 1,
        "created_at": utc_now(),
        "final_obs_contract_version": FINAL_OBS_CONTRACT_VERSION,
        "plot_style_version": PLOT_STYLE_VERSION,
        "plot_style": PLOT_STYLE_NAME,
        "umap_api": "scanpy.pl.umap",
        "panel_size_inches": list(PLOT_PANEL_SIZE_INCHES),
        "umap_base_figsize_inches": list(PLOT_PANEL_SIZE_INCHES),
        "non_umap_panel_size_inches": list(PLOT_PANEL_SIZE_INCHES),
        "embedding_figures_separate": True,
        "embedding_figure_size_inches": list(PLOT_PANEL_SIZE_INCHES),
        "legacy_combined_embedding_figure_absent": not legacy_comparison_path.exists(),
        "legacy_combined_embedding_figure_removed_this_run": legacy_removed,
        "heatmap_style": {
            "compact_l2_labels": True,
            "white_cell_separators": True,
            "confusion_annotations_minimum": 0.10,
            "composition_orientation": "cell_type_by_cohort",
            "composition_color_norm": "PowerNorm(gamma=0.5)",
            "x_tick_rotation_degrees": 45,
            "x_tick_horizontal_alignment": "right",
        },
        "umap_appearance_overrides": ["title"],
        "umap_plot_label_transforms": {"cohort_id": "study_accession"},
        "figure_count": len(figures),
        "figures": figures,
        "reused": False,
    }
    write_json_atomic(manifest_path, result)
    return result
