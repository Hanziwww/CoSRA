"""Lightweight, source-data-backed figures for the Scientific Data descriptor."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import sparse

from .atlas_figures import _style_heatmap_x_ticks
from .config import CosraConfig
from .plot_defaults import configure_scanpy_plotting, umap_adata
from .publication_release import publication_atlas_path, publication_atlas_root, publication_root
from .publication_sample_design import apply_publication_sample_design
from .utils import atomic_output, sha256_file, utc_now, write_json_atomic


STATE_BIASED_MARKERS = {
    "Mki67",
    "Top2a",
    "Birc5",
    "Cdk1",
    "Cdk4",
    "Stmn1",
    "Fos",
    "Jun",
    "Egr1",
    "Hba-a1",
    "Hba-a2",
    "Hbb-bs",
    "Hbb-bt",
}


NON_UMAP_TYPOGRAPHY = {
    "title": 10.5,
    "axis_label": 9.0,
    "tick": 8.0,
    "medium_dense_tick": 7.0,
    "dense_tick": 6.5,
    "legend": 7.5,
    "legend_title": 8.0,
    "annotation": 7.5,
    "dense_annotation": 5.5,
}


def _disable_axes_grids(fig: Any) -> None:
    """Remove coordinate grids without changing any other plot styling."""

    for axis in fig.get_axes():
        axis.grid(False, which="both", axis="both")


def _tick_size(labels: list[Any]) -> float:
    n_labels = sum(bool(str(label.get_text()).strip()) for label in labels if label.get_visible())
    if n_labels > 15:
        return NON_UMAP_TYPOGRAPHY["dense_tick"]
    if n_labels > 10:
        return NON_UMAP_TYPOGRAPHY["medium_dense_tick"]
    return NON_UMAP_TYPOGRAPHY["tick"]


def _standardize_non_umap_typography(fig: Any) -> None:
    """Apply one readable hierarchy to every manually drawn publication panel."""

    for axis in fig.get_axes():
        axis.title.set_fontsize(NON_UMAP_TYPOGRAPHY["title"])
        axis.title.set_fontweight("normal")
        axis.xaxis.label.set_fontsize(NON_UMAP_TYPOGRAPHY["axis_label"])
        axis.yaxis.label.set_fontsize(NON_UMAP_TYPOGRAPHY["axis_label"])
        x_labels = list(axis.get_xticklabels())
        y_labels = list(axis.get_yticklabels())
        for label in x_labels:
            label.set_fontsize(_tick_size(x_labels))
        for label in y_labels:
            label.set_fontsize(_tick_size(y_labels))

        legend = axis.get_legend()
        if legend is not None:
            for text in legend.get_texts():
                text.set_fontsize(NON_UMAP_TYPOGRAPHY["legend"])
            legend_title = legend.get_title()
            if legend_title is not None:
                legend_title.set_fontsize(NON_UMAP_TYPOGRAPHY["legend_title"])

        annotations = [text for text in axis.texts if text.get_visible()]
        if len(annotations) > 20:
            annotation_size = NON_UMAP_TYPOGRAPHY["dense_annotation"]
        elif len(annotations) > 10:
            annotation_size = NON_UMAP_TYPOGRAPHY["dense_tick"]
        else:
            annotation_size = NON_UMAP_TYPOGRAPHY["annotation"]
        for text in annotations:
            if float(text.get_fontsize()) < annotation_size:
                text.set_fontsize(annotation_size)


def _save_figure(
    fig: Any,
    path: Path,
    config: CosraConfig,
    *,
    standardize_non_umap: bool = True,
) -> None:
    if standardize_non_umap:
        _standardize_non_umap_typography(fig)
    _disable_axes_grids(fig)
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


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_output(path) as partial:
        frame.to_csv(partial, index=False, encoding="utf-8", lineterminator="\n")


def _as_bool_series(values: pd.Series) -> pd.Series:
    """Normalize boolean-like obs values loaded from HDF5-backed categorical columns."""

    series = pd.Series(values, index=values.index)
    if pd.api.types.is_bool_dtype(series.dtype):
        return series.fillna(False).astype(bool)
    normalized = series.fillna("").astype(str).str.strip().str.lower()
    unknown = ~normalized.isin({"true", "false", "1", "0", "yes", "no", "y", "n", ""})
    if bool(unknown.any()):
        examples = sorted(set(normalized.loc[unknown]))[:5]
        raise ValueError(f"unrecognized boolean values: {examples}")
    return normalized.isin({"true", "1", "yes", "y"})


def _scanpy_umap(
    coordinates: np.ndarray,
    labels: pd.Series,
    *,
    title: str,
    output: Path,
    config: CosraConfig,
) -> None:
    import matplotlib.pyplot as plt
    import scanpy as sc

    label_name = str(labels.name)
    plot_obs = pd.DataFrame(
        {label_name: pd.Categorical(labels.astype(str))},
        index=labels.index,
    )
    adata = umap_adata(coordinates, plot_obs)
    fig = sc.pl.umap(
        adata,
        color=label_name,
        title=title,
        show=False,
        return_fig=True,
    )
    _save_figure(fig, output, config, standardize_non_umap=False)
    plt.close(fig)


def _build_overview_panels(
    config: CosraConfig,
    obs: pd.DataFrame,
    figure_root: Path,
    source_root: Path,
) -> list[dict[str, Any]]:
    import matplotlib.pyplot as plt
    import seaborn as sns

    outputs: list[dict[str, Any]] = []
    flow = pd.DataFrame(
        {
            "stage": [
                "SRA sample selection",
                "FASTQ conversion and uniform STARsolo quantification",
                "QC-pass atlas samples",
                "Integrated cohorts",
                "Atlas cells",
            ],
            "value": [47, 47, 46, 15, 321_152],
            "unit": ["samples", "samples", "samples", "cohorts", "cells"],
        }
    )
    flow_path = source_root / "figure_1a_assembly_flow.csv"
    _write_csv(flow, flow_path)
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.axis("off")
    y = np.linspace(0.90, 0.10, len(flow))
    colors = sns.color_palette(n_colors=len(flow))
    for position, row in enumerate(flow.itertuples(index=False)):
        display_stage = (
            "FASTQ conversion +\nuniform STARsolo quantification"
            if row.stage == "FASTQ conversion and uniform STARsolo quantification"
            else row.stage
        )
        ax.text(
            0.5,
            y[position],
            f"{row.value:,} {row.unit}\n{display_stage}",
            ha="center",
            va="center",
            fontsize=9,
            bbox={
                "boxstyle": "round,pad=0.45",
                "facecolor": colors[position],
                "edgecolor": "none",
                "alpha": 0.85,
            },
        )
        if position < len(flow) - 1:
            ax.annotate(
                "",
                xy=(0.5, y[position + 1] + 0.075),
                xytext=(0.5, y[position] - 0.075),
                arrowprops={"arrowstyle": "->", "color": "0.35", "lw": 1.2},
            )
    ax.set_title("Dataset assembly")
    output = figure_root / "Figure_1a_dataset_assembly.png"
    _save_figure(fig, output, config)
    plt.close(fig)
    outputs.append({"path": output, "source": flow_path})

    cohort_counts = (
        obs.groupby("cohort_id", observed=True)
        .size()
        .rename("n_cells")
        .reset_index()
    )
    cohort_counts["study_accession"] = (
        cohort_counts["cohort_id"].astype(str).str.split("__", n=1).str[0].str.upper()
    )
    cohort_counts = cohort_counts.sort_values("n_cells", ascending=True, kind="mergesort")
    cohort_path = source_root / "figure_1b_cells_by_cohort.csv"
    _write_csv(cohort_counts, cohort_path)
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.barh(cohort_counts["study_accession"], cohort_counts["n_cells"])
    ax.set_xlabel("QC-pass cells")
    ax.set_ylabel("Cohort")
    ax.set_title("Cells across 15 cohorts")
    ax.tick_params(axis="y", labelsize=7)
    output = figure_root / "Figure_1b_cells_by_cohort.png"
    _save_figure(fig, output, config)
    plt.close(fig)
    outputs.append({"path": output, "source": cohort_path})

    sample_meta = obs.groupby("sample_id", observed=True).first()
    coverage = pd.concat(
        [
            sample_meta["age_stage"].astype(str).value_counts().rename_axis("category").rename("n_samples").reset_index().assign(variable="Age stage"),
            sample_meta["assay_mode"].astype(str).value_counts().rename_axis("category").rename("n_samples").reset_index().assign(variable="Assay mode"),
        ],
        ignore_index=True,
    )
    coverage_path = source_root / "figure_1c_sample_coverage.csv"
    _write_csv(coverage, coverage_path)
    fig, ax = plt.subplots(figsize=(4, 4))
    sns.barplot(
        data=coverage,
        y="category",
        x="n_samples",
        hue="variable",
        dodge=False,
        ax=ax,
    )
    ax.set_xlabel("Samples")
    ax.set_ylabel("")
    ax.set_title("Age and assay coverage")
    ax.legend(frameon=False, fontsize=7)
    ax.tick_params(axis="y", labelsize=7)
    output = figure_root / "Figure_1c_sample_coverage.png"
    _save_figure(fig, output, config)
    plt.close(fig)
    outputs.append({"path": output, "source": coverage_path})

    eligibility = pd.DataFrame(
        {
            "eligibility": ["Abundance eligible", "Target-enriched or ineligible"],
            "n_samples": [
                int(_as_bool_series(sample_meta["atlas_abundance_eligible"]).sum()),
                int((~_as_bool_series(sample_meta["atlas_abundance_eligible"])).sum()),
            ],
            "n_cells": [
                int(_as_bool_series(obs["atlas_abundance_eligible"]).sum()),
                int((~_as_bool_series(obs["atlas_abundance_eligible"])).sum()),
            ],
        }
    )
    eligibility_path = source_root / "figure_1d_abundance_eligibility.csv"
    _write_csv(eligibility, eligibility_path)
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.bar(eligibility["eligibility"], eligibility["n_cells"])
    ax.set_ylabel("Cells")
    ax.set_title("Abundance-analysis eligibility")
    ax.tick_params(axis="x", labelrotation=45, labelsize=8)
    for label in ax.get_xticklabels():
        label.set_horizontalalignment("right")
        label.set_rotation_mode("anchor")
    for index, value in enumerate(eligibility["n_cells"]):
        ax.text(index, value, f"{value:,}", ha="center", va="bottom", fontsize=8)
    output = figure_root / "Figure_1d_abundance_eligibility.png"
    _save_figure(fig, output, config)
    plt.close(fig)
    outputs.append({"path": output, "source": eligibility_path})

    assay_cells = (
        obs.groupby("assay_mode", observed=True)
        .agg(
            n_cells=("sample_id", "size"),
            n_samples=("sample_id", "nunique"),
        )
        .reset_index()
        .sort_values("n_cells", ascending=False, kind="mergesort")
    )
    assay_cells["fraction_cells"] = assay_cells["n_cells"] / len(obs)
    assay_cells_path = source_root / "figure_1e_cells_by_assay.csv"
    _write_csv(assay_cells, assay_cells_path)
    fig, ax = plt.subplots(figsize=(4, 4))
    colors = sns.color_palette(n_colors=len(assay_cells))
    compact_labels = assay_cells["assay_mode"].astype(str).str.replace("_", " ")
    ax.pie(
        assay_cells["n_cells"],
        labels=compact_labels,
        autopct=lambda value: f"{value:.1f}%",
        startangle=90,
        counterclock=False,
        colors=colors,
        textprops={"fontsize": 7},
        wedgeprops={"width": 0.44, "edgecolor": "white"},
    )
    ax.set_title("Cell contribution by assay")
    output = figure_root / "Figure_1e_cells_by_assay.png"
    _save_figure(fig, output, config)
    plt.close(fig)
    outputs.append({"path": output, "source": assay_cells_path})

    age_order = ["embryonic", "P0-P7", "P8-P21", "P22+", "unknown"]
    sample_design = (
        sample_meta.reset_index()
        .groupby(["age_stage", "assay_mode"], observed=True)
        .size()
        .rename("n_samples")
        .reset_index()
    )
    sample_design_path = source_root / "figure_1f_sample_design_matrix.csv"
    _write_csv(sample_design, sample_design_path)
    design_matrix = sample_design.pivot(
        index="age_stage", columns="assay_mode", values="n_samples"
    ).fillna(0)
    present_age_order = [value for value in age_order if value in design_matrix.index]
    remaining_ages = sorted(set(design_matrix.index.astype(str)) - set(present_age_order))
    design_matrix = design_matrix.loc[present_age_order + remaining_ages]
    fig, ax = plt.subplots(figsize=(4, 4))
    sns.heatmap(
        design_matrix,
        cmap="Blues",
        annot=True,
        fmt=".0f",
        linewidths=0.25,
        linecolor="white",
        cbar=False,
        ax=ax,
    )
    _style_heatmap_x_ticks(ax, labelsize=7)
    ax.tick_params(axis="y", labelrotation=0, labelsize=7)
    ax.set_xlabel("Assay mode")
    ax.set_ylabel("Age stage")
    ax.set_title("Sample design coverage")
    output = figure_root / "Figure_1f_sample_design_matrix.png"
    _save_figure(fig, output, config)
    plt.close(fig)
    outputs.append({"path": output, "source": sample_design_path})

    design_counts = (
        obs.groupby("atlas_experimental_group", observed=True)
        .agg(n_cells=("sample_id", "size"), n_samples=("sample_id", "nunique"))
        .reset_index()
        .sort_values("n_samples", ascending=True, kind="mergesort")
    )
    design_counts_path = source_root / "figure_1g_experimental_groups.csv"
    _write_csv(design_counts, design_counts_path)
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.barh(design_counts["atlas_experimental_group"], design_counts["n_samples"])
    ax.set_xlabel("Samples")
    ax.set_ylabel("Experimental group")
    ax.set_title("Reference and perturbation design")
    ax.tick_params(axis="y", labelsize=7)
    for index, row in enumerate(design_counts.itertuples(index=False)):
        ax.text(row.n_samples, index, f"  {row.n_cells:,} cells", va="center", fontsize=7)
    ax.set_xlim(0, max(design_counts["n_samples"]) * 1.35)
    output = figure_root / "Figure_1g_experimental_groups.png"
    _save_figure(fig, output, config)
    plt.close(fig)
    outputs.append({"path": output, "source": design_counts_path})

    perturbations = (
        sample_meta.groupby("atlas_perturbation_class", observed=True)
        .size()
        .rename("n_samples")
        .reset_index()
        .sort_values(["n_samples", "atlas_perturbation_class"], kind="mergesort")
    )
    perturbations_path = source_root / "figure_1h_perturbation_classes.csv"
    _write_csv(perturbations, perturbations_path)
    fig, ax = plt.subplots(figsize=(4, 4))
    colors = np.where(
        perturbations["atlas_perturbation_class"].eq("None/reference"),
        "#4C72B0",
        "#DD8452",
    )
    ax.barh(perturbations["atlas_perturbation_class"], perturbations["n_samples"], color=colors)
    ax.set_xlabel("Samples")
    ax.set_ylabel("Perturbation class")
    ax.set_title("Biological perturbations represented")
    ax.tick_params(axis="y", labelsize=6)
    output = figure_root / "Figure_1h_perturbation_classes.png"
    _save_figure(fig, output, config)
    plt.close(fig)
    outputs.append({"path": output, "source": perturbations_path})

    cohort_design = (
        sample_meta.reset_index()
        .assign(
            cohort=lambda frame: frame["cohort_id"].astype(str).str.split("__", n=1).str[0].str.upper()
        )
        .groupby(["cohort", "atlas_experimental_group"], observed=True)
        .size()
        .rename("n_samples")
        .reset_index()
    )
    cohort_design_path = source_root / "figure_1i_cohort_experimental_design.csv"
    _write_csv(cohort_design, cohort_design_path)
    cohort_design_matrix = cohort_design.pivot(
        index="cohort", columns="atlas_experimental_group", values="n_samples"
    ).fillna(0)
    cohort_design_matrix = cohort_design_matrix.loc[sorted(cohort_design_matrix.index)]
    fig, ax = plt.subplots(figsize=(4, 4))
    sns.heatmap(
        cohort_design_matrix,
        cmap="Blues",
        annot=True,
        fmt=".0f",
        linewidths=0.25,
        linecolor="white",
        cbar=False,
        ax=ax,
    )
    _style_heatmap_x_ticks(ax, labelsize=6)
    ax.tick_params(axis="y", labelrotation=0, labelsize=6)
    ax.set_xlabel("Experimental group")
    ax.set_ylabel("Cohort")
    ax.set_title("Experimental design across cohorts")
    output = figure_root / "Figure_1i_cohort_experimental_design.png"
    _save_figure(fig, output, config)
    plt.close(fig)
    outputs.append({"path": output, "source": cohort_design_path})
    return outputs


def _build_umap_panels(
    config: CosraConfig,
    obs: pd.DataFrame,
    coordinates: np.ndarray,
    figure_root: Path,
    source_root: Path,
) -> list[dict[str, Any]]:
    import matplotlib.pyplot as plt
    import seaborn as sns

    compact_cohort = obs["cohort_id"].astype(str).str.split("__", n=1).str[0].str.upper()
    fields = {
        "Figure_2a_umap_by_cohort.png": (compact_cohort.rename("Cohort"), "Atlas UMAP by cohort"),
        "Figure_2b_umap_by_assay.png": (obs["assay_mode"].astype(str).rename("Assay mode"), "Atlas UMAP by assay mode"),
        "Figure_2c_umap_by_l2.png": (obs["atlas_cell_type_level_2"].astype(str).rename("L2 cell type"), "Atlas UMAP by L2 cell type"),
        "Figure_2d_umap_by_fine_type.png": (obs["atlas_cell_type_display"].astype(str).rename("Fine cell type"), "Atlas UMAP by fine cell type"),
        "Figure_2e_umap_by_l1.png": (obs["atlas_cell_type_level_1"].astype(str).rename("L1 lineage"), "Atlas UMAP by L1 lineage"),
        "Figure_2f_umap_by_age_stage.png": (obs["age_stage"].astype(str).rename("Age stage"), "Atlas UMAP by age stage"),
        "Figure_2g_umap_by_confidence.png": (
            obs["atlas_annotation_confidence"].astype(str).rename("Annotation confidence"),
            "Atlas UMAP by annotation confidence",
        ),
        "Figure_2i_umap_by_experimental_group.png": (
            obs["atlas_experimental_group"].astype(str).rename("Experimental group"),
            "Atlas UMAP by experimental group",
        ),
        "Figure_2j_umap_by_perturbation_class.png": (
            obs["atlas_perturbation_class"].astype(str).rename("Perturbation class"),
            "Atlas UMAP by perturbation class",
        ),
    }
    source = pd.DataFrame(
        {
            "cell_id": obs.index.astype(str),
            "UMAP1": coordinates[:, 0],
            "UMAP2": coordinates[:, 1],
            "cohort": compact_cohort.to_numpy(),
            "assay_mode": obs["assay_mode"].astype(str).to_numpy(),
            "atlas_l2": obs["atlas_cell_type_level_2"].astype(str).to_numpy(),
            "atlas_fine_cell_type": obs["atlas_cell_type_display"].astype(str).to_numpy(),
            "atlas_l1": obs["atlas_cell_type_level_1"].astype(str).to_numpy(),
            "age_stage": obs["age_stage"].astype(str).to_numpy(),
            "annotation_confidence": obs["atlas_annotation_confidence"].astype(str).to_numpy(),
            "experimental_group": obs["atlas_experimental_group"].astype(str).to_numpy(),
            "perturbation_class": obs["atlas_perturbation_class"].astype(str).to_numpy(),
        }
    )
    source_path = source_root / "figure_2_umap_source.parquet"
    source.to_parquet(source_path, index=False, compression="zstd")
    outputs: list[dict[str, Any]] = []
    for filename, (labels, title) in fields.items():
        output = figure_root / filename
        _scanpy_umap(
            coordinates,
            labels,
            title=title,
            output=output,
            config=config,
        )
        outputs.append({"path": output, "source": source_path})

    assay_lineage = (
        obs.groupby(["assay_mode", "atlas_cell_type_level_1"], observed=True)
        .size()
        .rename("n_cells")
        .reset_index()
    )
    assay_lineage["fraction_within_assay"] = assay_lineage["n_cells"] / assay_lineage.groupby(
        "assay_mode"
    )["n_cells"].transform("sum")
    assay_lineage_path = source_root / "figure_2h_l1_by_assay.csv"
    _write_csv(assay_lineage, assay_lineage_path)
    composition = assay_lineage.pivot(
        index="assay_mode",
        columns="atlas_cell_type_level_1",
        values="fraction_within_assay",
    ).fillna(0)
    fig, ax = plt.subplots(figsize=(4, 4))
    sns.heatmap(
        composition,
        cmap="viridis",
        vmin=0,
        vmax=max(float(composition.to_numpy().max()), 0.01),
        linewidths=0.25,
        linecolor="white",
        cbar_kws={"label": "Fraction within assay", "shrink": 0.72},
        ax=ax,
    )
    _style_heatmap_x_ticks(ax, labelsize=6)
    ax.tick_params(axis="y", labelrotation=0, labelsize=7)
    ax.set_xlabel("L1 lineage")
    ax.set_ylabel("Assay mode")
    ax.set_title("Lineage representation by assay")
    output = figure_root / "Figure_2h_l1_by_assay.png"
    _save_figure(fig, output, config)
    plt.close(fig)
    outputs.append({"path": output, "source": assay_lineage_path})
    return outputs


def _sample_qc_table(config: CosraConfig) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for path in sorted((config.paths.output_dir / "cohorts").glob("*/evidence/qc/*.qc.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows.append(
            {
                "sample_id": str(payload["sample_id"]),
                "cohort": path.parents[2].name.split("__", 1)[0].upper(),
                "n_source": int(payload["n_source"]),
                "n_pass": int(payload["n_pass"]),
                "retention": float(payload["retention"]),
                "sample_status": str(payload["sample_status"]),
                "scrublet_predicted": int(payload.get("scrublet", {}).get("n_predicted", 0)),
            }
        )
    return pd.DataFrame(rows).sort_values(["sample_status", "retention", "sample_id"])


def _build_validation_panels(
    config: CosraConfig,
    figure_root: Path,
    source_root: Path,
) -> list[dict[str, Any]]:
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics import confusion_matrix

    atlas_source_root = publication_atlas_root(config).parent / "v1.0.0"
    outputs: list[dict[str, Any]] = []
    qc = _sample_qc_table(config)
    qc_path = source_root / "figure_3a_sample_qc_retention.csv"
    _write_csv(qc, qc_path)
    fig, ax = plt.subplots(figsize=(4, 4))
    colors = np.where(qc["sample_status"].eq("passed"), "#4C72B0", "#C44E52")
    ax.bar(np.arange(len(qc)), qc["retention"], color=colors, width=0.9)
    ax.axhline(0.10, color="0.25", linestyle="--", linewidth=1, label="10% exclusion floor")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Source-eligible samples")
    ax.set_ylabel("QC retention")
    ax.set_title("Sample-level QC retention")
    ax.legend(frameon=False, fontsize=7)
    output = figure_root / "Figure_3a_sample_qc_retention.png"
    _save_figure(fig, output, config)
    plt.close(fig)
    outputs.append({"path": output, "source": qc_path})

    integration_path = atlas_source_root / "integration_metrics_cohort_id_seed0.json"
    integration = json.loads(integration_path.read_text(encoding="utf-8"))
    integration_source = pd.DataFrame(
        {
            "metric": ["Batch removal", "Biology conservation", "Covariate structure"],
            "unintegrated_pca": [
                integration["baseline"]["batch_composite"],
                integration["baseline"]["biology_composite"],
                integration["baseline"]["biological_covariate_enrichment"],
            ],
            "scanvi": [
                integration["integrated"]["batch_composite"],
                integration["integrated"]["biology_composite"],
                integration["integrated"]["biological_covariate_enrichment"],
            ],
        }
    )
    integration_source["change_or_retention"] = [
        integration["batch_composite_gain"],
        integration["biology_retention"],
        integration["biological_covariate_retention"],
    ]
    integration_source_path = source_root / "figure_3b_integration_metrics.csv"
    _write_csv(integration_source, integration_source_path)
    x = np.arange(len(integration_source))
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.bar(x - 0.18, integration_source["unintegrated_pca"], width=0.36, label="Unintegrated PCA")
    ax.bar(x + 0.18, integration_source["scanvi"], width=0.36, label="scANVI")
    ax.set_xticks(x, ["Batch\nremoval", "Biology\nconservation", "Covariate\nstructure"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Composite score")
    ax.set_title("Integration validation")
    ax.legend(frameon=False, fontsize=7)
    output = figure_root / "Figure_3b_integration_metrics.png"
    _save_figure(fig, output, config)
    plt.close(fig)
    outputs.append({"path": output, "source": integration_source_path})

    cv_path = atlas_source_root / "cross_validation_predictions.parquet"
    cv = pd.read_parquet(cv_path)
    labels = sorted(set(cv["truth"].astype(str)) | set(cv["prediction"].astype(str)))
    matrix = confusion_matrix(
        cv["truth"].astype(str),
        cv["prediction"].astype(str),
        labels=labels,
        normalize="true",
    )
    confusion_source = pd.DataFrame(matrix, index=labels, columns=labels)
    confusion_source.index.name = "held_out_truth"
    confusion_source_path = source_root / "figure_3c_cross_cohort_confusion.csv"
    _write_csv(confusion_source.reset_index(), confusion_source_path)
    compact = [
        label.replace("Developmental epithelial cell", "Developmental epi.")
        .replace("Nonsensory epithelial cell", "Nonsensory epi.")
        .replace("Spiral ganglion neuron", "SGN")
        for label in labels
    ]
    fig, ax = plt.subplots(figsize=(4, 4))
    annotations = np.full(matrix.shape, "", dtype=object)
    visible = matrix >= 0.10
    annotations[visible] = np.vectorize(lambda value: f"{value:.1f}")(matrix[visible])
    sns.heatmap(
        matrix,
        cmap="Blues",
        vmin=0,
        vmax=1,
        square=True,
        linewidths=0.25,
        linecolor="white",
        annot=annotations,
        fmt="",
        annot_kws={"fontsize": 4.5},
        xticklabels=compact,
        yticklabels=compact,
        cbar_kws={"label": "Row-normalized fraction", "shrink": 0.72},
        ax=ax,
    )
    _style_heatmap_x_ticks(ax, labelsize=5.5)
    ax.tick_params(axis="y", labelrotation=0, labelsize=5.5)
    ax.set_xlabel("Predicted L2")
    ax.set_ylabel("Held-out cohort L2")
    ax.set_title("Whole-cohort validation")
    output = figure_root / "Figure_3c_cross_cohort_confusion.png"
    _save_figure(fig, output, config)
    plt.close(fig)
    outputs.append({"path": output, "source": confusion_source_path})

    graph = json.loads((atlas_source_root / "graph_manifest.json").read_text(encoding="utf-8"))
    final_validation = json.loads(
        (atlas_source_root / "final_validation_report.json").read_text(encoding="utf-8")
    )["details"]
    stability = pd.DataFrame(
        {
            "metric": [
                "Prediction agreement",
                "Leiden seed ARI",
                "30-NN Jaccard",
                "L1 neighbor agreement",
                "L2 neighbor agreement",
            ],
            "value": [
                graph["prediction_agreement"],
                graph["leiden_cross_seed_ari"],
                graph["median_30nn_jaccard"],
                1 - final_validation["l1_15nn_discordance"],
                1 - final_validation["l2_15nn_discordance"],
            ],
            "threshold": [0.90, 0.80, 0.70, 0.95, 0.85],
            "direction": ["higher", "higher", "higher", "higher", "higher"],
        }
    )
    stability["passed"] = stability["value"] >= stability["threshold"]
    stability_path = source_root / "figure_3d_graph_stability.csv"
    _write_csv(stability, stability_path)
    fig, ax = plt.subplots(figsize=(4, 4))
    colors = np.where(stability["passed"], "#55A868", "#C44E52")
    y = np.arange(len(stability))
    ax.barh(y, stability["value"], color=colors)
    ax.scatter(stability["threshold"], y, marker="|", s=180, color="black", label="Internal threshold")
    ax.set_yticks(y, stability["metric"])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("Score")
    ax.set_title("Graph and label stability", pad=28)
    ax.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.005),
        borderaxespad=0,
        handlelength=1.0,
        handletextpad=0.4,
    )
    ax.tick_params(axis="y", labelsize=7)
    output = figure_root / "Figure_3d_graph_stability.png"
    _save_figure(fig, output, config)
    plt.close(fig)
    outputs.append({"path": output, "source": stability_path})

    cv_metrics = json.loads(
        (atlas_source_root / "cross_validation_metrics.json").read_text(encoding="utf-8")
    )
    per_class_rows = []
    for label, values in cv_metrics["aggregate"]["per_class"].items():
        recall = float(values["recall"])
        per_class_rows.append(
            {
                "l2_cell_type": str(label),
                "n_validation_cells": int(values["n_cells"]),
                "recall": recall,
                "threshold": 0.60,
                "passed": recall >= 0.60,
            }
        )
    per_class = pd.DataFrame(per_class_rows).sort_values(
        ["recall", "l2_cell_type"], ascending=[True, True], kind="mergesort"
    )
    per_class_path = source_root / "figure_3e_cross_cohort_recall.csv"
    _write_csv(per_class, per_class_path)
    fig, ax = plt.subplots(figsize=(4, 4))
    y = np.arange(len(per_class))
    colors = np.where(per_class["passed"], "#55A868", "#C44E52")
    ax.barh(y, per_class["recall"], color=colors)
    ax.axvline(0.60, color="0.25", linestyle="--", linewidth=1, label="Internal threshold")
    ax.set_yticks(y, per_class["l2_cell_type"])
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("Whole-cohort recall")
    ax.set_title("Cross-cohort recall by L2 type")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    ax.tick_params(axis="y", labelsize=6)
    output = figure_root / "Figure_3e_cross_cohort_recall.png"
    _save_figure(fig, output, config)
    plt.close(fig)
    outputs.append({"path": output, "source": per_class_path})

    metric_specs = [
        ("macro_f1", "Macro-F1", 0.80, False),
        ("balanced_accuracy", "Balanced accuracy", 0.80, False),
        ("expected_calibration_error", "Calibration (1-ECE)", 0.85, True),
        ("minimum_supported_class_recall", "Minimum class recall", 0.60, False),
    ]
    fold_rows = []
    for fold in cv_metrics["folds"]:
        for key, display, threshold, invert in metric_specs:
            raw_value = float(fold[key])
            display_value = 1.0 - raw_value if invert else raw_value
            fold_rows.append(
                {
                    "fold": int(fold["fold"]),
                    "held_cohorts": ";".join(map(str, fold["held_cohorts"])),
                    "metric": key,
                    "display_metric": display,
                    "raw_value": raw_value,
                    "display_value": display_value,
                    "display_threshold": threshold,
                    "passed": display_value >= threshold,
                }
            )
    fold_metrics = pd.DataFrame(fold_rows)
    fold_metrics_path = source_root / "figure_3f_cross_validation_folds.csv"
    _write_csv(fold_metrics, fold_metrics_path)
    fig, ax = plt.subplots(figsize=(4, 4))
    metric_order = [item[1] for item in metric_specs]
    offsets = np.linspace(-0.18, 0.18, len(cv_metrics["folds"]))
    palette = sns.color_palette(n_colors=len(cv_metrics["folds"]))
    for fold_index, (fold, offset, color) in enumerate(
        zip(cv_metrics["folds"], offsets, palette, strict=True)
    ):
        subset = fold_metrics.loc[fold_metrics["fold"].eq(int(fold["fold"]))].set_index(
            "display_metric"
        )
        values = [float(subset.loc[metric, "display_value"]) for metric in metric_order]
        ax.scatter(
            values,
            np.arange(len(metric_order)) + offset,
            s=32,
            color=color,
            label=f"Fold {fold_index + 1}",
            zorder=3,
        )
    thresholds = [item[2] for item in metric_specs]
    ax.scatter(
        thresholds,
        np.arange(len(metric_order)),
        marker="|",
        s=220,
        color="black",
        label="Internal threshold",
        zorder=4,
    )
    ax.set_yticks(np.arange(len(metric_order)), metric_order)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("Validation score")
    ax.set_title("Performance across held-out folds")
    ax.legend(
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(0.02, 0.98),
        borderaxespad=0,
        labelspacing=0.35,
        handletextpad=0.4,
    )
    ax.tick_params(axis="y", labelsize=7)
    output = figure_root / "Figure_3f_cross_validation_folds.png"
    _save_figure(fig, output, config)
    plt.close(fig)
    outputs.append({"path": output, "source": fold_metrics_path})
    return outputs


def _select_marker_panel(config: CosraConfig, var: pd.DataFrame) -> pd.DataFrame:
    source_root = publication_atlas_root(config).parent / "v1.0.0"
    review = pd.read_csv(
        publication_atlas_root(config) / "expert_fine_annotation_review.csv",
        keep_default_na=False,
    )
    evidence = pd.read_csv(source_root / "atlas_fine_annotation_evidence.csv", keep_default_na=False)
    fine_markers = pd.read_parquet(source_root / "atlas_fine_subcluster_markers_top100.parquet")
    symbol_column = "gene_symbol" if "gene_symbol" in var.columns else "gene_symbols"
    symbol_to_ids: dict[str, list[str]] = {}
    for gene_id, symbol in var[symbol_column].fillna("").astype(str).items():
        if symbol:
            symbol_to_ids.setdefault(symbol, []).append(str(gene_id))

    rows: list[dict[str, Any]] = []
    for display, group in review.groupby("expert_final_display", sort=False):
        fine_ids = set(group["fine_subcluster"].astype(str))
        candidates: list[tuple[int, float, str, str]] = []
        evidence_group = evidence.loc[evidence["fine_subcluster"].astype(str).isin(fine_ids)]
        for marker in evidence_group.itertuples(index=False):
            symbol = str(marker.gene_symbol)
            if symbol in STATE_BIASED_MARKERS:
                continue
            ranked = str(marker.ranked_source) != "canonical_context_not_in_top100"
            rank_value = float(marker.rank) if ranked and str(marker.rank) not in {"", "nan"} else 1_000.0
            candidates.append((0 if ranked else 2, rank_value, symbol, str(marker.ranked_source)))
        marker_group = fine_markers.loc[
            fine_markers["fine_subcluster"].astype(str).isin(fine_ids)
        ]
        for marker in marker_group.sort_values("rank", kind="mergesort").itertuples(index=False):
            symbol = str(marker.gene_symbol)
            if symbol in STATE_BIASED_MARKERS:
                continue
            candidates.append((1, float(marker.rank), symbol, "fine_sibling_top100"))
        selected: list[tuple[str, str]] = []
        for _, _, symbol, source in sorted(candidates):
            if symbol not in symbol_to_ids or symbol in {item[0] for item in selected}:
                continue
            selected.append((symbol, source))
            if len(selected) == 3:
                break
        if len(selected) < 2:
            raise ValueError(f"publication marker panel has fewer than two mapped genes for {display}")
        l1 = str(group["coarse_l2"].iloc[0])
        for order, (symbol, source) in enumerate(selected, start=1):
            gene_ids = sorted(symbol_to_ids[symbol])
            rows.append(
                {
                    "atlas_fine_cell_type": str(display),
                    "atlas_l2": str(group["coarse_l2"].iloc[0]),
                    "gene_id": gene_ids[0],
                    "gene_symbol": symbol,
                    "display_order": order,
                    "selection_source": source,
                    "symbol_duplicate_count": len(gene_ids),
                    "duplicate_mapping_rule": "lexicographically_first_ensembl_id",
                    "lineage_hint": l1,
                }
            )
    panel = pd.DataFrame(rows)
    if panel["gene_id"].duplicated().any():
        # A shared marker is represented once in expression extraction but may
        # legitimately appear for more than one label in the evidence table.
        pass
    return panel


def _stream_marker_statistics(
    atlas_path: Path,
    obs: pd.DataFrame,
    var: pd.DataFrame,
    panel: pd.DataFrame,
    *,
    chunk_cells: int = 8192,
) -> pd.DataFrame:
    unique_panel = panel.drop_duplicates("gene_id").copy()
    gene_ids = unique_panel["gene_id"].astype(str).tolist()
    var_position = pd.Series(np.arange(len(var), dtype=np.int64), index=var.index.astype(str))
    gene_positions = var_position.loc[gene_ids].to_numpy(dtype=np.int64)
    order = np.argsort(gene_positions)
    sorted_positions = gene_positions[order]
    sorted_gene_ids = [gene_ids[index] for index in order]
    labels = sorted(obs["atlas_cell_type_display"].astype(str).unique())
    label_codes = pd.Categorical(obs["atlas_cell_type_display"].astype(str), categories=labels).codes
    libraries = pd.to_numeric(obs["total_counts_unique"], errors="coerce").fillna(0).to_numpy(dtype=np.float64)
    sums = np.zeros((len(labels), len(sorted_positions)), dtype=np.float64)
    detections = np.zeros_like(sums)
    counts = np.zeros(len(labels), dtype=np.int64)

    with h5py.File(atlas_path, "r") as handle:
        x = handle["X"]
        indptr = x["indptr"]
        n_genes = int(x.attrs["shape"][1])
        for start in range(0, len(obs), chunk_cells):
            end = min(start + chunk_cells, len(obs))
            ptr = np.asarray(indptr[start : end + 1], dtype=np.int64)
            data_start, data_end = int(ptr[0]), int(ptr[-1])
            local_ptr = ptr - data_start
            matrix = sparse.csr_matrix(
                (
                    np.asarray(x["data"][data_start:data_end], dtype=np.float32),
                    np.asarray(x["indices"][data_start:data_end], dtype=np.int32),
                    local_ptr,
                ),
                shape=(end - start, n_genes),
            )
            dense = matrix[:, sorted_positions].toarray().astype(np.float32, copy=False)
            scale = np.divide(
                10_000.0,
                libraries[start:end],
                out=np.zeros(end - start, dtype=np.float64),
                where=libraries[start:end] > 0,
            ).astype(np.float32)
            log_values = np.log1p(dense * scale[:, None])
            chunk_codes = label_codes[start:end]
            for code in np.unique(chunk_codes):
                selected = chunk_codes == code
                counts[code] += int(selected.sum())
                sums[code] += log_values[selected].sum(axis=0, dtype=np.float64)
                detections[code] += (dense[selected] > 0).sum(axis=0, dtype=np.int64)

    rows: list[dict[str, Any]] = []
    symbol_by_id = unique_panel.set_index("gene_id")["gene_symbol"].astype(str).to_dict()
    for label_code, label in enumerate(labels):
        for gene_index, gene_id in enumerate(sorted_gene_ids):
            rows.append(
                {
                    "atlas_fine_cell_type": label,
                    "gene_id": gene_id,
                    "gene_symbol": symbol_by_id[gene_id],
                    "n_cells": int(counts[label_code]),
                    "mean_log1p_10k": float(sums[label_code, gene_index] / max(counts[label_code], 1)),
                    "fraction_detected": float(detections[label_code, gene_index] / max(counts[label_code], 1)),
                }
            )
    result = pd.DataFrame(rows)
    result["scaled_mean"] = result.groupby("gene_id")["mean_log1p_10k"].transform(
        lambda values: (
            (values - values.min()) / (values.max() - values.min())
            if values.max() > values.min()
            else np.zeros(len(values), dtype=float)
        )
    )
    return result


def _lineage_group(l2: str) -> str:
    if l2 in {
        "Developmental epithelial cell",
        "Nonsensory epithelial cell",
        "Sensory hair cell",
        "Stria vascularis cell",
        "Supporting cell",
    }:
        return "Epithelial"
    if l2 in {"Peripheral glial cell", "Spiral ganglion neuron"}:
        return "Neural and glial"
    if l2 in {"Endothelial lineage", "Fibroblast lineage", "Mural cell", "Skeletal lineage"}:
        return "Mesenchymal and vascular"
    return "Immune and erythroid"


def _build_annotation_panels(
    config: CosraConfig,
    obs: pd.DataFrame,
    var: pd.DataFrame,
    figure_root: Path,
    source_root: Path,
) -> list[dict[str, Any]]:
    import matplotlib.pyplot as plt
    import seaborn as sns

    panel = _select_marker_panel(config, var)
    panel["lineage_group"] = panel["atlas_l2"].map(_lineage_group)
    panel_path = source_root / "figure_4_marker_panel_snapshot.csv"
    _write_csv(panel, panel_path)
    statistics = _stream_marker_statistics(publication_atlas_path(config), obs, var, panel)
    statistics = statistics.merge(
        panel[["atlas_fine_cell_type", "atlas_l2", "gene_id", "gene_symbol", "display_order", "lineage_group"]],
        on=["atlas_fine_cell_type", "gene_id", "gene_symbol"],
        how="left",
    )
    statistics_path = source_root / "figure_4a_marker_dotplot_source.parquet"
    statistics.to_parquet(statistics_path, index=False, compression="zstd")
    outputs: list[dict[str, Any]] = []
    group_order = ["Epithelial", "Neural and glial", "Mesenchymal and vascular", "Immune and erythroid"]
    suffixes = ["i", "ii", "iii", "iv"]
    for group_name, suffix in zip(group_order, suffixes, strict=True):
        group_panel = panel.loc[panel["lineage_group"].eq(group_name)].copy()
        types = list(dict.fromkeys(group_panel["atlas_fine_cell_type"].astype(str)))
        genes = list(dict.fromkeys(group_panel["gene_symbol"].astype(str)))
        plot_data = statistics.loc[
            statistics["atlas_fine_cell_type"].isin(types)
            & statistics["gene_symbol"].isin(genes)
        ].copy()
        x_map = {gene: index for index, gene in enumerate(genes)}
        y_map = {label: index for index, label in enumerate(reversed(types))}
        fig, ax = plt.subplots(figsize=(7.2, 4.0))
        scatter = ax.scatter(
            plot_data["gene_symbol"].map(x_map),
            plot_data["atlas_fine_cell_type"].map(y_map),
            s=8 + 120 * plot_data["fraction_detected"].clip(0, 1),
            c=plot_data["scaled_mean"],
            cmap="Reds",
            vmin=0,
            vmax=1,
            linewidths=0,
        )
        ax.set_xticks(range(len(genes)), genes)
        ax.set_yticks(range(len(types)), list(reversed(types)))
        _style_heatmap_x_ticks(ax, labelsize=6)
        ax.tick_params(axis="y", labelsize=6)
        ax.set_xlabel("Publication marker snapshot")
        ax.set_ylabel("Expert-reviewed cell type")
        ax.set_title(f"Fine annotation markers — {group_name}")
        fig.colorbar(scatter, ax=ax, label="Scaled mean log1p expression", shrink=0.7)
        output = figure_root / f"Figure_4a_{suffix}_marker_dotplot_{group_name.lower().replace(' ', '_')}.png"
        _save_figure(fig, output, config)
        plt.close(fig)
        outputs.append({"path": output, "source": statistics_path})

    recurrence = (
        obs.reset_index()
        .groupby(["cohort_id", "atlas_cell_type_display"], observed=True)
        .agg(
            n_cells=("cell_id", "size"),
            n_samples=("sample_id", "nunique"),
            all_target_enriched=("target_enriched", lambda values: bool(_as_bool_series(pd.Series(values)).all())),
            all_parent_fallback=("atlas_annotation_level", lambda values: bool(pd.Series(values).astype(str).eq("L2").all())),
        )
        .reset_index()
    )
    recurrence["cohort"] = recurrence["cohort_id"].astype(str).str.split("__", n=1).str[0].str.upper()
    recurrence_path = source_root / "figure_4b_cohort_cell_type_support.csv"
    _write_csv(recurrence, recurrence_path)
    matrix = recurrence.pivot(index="cohort", columns="atlas_cell_type_display", values="n_cells").fillna(0)
    matrix = matrix.loc[sorted(matrix.index), sorted(matrix.columns)]
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    sns.heatmap(
        np.log10(matrix + 1),
        ax=ax,
        cmap="viridis",
        linewidths=0.15,
        linecolor="white",
        xticklabels=matrix.columns,
        yticklabels=matrix.index,
        cbar_kws={"label": "log10(cells + 1)", "shrink": 0.72},
    )
    _style_heatmap_x_ticks(ax, labelsize=5)
    ax.tick_params(axis="y", labelsize=6, labelrotation=0)
    ax.set_xlabel("Expert-reviewed cell type")
    ax.set_ylabel("Cohort")
    ax.set_title("Cell-type support across cohorts")
    output = figure_root / "Figure_4b_cohort_cell_type_support.png"
    _save_figure(fig, output, config)
    plt.close(fig)
    outputs.append({"path": output, "source": recurrence_path})

    confidence = (
        obs.groupby(["atlas_annotation_level", "atlas_annotation_confidence"], observed=True)
        .size()
        .rename("n_cells")
        .reset_index()
    )
    confidence["fraction"] = confidence["n_cells"] / len(obs)
    confidence_path = source_root / "figure_4c_annotation_confidence.csv"
    _write_csv(confidence, confidence_path)
    confidence_order = ["High", "Medium", "Low"]
    level_order = [
        value
        for value in ["L3", "L2"]
        if value in set(confidence["atlas_annotation_level"].astype(str))
    ]
    confidence_matrix = confidence.pivot(
        index="atlas_annotation_confidence",
        columns="atlas_annotation_level",
        values="n_cells",
    ).fillna(0)
    confidence_matrix = confidence_matrix.reindex(confidence_order, fill_value=0)
    confidence_matrix = confidence_matrix.reindex(columns=level_order, fill_value=0)
    annotation_level_colors = {"L3": "#4C72B0", "L2": "#DD8452"}
    fig, ax = plt.subplots(figsize=(4, 4))
    x = np.arange(len(confidence_order))
    bottom = np.zeros(len(confidence_order), dtype=float)
    for level in level_order:
        values = confidence_matrix[level].to_numpy(dtype=float)
        ax.bar(
            x,
            values,
            width=0.62,
            bottom=bottom,
            label=level,
            color=annotation_level_colors[level],
        )
        bottom += values
    ax.set_xticks(x, confidence_order)
    ax.set_xlim(-0.55, len(confidence_order) - 0.45)
    ax.set_xlabel("Expert-reviewed confidence")
    ax.set_ylabel("Cells")
    ax.set_title("Fine annotation confidence")
    ax.legend(title="Annotation level", frameon=False, loc="upper right")
    output = figure_root / "Figure_4c_annotation_confidence.png"
    _save_figure(fig, output, config)
    plt.close(fig)
    outputs.append({"path": output, "source": confidence_path})

    support_summary = (
        recurrence.groupby("atlas_cell_type_display", observed=True)
        .agg(
            n_cohorts=("cohort", "nunique"),
            n_samples=("n_samples", "sum"),
            n_cells=("n_cells", "sum"),
            targeted_only=("all_target_enriched", "all"),
            parent_fallback_only=("all_parent_fallback", "all"),
        )
        .reset_index()
        .sort_values(
            ["n_cohorts", "n_samples", "n_cells", "atlas_cell_type_display"],
            ascending=[False, False, False, True],
            kind="mergesort",
        )
    )
    support_summary_path = source_root / "figure_4d_cell_type_recurrence.csv"
    _write_csv(support_summary, support_summary_path)
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    x = np.arange(len(support_summary))
    max_samples = max(float(support_summary["n_samples"].max()), 1.0)
    sizes = 12 + 110 * np.sqrt(support_summary["n_samples"] / max_samples)
    scatter = ax.scatter(
        x,
        support_summary["n_cohorts"],
        s=sizes,
        c=np.log10(support_summary["n_cells"] + 1),
        cmap="viridis",
        linewidths=0,
    )
    ax.set_xticks(x, support_summary["atlas_cell_type_display"])
    _style_heatmap_x_ticks(ax, labelsize=5)
    ax.set_xlabel("Expert-reviewed cell type")
    ax.set_ylabel("Supporting cohorts")
    ax.set_ylim(0, 15.8)
    ax.set_title("Recurrence of fine cell types")
    fig.colorbar(scatter, ax=ax, label="log10(cells + 1)", shrink=0.72)
    output = figure_root / "Figure_4d_cell_type_recurrence.png"
    _save_figure(fig, output, config)
    plt.close(fig)
    outputs.append({"path": output, "source": support_summary_path})

    level_by_cohort = (
        obs.assign(
            cohort=obs["cohort_id"].astype(str).str.split("__", n=1).str[0].str.upper()
        )
        .groupby(["cohort", "atlas_annotation_level"], observed=True)
        .size()
        .rename("n_cells")
        .reset_index()
    )
    level_by_cohort["fraction_within_cohort"] = level_by_cohort["n_cells"] / level_by_cohort.groupby(
        "cohort"
    )["n_cells"].transform("sum")
    level_by_cohort_path = source_root / "figure_4e_annotation_level_by_cohort.csv"
    _write_csv(level_by_cohort, level_by_cohort_path)
    level_matrix = level_by_cohort.pivot(
        index="cohort", columns="atlas_annotation_level", values="fraction_within_cohort"
    ).fillna(0)
    level_columns = [value for value in ["L3", "L2"] if value in level_matrix.columns]
    level_matrix = level_matrix.loc[sorted(level_matrix.index), level_columns]
    fig, ax = plt.subplots(figsize=(4, 4))
    left = np.zeros(len(level_matrix), dtype=float)
    annotation_level_colors = {"L3": "#4C72B0", "L2": "#DD8452"}
    for column in level_columns:
        values = level_matrix[column].to_numpy(dtype=float)
        ax.barh(
            level_matrix.index,
            values,
            left=left,
            label=column,
            color=annotation_level_colors[column],
        )
        left += values
    ax.set_xlim(0, 1)
    ax.set_xlabel("Fraction of cohort cells")
    ax.set_ylabel("Cohort")
    ax.set_title("Annotation depth by cohort")
    ax.legend(
        title="Final level",
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        borderaxespad=0,
    )
    ax.tick_params(axis="y", labelsize=7)
    output = figure_root / "Figure_4e_annotation_level_by_cohort.png"
    _save_figure(fig, output, config)
    plt.close(fig)
    outputs.append({"path": output, "source": level_by_cohort_path})

    age_support = (
        obs.groupby(["age_stage", "atlas_cell_type_display"], observed=True)
        .size()
        .rename("n_cells")
        .reset_index()
    )
    age_support_path = source_root / "figure_4f_age_stage_cell_type_support.csv"
    _write_csv(age_support, age_support_path)
    age_matrix = age_support.pivot(
        index="age_stage", columns="atlas_cell_type_display", values="n_cells"
    ).fillna(0)
    age_order = ["embryonic", "P0-P7", "P8-P21", "P22+", "unknown"]
    present_age_order = [value for value in age_order if value in age_matrix.index]
    remaining_ages = sorted(set(age_matrix.index.astype(str)) - set(present_age_order))
    age_matrix = age_matrix.loc[present_age_order + remaining_ages, sorted(age_matrix.columns)]
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    sns.heatmap(
        np.log10(age_matrix + 1),
        ax=ax,
        cmap="mako",
        linewidths=0.15,
        linecolor="white",
        xticklabels=age_matrix.columns,
        yticklabels=age_matrix.index,
        cbar_kws={"label": "log10(cells + 1)", "shrink": 0.72},
    )
    _style_heatmap_x_ticks(ax, labelsize=5)
    ax.tick_params(axis="y", labelrotation=0, labelsize=7)
    ax.set_xlabel("Expert-reviewed cell type")
    ax.set_ylabel("Age stage")
    ax.set_title("Cell-type support across life stages")
    output = figure_root / "Figure_4f_age_stage_cell_type_support.png"
    _save_figure(fig, output, config)
    plt.close(fig)
    outputs.append({"path": output, "source": age_support_path})
    return outputs


def build_publication_figures(config: CosraConfig, *, force: bool = False) -> dict[str, Any]:
    """Generate stand-alone English panels and compact source-data tables."""

    configure_scanpy_plotting(dpi_save=config.output.figure_dpi)
    root = publication_root(config)
    figure_root = root / "figures"
    source_root = root / "figure_source_data"
    manifest_path = figure_root / "figure_manifest.json"
    if manifest_path.exists() and not force:
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if all(Path(item["path"]).exists() for item in existing.get("figures", [])):
            return existing | {"reused": True}

    atlas_path = publication_atlas_path(config)
    atlas = ad.read_h5ad(atlas_path, backed="r")
    try:
        obs = atlas.obs.copy()
        var = atlas.var.copy()
        coordinates = np.asarray(atlas.obsm["X_umap"], dtype=np.float32)
    finally:
        atlas.file.close()
    obs, _, _ = apply_publication_sample_design(
        obs,
        catalog_path=config.paths.catalog_dir / "cell_types.csv",
    )
    outputs: list[dict[str, Any]] = []
    outputs.extend(_build_overview_panels(config, obs, figure_root, source_root))
    outputs.extend(_build_umap_panels(config, obs, coordinates, figure_root, source_root))
    outputs.extend(_build_validation_panels(config, figure_root, source_root))
    outputs.extend(_build_annotation_panels(config, obs, var, figure_root, source_root))

    from PIL import Image

    figures: list[dict[str, Any]] = []
    for item in outputs:
        path = Path(item["path"])
        source = Path(item["source"])
        with Image.open(path) as image:
            pixel_dimensions = [int(image.width), int(image.height)]
            dpi = image.info.get("dpi", (config.output.figure_dpi, config.output.figure_dpi))
        figures.append(
            {
                "name": path.name,
                "path": str(path.resolve()),
                "sha256": sha256_file(path),
                "size_bytes": path.stat().st_size,
                "pixel_dimensions": pixel_dimensions,
                "dpi": [float(dpi[0]), float(dpi[1])],
                "language": "English",
                "source_data": str(source.resolve()),
                "source_data_sha256": sha256_file(source),
            }
        )
    result = {
        "schema_version": 1,
        "created_at": utc_now(),
        "plot_style": "scanpy_omicverse_plot_set_defaults",
        "umap_typography": "scanpy_default_unchanged",
        "non_umap_typography": NON_UMAP_TYPOGRAPHY,
        "base_panel_size_inches": [4.0, 4.0],
        "umap_api": "scanpy.pl.umap",
        "figure_dpi": config.output.figure_dpi,
        "scatter_rasterized": True,
        "axes_grid": False,
        "heatmap_x_tick_rotation_degrees": 45,
        "standalone_panels": True,
        "main_figure_groups": {
            "Figure 1": sorted(
                item["name"] for item in figures if item["name"].startswith("Figure_1")
            ),
            "Figure 2": sorted(
                item["name"] for item in figures if item["name"].startswith("Figure_2")
            ),
            "Figure 3": sorted(
                item["name"] for item in figures if item["name"].startswith("Figure_3")
            ),
            "Figure 4": sorted(
                item["name"] for item in figures if item["name"].startswith("Figure_4")
            ),
        },
        "figure_count": len(figures),
        "figures": figures,
        "reused": False,
    }
    write_json_atomic(manifest_path, result)
    return result
