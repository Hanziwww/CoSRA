"""English, compact 600 ppi static figures with one source table per figure."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from .analysis import normalized_log1p
from .catalog import Catalog
from .config import CosraConfig
from .utils import atomic_output, sha256_file, slugify, utc_now, write_json_atomic


FIGURE_NAMES = [
    "01-qc-distributions",
    "02-retention-reasons",
    "03-doublet-diagnostics",
    "04-integration-comparison",
    "05-integration-metrics",
    "06-cluster-stability",
    "07-umap-by-sample",
    "08-biological-covariates",
    "09-cell-type-level-1",
    "10-cell-type-level-2",
    "11-cell-type-level-3",
    "12-state-and-confidence",
    "13-catalog-marker-dotplot",
    "14-de-novo-marker-heatmap",
    "15-sample-by-type-composition",
]


def _mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7,
            "axes.titlesize": 8,
            "axes.labelsize": 7,
            "legend.fontsize": 6,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "axes.linewidth": 0.6,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )
    return plt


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
    _mpl().close(fig)


def _na_figure(path: Path, title: str, reason: str, config: CosraConfig) -> None:
    plt = _mpl()
    fig, axis = plt.subplots(figsize=(3.6, 2.2))
    axis.axis("off")
    axis.text(0.5, 0.62, title, ha="center", va="center", weight="bold")
    axis.text(0.5, 0.40, "Not applicable", ha="center", va="center")
    axis.text(0.5, 0.24, reason, ha="center", va="center", color="#555555", wrap=True)
    _save_figure(fig, path, config)


def _write_source(frame: pd.DataFrame, figure_path: Path) -> Path:
    source_path = figure_path.with_name(figure_path.stem + ".source.csv.gz")
    with atomic_output(source_path) as partial:
        frame.to_csv(partial, index=False, compression="gzip", encoding="utf-8")
    return source_path


def _stable_colors(categories: list[str]) -> dict[str, str]:
    plt = _mpl()
    palette = list(plt.get_cmap("tab20").colors) + list(plt.get_cmap("Dark2").colors)
    return {category: palette[index % len(palette)] for index, category in enumerate(sorted(categories))}


def _scatter_embedding(
    adata: ad.AnnData,
    column: str,
    path: Path,
    title: str,
    config: CosraConfig,
) -> pd.DataFrame:
    if "X_umap" not in adata.obsm or column not in adata.obs:
        raise KeyError(f"missing UMAP or {column}")
    embedding = np.asarray(adata.obsm["X_umap"])
    values = adata.obs[column].astype(str).to_numpy()
    categories = sorted(np.unique(values))
    colors = _stable_colors(categories)
    plt = _mpl()
    fig, axis = plt.subplots(figsize=(5.2, 4.0))
    order = np.argsort(values, kind="stable")
    for category in categories:
        mask = values[order] == category
        indexes = order[mask]
        axis.scatter(
            embedding[indexes, 0],
            embedding[indexes, 1],
            s=max(0.4, min(4.0, 15000 / max(len(values), 1))),
            c=[colors[category]],
            label=category,
            linewidths=0,
            alpha=0.75,
            rasterized=True,
        )
    axis.set_title(title)
    axis.set_xlabel("UMAP 1")
    axis.set_ylabel("UMAP 2")
    axis.set_xticks([])
    axis.set_yticks([])
    if len(categories) <= 24:
        axis.legend(frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left", markerscale=2)
    _save_figure(fig, path, config)
    return pd.DataFrame({"cell_id": adata.obs_names, "umap_1": embedding[:, 0], "umap_2": embedding[:, 1], column: values})


def _embedding_source(adata: ad.AnnData, column: str) -> pd.DataFrame:
    if "X_umap" not in adata.obsm or column not in adata.obs:
        return pd.DataFrame()
    embedding = np.asarray(adata.obsm["X_umap"])
    return pd.DataFrame(
        {
            "cell_id": adata.obs_names.astype(str),
            "umap_1": embedding[:, 0],
            "umap_2": embedding[:, 1],
            column: adata.obs[column].astype(str).to_numpy(),
        }
    )


def render_qc_distributions(
    qc_frame: pd.DataFrame,
    path: Path,
    config: CosraConfig,
) -> None:
    """Render an identifiable per-sample QC panel without inter-axis label overlap."""
    plt = _mpl()
    samples = sorted(qc_frame["sample_id"].astype(str).unique())
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(7.2, 3.4),
        layout="constrained",
    )
    for axis, column, title, ylabel in zip(
        axes,
        ["n_genes_unique", "total_counts_unique", "mt_fraction"],
        ["Detected genes", "Unique UMI", "Mitochondrial fraction"],
        ["Genes", "UMIs", "Fraction"],
        strict=True,
    ):
        axis.boxplot(
            [
                qc_frame.loc[qc_frame["sample_id"].astype(str) == sample, column]
                for sample in samples
            ],
            showfliers=False,
            tick_labels=samples,
        )
        axis.set_title(title)
        axis.set_ylabel(ylabel)
        axis.tick_params(axis="x", rotation=90, labelsize=4)
    fig.suptitle("Per-sample QC distributions")
    _save_figure(fig, path, config)


def render_global_audit_figures(config: CosraConfig) -> dict[str, Any]:
    audit_dir = config.paths.output_dir / "audit"
    source_audit = pd.read_csv(audit_dir / "source_audit.csv", keep_default_na=False)
    numeric = pd.read_csv(config.paths.obs_profile / "obs_numeric_summary.csv", low_memory=False)
    files = pd.read_csv(config.paths.obs_profile / "obs_file_summary.csv", low_memory=False)
    out = config.paths.output_dir / "figures" / "global"
    out.mkdir(parents=True, exist_ok=True)
    manifest = []
    plt = _mpl()

    # 1. Cell counts by sample.
    frame = source_audit[["srx_accession", "obs_count", "source_category"]].sort_values("obs_count", ascending=False)
    fig, axis = plt.subplots(figsize=(7.2, 3.6))
    axis.plot(np.arange(len(frame)), frame["obs_count"], color="#2A6F97", linewidth=0.8)
    axis.fill_between(np.arange(len(frame)), frame["obs_count"], color="#61A5C2", alpha=0.35)
    axis.set_yscale("log")
    axis.set_title("Cells per sample across 141 source files")
    axis.set_xlabel("Samples ranked by cell count")
    axis.set_ylabel("Cells (log scale)")
    path = out / "01-source-cell-counts.png"
    _save_figure(fig, path, config)
    manifest.append({"figure": path.name, "source": _write_source(frame, path).name, "status": "complete"})

    # 2. Source categories.
    frame = source_audit.groupby(["organism", "source_category"], observed=True).size().reset_index(name="samples")
    pivot = frame.pivot(index="source_category", columns="organism", values="samples").fillna(0)
    fig, axis = plt.subplots(figsize=(6.0, 3.8))
    pivot.plot(kind="barh", stacked=True, ax=axis, color=["#2A6F97", "#E76F51"][: len(pivot.columns)])
    axis.set_title("Sample sources by organism and material")
    axis.set_xlabel("Samples")
    axis.set_ylabel("Source category")
    axis.legend(title="Organism", frameon=False)
    path = out / "02-source-composition.png"
    _save_figure(fig, path, config)
    manifest.append({"figure": path.name, "source": _write_source(frame, path).name, "status": "complete"})

    # 3. Six obs numeric medians.
    columns = sorted(numeric["column"].unique())
    display_names = {
        "gene_count_Unique": "Genes\nunique reads",
        "gene_count_UniqueAndMult-EM": "Genes\nunique + multimappers (EM)",
        "gene_count_UniqueAndMult-Uniform": "Genes\nunique + multimappers (uniform)",
        "umi_count_Unique": "UMIs\nunique reads",
        "umi_count_UniqueAndMult-EM": "UMIs\nunique + multimappers (EM)",
        "umi_count_UniqueAndMult-Uniform": "UMIs\nunique + multimappers (uniform)",
    }
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.0), constrained_layout=True)
    for axis, column in zip(axes.flat, columns, strict=False):
        values = numeric.loc[numeric["column"] == column, "median"].dropna().astype(float)
        axis.hist(np.log10(values + 1), bins=24, color="#2A9D8F", edgecolor="none")
        axis.set_title(display_names.get(column, column.replace("_", " ")), pad=5)
        axis.set_xlabel("log10(sample median + 1)")
    for row in range(2):
        axes[row, 0].set_ylabel("Samples")
    for axis in axes.flat[len(columns) :]:
        axis.axis("off")
    fig.suptitle("Per-sample medians for six source obs metrics")
    path = out / "03-obs-numeric-distributions.png"
    _save_figure(fig, path, config)
    manifest.append({"figure": path.name, "source": _write_source(numeric, path).name, "status": "complete"})

    # 4. Source annotation coverage.
    nonmissing_column = next(
        (name for name in ("cell_type_nonmissing_cells", "cell_type_nonmissing") if name in files.columns),
        None,
    )
    if nonmissing_column is None:
        raise ValueError("obs file summary lacks a source cell-type nonmissing-count column")
    frame = files[["srx_accession", "h5ad_n_obs", nonmissing_column, "cell_type_annotation_rate"]].copy()
    frame = frame.rename(columns={"h5ad_n_obs": "n_obs", nonmissing_column: "cell_type_nonmissing"})
    frame = frame.sort_values("cell_type_annotation_rate", ascending=False).reset_index(drop=True)
    frame["source_annotation_rank"] = np.arange(1, len(frame) + 1)
    coverage_percent = frame["cell_type_annotation_rate"].astype(float) * 100
    files_with_labels = int((coverage_percent > 0).sum())
    fully_annotated = int((coverage_percent >= 99.999).sum())
    fig, axis = plt.subplots(figsize=(7.2, 3.2))
    axis.bar(np.arange(len(frame)), coverage_percent, color="#6C757D", width=1)
    axis.set_title("Source cell-type annotation coverage (audit only)")
    axis.set_xlabel("Samples ranked by source annotation coverage")
    axis.set_ylabel("Annotated source cells (%)")
    axis.set_ylim(0, 100)
    axis.text(
        0.98,
        0.94,
        f"Files with source labels: {files_with_labels}/{len(frame)}\nFully annotated: {fully_annotated}/{len(frame)}",
        transform=axis.transAxes,
        ha="right",
        va="top",
        color="#333333",
    )
    path = out / "04-source-annotation-coverage.png"
    _save_figure(fig, path, config)
    manifest.append({"figure": path.name, "source": _write_source(frame, path).name, "status": "complete"})

    # 5. V1 decisions.
    frame = source_audit.groupby(["v1_status", "v1_reason"], observed=True).size().reset_index(name="samples")
    totals = frame.groupby("v1_status", observed=True)["samples"].sum().sort_values(ascending=False)
    fig, axis = plt.subplots(figsize=(4.8, 3.2))
    axis.bar(totals.index, totals.values, color="#457B9D")
    axis.set_title("CoSRA v1 source-audit decisions")
    axis.set_xlabel("Decision")
    axis.set_ylabel("Samples")
    axis.tick_params(axis="x", rotation=20)
    path = out / "05-v1-inclusion-status.png"
    _save_figure(fig, path, config)
    manifest.append({"figure": path.name, "source": _write_source(frame, path).name, "status": "complete"})

    report = {
        "schema_version": 1,
        "created_at": utc_now(),
        "figure_dpi": config.output.figure_dpi,
        "language": "English",
        "n_figures": len(manifest),
        "figures": manifest,
    }
    write_json_atomic(out / "figure_manifest.json", report)
    return report


def render_cohort_figures(
    adata: ad.AnnData,
    catalog: Catalog,
    config: CosraConfig,
    cohort_id: str,
    cache_dir: Path,
    output_dir: Path,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    plt = _mpl()

    def finish(name: str, frame: pd.DataFrame | None, builder: Callable[[Path], None], reason: str = "") -> None:
        path = output_dir / f"{name}.png"
        try:
            if frame is None or frame.empty:
                _na_figure(path, name.replace("-", " ").title(), reason or "Required data are unavailable.", config)
                source = _write_source(
                    pd.DataFrame(
                        [{"status": "not_applicable", "reason": reason or "Required data are unavailable."}]
                    ),
                    path,
                )
                entries.append({"figure": path.name, "source": source.name, "status": "not_applicable", "reason": reason})
            else:
                builder(path)
                source = _write_source(frame, path)
                entries.append({"figure": path.name, "source": source.name, "status": "complete"})
        except Exception as exc:
            _na_figure(path, name.replace("-", " ").title(), f"Plot failed: {type(exc).__name__}: {exc}", config)
            source = _write_source(
                pd.DataFrame([{"status": "plot_failed", "reason": f"{type(exc).__name__}: {exc}"}]),
                path,
            )
            entries.append({"figure": path.name, "source": source.name, "status": "not_applicable", "reason": str(exc)})

    # 1 QC distributions.
    qc_frame = adata.obs[["sample_id", "n_genes_unique", "total_counts_unique", "mt_fraction"]].copy()
    def qc_plot(path: Path) -> None:
        render_qc_distributions(qc_frame, path, config)
    finish(FIGURE_NAMES[0], qc_frame, qc_plot)

    # 2 retention reasons.
    reason_cols = ["sample_id", "hard_pass", "adaptive_fail", "qc_pass"]
    qc_tables = []
    for qc_path in sorted((cache_dir / "qc").glob("*.qc.parquet")):
        qc_tables.append(pd.read_parquet(qc_path, columns=reason_cols))
    all_qc = pd.concat(qc_tables, ignore_index=True) if qc_tables else pd.DataFrame(columns=reason_cols)
    retention = all_qc.groupby("sample_id", observed=True)[reason_cols[1:]].agg(["count", "sum"])
    retention.columns = ["_".join(column) for column in retention.columns]
    retention = retention.reset_index()
    def retention_plot(path: Path) -> None:
        frame = retention.set_index("sample_id")
        passed = frame["qc_pass_sum"]
        adaptive = frame["adaptive_fail_sum"]
        hard = frame["hard_pass_count"] - frame["hard_pass_sum"]
        fig, axis = plt.subplots(figsize=(6.2, 3.2))
        axis.bar(frame.index, passed, label="QC pass", color="#2A9D8F")
        axis.bar(frame.index, adaptive, bottom=passed, label="Adaptive fail", color="#E9C46A")
        axis.bar(frame.index, hard, bottom=passed + adaptive, label="Hard-floor fail", color="#E76F51")
        axis.set_title("Cell retention by sample")
        axis.set_xlabel("Sample")
        axis.set_ylabel("Cells")
        axis.tick_params(axis="x", rotation=90)
        axis.legend(frameon=False)
        _save_figure(fig, path, config)
    finish(FIGURE_NAMES[1], retention, retention_plot)

    # 3 doublets.
    doublet = adata.obs[["sample_id", "scrublet_score", "scrublet_predicted", "doublet_confirmed", "high_complexity"]].copy()
    def doublet_plot(path: Path) -> None:
        fig, axis = plt.subplots(figsize=(5.4, 3.4))
        finite = np.isfinite(doublet["scrublet_score"])
        axis.hist(doublet.loc[finite & ~doublet["scrublet_predicted"], "scrublet_score"], bins=30, alpha=0.7, label="Not predicted", color="#457B9D")
        axis.hist(doublet.loc[finite & doublet["scrublet_predicted"], "scrublet_score"], bins=30, alpha=0.7, label="Predicted", color="#E76F51")
        axis.set_title("Scrublet diagnostics")
        axis.set_xlabel("Doublet score")
        axis.set_ylabel("Cells")
        axis.legend(frameon=False)
        _save_figure(fig, path, config)
    finish(FIGURE_NAMES[2], doublet.loc[np.isfinite(doublet["scrublet_score"])], doublet_plot, "Scrublet scores unavailable.")

    # 4 embeddings.
    reps = [key for key in ["X_pca", "X_scVI_seed0", "X_harmony"] if key in adata.obsm]
    integration_frame = pd.DataFrame({"cell_id": adata.obs_names.astype(str)}) if reps else pd.DataFrame()
    for rep in reps:
        values = np.asarray(adata.obsm[rep])[:, :2]
        integration_frame[f"{rep}_1"] = values[:, 0]
        integration_frame[f"{rep}_2"] = values[:, 1]
    if reps:
        integration_frame["sample_id"] = adata.obs["sample_id"].astype(str).to_numpy()
    def integration_plot(path: Path) -> None:
        fig, axes = plt.subplots(1, len(reps), figsize=(min(7.2, 2.5 * len(reps)), 2.7), squeeze=False)
        colors = pd.Categorical(adata.obs["sample_id"]).codes
        for axis, rep in zip(axes.flat, reps, strict=True):
            values = np.asarray(adata.obsm[rep])[:, :2]
            axis.scatter(values[:, 0], values[:, 1], c=colors, cmap="tab20", s=1, linewidths=0, rasterized=True)
            axis.set_title(rep.replace("X_", ""))
            axis.set_xticks([])
            axis.set_yticks([])
        fig.suptitle("Candidate embedding comparison")
        _save_figure(fig, path, config)
    finish(FIGURE_NAMES[3], integration_frame, integration_plot, "No candidate embeddings available.")

    # 5 integration metrics.
    integration_path = cache_dir / "integration_evidence.json"
    integration_evidence = json.loads(integration_path.read_text(encoding="utf-8")) if integration_path.exists() else {}
    metric_rows = []
    for candidate, values in integration_evidence.get("candidates", {}).items():
        if "batch_composite" in values:
            metric_rows.extend(
                [
                    {"candidate": candidate, "metric": "Batch composite", "value": values["batch_composite"]},
                    {"candidate": candidate, "metric": "Biology composite", "value": values["biology_composite"]},
                ]
            )
    metric_frame = pd.DataFrame(metric_rows)
    def integration_metric_plot(path: Path) -> None:
        pivot = metric_frame.pivot(index="candidate", columns="metric", values="value")
        fig, axis = plt.subplots(figsize=(4.8, 3.2))
        pivot.plot(kind="bar", ax=axis, color=["#2A9D8F", "#457B9D"])
        axis.set_title("Integration gate metrics")
        axis.set_xlabel("Candidate")
        axis.set_ylabel("Composite score")
        axis.set_ylim(0, 1)
        axis.legend(frameon=False)
        _save_figure(fig, path, config)
    finish(FIGURE_NAMES[4], metric_frame, integration_metric_plot, "Integration metrics unavailable.")

    # 6 clustering stability.
    clustering_path = cache_dir / "clustering_evidence.json"
    clustering_evidence = json.loads(clustering_path.read_text(encoding="utf-8")) if clustering_path.exists() else {}
    stability = pd.DataFrame(clustering_evidence.get("resolutions", []))
    def stability_plot(path: Path) -> None:
        fig, axis = plt.subplots(figsize=(4.8, 3.2))
        axis.plot(stability["resolution"], stability["median_pairwise_ari"], marker="o", label="Median ARI", color="#457B9D")
        axis.plot(stability["resolution"], stability["median_cluster_jaccard"], marker="s", label="Median Jaccard", color="#2A9D8F")
        axis.axhline(config.clustering.median_seed_ari_min, color="#6C757D", linewidth=0.7, linestyle="--")
        axis.set_title("Leiden stability across seeds")
        axis.set_xlabel("Resolution")
        axis.set_ylabel("Stability")
        axis.set_ylim(0, 1.02)
        axis.legend(frameon=False)
        _save_figure(fig, path, config)
    finish(FIGURE_NAMES[5], stability, stability_plot, "Clustering evidence unavailable.")

    # 7-12 UMAP category views.
    for index, column, title in [
        (6, "sample_id", "UMAP by sample"),
        (8, "cell_type_level_1", "Cell type level 1"),
        (9, "cell_type_level_2", "Cell type level 2"),
        (10, "cell_type_level_3", "Cell type level 3"),
    ]:
        frame = _embedding_source(adata, column)
        finish(
            FIGURE_NAMES[index],
            frame,
            lambda path, column=column, title=title: _scatter_embedding(adata, column, path, title, config),
            f"{column} or UMAP unavailable.",
        )

    # 8 biological covariates: age on UMAP.
    bio_column = next((column for column in ["age", "condition", "genotype"] if column in adata.obs and adata.obs[column].astype(str).ne("").any()), None)
    bio_frame = _embedding_source(adata, bio_column) if bio_column else pd.DataFrame()
    finish(
        FIGURE_NAMES[7],
        bio_frame,
        lambda path: _scatter_embedding(adata, bio_column, path, f"UMAP by {bio_column}", config),
        "No populated biological covariate or UMAP.",
    )

    state_column = None
    if "cell_state" in adata.obs or "annotation_confidence" in adata.obs:
        state = adata.obs.get("cell_state", pd.Series("not_assigned", index=adata.obs_names)).astype(str)
        confidence = adata.obs.get(
            "annotation_confidence", pd.Series("not_assigned", index=adata.obs_names)
        ).astype(str)
        state_column = "state_confidence"
        adata.obs[state_column] = state + " | " + confidence
    state_frame = _embedding_source(adata, state_column) if state_column else pd.DataFrame()
    finish(
        FIGURE_NAMES[11],
        state_frame,
        lambda path: _scatter_embedding(adata, state_column, path, "Cell state and confidence", config),
        "Annotation state unavailable.",
    )

    # 13 catalog marker dotplot.
    marker_symbols = catalog.marker_evidence.loc[
        (catalog.marker_evidence["direction"] == "positive")
        & (catalog.marker_evidence["cosra_id"].isin(adata.obs.get("cosra_cell_type_id", pd.Series(dtype=str)).astype(str).unique())),
        "gene_symbol",
    ].drop_duplicates().head(36).tolist()
    marker_indices = {symbol: int(np.flatnonzero(adata.var["gene_symbol"].astype(str).to_numpy() == symbol)[0]) for symbol in marker_symbols if (adata.var["gene_symbol"].astype(str) == symbol).sum() == 1}
    dot_rows = []
    if marker_indices and "cell_type" in adata.obs:
        log = normalized_log1p(adata.X, config.preprocessing.target_sum)
        for cell_type in sorted(adata.obs["cell_type"].astype(str).unique()):
            mask = adata.obs["cell_type"].astype(str).to_numpy() == cell_type
            for symbol, gene_index in marker_indices.items():
                dot_rows.append({"cell_type": cell_type, "gene_symbol": symbol, "mean_log1p": float(log[mask, gene_index].mean()), "detected_fraction": float((log[mask, gene_index] > 0).mean())})
    dot = pd.DataFrame(dot_rows)
    def dotplot(path: Path) -> None:
        types = sorted(dot["cell_type"].unique())
        genes = list(dict.fromkeys(dot["gene_symbol"]))
        fig, axis = plt.subplots(figsize=(7.2, max(2.8, 0.18 * len(types) + 1.2)))
        for _, row in dot.iterrows():
            axis.scatter(genes.index(row["gene_symbol"]), types.index(row["cell_type"]), s=5 + 40 * row["detected_fraction"], c=row["mean_log1p"], cmap="viridis", vmin=dot["mean_log1p"].min(), vmax=dot["mean_log1p"].max(), rasterized=True)
        axis.set_xticks(range(len(genes)), genes, rotation=90)
        axis.set_yticks(range(len(types)), types)
        axis.set_title("Catalog marker expression")
        axis.set_xlabel("Marker gene")
        axis.set_ylabel("Cell type")
        _save_figure(fig, path, config)
    finish(FIGURE_NAMES[12], dot, dotplot, "Catalog-matched annotated types unavailable.")

    # 14 de novo marker heatmap from cell marker table.
    marker_path = cache_dir / "markers_cell_level.parquet"
    marker_table = pd.read_parquet(marker_path) if marker_path.exists() else pd.DataFrame()
    chosen = marker_table.loc[(marker_table.get("comparison") == "one_vs_rest") & (marker_table.get("passes_marker_filter") == True)].groupby("cluster", observed=True).head(3) if not marker_table.empty else pd.DataFrame()
    heat_rows = []
    if not chosen.empty:
        genes = chosen["gene_id"].drop_duplicates().tolist()
        gene_index = {gene: adata.var_names.get_loc(gene) for gene in genes}
        log = normalized_log1p(adata.X, config.preprocessing.target_sum)
        for cluster in sorted(adata.obs["cluster"].astype(str).unique()):
            mask = adata.obs["cluster"].astype(str).to_numpy() == cluster
            for gene in genes:
                heat_rows.append({"cluster": cluster, "gene_id": gene, "gene_symbol": adata.var.at[gene, "gene_symbol"], "mean_log1p": float(log[mask, gene_index[gene]].mean())})
    heat = pd.DataFrame(heat_rows)
    def heatmap(path: Path) -> None:
        pivot = heat.pivot(index="cluster", columns="gene_symbol", values="mean_log1p")
        fig, axis = plt.subplots(figsize=(7.2, max(2.8, 0.22 * len(pivot) + 1.2)))
        image = axis.imshow(pivot.to_numpy(), aspect="auto", cmap="magma")
        axis.set_xticks(range(len(pivot.columns)), pivot.columns, rotation=90)
        axis.set_yticks(range(len(pivot.index)), pivot.index)
        axis.set_title("De novo cluster markers")
        axis.set_xlabel("Marker gene")
        axis.set_ylabel("Cluster")
        fig.colorbar(image, ax=axis, label="Mean log1p expression", fraction=0.03)
        _save_figure(fig, path, config)
    finish(FIGURE_NAMES[13], heat, heatmap, "Filtered de novo markers unavailable.")

    # 15 sample by type composition.
    composition = adata.obs.groupby(["sample_id", "cell_type"], observed=True).size().reset_index(name="cells") if "cell_type" in adata.obs else pd.DataFrame()
    if not composition.empty:
        composition["fraction_within_sample"] = composition["cells"] / composition.groupby("sample_id")["cells"].transform("sum")
    def composition_plot(path: Path) -> None:
        pivot = composition.pivot(index="sample_id", columns="cell_type", values="fraction_within_sample").fillna(0)
        fig, axis = plt.subplots(figsize=(7.2, max(2.8, 0.24 * len(pivot) + 1.2)))
        image = axis.imshow(pivot.to_numpy(), aspect="auto", cmap="Blues", vmin=0, vmax=max(0.01, pivot.to_numpy().max()))
        axis.set_xticks(range(len(pivot.columns)), pivot.columns, rotation=90)
        axis.set_yticks(range(len(pivot.index)), pivot.index)
        axis.set_title("Sample-by-cell-type composition")
        axis.set_xlabel("Cell type")
        axis.set_ylabel("Sample")
        fig.colorbar(image, ax=axis, label="Fraction within sample", fraction=0.03)
        _save_figure(fig, path, config)
    finish(FIGURE_NAMES[14], composition, composition_plot, "Final cell-type annotations unavailable.")

    if len(entries) != len(FIGURE_NAMES):
        raise RuntimeError(f"expected {len(FIGURE_NAMES)} figures, produced {len(entries)}")
    report = {
        "schema_version": 1,
        "created_at": utc_now(),
        "cohort_id": cohort_id,
        "figure_dpi": config.output.figure_dpi,
        "language": "English",
        "n_figures": len(entries),
        "figures": entries,
    }
    write_json_atomic(output_dir / "figure_manifest.json", report)
    return report


FORMAL_CELL_INDEX_COLUMNS = [
    "sample_id",
    "source_cell_id",
    "cluster_original",
    "cluster",
    "cosra_cell_type_id",
    "cell_type_level_1",
    "cell_type_level_2",
    "cell_type_level_3",
    "cell_type",
    "annotation_resolution",
    "annotation_confidence",
    "annotation_method",
    "annotation_marker_method",
    "catalog_version",
    "repair_decision_hash",
]


def refresh_committed_cell_indexes(config: CosraConfig) -> list[Path]:
    """Rebuild lightweight cell indexes from formally committed H5AD obs.

    This never loads ``X``.  It prevents a pre-repair cell-index sidecar from
    silently carrying obsolete clusters, labels, or catalog versions into the
    cross-cohort summary.
    """

    cohort_root = config.paths.output_dir / "cohorts"
    repair_root = config.paths.output_dir / "repair"
    refreshed: list[Path] = []
    for repair_dir in sorted(path for path in repair_root.glob("*") if path.is_dir()):
        repair_manifest_path = repair_dir / "repair_manifest.json"
        if not repair_manifest_path.exists():
            continue
        repair_manifest = json.loads(repair_manifest_path.read_text(encoding="utf-8"))
        if repair_manifest.get("status") != "committed":
            continue
        cohort_id = str(repair_manifest["cohort_id"])
        cohort_dir = cohort_root / cohort_id
        h5ad_candidates = sorted(cohort_dir.glob("*.annotated.h5ad"))
        manifest_candidates = sorted(cohort_dir.glob("*.manifest.json"))
        if len(h5ad_candidates) != 1 or len(manifest_candidates) != 1:
            raise ValueError(f"expected one formal H5AD and manifest for {cohort_id}")
        h5ad_path = h5ad_candidates[0]
        backed = ad.read_h5ad(h5ad_path, backed="r")
        try:
            missing = [column for column in FORMAL_CELL_INDEX_COLUMNS if column not in backed.obs]
            if missing:
                raise ValueError(f"formal H5AD {cohort_id} lacks cell-index fields: {missing}")
            frame = backed.obs[FORMAL_CELL_INDEX_COLUMNS].copy()
            frame.insert(0, "cell_id", backed.obs_names.astype(str))
        finally:
            backed.file.close()
        target = cohort_dir / f"{cohort_id}.cell_index.csv.gz"
        with atomic_output(target) as partial:
            frame.to_csv(partial, index=False, compression="gzip", encoding="utf-8")
        cohort_manifest_path = manifest_candidates[0]
        cohort_manifest = json.loads(cohort_manifest_path.read_text(encoding="utf-8"))
        cohort_manifest["cell_index_path"] = str(target.resolve())
        cohort_manifest["cell_index_sha256"] = sha256_file(target)
        cohort_manifest["cell_index_size_bytes"] = target.stat().st_size
        cohort_manifest["cell_index_catalog_version"] = str(frame["catalog_version"].iloc[0])
        cohort_manifest["updated_at"] = utc_now()
        write_json_atomic(cohort_manifest_path, cohort_manifest)
        refreshed.append(target)
    return refreshed


def build_cross_cohort_summary(config: CosraConfig) -> dict[str, Any]:
    cohort_root = config.paths.output_dir / "cohorts"
    refreshed = refresh_committed_cell_indexes(config)
    files = refreshed or (
        sorted(cohort_root.glob("*/*.cell_index.csv.gz")) if cohort_root.exists() else []
    )
    frames = []
    for path in files:
        frame = pd.read_csv(path, compression="gzip", keep_default_na=False)
        frame["cohort_id"] = path.parent.name
        frames.append(frame)
    output = config.paths.output_dir / "summary"
    output.mkdir(parents=True, exist_ok=True)
    if not frames:
        report = {"created_at": utc_now(), "n_cohorts": 0, "n_cells": 0}
        write_json_atomic(output / "cross_cohort_manifest.json", report)
        return report
    cells = pd.concat(frames, ignore_index=True)
    source_path = config.paths.output_dir / "audit" / "source_audit.csv"
    source = pd.read_csv(
        source_path,
        usecols=[
            "srx_accession",
            "condition_role",
            "target_enriched",
            "abundance_eligible",
        ],
        keep_default_na=False,
    ).rename(columns={"srx_accession": "sample_id"})
    if source["sample_id"].duplicated().any():
        raise ValueError("source audit contains duplicate sample identifiers")
    for column in ("target_enriched", "abundance_eligible"):
        normalized = source[column].astype(str).str.strip().str.lower().map(
            {"true": True, "false": False}
        )
        if normalized.isna().any():
            raise ValueError(f"source audit contains invalid {column} values")
        source[column] = normalized.astype(bool)
    cells = cells.merge(source, on="sample_id", how="left", validate="many_to_one")
    if cells[["condition_role", "target_enriched", "abundance_eligible"]].isna().any().any():
        missing = sorted(
            cells.loc[cells["abundance_eligible"].isna(), "sample_id"].astype(str).unique()
        )
        raise ValueError(f"cross-cohort cells lack source-audit metadata: {missing}")
    group_columns = [
        "cohort_id",
        "sample_id",
        "condition_role",
        "target_enriched",
        "abundance_eligible",
        "cosra_cell_type_id",
        "cell_type",
    ]
    counts = cells.groupby(group_columns, observed=True).size().reset_index(name="cells")
    counts["fraction_within_sample"] = counts["cells"] / counts.groupby(
        ["cohort_id", "sample_id"]
    )["cells"].transform("sum")
    with atomic_output(output / "cross_cohort_cell_type_counts.csv.gz") as partial:
        counts.to_csv(partial, index=False, compression="gzip")
    abundance_counts = counts.loc[counts["abundance_eligible"]].copy()
    with atomic_output(
        output / "cross_cohort_abundance_eligible_cell_type_counts.csv.gz"
    ) as partial:
        abundance_counts.to_csv(partial, index=False, compression="gzip")
    sample_metadata = cells[
        ["sample_id", "target_enriched", "abundance_eligible"]
    ].drop_duplicates()
    report = {
        "schema_version": 1,
        "created_at": utc_now(),
        "n_cohorts": int(cells["cohort_id"].nunique()),
        "n_cells": int(len(cells)),
        "n_samples": int(cells["sample_id"].nunique()),
        "n_cell_types": int(cells["cell_type"].nunique()),
        "n_target_enriched_samples": int(sample_metadata["target_enriched"].sum()),
        "n_abundance_eligible_samples": int(sample_metadata["abundance_eligible"].sum()),
        "n_abundance_ineligible_samples": int((~sample_metadata["abundance_eligible"]).sum()),
        "n_abundance_eligible_cells": int(cells["abundance_eligible"].sum()),
        "n_abundance_ineligible_cells": int((~cells["abundance_eligible"]).sum()),
        "catalog_versions": sorted(cells["catalog_version"].astype(str).unique()),
        "all_counts_artifact": "cross_cohort_cell_type_counts.csv.gz",
        "abundance_eligible_artifact": (
            "cross_cohort_abundance_eligible_cell_type_counts.csv.gz"
        ),
    }
    write_json_atomic(output / "cross_cohort_manifest.json", report)
    return report
