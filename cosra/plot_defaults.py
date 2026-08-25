"""Shared Scanpy plotting defaults for compact CoSRA embedding figures.

The values mirror ``omicverse.pl.plot_set`` defaults.  CoSRA deliberately
overrides only ``dpi_save`` because the project output contract requires
600-dpi PNG files.  With Scanpy 1.12.3, ``figsize=None`` resolves to the
Scanpy default 4 x 4 inch canvas.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd


PLOT_STYLE_VERSION = 5
PLOT_STYLE_NAME = "scanpy_omicverse_plot_set_defaults"
PLOT_PANEL_SIZE_INCHES = (4.0, 4.0)


def panel_figure_size(*, columns: int = 1, rows: int = 1) -> tuple[float, float]:
    """Return a canvas made of Omicverse-aligned 4 x 4 inch panels."""

    if columns < 1 or rows < 1:
        raise ValueError("panel grid dimensions must be positive")
    return (
        PLOT_PANEL_SIZE_INCHES[0] * columns,
        PLOT_PANEL_SIZE_INCHES[1] * rows,
    )


def configure_scanpy_plotting(*, dpi_save: int) -> Any:
    """Configure Scanpy with Omicverse ``plot_set`` appearance defaults."""

    import matplotlib

    matplotlib.use("Agg", force=True)
    import scanpy as sc

    sc.set_figure_params(
        scanpy=True,
        dpi=80,
        dpi_save=dpi_save,
        frameon=True,
        vector_friendly=True,
        fontsize=14,
        figsize=None,
        color_map=None,
        facecolor="white",
        transparent=False,
        ipython_format="retina",
    )
    return sc


def embedding_adata(
    embeddings: dict[str, np.ndarray],
    obs: pd.DataFrame,
) -> Any:
    """Create an expression-free AnnData view for saved low-dimensional arrays.

    Keys may be supplied as ``pca`` or ``X_pca``; they are normalized to the
    AnnData ``X_<basis>`` convention used by Scanpy.
    """

    import anndata as ad
    from anndata import ImplicitModificationWarning

    if not embeddings:
        raise ValueError("at least one embedding is required")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=ImplicitModificationWarning)
        result = ad.AnnData(obs=obs.copy())
    for basis, coordinates in embeddings.items():
        values = np.asarray(coordinates, dtype=np.float32)
        if values.ndim != 2 or values.shape[1] < 2:
            raise ValueError(
                f"expected n_cells x >=2 coordinates for {basis}, got {values.shape}"
            )
        if len(obs) != values.shape[0]:
            raise ValueError(f"{basis} coordinates and obs are not row-aligned")
        key = str(basis) if str(basis).startswith("X_") else f"X_{basis}"
        result.obsm[key] = values
    return result


def umap_adata(coordinates: np.ndarray, obs: pd.DataFrame) -> Any:
    """Create an expression-free AnnData view for plotting a saved UMAP."""

    values = np.asarray(coordinates, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != 2:
        raise ValueError(f"expected n_cells x 2 UMAP coordinates, got {values.shape}")
    return embedding_adata({"umap": values}, obs)
