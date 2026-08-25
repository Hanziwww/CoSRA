from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def test_omicverse_aligned_scanpy_defaults_and_expression_free_umap() -> None:
    pytest.importorskip("scanpy")
    import matplotlib.pyplot as plt

    from cosra.plot_defaults import (
        PLOT_PANEL_SIZE_INCHES,
        configure_scanpy_plotting,
        embedding_adata,
        panel_figure_size,
        umap_adata,
    )

    sc = configure_scanpy_plotting(dpi_save=600)
    assert tuple(plt.rcParams["figure.figsize"]) == (4.0, 4.0)
    assert PLOT_PANEL_SIZE_INCHES == (4.0, 4.0)
    assert panel_figure_size() == (4.0, 4.0)
    assert panel_figure_size(columns=3) == (12.0, 4.0)
    assert plt.rcParams["font.size"] == 14.0

    coordinates = np.asarray([[0, 0], [1, 0], [0, 1]], dtype=np.float32)
    obs = pd.DataFrame(
        {"group": pd.Categorical(["a", "b", "a"])},
        index=["c1", "c2", "c3"],
    )
    adata = umap_adata(coordinates, obs)
    assert adata.shape == (3, 0)
    np.testing.assert_array_equal(adata.obsm["X_umap"], coordinates)

    embeddings = embedding_adata(
        {
            "pca": coordinates,
            "X_scvi": coordinates + 1,
        },
        obs,
    )
    assert set(embeddings.obsm) == {"X_pca", "X_scvi"}
    np.testing.assert_array_equal(embeddings.obsm["X_scvi"], coordinates + 1)

    fig = sc.pl.umap(
        adata,
        color="group",
        title="Test UMAP",
        show=False,
        return_fig=True,
    )
    assert tuple(fig.get_size_inches()) == (4.0, 4.0)
    plt.close(fig)


def test_panel_figure_size_rejects_nonpositive_grids() -> None:
    from cosra.plot_defaults import panel_figure_size

    with pytest.raises(ValueError, match="positive"):
        panel_figure_size(columns=0)


def test_atlas_heatmap_x_ticks_are_anchored_at_45_degrees() -> None:
    import matplotlib.pyplot as plt

    from cosra.atlas_figures import _style_heatmap_x_ticks

    fig, ax = plt.subplots()
    ax.set_xticks([0.5, 1.5], labels=["Long label A", "Long label B"])
    _style_heatmap_x_ticks(ax, labelsize=6)

    for label in ax.get_xticklabels():
        assert label.get_rotation() == 45
        assert label.get_horizontalalignment() == "right"
        assert label.get_rotation_mode() == "anchor"
        assert label.get_fontsize() == 6
    plt.close(fig)


def test_umap_adata_rejects_misaligned_inputs() -> None:
    pytest.importorskip("anndata")
    from cosra.plot_defaults import umap_adata

    with pytest.raises(ValueError, match="not row-aligned"):
        umap_adata(
            np.zeros((2, 2), dtype=np.float32),
            pd.DataFrame(index=["only_one"]),
        )
