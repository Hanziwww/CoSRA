from pathlib import Path

from PIL import Image


def _write_panel(path: Path, color: str, size: tuple[int, int]) -> None:
    Image.new("RGB", size, color).save(path, format="PNG", dpi=(600, 600))


def test_saved_panel_compositor_uses_fixed_slots_and_preserves_sources(tmp_path: Path) -> None:
    from cosra.publication_composite import SLOT_GAP_PIXELS, compose_saved_panels
    from cosra.utils import sha256_file

    panel_root = tmp_path / "panels"
    panel_root.mkdir()
    _write_panel(panel_root / "a.png", "red", (300, 200))
    _write_panel(panel_root / "b.png", "blue", (200, 300))
    source_hashes = {
        name: sha256_file(panel_root / name) for name in ["a.png", "b.png"]
    }

    output = tmp_path / "composite.png"
    result = compose_saved_panels(
        panel_root,
        output,
        [("a", "a.png"), ("b", "b.png")],
        columns=2,
        slot_size=(400, 300),
    )

    assert result["pixel_dimensions"] == [800 + SLOT_GAP_PIXELS, 300]
    assert result["columns"] == 2
    assert result["rows"] == 1
    assert [item["source_sha256"] for item in result["panels"]] == [
        source_hashes["a.png"],
        source_hashes["b.png"],
    ]
    assert source_hashes == {
        name: sha256_file(panel_root / name) for name in ["a.png", "b.png"]
    }
    with Image.open(output) as image:
        assert image.size == (800 + SLOT_GAP_PIXELS, 300)
        assert all(abs(float(value) - 600.0) < 1.0 for value in image.info["dpi"])


def test_packed_row_compositor_centers_panorama_without_inserting_internal_space(
    tmp_path: Path,
) -> None:
    from cosra.publication_composite import (
        PACKED_PANEL_IMAGE_MARGIN_PIXELS,
        compose_saved_panels_rows,
    )
    from cosra.utils import sha256_file

    panel_root = tmp_path / "panels"
    panel_root.mkdir()
    _write_panel(panel_root / "wide.png", "red", (1200, 300))
    _write_panel(panel_root / "left.png", "blue", (500, 500))
    _write_panel(panel_root / "right.png", "green", (500, 500))
    wide_hash = sha256_file(panel_root / "wide.png")

    output = tmp_path / "adaptive.png"
    result = compose_saved_panels_rows(
        panel_root,
        output,
        [
            [("a", "wide.png")],
            [("b", "left.png"), ("c", "right.png")],
        ],
        canvas_width=1800,
    )

    wide_record = next(item for item in result["panels"] if item["filename"] == "wide.png")
    assert result["layout_mode"] == "packed_rows"
    assert result["row_count"] == 2
    assert wide_record["placed_pixel_dimensions"] == [1200, 300]
    assert wide_record["scale_factor"] == 1.0
    expected_group_width = (
        PACKED_PANEL_IMAGE_MARGIN_PIXELS[0]
        + 1200
        + PACKED_PANEL_IMAGE_MARGIN_PIXELS[2]
    )
    first_row = result["layout_rows"][0]
    assert first_row["packed_group_width_pixels"] == expected_group_width
    assert first_row["packed_group_origin_x"] == (1800 - expected_group_width) // 2
    assert wide_record["slot_pixel_dimensions"][0] == expected_group_width
    assert wide_record["source_sha256"] == wide_hash
    assert sha256_file(panel_root / "wide.png") == wide_hash
    with Image.open(output) as image:
        assert image.width == 1800
        assert all(abs(float(value) - 600.0) < 1.0 for value in image.info["dpi"])


def test_figure_2_uses_four_wide_rows() -> None:
    from cosra.publication_composite import COMPOSITE_SPECS

    spec = COMPOSITE_SPECS["Figure 2"]
    assert spec["canvas_width"] == 11000
    assert len(spec["rows"]) == 4
    assert [label for label, _ in spec["rows"][0]] == ["a", "b", "c"]
    assert [label for label, _ in spec["rows"][1]] == ["d", "e", "f"]
    assert [label for label, _ in spec["rows"][2]] == ["g"]
    assert [label for label, _ in spec["rows"][3]] == ["h", "i", "j"]


def test_publication_save_disables_axes_grids_without_other_axis_changes() -> None:
    import matplotlib.pyplot as plt

    from cosra.publication_figures import _disable_axes_grids

    fig, ax = plt.subplots()
    ax.set_title("Unchanged title")
    ax.grid(True)
    _disable_axes_grids(fig)

    assert ax.get_title() == "Unchanged title"
    assert not any(line.get_visible() for line in ax.xaxis.get_gridlines())
    assert not any(line.get_visible() for line in ax.yaxis.get_gridlines())
    plt.close(fig)


def test_non_umap_typography_uses_one_readable_hierarchy() -> None:
    import matplotlib.pyplot as plt

    from cosra.publication_figures import (
        NON_UMAP_TYPOGRAPHY,
        _standardize_non_umap_typography,
    )

    fig, ax = plt.subplots()
    ax.set_title("Oversized title", fontsize=22)
    ax.set_xlabel("X label", fontsize=18)
    ax.set_ylabel("Y label", fontsize=18)
    ax.set_xticks([0, 1], ["A", "B"])
    ax.tick_params(labelsize=4)
    ax.text(0.5, 0.5, "annotation", fontsize=3)
    ax.plot([0, 1], [0, 1], label="Series")
    legend = ax.legend(title="Legend title")

    _standardize_non_umap_typography(fig)

    assert ax.title.get_fontsize() == NON_UMAP_TYPOGRAPHY["title"]
    assert ax.xaxis.label.get_fontsize() == NON_UMAP_TYPOGRAPHY["axis_label"]
    assert ax.yaxis.label.get_fontsize() == NON_UMAP_TYPOGRAPHY["axis_label"]
    assert all(
        label.get_fontsize() == NON_UMAP_TYPOGRAPHY["tick"]
        for label in ax.get_xticklabels()
    )
    assert ax.texts[0].get_fontsize() == NON_UMAP_TYPOGRAPHY["annotation"]
    assert legend.get_texts()[0].get_fontsize() == NON_UMAP_TYPOGRAPHY["legend"]
    assert legend.get_title().get_fontsize() == NON_UMAP_TYPOGRAPHY["legend_title"]
    plt.close(fig)


def test_sample_design_resolves_age_and_distinguishes_perturbation_context() -> None:
    import pandas as pd

    from cosra.config import ROOT
    from cosra.publication_sample_design import apply_publication_sample_design

    obs = pd.DataFrame(
        {
            "sample_id": ["SRX11780892", "SRX11780895"],
            "cohort_id": ["srp332719__test", "srp332719__test"],
            "age": ["", ""],
            "age_stage": ["unknown", "unknown"],
            "condition_role": ["matched_control", "matched_control"],
            "atlas_cell_type_level_2": ["Sensory hair cell", "Sensory hair cell"],
            "atlas_cell_type_level_3": ["Immature hair cell", "Immature hair cell"],
            "atlas_cell_type_display": ["Immature hair cell", "Immature hair cell"],
            "atlas_cosra_cell_type_id": ["COSRA:0003", "COSRA:0003"],
            "atlas_annotation_level": ["L3", "L3"],
            "atlas_annotation_resolution": ["L3", "L3"],
            "atlas_annotation_confidence": ["High", "High"],
            "atlas_l3_status": ["expert_reviewed_l3", "expert_reviewed_l3"],
            "atlas_annotation_reason_code": ["marker_supported", "marker_supported"],
            "atlas_age_applicability": ["compatible", "compatible"],
        },
        index=["perturbed_cell", "control_cell"],
    )

    result, design, report = apply_publication_sample_design(
        obs,
        catalog_path=ROOT / "catalog" / "cell_types.csv",
    )

    assert set(design["curated_age_stage"]) == {"P8-P21"}
    assert result.loc["perturbed_cell", "atlas_experimental_group"] == "Perturbation"
    assert (
        result.loc["perturbed_cell", "atlas_age_applicability"]
        == "perturbation_induced_developmental_program"
    )
    assert result.loc["control_cell", "atlas_annotation_level"] == "L2"
    assert result.loc["control_cell", "atlas_pre_age_correction_l3"] == "Immature hair cell"
    assert report["age_parent_fallback_cells"] == 1
    assert report["perturbation_context_age_exception_cells"] == 1
