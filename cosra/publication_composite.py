"""Compose saved publication panels into deterministic manuscript figures.

This module never opens an H5AD or recalculates a plot.  It preserves the
standalone panel PNGs and uses either a compact fixed grid or an explicit,
layout-aware row plan.  Panoramic panels can therefore occupy a full row instead
of being squeezed into the same slot as a near-square panel.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont, ImageOps

from .config import CosraConfig
from .publication_release import publication_root
from .utils import recorded_path, atomic_output, sha256_file, utc_now, write_json_atomic


COMPOSITE_DPI = 600
SLOT_SIZE_PIXELS = (2800, 2400)
SLOT_GAP_PIXELS = 80
ADAPTIVE_CANVAS_WIDTH_PIXELS = 8560
PANEL_LABEL_MARGIN_PIXELS = 32
PANEL_IMAGE_MARGIN_PIXELS = (90, 130, 90, 70)
PACKED_ROW_GAP_PIXELS = 50
PACKED_PANEL_IMAGE_MARGIN_PIXELS = (80, 120, 30, 40)

COMPOSITE_SPECS: dict[str, dict[str, Any]] = {
    "Figure 1": {
        "filename": "Figure_1_dataset_assembly_and_scope.png",
        "canvas_width": 8560,
        "max_upscale": 1.15,
        "rows": [
            [
                ("a", "Figure_1a_dataset_assembly.png"),
                ("b", "Figure_1b_cells_by_cohort.png"),
                ("c", "Figure_1c_sample_coverage.png"),
            ],
            [
                ("d", "Figure_1d_abundance_eligibility.png"),
                ("e", "Figure_1e_cells_by_assay.png"),
                ("f", "Figure_1f_sample_design_matrix.png"),
            ],
            [
                ("g", "Figure_1g_experimental_groups.png"),
                ("h", "Figure_1h_perturbation_classes.png"),
                ("i", "Figure_1i_cohort_experimental_design.png"),
            ],
        ],
    },
    "Figure 2": {
        "filename": "Figure_2_integrated_mouse_cochlear_atlas.png",
        "canvas_width": 11000,
        "max_upscale": 1.25,
        "rows": [
            [
                ("a", "Figure_2a_umap_by_cohort.png"),
                ("b", "Figure_2b_umap_by_assay.png"),
                ("c", "Figure_2e_umap_by_l1.png"),
            ],
            [
                ("d", "Figure_2c_umap_by_l2.png"),
                ("e", "Figure_2f_umap_by_age_stage.png"),
                ("f", "Figure_2g_umap_by_confidence.png"),
            ],
            [("g", "Figure_2d_umap_by_fine_type.png")],
            [
                ("h", "Figure_2h_l1_by_assay.png"),
                ("i", "Figure_2i_umap_by_experimental_group.png"),
                ("j", "Figure_2j_umap_by_perturbation_class.png"),
            ],
        ],
    },
    "Figure 3": {
        "filename": "Figure_3_technical_validation.png",
        "canvas_width": 8560,
        "max_upscale": 1.10,
        "rows": [
            [
                ("a", "Figure_3a_sample_qc_retention.png"),
                ("b", "Figure_3b_integration_metrics.png"),
                ("c", "Figure_3c_cross_cohort_confusion.png"),
            ],
            [
                ("d", "Figure_3d_graph_stability.png"),
                ("e", "Figure_3e_cross_cohort_recall.png"),
                ("f", "Figure_3f_cross_validation_folds.png"),
            ],
        ],
    },
    "Figure 4": {
        "filename": "Figure_4_hierarchical_annotation_validation.png",
        "canvas_width": 8560,
        "max_upscale": 1.05,
        "rows": [
            [
                ("a", "Figure_4a_i_marker_dotplot_epithelial.png"),
                ("b", "Figure_4a_ii_marker_dotplot_neural_and_glial.png"),
            ],
            [
                ("c", "Figure_4a_iii_marker_dotplot_mesenchymal_and_vascular.png"),
                ("d", "Figure_4a_iv_marker_dotplot_immune_and_erythroid.png"),
            ],
            [
                ("e", "Figure_4b_cohort_cell_type_support.png"),
                ("f", "Figure_4c_annotation_confidence.png"),
                ("g", "Figure_4d_cell_type_recurrence.png"),
            ],
            [
                ("h", "Figure_4e_annotation_level_by_cohort.png"),
                ("i", "Figure_4f_age_stage_cell_type_support.png"),
            ],
        ],
    },
}


def _panel_label_font(size: int = 112) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        from matplotlib import font_manager

        font_path = font_manager.findfont(
            font_manager.FontProperties(family="DejaVu Sans", weight="bold")
        )
        return ImageFont.truetype(font_path, size=size)
    except Exception:
        return ImageFont.load_default()


def compose_saved_panels(
    panel_root: Path,
    output_path: Path,
    panels: list[tuple[str, str]],
    *,
    columns: int,
    dpi: int = COMPOSITE_DPI,
    slot_size: tuple[int, int] = SLOT_SIZE_PIXELS,
) -> dict[str, Any]:
    """Compose existing PNGs into fixed slots and return verified metadata."""

    if columns < 1:
        raise ValueError("columns must be positive")
    if not panels:
        raise ValueError("at least one panel is required")
    source_paths = [panel_root / filename for _, filename in panels]
    missing = [str(path) for path in source_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing saved publication panels: {missing}")

    rows = (len(panels) + columns - 1) // columns
    slot_width, slot_height = slot_size
    canvas_width = columns * slot_width + (columns - 1) * SLOT_GAP_PIXELS
    canvas_height = rows * slot_height + (rows - 1) * SLOT_GAP_PIXELS
    canvas = Image.new("RGB", (canvas_width, canvas_height), "white")
    draw = ImageDraw.Draw(canvas)
    font = _panel_label_font()
    left_margin, top_margin, right_margin, bottom_margin = PANEL_IMAGE_MARGIN_PIXELS
    image_box = (
        slot_width - left_margin - right_margin,
        slot_height - top_margin - bottom_margin,
    )
    panel_records: list[dict[str, Any]] = []
    for index, ((label, filename), source_path) in enumerate(zip(panels, source_paths, strict=True)):
        row, column = divmod(index, columns)
        slot_x = column * (slot_width + SLOT_GAP_PIXELS)
        slot_y = row * (slot_height + SLOT_GAP_PIXELS)
        with Image.open(source_path) as source_image:
            image = ImageOps.exif_transpose(source_image).convert("RGB")
            original_dimensions = [int(image.width), int(image.height)]
            fitted = ImageOps.contain(image, image_box, method=Image.Resampling.LANCZOS)
        x = slot_x + left_margin + (image_box[0] - fitted.width) // 2
        y = slot_y + top_margin + (image_box[1] - fitted.height) // 2
        canvas.paste(fitted, (x, y))
        draw.text(
            (slot_x + PANEL_LABEL_MARGIN_PIXELS, slot_y + PANEL_LABEL_MARGIN_PIXELS),
            label,
            fill="black",
            font=font,
        )
        panel_records.append(
            {
                "panel_label": label,
                "filename": filename,
                "source_path": str(source_path.resolve()),
                "source_sha256": sha256_file(source_path),
                "source_pixel_dimensions": original_dimensions,
                "placed_pixel_dimensions": [int(fitted.width), int(fitted.height)],
                "scale_factor": float(fitted.width / original_dimensions[0]),
                "slot_row": row,
                "slot_column": column,
                "slot_pixel_dimensions": [slot_width, slot_height],
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_output(output_path) as partial:
        canvas.save(
            partial,
            format="PNG",
            dpi=(dpi, dpi),
            compress_level=9,
        )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", Image.DecompressionBombWarning)
        with Image.open(output_path) as reopened:
            reopened_dimensions = [int(reopened.width), int(reopened.height)]
            reopened_dpi = [float(value) for value in reopened.info.get("dpi", ())]
    expected_dimensions = [canvas_width, canvas_height]
    if reopened_dimensions != expected_dimensions:
        raise ValueError(
            f"composite dimensions changed on reopen: {reopened_dimensions} != {expected_dimensions}"
        )
    if len(reopened_dpi) != 2 or not all(abs(value - dpi) < 1 for value in reopened_dpi):
        raise ValueError(f"composite DPI mismatch: {reopened_dpi}")
    return {
        "path": str(output_path.resolve()),
        "sha256": sha256_file(output_path),
        "size_bytes": output_path.stat().st_size,
        "pixel_dimensions": reopened_dimensions,
        "dpi": reopened_dpi,
        "layout_mode": "fixed_grid",
        "columns": columns,
        "rows": rows,
        "panels": panel_records,
    }


def compose_saved_panels_rows(
    panel_root: Path,
    output_path: Path,
    rows: list[list[tuple[str, str]]],
    *,
    canvas_width: int = ADAPTIVE_CANVAS_WIDTH_PIXELS,
    dpi: int = COMPOSITE_DPI,
    max_upscale: float = 1.0,
) -> dict[str, Any]:
    """Compose compact rows with one scale factor per row.

    Panels are packed next to one another and the complete row is centered.
    This avoids inserting unused slot width between panels.  Every panel in a
    row receives the same scale factor, so typography remains visually
    balanced even when the source aspect ratios differ.  Moderate enlargement
    can be enabled per figure while preserving the 600-dpi source panels.
    """

    if not rows or any(not row for row in rows):
        raise ValueError("each adaptive layout row must contain at least one panel")
    if canvas_width < 1:
        raise ValueError("canvas_width must be positive")
    if max_upscale <= 0:
        raise ValueError("max_upscale must be positive")
    flattened = [panel for row in rows for panel in row]
    source_paths = [panel_root / filename for _, filename in flattened]
    missing = [str(path) for path in source_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing saved publication panels: {missing}")

    source_metadata: dict[str, dict[str, Any]] = {}
    for source_path in source_paths:
        with Image.open(source_path) as source_image:
            transposed = ImageOps.exif_transpose(source_image)
            source_metadata[str(source_path)] = {
                "dimensions": [int(transposed.width), int(transposed.height)],
                "sha256": sha256_file(source_path),
            }

    left_margin, top_margin, right_margin, bottom_margin = (
        PACKED_PANEL_IMAGE_MARGIN_PIXELS
    )
    prepared_rows: list[dict[str, Any]] = []
    flattened_index = 0
    for row_index, row_panels in enumerate(rows):
        row_paths = source_paths[flattened_index : flattened_index + len(row_panels)]
        flattened_index += len(row_panels)
        source_widths = [
            source_metadata[str(path)]["dimensions"][0] for path in row_paths
        ]
        horizontal_overhead = (
            len(row_panels) * (left_margin + right_margin)
            + (len(row_panels) - 1) * PACKED_ROW_GAP_PIXELS
        )
        available_image_width = canvas_width - horizontal_overhead
        if available_image_width < len(row_panels):
            raise ValueError("canvas is too narrow for the requested packed row")
        row_scale = min(max_upscale, available_image_width / sum(source_widths))
        placements: list[dict[str, Any]] = []
        for (label, filename), source_path in zip(row_panels, row_paths, strict=True):
            source_width, source_height = source_metadata[str(source_path)]["dimensions"]
            placed_width = max(1, int(source_width * row_scale))
            placed_height = max(1, int(source_height * row_scale))
            slot_width = left_margin + placed_width + right_margin
            placements.append(
                {
                    "panel_label": label,
                    "filename": filename,
                    "source_path": source_path,
                    "source_width": source_width,
                    "source_height": source_height,
                    "source_sha256": source_metadata[str(source_path)]["sha256"],
                    "slot_width": slot_width,
                    "placed_width": placed_width,
                    "placed_height": placed_height,
                    "scale_factor": float(placed_width / source_width),
                }
            )
        packed_group_width = sum(item["slot_width"] for item in placements) + (
            len(placements) - 1
        ) * PACKED_ROW_GAP_PIXELS
        if packed_group_width > canvas_width:
            raise ValueError(
                f"packed row {row_index} exceeds canvas: "
                f"{packed_group_width} > {canvas_width}"
            )
        row_height = max(
            top_margin + item["placed_height"] + bottom_margin for item in placements
        )
        prepared_rows.append(
            {
                "row_index": row_index,
                "height": row_height,
                "row_scale_factor": float(row_scale),
                "packed_group_width": packed_group_width,
                "group_origin_x": (canvas_width - packed_group_width) // 2,
                "placements": placements,
            }
        )

    canvas_height = sum(row["height"] for row in prepared_rows) + (
        PACKED_ROW_GAP_PIXELS * (len(prepared_rows) - 1)
    )
    canvas = Image.new("RGB", (canvas_width, canvas_height), "white")
    draw = ImageDraw.Draw(canvas)
    font = _panel_label_font()
    panel_records: list[dict[str, Any]] = []
    row_records: list[dict[str, Any]] = []
    row_y = 0
    for row in prepared_rows:
        slot_x = row["group_origin_x"]
        row_labels: list[str] = []
        slot_width_record: list[int] = []
        for column_index, placement in enumerate(row["placements"]):
            source_path = placement["source_path"]
            with Image.open(source_path) as source_image:
                image = ImageOps.exif_transpose(source_image).convert("RGB")
                if (
                    image.width != placement["placed_width"]
                    or image.height != placement["placed_height"]
                ):
                    image = image.resize(
                        (placement["placed_width"], placement["placed_height"]),
                        resample=Image.Resampling.LANCZOS,
                    )
            x = slot_x + left_margin
            y = row_y + top_margin
            canvas.paste(image, (x, y))
            draw.text(
                (slot_x + PANEL_LABEL_MARGIN_PIXELS, row_y + PANEL_LABEL_MARGIN_PIXELS),
                placement["panel_label"],
                fill="black",
                font=font,
            )
            panel_records.append(
                {
                    "panel_label": placement["panel_label"],
                    "filename": placement["filename"],
                    "source_path": str(source_path.resolve()),
                    "source_sha256": placement["source_sha256"],
                    "source_pixel_dimensions": [
                        placement["source_width"],
                        placement["source_height"],
                    ],
                    "placed_pixel_dimensions": [image.width, image.height],
                    "scale_factor": placement["scale_factor"],
                    "slot_row": row["row_index"],
                    "slot_column": column_index,
                    "slot_pixel_dimensions": [placement["slot_width"], row["height"]],
                }
            )
            row_labels.append(placement["panel_label"])
            slot_width_record.append(placement["slot_width"])
            slot_x += placement["slot_width"] + PACKED_ROW_GAP_PIXELS
        row_records.append(
            {
                "row_index": row["row_index"],
                "panel_labels": row_labels,
                "slot_widths_pixels": slot_width_record,
                "row_height_pixels": row["height"],
                "row_scale_factor": row["row_scale_factor"],
                "packed_group_origin_x": row["group_origin_x"],
                "packed_group_width_pixels": row["packed_group_width"],
                "horizontal_fill_fraction": float(
                    row["packed_group_width"] / canvas_width
                ),
                "outer_whitespace_pixels": int(
                    canvas_width - row["packed_group_width"]
                ),
                "placed_height_range_pixels": [
                    min(item["placed_height"] for item in row["placements"]),
                    max(item["placed_height"] for item in row["placements"]),
                ],
            }
        )
        row_y += row["height"] + PACKED_ROW_GAP_PIXELS

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_output(output_path) as partial:
        canvas.save(partial, format="PNG", dpi=(dpi, dpi), compress_level=9)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", Image.DecompressionBombWarning)
        with Image.open(output_path) as reopened:
            reopened_dimensions = [int(reopened.width), int(reopened.height)]
            reopened_dpi = [float(value) for value in reopened.info.get("dpi", ())]
    expected_dimensions = [canvas_width, canvas_height]
    if reopened_dimensions != expected_dimensions:
        raise ValueError(
            f"composite dimensions changed on reopen: {reopened_dimensions} != {expected_dimensions}"
        )
    if len(reopened_dpi) != 2 or not all(abs(value - dpi) < 1 for value in reopened_dpi):
        raise ValueError(f"composite DPI mismatch: {reopened_dpi}")
    return {
        "path": str(output_path.resolve()),
        "sha256": sha256_file(output_path),
        "size_bytes": output_path.stat().st_size,
        "pixel_dimensions": reopened_dimensions,
        "dpi": reopened_dpi,
        "layout_mode": "packed_rows",
        "canvas_width_pixels": canvas_width,
        "row_count": len(rows),
        "max_upscale": float(max_upscale),
        "row_gap_pixels": PACKED_ROW_GAP_PIXELS,
        "panel_image_margins_pixels": list(PACKED_PANEL_IMAGE_MARGIN_PIXELS),
        "panel_pixel_fill_fraction": float(
            sum(
                panel["placed_pixel_dimensions"][0]
                * panel["placed_pixel_dimensions"][1]
                for panel in panel_records
            )
            / (canvas_width * canvas_height)
        ),
        "layout_rows": row_records,
        "panels": panel_records,
    }


def compose_publication_figures(config: CosraConfig, *, force: bool = False) -> dict[str, Any]:
    """Compose the four main manuscript figures from saved standalone panels."""

    root = publication_root(config)
    panel_root = root / "figures"
    output_root = root / "composite_figures"
    manifest_path = output_root / "composite_figure_manifest.json"
    panel_manifest_path = panel_root / "figure_manifest.json"
    panel_manifest = json.loads(panel_manifest_path.read_text(encoding="utf-8"))
    if panel_manifest.get("axes_grid") is not False:
        raise ValueError("panel manifest does not certify grid-free axes")

    if manifest_path.exists() and not force:
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing.get("schema_version") == 3 and all(
            recorded_path(item["path"]).is_file()
            and sha256_file(recorded_path(item["path"])) == item.get("sha256")
            for item in existing.get("composites", [])
        ):
            return existing | {"reused": True}

    composites = []
    for figure_name, spec in COMPOSITE_SPECS.items():
        if "rows" in spec:
            composed = compose_saved_panels_rows(
                panel_root,
                output_root / str(spec["filename"]),
                [list(row) for row in spec["rows"]],
                canvas_width=int(spec.get("canvas_width", ADAPTIVE_CANVAS_WIDTH_PIXELS)),
                max_upscale=float(spec.get("max_upscale", 1.0)),
            )
        else:
            composed = compose_saved_panels(
                panel_root,
                output_root / str(spec["filename"]),
                list(spec["panels"]),
                columns=int(spec["columns"]),
            )
        composed["figure"] = figure_name
        composites.append(composed)
    result = {
        "schema_version": 3,
        "created_at": utc_now(),
        "composition_method": "saved_png_compact_row_packing_aspect_preserving",
        "expression_data_opened": False,
        "source_figure_manifest": str(panel_manifest_path.resolve()),
        "source_figure_manifest_sha256": sha256_file(panel_manifest_path),
        "fixed_panel_slot_pixels": list(SLOT_SIZE_PIXELS),
        "packed_canvas_width_pixels": sorted(
            {
                int(item.get("canvas_width_pixels"))
                for item in composites
                if item.get("layout_mode") == "packed_rows"
            }
        ),
        "packed_panel_max_upscale": {
            figure_name: float(spec.get("max_upscale", 1.0))
            for figure_name, spec in COMPOSITE_SPECS.items()
        },
        "slot_gap_pixels": SLOT_GAP_PIXELS,
        "packed_row_gap_pixels": PACKED_ROW_GAP_PIXELS,
        "figure_dpi": COMPOSITE_DPI,
        "composite_count": len(composites),
        "composites": composites,
        "reused": False,
    }
    write_json_atomic(manifest_path, result)
    return result
