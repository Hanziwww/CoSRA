"""Colour, order and short-label conventions shared by every CoSRA figure.

Class (L2) hues follow the coca-rythum cochlear atlas families (Paul Tol
"muted" plus extras). Four CoSRA classes without a coca-rythum counterpart
(nonsensory epithelium, stria vascularis, mural cells, granulocytes) received
hues chosen so that every pair of the 15 class colours keeps a CIE76 colour
difference of at least 11 under protanopia, deuteranopia and tritanopia
(Machado et al. 2009). Displayed cell types are lightness steps around their
class hue. The palette is written once to ``palette_celltypes.csv`` and every
figure reads it from there.
"""

from __future__ import annotations

import colorsys
from pathlib import Path

import pandas as pd

L1_ORDER = ["Epithelial", "Neural", "Glial", "Mesenchymal", "Vascular", "Immune", "Blood"]

L2_ORDER = [
    "Developmental epithelial cell",
    "Sensory hair cell",
    "Supporting cell",
    "Nonsensory epithelial cell",
    "Stria vascularis cell",
    "Spiral ganglion neuron",
    "Peripheral glial cell",
    "Fibroblast lineage",
    "Skeletal lineage",
    "Endothelial lineage",
    "Mural cell",
    "Myeloid cell",
    "Granulocyte",
    "Lymphoid cell",
    "Erythroid cell",
]

L2_COLOUR = {
    "Developmental epithelial cell": "#332288",  # coca 'Progenitor'
    "Sensory hair cell": "#CC6677",  # coca 'Sensory'
    "Supporting cell": "#44AA99",  # coca 'Epithelial'
    "Nonsensory epithelial cell": "#355C7D",
    "Stria vascularis cell": "#2E86C1",
    "Spiral ganglion neuron": "#882255",  # coca 'Neuronal'
    "Peripheral glial cell": "#AA4499",  # coca 'Glia'
    "Fibroblast lineage": "#999933",  # coca 'Stromal'
    "Skeletal lineage": "#DDCC77",  # coca 'Bone'
    "Endothelial lineage": "#88CCEE",  # coca 'Endothelial'
    "Mural cell": "#9E9AC8",
    "Myeloid cell": "#E69F00",  # coca 'Myeloid'
    "Granulocyte": "#B35806",
    "Lymphoid cell": "#117733",  # coca 'Lymphoid'
    "Erythroid cell": "#7A0403",  # coca 'Erythroid'
}

L2_SHORT = {
    "Developmental epithelial cell": "Developmental epithelium",
    "Sensory hair cell": "Hair cells",
    "Supporting cell": "Supporting cells",
    "Nonsensory epithelial cell": "Nonsensory epithelium",
    "Stria vascularis cell": "Stria vascularis",
    "Spiral ganglion neuron": "Spiral ganglion neurons",
    "Peripheral glial cell": "Glia",
    "Fibroblast lineage": "Fibroblasts",
    "Skeletal lineage": "Skeletal cells",
    "Endothelial lineage": "Endothelial cells",
    "Mural cell": "Mural cells",
    "Myeloid cell": "Myeloid cells",
    "Granulocyte": "Granulocytes",
    "Lymphoid cell": "Lymphoid cells",
    "Erythroid cell": "Erythroid cells",
}

L1_COLOUR = {
    "Epithelial": "#44AA99",
    "Neural": "#882255",
    "Glial": "#AA4499",
    "Mesenchymal": "#999933",
    "Vascular": "#88CCEE",
    "Immune": "#E69F00",
    "Blood": "#7A0403",
}

# Display order of the 41 displayed types within their class; parent-level (L2) labels last.
TYPE_ORDER = [
    "Prosensory cell", "Kolliker organ cell", "Developmental epithelial cell",
    "Immature hair cell", "Inner hair cell", "Outer hair cell", "Sensory hair cell",
    "Inner border or phalangeal cell", "Outer pillar cell", "Deiters cell", "Hensen cell", "Claudius cell",
    "Supporting cell",
    "Interdental cell", "Reissner membrane epithelial cell", "Outer sulcus cell", "Nonsensory epithelial cell",
    "Stria vascularis marginal cell", "Stria vascularis intermediate cell", "Stria vascularis basal cell",
    "Stria vascularis cell",
    "Immature spiral ganglion neuron", "Type I spiral ganglion neuron", "Type II spiral ganglion neuron",
    "Spiral ganglion neuron",
    "Schwann cell", "Satellite glial cell",
    "Cochlear fibroblast",
    "Chondrocyte", "Osteoblast", "Skeletal lineage",
    "Endothelial cell",
    "Pericyte", "Smooth muscle cell",
    "Macrophage",
    "Neutrophil", "Granulocyte",
    "B cell", "T cell", "Lymphoid cell",
    "Erythrocyte",
]

TYPE_SHORT = {
    "Prosensory cell": "Prosensory",
    "Kolliker organ cell": "Kölliker organ",
    "Developmental epithelial cell": "Dev. epithelium (L2)",
    "Immature hair cell": "Immature HC",
    "Inner hair cell": "IHC",
    "Outer hair cell": "OHC",
    "Sensory hair cell": "Hair cell (L2)",
    "Inner border or phalangeal cell": "IBC/IPhC",
    "Outer pillar cell": "Outer pillar",
    "Deiters cell": "Deiters",
    "Hensen cell": "Hensen",
    "Claudius cell": "Claudius",
    "Supporting cell": "Supporting (L2)",
    "Interdental cell": "Interdental",
    "Reissner membrane epithelial cell": "Reissner membrane",
    "Outer sulcus cell": "Outer sulcus",
    "Nonsensory epithelial cell": "Nonsensory (L2)",
    "Stria vascularis marginal cell": "SV marginal",
    "Stria vascularis intermediate cell": "SV intermediate",
    "Stria vascularis basal cell": "SV basal",
    "Stria vascularis cell": "SV (L2)",
    "Immature spiral ganglion neuron": "Immature SGN",
    "Type I spiral ganglion neuron": "Type I SGN",
    "Type II spiral ganglion neuron": "Type II SGN",
    "Spiral ganglion neuron": "SGN (L2)",
    "Schwann cell": "Schwann",
    "Satellite glial cell": "Satellite glia",
    "Cochlear fibroblast": "Fibroblast",
    "Chondrocyte": "Chondrocyte",
    "Osteoblast": "Osteoblast",
    "Skeletal lineage": "Skeletal (L2)",
    "Endothelial cell": "Endothelial",
    "Pericyte": "Pericyte",
    "Smooth muscle cell": "Smooth muscle",
    "Macrophage": "Macrophage",
    "Neutrophil": "Neutrophil",
    "Granulocyte": "Granulocyte (L2)",
    "B cell": "B cell",
    "T cell": "T cell",
    "Lymphoid cell": "Lymphoid (L2)",
    "Erythrocyte": "Erythrocyte",
}

STAGE_ORDER = ["embryonic", "P0-P7", "P8-P21", "P22+"]
STAGE_LABEL = {"embryonic": "Embryonic", "P0-P7": "P0–P7", "P8-P21": "P8–P21", "P22+": "P22+"}
STAGE_COLOUR = {"embryonic": "#A1DAB4", "P0-P7": "#41B6C4", "P8-P21": "#2C7FB8", "P22+": "#253494"}  # YlGnBu

ASSAY_ORDER = ["cell_10x_rna", "nucleus_10x_rna", "nucleus_multiome_rna"]
ASSAY_LABEL = {"cell_10x_rna": "Cells, 10x RNA", "nucleus_10x_rna": "Nuclei, 10x RNA",
               "nucleus_multiome_rna": "Nuclei, multiome RNA"}
ASSAY_COLOUR = {"cell_10x_rna": "#0072B2", "nucleus_10x_rna": "#D55E00", "nucleus_multiome_rna": "#CC79A7"}

GROUP_ORDER = ["Reference/control", "Perturbation", "Mixed control/perturbation pool"]
GROUP_LABEL = {"Reference/control": "Reference/control", "Perturbation": "Perturbation",
               "Mixed control/perturbation pool": "Mixed pool"}
GROUP_COLOUR = {"Reference/control": "#1A1A1A", "Perturbation": "#E69F00",
                "Mixed control/perturbation pool": "#8C8C8C"}

ELIGIBLE_COLOUR = {True: "#0E5A4E", False: "#9A9A9A"}  # abundance-eligible vs targeted preparations

PURPLES = ["#F2F0F7", "#CBC9E2", "#9E9AC8", "#756BB1", "#54278F"]
GREYS = ["#FFFFFF", "#D9D9D9", "#969696", "#525252", "#000000"]


def shade(hex_colour: str, k: int, n: int) -> str:
    """k-th of n lightness steps around a class hue (a single type keeps the class colour)."""
    if n == 1:
        return hex_colour
    r, g, b = (int(hex_colour[i:i + 2], 16) / 255 for i in (1, 3, 5))
    h, lightness, s = colorsys.rgb_to_hls(r, g, b)
    if n >= 4:
        lo, hi = max(0.15, lightness - 0.18), min(0.80, lightness + 0.36)
        h = (h - 0.035 + 0.07 * k / (n - 1)) % 1.0
    else:
        lo, hi = max(0.26, lightness - 0.12), min(0.82, lightness + 0.22)
    value = lo + (hi - lo) * k / (n - 1)
    r, g, b = colorsys.hls_to_rgb(h, value, s)
    return "#{:02X}{:02X}{:02X}".format(round(r * 255), round(g * 255), round(b * 255))


def celltype_table(types: pd.DataFrame) -> pd.DataFrame:
    """One row per displayed type: L1, L2, order, colour, short label, parent-fallback flag.

    ``types`` needs columns ``atlas_l1``, ``atlas_l2`` and ``atlas_fine_cell_type``.
    """

    lookup = types.drop_duplicates("atlas_fine_cell_type").set_index("atlas_fine_cell_type")
    missing = sorted(set(lookup.index) - set(TYPE_ORDER))
    extra = sorted(set(TYPE_ORDER) - set(lookup.index))
    if missing or extra:
        raise ValueError(f"cell-type set changed: missing order for {missing}; absent {extra}")
    rows = []
    for order, cell_type in enumerate(TYPE_ORDER, start=1):
        l2 = lookup.loc[cell_type, "atlas_l2"]
        siblings = [t for t in TYPE_ORDER if lookup.loc[t, "atlas_l2"] == l2]
        rows.append(
            {
                "cell_type": cell_type,
                "short": TYPE_SHORT[cell_type],
                "l1": lookup.loc[cell_type, "atlas_l1"],
                "l2": l2,
                "order": order,
                "l2_order": L2_ORDER.index(l2) + 1,
                "colour": shade(L2_COLOUR[l2], siblings.index(cell_type), len(siblings)),
                "l2_colour": L2_COLOUR[l2],
                "parent_level": cell_type == l2,
            }
        )
    return pd.DataFrame(rows)


def write_palette(types: pd.DataFrame, path: Path) -> pd.DataFrame:
    table = celltype_table(types)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    return table


PALETTES_FOR_QC = {
    "L2 classes": L2_COLOUR,
    "life stages": STAGE_COLOUR,
    "assays": ASSAY_COLOUR,
    "experimental groups": GROUP_COLOUR,
}
