"""Figure quality checks, adapted from the coca-rythum figure QA (906_figure_qc.py).

* Colour-vision (Machado, Oliveira & Fernandes 2009, severity 1.0) and
  greyscale simulations of each rendered preview.
* The smallest CIE76 colour difference within each palette, normally and under
  each simulation.
* Text geometry in the vector PDFs: overlapping text spans (> 0.3 mm in both
  directions), text below 5 pt, text leaving the page, and coloured text
  (figure text is black or grey; colour lives in keys and marks).
"""

from __future__ import annotations

import csv
import itertools
from pathlib import Path

import numpy as np

from . import palette as P
from .data import FIGURE_DIR

MACHADO = {
    "protanopia": np.array([[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216],
                            [-0.003882, -0.048116, 1.051998]]),
    "deuteranopia": np.array([[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413],
                              [-0.011820, 0.042940, 0.968881]]),
    "tritanopia": np.array([[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602],
                            [0.004733, 0.691367, 0.303900]]),
}
PT_MM = 25.4 / 72
TOL_MM = 0.3
MIN_PT = 5.0


def _lin(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def simulate(rgb, kind: str):
    if kind == "greyscale":
        y = _lin(rgb) @ np.array([0.2126, 0.7152, 0.0722])
        return np.repeat(_srgb(y)[..., None], 3, axis=-1)
    return _srgb(_lin(rgb) @ MACHADO[kind].T)


def _lab(rgb):
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = _lin(rgb) @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def _hex(h: str):
    return np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)])


def palette_report(out_dir: Path) -> list[dict]:
    rows = []
    for name, colours in P.PALETTES_FOR_QC.items():
        labels = list(colours)
        rgb = np.array([_hex(colours[k]) for k in labels])
        for kind in ("normal", "protanopia", "deuteranopia", "tritanopia", "greyscale"):
            lab = _lab(rgb if kind == "normal" else simulate(rgb, kind))
            pairs = sorted((float(np.linalg.norm(lab[i] - lab[j])), labels[i], labels[j])
                           for i, j in itertools.combinations(range(len(labels)), 2))
            rows.append({"palette": name, "vision": kind, "min_delta_e": round(pairs[0][0], 1),
                         "closest_pair": f"{pairs[0][1]} ~ {pairs[0][2]}",
                         "pairs_below_10": "; ".join(f"{a} ~ {b} ({d:.1f})" for d, a, b in pairs if d < 10)})
    path = out_dir / "palette_distinguishability.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def simulate_image(path: Path, out_dir: Path) -> list[Path]:
    from PIL import Image

    image = np.asarray(Image.open(path).convert("RGB"), float) / 255
    outputs = []
    for kind in ("protanopia", "deuteranopia", "tritanopia", "greyscale"):
        out = out_dir / f"{path.stem}_{kind}.png"
        Image.fromarray((simulate(image, kind) * 255 + 0.5).astype(np.uint8)).save(out)
        outputs.append(out)
    return outputs


def text_issues(pdf: Path) -> list[dict]:
    import pymupdf

    rows = []
    with pymupdf.open(pdf) as document:
        for page_number, page in enumerate(document, start=1):
            spans = []
            bounds = page.rect
            for block in page.get_text("dict", flags=pymupdf.TEXT_ACCURATE_BBOXES)["blocks"]:
                for line in block.get("lines", []):
                    dx, dy = line["dir"]
                    for span in line["spans"]:
                        text = span["text"].strip()
                        if not text:
                            continue
                        x0, y0, x1, y1 = span["bbox"]
                        outside = max(bounds.x0 - x0, bounds.y0 - y0, x1 - bounds.x1, y1 - bounds.y1) * PT_MM
                        if outside > 0.05:
                            rows.append(_row(pdf, page_number, "off_page", span, overlap_w=round(outside, 2)))
                        colour = span.get("color", 0)
                        r, g, b = ((colour >> 16) & 255) / 255, ((colour >> 8) & 255) / 255, (colour & 255) / 255
                        if max(r, g, b) - min(r, g, b) > 0.25:
                            rows.append(_row(pdf, page_number, "coloured_text", span, text_b=f"#{colour:06X}"))
                        if span["size"] < MIN_PT - 1e-3:
                            rows.append(_row(pdf, page_number, "below_5pt", span))
                        if min(abs(dx), abs(dy)) <= 1e-3:
                            spans.append(span)
            for a, c in itertools.combinations(spans, 2):
                width = (min(a["bbox"][2], c["bbox"][2]) - max(a["bbox"][0], c["bbox"][0])) * PT_MM
                height = (min(a["bbox"][3], c["bbox"][3]) - max(a["bbox"][1], c["bbox"][1])) * PT_MM
                if width > TOL_MM and height > TOL_MM:
                    rows.append(_row(pdf, page_number, "overlap", a, text_b=c["text"], overlap_w=round(width, 2),
                                     overlap_h=round(height, 2)))
    return rows


def _row(pdf: Path, page: int, issue: str, span: dict, text_b: str = "", overlap_w="", overlap_h="") -> dict:
    return {"file": pdf.name, "page": page, "issue": issue, "text_a": span["text"], "text_b": text_b,
            "size_pt": round(span["size"], 2), "x_mm": round(span["bbox"][0] * PT_MM, 1),
            "y_mm": round(span["bbox"][1] * PT_MM, 1), "overlap_w_mm": overlap_w, "overlap_h_mm": overlap_h}


def run(figures: list[str] | None = None) -> dict:
    out_dir = FIGURE_DIR / "qc"
    out_dir.mkdir(parents=True, exist_ok=True)
    palette_rows = palette_report(out_dir)
    pdfs = sorted(FIGURE_DIR.glob("Figure_*.pdf"))
    previews = sorted((FIGURE_DIR / "preview").glob("Figure_*_preview.png"))
    if figures:
        pdfs = [p for p in pdfs if any(p.name.startswith(f"Figure_{f}_") for f in figures)]
        previews = [p for p in previews if any(p.name.startswith(f"Figure_{f}_") for f in figures)]
    if not figures or "A" in figures:
        pdfs += sorted((FIGURE_DIR / "additional").glob("Additional_Figure_*.pdf"))
        previews += sorted((FIGURE_DIR / "additional" / "preview").glob("Additional_Figure_*_preview.png"))
    text_rows: list[dict] = []
    for pdf in pdfs:
        text_rows += text_issues(pdf)
    for preview in previews:
        simulate_image(preview, out_dir)
    path = out_dir / "text_issues.csv"
    columns = ["file", "page", "issue", "text_a", "text_b", "size_pt", "x_mm", "y_mm", "overlap_w_mm", "overlap_h_mm"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(text_rows)
    summary = {
        "pdfs": [p.name for p in pdfs],
        "issues": {kind: sum(r["issue"] == kind for r in text_rows)
                   for kind in ("overlap", "below_5pt", "off_page", "coloured_text")},
        "palette_min_delta_e": {f"{r['palette']} / {r['vision']}": r["min_delta_e"] for r in palette_rows},
    }
    return summary
