"""Figure canvas and drawing helpers for the CoSRA manuscript figures.

Adapted from the coca-rythum figure library (lib/figstyle.py). Figures are
built in code at journal size: 180 mm wide, at most 215 mm tall, Arial 5-7 pt
text, 8 pt bold panel letters, 0.5 pt lines. Axes are placed in millimetres
from the top-left corner. Point clouds are rasterised at 600 dpi while all
text stays as text. Export: PDF (TrueType fonts, no creation date), SVG (text
as text), a 600-dpi PNG and a 200-dpi preview PNG.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager, patheffects  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402
from matplotlib.textpath import TextToPath  # noqa: E402
from matplotlib.ticker import AutoMinorLocator, LogLocator, NullFormatter  # noqa: E402

MM = 1 / 25.4
FULL, MAX_H = 180.0, 215.0
PT, PT_SMALL, PT_LETTER = 6.0, 5.0, 8.0
LW, LW_THIN = 0.5, 0.35
TEXT, TEXT2, AXIS, GRID = "#1A1A1A", "#4D4D4D", "#333333", "#D9D9D9"
BACKGROUND_CELLS = "#E3E3E3"
DPI = 600


def _font() -> str:
    available = {entry.name for entry in font_manager.fontManager.ttflist}
    for name in ("Arial", "Liberation Sans", "DejaVu Sans"):
        if name in available:
            return name
    return "DejaVu Sans"


FONT = _font()


def setup() -> None:
    plt.rcParams.update(
        {
            "font.family": FONT,
            "font.size": PT,
            "axes.titlesize": PT,
            "axes.labelsize": PT,
            "xtick.labelsize": PT_SMALL,
            "ytick.labelsize": PT_SMALL,
            "legend.fontsize": PT_SMALL,
            "axes.linewidth": LW,
            "xtick.major.width": LW,
            "ytick.major.width": LW,
            "xtick.major.size": 2.0,
            "ytick.major.size": 2.0,
            "xtick.major.pad": 1.0,
            "ytick.major.pad": 1.0,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.minor.size": 1.1,
            "ytick.minor.size": 1.1,
            "xtick.minor.width": LW_THIN,
            "ytick.minor.width": LW_THIN,
            "xtick.minor.visible": False,
            "ytick.minor.visible": False,
            "axes.labelpad": 1.5,
            "axes.edgecolor": AXIS,
            "xtick.color": AXIS,
            "ytick.color": AXIS,
            "text.color": TEXT,
            "axes.labelcolor": TEXT,
            "axes.grid": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.dpi": DPI,
            "figure.dpi": 150,
            "lines.linewidth": LW,
            "patch.linewidth": LW,
            "hatch.linewidth": LW,
            "mathtext.default": "regular",
            "axes.unicode_minus": True,
        }
    )


class Canvas:
    """A figure of width x height mm whose axes and text are placed in millimetres from the top-left corner."""

    def __init__(self, width: float = FULL, height: float = MAX_H):
        if width > FULL + 1e-6 or height > MAX_H + 1e-6:
            raise ValueError(f"canvas {width} x {height} mm exceeds {FULL} x {MAX_H} mm")
        setup()
        self.w, self.h = float(width), float(height)
        self.fig = plt.figure(figsize=(self.w * MM, self.h * MM))
        self.letters: list[str] = []

    def axes(self, left: float, top: float, width: float, height: float, **kw):
        return self.fig.add_axes((left / self.w, 1 - (top + height) / self.h, width / self.w, height / self.h), **kw)

    def letter(self, x: float, y: float, letter: str, title: str | None = None) -> None:
        self.letters.append(letter)
        self.fig.text(x / self.w, 1 - y / self.h, letter, fontweight="bold", fontsize=PT_LETTER, va="top",
                      ha="left", gid=f"letter_{letter}")
        if title:
            self.fig.text((x + 3.0) / self.w, 1 - (y + 0.55) / self.h, title, fontsize=PT, va="top", ha="left",
                          fontweight="bold", color=TEXT)

    def text(self, x: float, y: float, s: str, size: float = PT, **kw):
        return self.fig.text(x / self.w, 1 - y / self.h, s, fontsize=size, **kw)

    def mark(self, x: float, y: float, s: float = 6.0, marker: str = "o", fc: str = TEXT, ec: str | None = None,
             lw: float = 0.5) -> None:
        """A legend glyph centred at (x, y) mm; s is the scatter size (points squared)."""
        self.fig.add_artist(Line2D([x / self.w], [1 - y / self.h], transform=self.fig.transFigure, marker=marker,
                                   markersize=s ** 0.5, markerfacecolor=fc, markeredgecolor=ec or fc,
                                   markeredgewidth=lw, linestyle="none"))

    def box(self, x: float, y: float, w: float, h: float, fc: str, ec: str = "none", lw: float = 0.0,
            **kw) -> None:
        """A rectangle with its top-left corner at (x, y) mm."""
        self.fig.patches.append(Rectangle((x / self.w, 1 - (y + h) / self.h), w / self.w, h / self.h,
                                          transform=self.fig.transFigure, facecolor=fc, edgecolor=ec,
                                          linewidth=lw, **kw))

    def rounded(self, x: float, y: float, w: float, h: float, fc: str, ec: str = "none", lw: float = 0.0,
                radius: float = 1.0) -> None:
        """A rounded rectangle with its top-left corner at (x, y) mm (radius in mm)."""
        self.fig.patches.append(
            FancyBboxPatch((x / self.w, 1 - (y + h) / self.h), w / self.w, h / self.h,
                           boxstyle=f"round,pad=0,rounding_size={radius / self.h}",
                           transform=self.fig.transFigure, facecolor=fc, edgecolor=ec, linewidth=lw,
                           mutation_aspect=self.h / self.w)
        )

    def line(self, xs, ys, colour: str = TEXT, lw: float = LW, **kw) -> None:
        self.fig.add_artist(Line2D([x / self.w for x in xs], [1 - y / self.h for y in ys],
                                   transform=self.fig.transFigure, color=colour, linewidth=lw, **kw))

    def arrow(self, xa: float, ya: float, xb: float, yb: float, colour: str = TEXT2, lw: float = LW,
              head: float = 1.2) -> None:
        from matplotlib.patches import FancyArrowPatch

        self.fig.add_artist(FancyArrowPatch((xa / self.w, 1 - ya / self.h), (xb / self.w, 1 - yb / self.h),
                                            transform=self.fig.transFigure,
                                            arrowstyle=f"-|>,head_length={head},head_width={head * 0.5}",
                                            mutation_scale=2.2, color=colour, linewidth=lw, shrinkA=0, shrinkB=0))

    def key(self, x: float, y: float, items, size: float = PT_SMALL, gap: float = 2.4, pad: float = 0.8,
            colour: str = TEXT) -> float:
        """One legend row starting at x mm, centred on y mm. items: (glyphs, label) pairs, glyphs a list of dicts
        {"kind": "mark" | "box" | "hline", ...}. Labels are placed by measured width. Returns the row's right end."""
        for glyphs, label in items:
            for glyph in glyphs:
                kind = glyph.get("kind", "mark")
                if kind == "mark":
                    diameter = glyph.get("s", 6.0) ** 0.5 * 25.4 / 72
                    self.mark(x + diameter / 2, y, glyph.get("s", 6.0), glyph.get("marker", "o"),
                              glyph.get("fc", TEXT), glyph.get("ec"), glyph.get("lw", 0.5))
                    x += diameter + glyph.get("space", 0.5)
                elif kind == "box":
                    side = glyph.get("size", 1.4)
                    self.box(x, y - side / 2, side, side, glyph.get("fc", TEXT), glyph.get("ec", "none"),
                             glyph.get("lw", 0.0), linestyle=glyph.get("ls", "solid"))
                    x += side + 0.5
                elif kind == "hline":
                    width = glyph.get("w", 2.4)
                    self.line([x, x + width], [y, y], glyph.get("colour", TEXT), glyph.get("lw", 0.9),
                              linestyle=glyph.get("ls", "-"))
                    x += width + 0.5
            if label:
                self.text(x + pad - 0.5, y, label, size=size, va="center", ha="left", color=colour)
                x += pad - 0.5 + text_width(label, size)
            x += gap
        return x - gap

    def save(self, out_dir: Path, name: str) -> dict[str, Path]:
        out_dir.mkdir(parents=True, exist_ok=True)
        paths = {
            "pdf": out_dir / f"{name}.pdf",
            "svg": out_dir / f"{name}.svg",
            "png": out_dir / f"{name}.png",
            "preview": out_dir / "preview" / f"{name}_preview.png",
        }
        paths["preview"].parent.mkdir(parents=True, exist_ok=True)
        self.fig.savefig(paths["pdf"], dpi=DPI, facecolor="white", metadata={"CreationDate": None})
        self.fig.savefig(paths["svg"], dpi=DPI, facecolor="white", metadata={"Date": None})
        self.fig.savefig(paths["png"], dpi=DPI, facecolor="white")
        self.fig.savefig(paths["preview"], dpi=200, facecolor="white")
        plt.close(self.fig)
        return paths


_T2P = TextToPath()


def text_width(s: str, size: float = PT, weight: str = "normal", style: str = "normal") -> float:
    """Advance width of s in mm at the given size, as rendered."""
    width, _, _ = _T2P.get_text_width_height_descent(
        s, FontProperties(family=FONT, size=size, weight=weight, style=style), ismath="$" in s
    )
    return width * 25.4 / 72


def clean(ax, left: bool = True, bottom: bool = True) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_visible(left)
    ax.spines["bottom"].set_visible(bottom)
    if not left:
        ax.set_yticks([])
    if not bottom:
        ax.set_xticks([])


def blank(ax) -> None:
    ax.set_axis_off()


def halo(width: float = 1.2, colour: str = "white"):
    return [patheffects.withStroke(linewidth=width, foreground=colour)]


def minor(ax, x: bool = True, y: bool = True, n: int = 2) -> None:
    """Unlabelled minor ticks on linear (n subdivisions) or log axes."""
    for on, axis in ((x, ax.xaxis), (y, ax.yaxis)):
        if not on:
            continue
        if axis.get_scale() == "log":
            axis.set_minor_locator(LogLocator(base=10, subs=tuple(np.arange(2, 10)), numticks=20))
            axis.set_minor_formatter(NullFormatter())
        else:
            axis.set_minor_locator(AutoMinorLocator(n))


def ref_line(ax, value: float, orient: str = "h", colour: str = GRID, lw: float = LW_THIN, ls=(0, (2, 1.5))) -> None:
    """A dashed reference line behind the data."""
    (ax.axhline if orient == "h" else ax.axvline)(value, color=colour, lw=lw, ls=ls, zorder=0)


def violin(ax, pos: float, values, colour: str, width: float = 0.38, log: bool = False, alpha: float = 0.9,
           orient: str = "v", lw: float = 0.0, ec: str = "none", points: int = 120, clip: tuple | None = None) -> None:
    """A symmetric kernel-density violin at position pos (log=True estimates on log10 values)."""
    from scipy.stats import gaussian_kde

    data = np.asarray(values, float)
    data = data[np.isfinite(data) & ((data > 0) if log else True)]
    if len(data) < 5 or np.ptp(data) == 0:
        return
    transformed = np.log10(data) if log else data
    if len(transformed) > 20000:
        transformed = np.random.default_rng(0).choice(transformed, 20000, replace=False)
    grid = np.linspace(np.percentile(transformed, 0.5), np.percentile(transformed, 99.5), points)
    if clip is not None:
        grid = np.clip(grid, *(np.log10(clip) if log else clip))
    density = gaussian_kde(transformed)(grid)
    density = width * density / density.max()
    coords = 10 ** grid if log else grid
    if orient == "v":
        ax.fill_betweenx(coords, pos - density, pos + density, facecolor=colour, alpha=alpha, lw=lw, edgecolor=ec,
                         zorder=2)
    else:
        ax.fill_between(coords, pos - density, pos + density, facecolor=colour, alpha=alpha, lw=lw, edgecolor=ec,
                        zorder=2)


def quartiles(ax, pos: float, values, colour: str = TEXT, orient: str = "v", lw: float = 0.6, ms: float = 2.0,
              log: bool = False) -> None:
    """Median dot and interquartile bar."""
    data = np.asarray(values, float)
    data = data[np.isfinite(data) & ((data > 0) if log else True)]
    if not len(data):
        return
    q25, median, q75 = np.percentile(data, [25, 50, 75])
    if orient == "v":
        ax.plot([pos, pos], [q25, q75], color=colour, lw=lw, solid_capstyle="butt", zorder=3)
        ax.scatter([pos], [median], s=ms, color="white", edgecolor=colour, linewidth=0.4, zorder=4)
    else:
        ax.plot([q25, q75], [pos, pos], color=colour, lw=lw, solid_capstyle="butt", zorder=3)
        ax.scatter([median], [pos], s=ms, color="white", edgecolor=colour, linewidth=0.4, zorder=4)


# ---------------------------------------------------------------------------------------- embeddings
def embedding_axes(cv: Canvas, x0: float, y0: float, w: float, h: float, xlim, ylim):
    """Embedding axes centred in the box (x0, y0, w, h) mm at 1:1 aspect; returns axes, mm rectangle, mm per unit."""
    dx, dy = xlim[1] - xlim[0], ylim[1] - ylim[0]
    k = min(w / dx, h / dy)
    aw, ah = dx * k, dy * k
    ax0, ay0 = x0 + (w - aw) / 2, y0 + (h - ah) / 2
    ax = cv.axes(ax0, ay0, aw, ah)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    blank(ax)
    return ax, (ax0, ay0, aw, ah), k


def to_mm(rect, xlim, ylim, k, x, y):
    ax0, ay0, aw, ah = rect
    return ax0 + (np.asarray(x) - xlim[0]) * k, ay0 + ah - (np.asarray(y) - ylim[0]) * k


def spread(values, lo: float, hi: float, gap: float) -> np.ndarray:
    """Shift label positions apart by at least gap within [lo, hi], keeping their order."""
    order = np.argsort(values)
    v = np.asarray(values, float)[order].copy()
    for i in range(1, len(v)):
        v[i] = max(v[i], v[i - 1] + gap)
    if len(v) and v[-1] > hi:
        v -= v[-1] - hi
        for i in range(len(v) - 2, -1, -1):
            v[i] = min(v[i], v[i + 1] - gap)
    v = np.clip(v, lo, hi)
    out = np.empty_like(v)
    out[order] = v
    return out


def repel(labels: dict[str, tuple[float, float]], rect, size: float = PT_SMALL, iters: int = 400,
          half_height: float = 1.0, pad: float = 0.35) -> dict[str, tuple[float, float]]:
    """Push label centres (mm) apart until their text boxes (plus pad mm on each side) do not overlap; keep them
    inside rect."""
    names = list(labels)
    p = np.array([labels[n] for n in names], float)
    half = np.array([[text_width(n, size) / 2 + pad, half_height] for n in names])
    ax0, ay0, aw, ah = rect
    for _ in range(iters):
        moved = False
        for i in range(len(p)):
            for j in range(i + 1, len(p)):
                dx, dy = p[j] - p[i]
                ox = half[i, 0] + half[j, 0] - abs(dx)
                oy = half[i, 1] + half[j, 1] - abs(dy)
                if ox > 0 and oy > 0:
                    moved = True
                    if oy < ox:
                        s = np.sign(dy) or 1.0
                        p[i, 1] -= s * oy / 2 + 0.05
                        p[j, 1] += s * oy / 2 + 0.05
                    else:
                        s = np.sign(dx) or 1.0
                        p[i, 0] -= s * ox / 2 + 0.05
                        p[j, 0] += s * ox / 2 + 0.05
        p[:, 0] = np.clip(p[:, 0], ax0 + half[:, 0], ax0 + aw - half[:, 0])
        p[:, 1] = np.clip(p[:, 1], ay0 + half[:, 1], ay0 + ah - half[:, 1])
        if not moved:
            break
    return {n: (float(x), float(y)) for n, (x, y) in zip(names, p)}


def colourbar(cv: Canvas, x: float, y: float, w: float, h: float, cmap, ticks, labels, title: str | None = None,
              size: float = PT_SMALL) -> None:
    """A thin horizontal colour bar at (x, y) mm with tick labels underneath and an optional title above."""
    ax = cv.axes(x, y, w, h)
    ax.imshow(np.linspace(0, 1, 256)[None, :], aspect="auto", cmap=cmap, extent=(0, 1, 0, 1))
    ax.set_yticks([])
    ax.set_xticks(list(ticks), list(labels))
    ax.tick_params(length=1.0, pad=0.6, labelsize=size, width=LW_THIN)
    for spine in ax.spines.values():
        spine.set_linewidth(LW_THIN)
    if title:
        cv.text(x, y - 0.6, title, size=size, va="bottom", ha="left")


def size_key(cv: Canvas, x: float, y: float, values, labels, size_fn, colour: str = "#7F7F7F",
             title: str | None = None, pitch: float = 5.5) -> float:
    """Dot-size legend: one dot per value, labels to the right; returns the right end (mm)."""
    if title:
        cv.text(x, y - 1.8, title, size=PT_SMALL, va="center", ha="left")
    for value, label in zip(values, labels):
        diameter_mm = size_fn(value)
        cv.mark(x + diameter_mm / 2, y + 0.9, s=(diameter_mm / 25.4 * 72) ** 2, fc=colour, ec=colour, lw=0)
        cv.text(x + diameter_mm + 0.6, y + 0.9, label, size=PT_SMALL, va="center")
        x += diameter_mm + 0.8 + text_width(label, PT_SMALL) + 1.6
    return x


def fits(x_end: float, right: float, what: str) -> None:
    if x_end > right + 1e-6:
        raise AssertionError(f"{what}: ends at {x_end:.1f} mm, beyond {right:.1f} mm")


def fmt_int(n) -> str:
    return f"{int(round(float(n))):,}"
