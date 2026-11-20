"""Locations, loaders and source-data bookkeeping for the CoSRA manuscript figures.

Figures read only saved tables: the v1.1.0 release tables and figure source
data, and the round-1 revision analyses in ``outputs/cosra/revision/r1``.
No statistic is computed here; each panel's plotted values are written to
one CSV in the figure source-data folder.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import palette as P

ROOT = Path(__file__).resolve().parents[2]
RELEASE_V11 = ROOT / "outputs" / "cosra" / "publication" / "scientific_data_v1.1.0"
RELEASE_V12 = ROOT / "outputs" / "cosra" / "publication" / "scientific_data_v1.2.0"
TABLES = RELEASE_V11 / "tables"
SOURCE_V11 = RELEASE_V11 / "figure_source_data"
REVISION = ROOT / "outputs" / "cosra" / "revision" / "r1"
FIGURE_DIR = RELEASE_V12 / "figures"
SOURCE_DIR = RELEASE_V12 / "figure_source_data"

# Display labels for the 15 source studies: first author and publication year (reference list of the manuscript).
STUDY_LABEL = {
    "SRP279938": "Wang S 2021",
    "SRP303518": "Taukulis 2021",
    "SRP307104": "Milon 2021",
    "SRP315352": "Kalra 2023",
    "SRP316064": "Yamashita 2018",
    "SRP332719": "Iyer 2022",
    "SRP334826": "Liu 2023",
    "SRP374451": "Wang S 2024",
    "SRP375006": "Xu Z 2022",
    "SRP401834": "Wang X 2023",
    "SRP407224": "Rose 2023",
    "SRP440152": "Xu M 2024",
    "SRP533082": "de Haan 2024",
    "SRP537477": "Zhao 2025",
    "SRP543579": "Bottom 2024",
}

PERTURBATION_SHORT = {
    "Tmie knockout": "Tmie knockout",
    "Gfi1 + Atoh1 + Pou4f3 overexpression": "Atoh1/Gfi1/Pou4f3",
    "Gfi1 + Atoh1 overexpression": "Atoh1/Gfi1/Pou4f3",
    "Atoh1 overexpression": "Atoh1/Gfi1/Pou4f3",
    "Atoh1-mediated hair-cell conversion": "Atoh1 conversion",
    "Nodder genetic model": "Nodder (Jag1)",
    "Imiquimod-induced SLE": "Imiquimod SLE",
    "Cisplatin exposure": "Cisplatin",
    "Acoustic trauma (pooled time course)": "Noise trauma (pool)",
}


class SourceLog:
    """Collects the source-data file and input fingerprints of every panel of one figure."""

    def __init__(self, figure: str):
        self.figure = figure
        self.panels: list[dict] = []
        self.inputs: set[Path] = set()

    def use(self, *paths: Path) -> None:
        self.inputs.update(Path(p) for p in paths)

    def save(self, frame: pd.DataFrame, panel: str, slug: str, description: str) -> Path:
        SOURCE_DIR.mkdir(parents=True, exist_ok=True)
        path = SOURCE_DIR / f"figure_{self.figure}{panel}_{slug}.csv"
        frame.to_csv(path, index=False)
        self.panels.append({"panel": panel, "description": description, "source_data": path.name,
                            "rows": int(len(frame)), "sha256": _sha256(path)})
        return path

    def copy(self, source: Path, panel: str, name: str, description: str) -> Path:
        """Register an existing source table (copied into the source-data folder when it changed)."""
        import shutil

        SOURCE_DIR.mkdir(parents=True, exist_ok=True)
        path = SOURCE_DIR / name
        if not path.exists() or _sha256(path) != _sha256(source):
            shutil.copyfile(source, path)
        self.panels.append({"panel": panel, "description": description, "source_data": path.name,
                            "rows": None, "sha256": _sha256(path)})
        return path

    def manifest(self, outputs: dict[str, Path]) -> dict:
        return {
            "figure": self.figure,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "outputs": {kind: {"file": Path(path).resolve().relative_to(FIGURE_DIR.resolve()).as_posix(),
                               "sha256": _sha256(path)} for kind, path in outputs.items()
                        if kind != "preview"},
            "panels": self.panels,
            "inputs": [_fingerprint(path) for path in sorted(self.inputs)],
        }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _fingerprint(path: Path) -> dict:
    stat = path.stat()
    record = {"path": path.resolve().relative_to(ROOT).as_posix(), "size_bytes": stat.st_size}
    if stat.st_size <= 512 * 1024 * 1024:
        record["sha256"] = _sha256(path)
    return record


def write_manifest(entries: list[dict]) -> Path:
    path = FIGURE_DIR / "figure_manifest.json"
    existing = {}
    if path.exists():
        existing = {item["figure"]: item for item in json.loads(path.read_text(encoding="utf-8")).get("figures", [])}
    for entry in entries:
        existing[entry["figure"]] = entry
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"figures": [existing[k] for k in sorted(existing)]}, indent=2), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------------------------- loaders
UMAP_SOURCE = SOURCE_V11 / "figure_2_umap_source.parquet"


def umap_cells() -> pd.DataFrame:
    cells = pd.read_parquet(UMAP_SOURCE)
    return cells


def palette(cells: pd.DataFrame | None = None) -> pd.DataFrame:
    path = SOURCE_DIR / "palette_celltypes.csv"
    if cells is None:
        cells = umap_cells()
    return P.write_palette(cells[["atlas_l1", "atlas_l2", "atlas_fine_cell_type"]], path)


def included_samples() -> pd.DataFrame:
    samples = pd.read_csv(TABLES / "included_samples_46.csv", keep_default_na=False)
    design = pd.read_csv(TABLES / "sample_design_review_46.csv", keep_default_na=False)
    merged = samples.merge(design[["sample_id", "study_accession", "curated_age_stage", "curated_age"]],
                           on="sample_id", how="left", validate="one_to_one")
    merged["n_cells"] = merged["n_cells"].astype(int)
    merged["target_enriched"] = merged["target_enriched"].astype(str).str.lower().eq("true")
    merged["atlas_abundance_eligible"] = merged["atlas_abundance_eligible"].astype(str).str.lower().eq("true")
    merged["study_label"] = merged["study_accession"].map(STUDY_LABEL)
    return merged
