"""Low-memory validation for one exported CoSRA cohort."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import anndata as ad
import h5py
import numpy as np
from PIL import Image

from cosra.config import load_config
from cosra.utils import write_json_atomic


REQUIRED_OBS = {
    "sample_id",
    "source_cell_id",
    "qc_pass",
    "doublet_confirmed",
    "cluster",
    "cosra_cell_type_id",
    "cell_type_level_1",
    "cell_type_level_2",
    "cell_type_level_3",
    "cell_type",
    "cell_state",
    "annotation_confidence",
    "catalog_version",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def validate(cohort_id: str) -> dict[str, Any]:
    config = load_config()
    cohort_dir = config.paths.output_dir / "cohorts" / cohort_id
    manifest_path = cohort_dir / f"{cohort_id}.manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    h5ad_path = cohort_dir / f"{cohort_id}.annotated.h5ad"
    failures: list[str] = []
    adata = ad.read_h5ad(h5ad_path, backed="r")
    shape = [int(adata.n_obs), int(adata.n_vars)]
    if shape != [int(manifest["n_cells"]), int(manifest["n_genes"])]:
        failures.append("shape does not match manifest")
    if adata.raw is not None:
        failures.append(".raw must be absent")
    missing_obs = sorted(REQUIRED_OBS - set(adata.obs.columns))
    if missing_obs:
        failures.append(f"missing obs columns: {missing_obs}")
    if not adata.obs_names.is_unique:
        failures.append("obs names are not unique")
    expected_obsm = {"X_pca", "X_chosen", "X_umap"}
    if not expected_obsm.issubset(adata.obsm.keys()):
        failures.append("required obsm representations are missing")
    for key in adata.obsm.keys():
        if adata.obsm[key].shape[0] != adata.n_obs:
            failures.append(f"obsm/{key} row count mismatch")
    for key in adata.obsp.keys():
        if adata.obsp[key].shape != (adata.n_obs, adata.n_obs):
            failures.append(f"obsp/{key} shape mismatch")
    adata.file.close()

    x_min: int | None = None
    x_max: int | None = None
    with h5py.File(h5ad_path, "r") as handle:
        layer_keys = list(handle["layers"].keys())
        if layer_keys:
            failures.append(f"unexpected layers: {layer_keys}")
        data = handle["X/data"]
        if not np.issubdtype(data.dtype, np.integer):
            failures.append(f"X/data is not integer: {data.dtype}")
        for start in range(0, data.shape[0], 2_000_000):
            values = data[start : min(start + 2_000_000, data.shape[0])]
            if values.size:
                current_min = int(values.min())
                current_max = int(values.max())
                x_min = current_min if x_min is None else min(x_min, current_min)
                x_max = current_max if x_max is None else max(x_max, current_max)
        if x_min is not None and x_min < 0:
            failures.append("negative counts detected")

    if h5ad_path.stat().st_size != int(manifest["h5ad_size_bytes"]):
        failures.append("H5AD size does not match manifest")
    if _sha256(h5ad_path) != manifest["h5ad_sha256"]:
        failures.append("H5AD sha256 does not match manifest")

    figure_dir = cohort_dir / "figures"
    figure_manifest = json.loads((figure_dir / "figure_manifest.json").read_text(encoding="utf-8"))
    if len(figure_manifest["figures"]) != 15:
        failures.append("figure manifest does not contain 15 figures")
    figure_checks: list[dict[str, Any]] = []
    for item in figure_manifest["figures"]:
        image_path = figure_dir / item["figure"]
        source_path = figure_dir / item["source"]
        if not image_path.exists() or not source_path.exists():
            failures.append(f"missing figure/source pair: {item}")
            continue
        with Image.open(image_path) as image:
            dpi = tuple(round(float(value), 1) for value in image.info.get("dpi", ()))
            if len(dpi) != 2 or any(abs(value - 600.0) > 1.0 for value in dpi):
                failures.append(f"incorrect DPI for {image_path.name}: {dpi}")
            figure_checks.append({"figure": image_path.name, "dpi": list(dpi)})
        if item.get("status") not in {"complete", "not_applicable"}:
            failures.append(f"invalid figure status: {item}")

    partials = [str(path) for path in config.paths.output_dir.rglob("*.partial")]
    if partials:
        failures.append(f"partial artifacts remain: {partials[:5]}")
    report = {
        "schema_version": 1,
        "cohort_id": cohort_id,
        "passed": not failures,
        "failures": failures,
        "shape": shape,
        "x_min_nonzero": x_min,
        "x_max": x_max,
        "x_dtype": manifest["x_dtype"],
        "h5ad_sha256": manifest["h5ad_sha256"],
        "n_figures": len(figure_checks),
        "figure_dpi": 600,
    }
    write_json_atomic(cohort_dir / f"{cohort_id}.validation.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", required=True)
    args = parser.parse_args()
    report = validate(args.cohort)
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
