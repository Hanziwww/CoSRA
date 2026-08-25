"""Read-only structural and optional count-value audit of source H5AD files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .config import CosraConfig
from .h5ad_io import inspect_h5ad, resolve_source_path
from .source_audit import audit_sources
from .utils import atomic_output, utc_now, write_json_atomic


def audit_inputs(
    config: CosraConfig,
    *,
    scope: str = "all",
    full_hash: bool = False,
    scan_counts: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if scope not in {"all", "v1"}:
        raise ValueError("scope must be all or v1")
    project_root = Path(__file__).resolve().parents[1]
    source_path = config.paths.output_dir / "audit" / "source_audit.csv"
    if source_path.exists():
        source = pd.read_csv(source_path, keep_default_na=False)
    else:
        source, _ = audit_sources(config)
    if scope == "v1":
        source = source.loc[source["v1_status"] == "include"].copy()
    rows = []
    for _, row in source.iterrows():
        path = resolve_source_path(project_root, row["local_h5ad_relative_path"])
        result = inspect_h5ad(path, full_hash=full_hash, scan_counts=scan_counts)
        result.update(
            {
                "srx_accession": row["srx_accession"],
                "cohort_id": row["cohort_id"],
                "v1_status": row["v1_status"],
                "expected_n_obs": int(row["obs_count"]),
                "obs_count_matches": result.get("n_obs") == int(row["obs_count"]),
            }
        )
        rows.append(result)
    frame = pd.DataFrame(rows)
    out = config.paths.output_dir / "audit"
    with atomic_output(out / f"input_audit_{scope}.csv") as partial:
        frame.to_csv(partial, index=False, encoding="utf-8")
    report = {
        "schema_version": 1,
        "created_at": utc_now(),
        "scope": scope,
        "full_sha256_computed": full_hash,
        "count_values_scanned": scan_counts,
        "n_files": int(len(frame)),
        "n_readable": int(frame.get("readable", pd.Series(dtype=bool)).fillna(False).sum()),
        "n_shape_consistent": int(frame.get("shape_consistent", pd.Series(dtype=bool)).fillna(False).sum()),
        "n_obs_count_matches": int(frame.get("obs_count_matches", pd.Series(dtype=bool)).fillna(False).sum()),
        "expression_layers_read": False,
        "unique_count_layer_read": bool(scan_counts),
    }
    write_json_atomic(out / f"input_audit_{scope}_manifest.json", report)
    return frame, report
