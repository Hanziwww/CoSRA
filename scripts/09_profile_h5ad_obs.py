"""Profile ``obs`` across the downloaded inner-ear scBaseCount H5AD files.

The profiler deliberately uses h5py instead of materialising AnnData objects.  It
never reads ``X`` or any layer and holds at most one obs vector in memory.  The
outputs are flat, auditable tables suitable for both programmatic reuse and the
review workbook built by ``10_build_sample_master.py``.

Outputs (under ``data/processed/obs_profile`` by default)
  obs_file_summary.csv          one row per H5AD file
  obs_column_summary.csv        one row per file x obs column
  obs_categorical_counts.csv    exact categorical counts per file and globally
  obs_numeric_summary.csv       exact numeric quantiles per file
  obs_numeric_histograms.csv    20-bin per-file and 50-bin global histograms
  obs_global_column_summary.csv one row per obs column, pooled across files
  obs_profile_manifest.json     run configuration and integrity checks
  docs/reports/obs_profile.md        concise audit report
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import h5py
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_H5AD_DIR = ROOT / "data" / "h5ad"
DEFAULT_METADATA = ROOT / "data" / "processed" / "inner_ear_samples_full.csv"
DEFAULT_OUT_DIR = ROOT / "data" / "processed" / "obs_profile"
DEFAULT_REPORT = ROOT / "docs" / "reports" / "obs_profile.md"

QUANTILES = (
    ("p01", 0.01),
    ("p05", 0.05),
    ("p25", 0.25),
    ("median", 0.50),
    ("p75", 0.75),
    ("p95", 0.95),
    ("p99", 0.99),
)

# Empty strings in the two annotation categoricals are source-level missing
# values, although AnnData stores them as an ordinary category with code 0.
TEXT_MISSING = {
    "",
    "-",
    "--",
    "n/a",
    "na",
    "nan",
    "none",
    "null",
    "missing",
    "unknown",
    "not available",
    "not provided",
    "not specified",
    "unspecified",
}
MISSING_LABEL = "<missing>"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h5ad-dir", type=Path, default=DEFAULT_H5AD_DIR)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--file-hist-bins", type=int, default=20)
    parser.add_argument("--global-hist-bins", type=int, default=50)
    return parser.parse_args()


def decode_text(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.bytes_):
        return bytes(value).decode("utf-8", errors="replace")
    return str(value)


def decode_attr_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (str, bytes, np.bytes_)):
        return [decode_text(value)]
    return [decode_text(v) for v in value]


def is_text_missing(value: str) -> bool:
    return value.strip().lower() in TEXT_MISSING


def obs_columns(obs: h5py.Group) -> list[str]:
    ordered = decode_attr_list(obs.attrs.get("column-order"))
    available = [key for key in obs.keys() if key != obs.attrs.get("_index", "_index")]
    return [key for key in ordered if key in available] + [
        key for key in available if key not in ordered
    ]


def frame_length(group: h5py.Group) -> int:
    index_key = decode_text(group.attrs.get("_index", "_index"))
    return int(group[index_key].shape[0])


def matrix_shape(node: h5py.Group | h5py.Dataset) -> tuple[int, int]:
    shape = node.attrs.get("shape") if isinstance(node, h5py.Group) else node.shape
    if shape is None or len(shape) != 2:
        raise ValueError("X does not expose a two-dimensional shape")
    return int(shape[0]), int(shape[1])


def numeric_stats(values: np.ndarray) -> tuple[dict[str, Any], np.ndarray]:
    arr = np.asarray(values)
    if np.issubdtype(arr.dtype, np.floating):
        finite_mask = np.isfinite(arr)
        finite = arr[finite_mask]
        n_infinite = int(np.isinf(arr).sum())
        n_missing = int(np.isnan(arr).sum())
    else:
        finite = arr
        n_infinite = 0
        n_missing = 0

    finite = np.asarray(finite)
    n_finite = int(finite.size)
    result: dict[str, Any] = {
        "n_values": int(arr.size),
        "n_nonmissing": n_finite + n_infinite,
        "n_missing": n_missing,
        "missing_rate": n_missing / int(arr.size) if arr.size else math.nan,
        "n_finite": n_finite,
        "n_infinite": n_infinite,
        "n_zero": int((finite == 0).sum()) if n_finite else 0,
        "zero_rate_finite": float((finite == 0).mean()) if n_finite else math.nan,
        "n_negative": int((finite < 0).sum()) if n_finite else 0,
        "min": math.nan,
        "max": math.nan,
        "mean": math.nan,
        "std_population": math.nan,
        "n_unique_observed": 0,
    }
    for label, _ in QUANTILES:
        result[label] = math.nan

    if n_finite:
        # Convert only the current obs vector; expression data are never touched.
        as_float = finite.astype(np.float64, copy=False)
        result.update(
            {
                "min": float(np.min(as_float)),
                "max": float(np.max(as_float)),
                "mean": float(np.mean(as_float)),
                "std_population": float(np.std(as_float, ddof=0)),
                "n_unique_observed": int(np.unique(finite).size),
            }
        )
        qs = np.quantile(as_float, [q for _, q in QUANTILES])
        for (label, _), value in zip(QUANTILES, qs, strict=True):
            result[label] = float(value)
    return result, finite


def histogram_rows(
    values: np.ndarray,
    bins: int,
    *,
    scope: str,
    column: str,
    srx_accession: str = "",
) -> list[dict[str, Any]]:
    if values.size == 0:
        return []
    as_float = values.astype(np.float64, copy=False)
    low = float(np.min(as_float))
    high = float(np.max(as_float))
    if low == high:
        return [
            {
                "scope": scope,
                "srx_accession": srx_accession,
                "column": column,
                "bin_index": 1,
                "bin_left": low,
                "bin_right": high,
                "right_edge_inclusive": True,
                "count": int(as_float.size),
                "fraction_finite": 1.0,
            }
        ]
    counts, edges = np.histogram(as_float, bins=bins, range=(low, high))
    total = int(counts.sum())
    return [
        {
            "scope": scope,
            "srx_accession": srx_accession,
            "column": column,
            "bin_index": i + 1,
            "bin_left": float(edges[i]),
            "bin_right": float(edges[i + 1]),
            "right_edge_inclusive": i == len(counts) - 1,
            "count": int(count),
            "fraction_finite": int(count) / total if total else math.nan,
        }
        for i, count in enumerate(counts)
    ]


def categorical_profile(
    node: h5py.Group,
) -> tuple[dict[str, Any], list[tuple[str, int]]]:
    categories = [decode_text(value) for value in node["categories"][:]]
    codes = np.asarray(node["codes"][:])
    invalid_mask = (codes < 0) | (codes >= len(categories))
    valid_codes = codes[~invalid_mask]
    bincount = (
        np.bincount(valid_codes.astype(np.int64), minlength=len(categories))
        if valid_codes.size
        else np.zeros(len(categories), dtype=np.int64)
    )

    counts: Counter[str] = Counter()
    missing = int(invalid_mask.sum())
    for category, count in zip(categories, bincount, strict=True):
        n = int(count)
        if not n:
            continue
        if is_text_missing(category):
            missing += n
        else:
            counts[category] += n

    observed = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    n_values = int(codes.size)
    nonmissing = n_values - missing
    profile = {
        "n_values": n_values,
        "n_nonmissing": nonmissing,
        "n_missing": missing,
        "missing_rate": missing / n_values if n_values else math.nan,
        "n_unique_observed": len(counts),
        "n_defined_categories": len(categories),
        "constant_value": observed[0][0] if len(observed) == 1 and missing == 0 else "",
        "top_values_preview": " | ".join(
            f"{value} ({count:,})" for value, count in observed[:8]
        ),
    }
    value_counts = observed.copy()
    if missing:
        value_counts.append((MISSING_LABEL, missing))
    return profile, value_counts


def read_metadata(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["srx_accession", "obs_count"])
    frame = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    if "srx_accession" not in frame.columns:
        raise ValueError(f"metadata lacks srx_accession: {path}")
    if frame["srx_accession"].duplicated().any():
        duplicates = frame.loc[frame["srx_accession"].duplicated(), "srx_accession"].tolist()
        raise ValueError(f"metadata has duplicate SRX rows: {duplicates[:10]}")
    return frame.set_index("srx_accession", drop=False)


def join_nonempty(values: Iterable[Any], sep: str = "; ") -> str:
    seen: list[str] = []
    for value in values:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            continue
        text = str(value).strip()
        if text and text.lower() != "nan" and text not in seen:
            seen.append(text)
    return sep.join(seen)


def pooled_numeric(
    files: list[Path], column: str, bins: int
) -> tuple[dict[str, Any], list[dict[str, Any]], int]:
    parts: list[np.ndarray] = []
    peak_vector_bytes = 0
    for path in files:
        with h5py.File(path, "r") as handle:
            node = handle["obs"].get(column)
            if not isinstance(node, h5py.Dataset) or not np.issubdtype(node.dtype, np.number):
                continue
            values = np.asarray(node[:])
            peak_vector_bytes = max(peak_vector_bytes, int(values.nbytes))
            if values.size:
                parts.append(values)
    pooled = np.concatenate(parts) if parts else np.asarray([], dtype=np.float64)
    stats, finite = numeric_stats(pooled)
    hist = histogram_rows(finite, bins, scope="global", column=column)
    # During concatenate, the per-file parts and the pooled array coexist.
    pooled_peak = sum(int(part.nbytes) for part in parts) + int(pooled.nbytes)
    return stats, hist, max(peak_vector_bytes, pooled_peak)


def build_report(
    file_df: pd.DataFrame,
    global_df: pd.DataFrame,
    metadata_count: int,
    output_sizes: dict[str, int],
) -> str:
    total_cells = int(file_df["h5ad_n_obs"].sum())
    count_match = int(file_df["obs_count_matches_metadata"].fillna(False).sum())
    readable = int((file_df["file_read_status"] == "ok").sum())
    annotated = int((file_df["cell_type_nonmissing_cells"] > 0).sum())
    categorical = global_df[global_df["logical_type"] == "categorical"]["column"].tolist()
    numeric = global_df[global_df["logical_type"] == "numeric"]["column"].tolist()
    size_mb = sum(output_sizes.values()) / 1_000_000

    return f"""# Source observation audit

The audit opened {readable} of {len(file_df)} H5AD files and counted {total_cells:,} observations. The metadata inventory contains {metadata_count} samples. Observation counts agreed for {count_match}/{len(file_df)} files.

Categorical fields include {', '.join(categorical)}. Numeric fields include {', '.join(numeric)}. Source cell-type labels were present in {annotated}/{len(file_df)} files. Empty categories count as missing.

| File | Contents |
| --- | --- |
| `obs_file_summary.csv` | Integrity, shape, field schema, label coverage and agreement with the inventory |
| `obs_column_summary.csv` | Missingness, distinct values and summaries per field and file |
| `obs_categorical_counts.csv` | Exact counts for each category, including `<missing>` |
| `obs_numeric_summary.csv` | Exact within-file quantiles for the six numeric fields |
| `obs_numeric_histograms.csv` | Histograms with 20 bins per file and 50 bins overall |
| `obs_global_column_summary.csv` | Field statistics across the collection |
| `obs_profile_manifest.json` | Run settings, coverage and output sizes |

The tables occupy {size_mb:.2f} MB. The audit reads observations one vector at a time and pools one numeric field at a time for exact quantiles. The cell-type fields describe labels supplied by scBaseCount. QC fields describe values stored in each H5AD. The audit reads only observation metadata and retains all cells.
"""


def main() -> None:
    args = parse_args()
    started = time.monotonic()
    files = sorted(args.h5ad_dir.glob("*.h5ad"))
    if not files:
        raise FileNotFoundError(f"no H5AD files found in {args.h5ad_dir}")
    metadata = read_metadata(args.metadata)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)

    file_rows: list[dict[str, Any]] = []
    column_rows: list[dict[str, Any]] = []
    categorical_rows: list[dict[str, Any]] = []
    numeric_rows: list[dict[str, Any]] = []
    histogram: list[dict[str, Any]] = []
    global_categorical: defaultdict[str, Counter[str]] = defaultdict(Counter)
    schema_signatures: Counter[tuple[str, ...]] = Counter()
    logical_types: defaultdict[str, set[str]] = defaultdict(set)
    stored_dtypes: defaultdict[str, set[str]] = defaultdict(set)
    column_file_counts: Counter[str] = Counter()
    peak_obs_vector_bytes = 0

    for index, path in enumerate(files, start=1):
        srx = path.stem
        row: dict[str, Any] = {
            "srx_accession": srx,
            "file_name": path.name,
            "relative_path": path.relative_to(ROOT).as_posix()
            if path.is_relative_to(ROOT)
            else str(path),
            "file_size_bytes": path.stat().st_size,
            "file_size_mb": path.stat().st_size / 1_000_000,
            "file_read_status": "error",
            "file_error": "",
        }
        try:
            with h5py.File(path, "r") as handle:
                obs = handle["obs"]
                columns = obs_columns(obs)
                schema_signatures[tuple(columns)] += 1
                n_obs = frame_length(obs)
                n_vars = frame_length(handle["var"])
                x_n_obs, x_n_vars = matrix_shape(handle["X"])
                row.update(
                    {
                        "file_read_status": "ok",
                        "h5ad_n_obs": n_obs,
                        "h5ad_n_vars": n_vars,
                        "x_n_obs": x_n_obs,
                        "x_n_vars": x_n_vars,
                        "shape_consistent": n_obs == x_n_obs and n_vars == x_n_vars,
                        "obs_column_count": len(columns),
                        "obs_columns": "; ".join(columns),
                        "x_encoding": decode_text(handle["X"].attrs.get("encoding-type", "dense")),
                        "layer_count": len(handle.get("layers", {})),
                        "layers": "; ".join(sorted(handle.get("layers", {}).keys())),
                    }
                )

                srx_values: list[str] = []
                for position, column in enumerate(columns, start=1):
                    node = obs[column]
                    base = {
                        "srx_accession": srx,
                        "file_name": path.name,
                        "column_position": position,
                        "column": column,
                        "n_obs_file": n_obs,
                        "storage_encoding": decode_text(node.attrs.get("encoding-type", "")),
                    }
                    column_file_counts[column] += 1
                    if isinstance(node, h5py.Group) and {"categories", "codes"}.issubset(node.keys()):
                        logical_type = "categorical"
                        stored_dtype = str(node["codes"].dtype)
                        profile, counts = categorical_profile(node)
                        summary = {
                            **base,
                            "logical_type": logical_type,
                            "stored_dtype": stored_dtype,
                            **profile,
                        }
                        if column == "SRX_accession":
                            srx_values = [value for value, count in counts if value != MISSING_LABEL and count]
                        for value, count in counts:
                            categorical_rows.append(
                                {
                                    "scope": "file",
                                    "srx_accession": srx,
                                    "column": column,
                                    "value": value,
                                    "count": count,
                                    "fraction_all_cells": count / n_obs if n_obs else math.nan,
                                }
                            )
                            global_categorical[column][value] += count
                    elif isinstance(node, h5py.Dataset) and np.issubdtype(node.dtype, np.number):
                        logical_type = "numeric"
                        stored_dtype = str(node.dtype)
                        values = np.asarray(node[:])
                        peak_obs_vector_bytes = max(peak_obs_vector_bytes, int(values.nbytes))
                        profile, finite = numeric_stats(values)
                        summary = {
                            **base,
                            "logical_type": logical_type,
                            "stored_dtype": stored_dtype,
                            "n_defined_categories": math.nan,
                            "constant_value": "",
                            "top_values_preview": "",
                            **profile,
                        }
                        numeric_rows.append(summary.copy())
                        histogram.extend(
                            histogram_rows(
                                finite,
                                args.file_hist_bins,
                                scope="file",
                                column=column,
                                srx_accession=srx,
                            )
                        )
                    else:
                        logical_type = "other"
                        stored_dtype = str(getattr(node, "dtype", "group"))
                        summary = {
                            **base,
                            "logical_type": logical_type,
                            "stored_dtype": stored_dtype,
                            "n_values": n_obs,
                            "n_nonmissing": math.nan,
                            "n_missing": math.nan,
                            "missing_rate": math.nan,
                            "n_unique_observed": math.nan,
                            "n_defined_categories": math.nan,
                            "constant_value": "",
                            "top_values_preview": "",
                        }
                    logical_types[column].add(logical_type)
                    stored_dtypes[column].add(stored_dtype)
                    column_rows.append(summary)

                row["srx_obs_values"] = "; ".join(srx_values)
                row["srx_accession_consistent"] = srx_values == [srx]
                cell_row = next(
                    (r for r in reversed(column_rows) if r["srx_accession"] == srx and r["column"] == "cell_type"),
                    None,
                )
                onto_row = next(
                    (
                        r
                        for r in reversed(column_rows)
                        if r["srx_accession"] == srx and r["column"] == "cell_ontology_term_id"
                    ),
                    None,
                )
                row["cell_type_nonmissing_cells"] = int(cell_row["n_nonmissing"]) if cell_row else 0
                row["cell_type_annotation_rate"] = (
                    float(cell_row["n_nonmissing"]) / n_obs if cell_row and n_obs else math.nan
                )
                row["cell_type_n_unique"] = int(cell_row["n_unique_observed"]) if cell_row else 0
                row["cell_type_top_values"] = cell_row["top_values_preview"] if cell_row else ""
                row["cell_ontology_nonmissing_cells"] = int(onto_row["n_nonmissing"]) if onto_row else 0
                row["cell_ontology_annotation_rate"] = (
                    float(onto_row["n_nonmissing"]) / n_obs if onto_row and n_obs else math.nan
                )
                row["cell_ontology_n_unique"] = int(onto_row["n_unique_observed"]) if onto_row else 0
        except Exception as exc:  # keep a complete inventory even when one file is bad
            row["file_error"] = f"{type(exc).__name__}: {exc}"

        if srx in metadata.index:
            meta = metadata.loc[srx]
            expected = pd.to_numeric(pd.Series([meta.get("obs_count")]), errors="coerce").iloc[0]
            row["metadata_row_present"] = True
            row["metadata_obs_count"] = None if pd.isna(expected) else int(expected)
            row["obs_count_matches_metadata"] = (
                False
                if pd.isna(expected) or row.get("h5ad_n_obs") is None
                else int(expected) == int(row["h5ad_n_obs"])
            )
            for key in (
                "organism",
                "study_accession",
                "gse_accession",
                "biosample",
                "gsm_accession",
                "mapped_region",
                "sample_kind",
                "tissue",
                "disease",
                "perturbation",
            ):
                if key in metadata.columns:
                    row[key] = meta.get(key)
        else:
            row["metadata_row_present"] = False
            row["metadata_obs_count"] = None
            row["obs_count_matches_metadata"] = False
        file_rows.append(row)
        if index % 25 == 0 or index == len(files):
            print(f"profiled {index}/{len(files)} files", flush=True)

    # Pool one numeric field at a time.  This adds a second obs-only pass but keeps
    # peak memory near one field across all 1.33M cells instead of six fields.
    global_rows: list[dict[str, Any]] = []
    numeric_columns = sorted(
        column for column, types in logical_types.items() if types == {"numeric"}
    )
    for column in numeric_columns:
        stats, pooled_hist, peak = pooled_numeric(files, column, args.global_hist_bins)
        peak_obs_vector_bytes = max(peak_obs_vector_bytes, peak)
        histogram.extend(pooled_hist)
        global_rows.append(
            {
                "column": column,
                "logical_type": "numeric",
                "files_present": column_file_counts[column],
                "files_total": len(files),
                "file_presence_rate": column_file_counts[column] / len(files),
                "stored_dtypes": "; ".join(sorted(stored_dtypes[column])),
                **stats,
            }
        )

    for column in sorted(global_categorical):
        counts = global_categorical[column]
        missing = counts.get(MISSING_LABEL, 0)
        valid_counts = {key: value for key, value in counts.items() if key != MISSING_LABEL}
        total = sum(counts.values())
        nonmissing = total - missing
        ordered = sorted(valid_counts.items(), key=lambda item: (-item[1], item[0]))
        global_rows.append(
            {
                "column": column,
                "logical_type": "categorical",
                "files_present": column_file_counts[column],
                "files_total": len(files),
                "file_presence_rate": column_file_counts[column] / len(files),
                "stored_dtypes": "; ".join(sorted(stored_dtypes[column])),
                "n_values": total,
                "n_nonmissing": nonmissing,
                "n_missing": missing,
                "missing_rate": missing / total if total else math.nan,
                "n_finite": math.nan,
                "n_infinite": math.nan,
                "n_zero": math.nan,
                "zero_rate_finite": math.nan,
                "n_negative": math.nan,
                "min": math.nan,
                "p01": math.nan,
                "p05": math.nan,
                "p25": math.nan,
                "median": math.nan,
                "p75": math.nan,
                "p95": math.nan,
                "p99": math.nan,
                "max": math.nan,
                "mean": math.nan,
                "std_population": math.nan,
                "n_unique_observed": len(valid_counts),
                "top_values_preview": " | ".join(
                    f"{value} ({count:,})" for value, count in ordered[:12]
                ),
            }
        )
        for value, count in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
            categorical_rows.append(
                {
                    "scope": "global",
                    "srx_accession": "",
                    "column": column,
                    "value": value,
                    "count": count,
                    "fraction_all_cells": count / total if total else math.nan,
                }
            )

    file_df = pd.DataFrame(file_rows).sort_values("srx_accession")
    column_df = pd.DataFrame(column_rows).sort_values(["srx_accession", "column_position"])
    categorical_df = pd.DataFrame(categorical_rows).sort_values(
        ["scope", "column", "srx_accession", "count", "value"],
        ascending=[True, True, True, False, True],
    )
    numeric_df = pd.DataFrame(numeric_rows).sort_values(["srx_accession", "column"])
    histogram_df = pd.DataFrame(histogram).sort_values(
        ["scope", "column", "srx_accession", "bin_index"]
    )
    global_df = pd.DataFrame(global_rows).sort_values(["logical_type", "column"])

    outputs = {
        "obs_file_summary.csv": file_df,
        "obs_column_summary.csv": column_df,
        "obs_categorical_counts.csv": categorical_df,
        "obs_numeric_summary.csv": numeric_df,
        "obs_numeric_histograms.csv": histogram_df,
        "obs_global_column_summary.csv": global_df,
    }
    output_sizes: dict[str, int] = {}
    for name, frame in outputs.items():
        path = args.out_dir / name
        frame.to_csv(path, index=False, encoding="utf-8-sig")
        output_sizes[name] = path.stat().st_size

    metadata_srx = set(metadata.index)
    file_srx = {path.stem for path in files}
    manifest = {
        "schema_version": 1,
        "input_h5ad_dir": str(args.h5ad_dir.resolve()),
        "input_metadata": str(args.metadata.resolve()),
        "n_h5ad_files": len(files),
        "n_metadata_rows": int(len(metadata)),
        "n_readable_files": int((file_df["file_read_status"] == "ok").sum()),
        "total_h5ad_obs": int(file_df["h5ad_n_obs"].fillna(0).sum()),
        "metadata_only_srx": sorted(metadata_srx - file_srx),
        "file_only_srx": sorted(file_srx - metadata_srx),
        "n_obs_count_matches": int(file_df["obs_count_matches_metadata"].fillna(False).sum()),
        "n_shape_consistent": int(file_df["shape_consistent"].fillna(False).sum()),
        "n_srx_accession_consistent": int(file_df["srx_accession_consistent"].fillna(False).sum()),
        "schema_signatures": [
            {"columns": list(columns), "file_count": count}
            for columns, count in schema_signatures.most_common()
        ],
        "file_histogram_bins": args.file_hist_bins,
        "global_histogram_bins": args.global_hist_bins,
        "peak_obs_values_held_bytes_estimate": peak_obs_vector_bytes,
        "expression_matrix_or_layers_read": False,
        "output_sizes_bytes": output_sizes,
        "elapsed_seconds": time.monotonic() - started,
    }
    manifest_path = args.out_dir / "obs_profile_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    output_sizes[manifest_path.name] = manifest_path.stat().st_size

    report = build_report(file_df, global_df, len(metadata), output_sizes)
    args.report.write_text(report, encoding="utf-8")

    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"wrote {args.report}")


if __name__ == "__main__":
    main()
