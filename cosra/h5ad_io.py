"""Narrow H5AD readers that never materialise unused expression layers."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
from scipy import sparse

from .utils import file_fingerprint


def decode_scalar(value: Any) -> str:
    if isinstance(value, (bytes, np.bytes_)):
        return bytes(value).decode("utf-8", errors="replace")
    return str(value)


def decode_array(values: np.ndarray) -> list[str]:
    return [decode_scalar(value) for value in values]


def read_encoded_array(node: h5py.Group | h5py.Dataset) -> np.ndarray:
    if isinstance(node, h5py.Dataset):
        values = node[:]
        if values.dtype.kind in {"O", "S", "U"}:
            return np.asarray(decode_array(values), dtype=object)
        return np.asarray(values)
    encoding = decode_scalar(node.attrs.get("encoding-type", ""))
    if encoding in {"nullable-string-array", "string-array"} and "values" in node:
        values = np.asarray(decode_array(node["values"][:]), dtype=object)
        if "mask" in node:
            values[np.asarray(node["mask"][:], dtype=bool)] = None
        return values
    if encoding == "categorical" or {"categories", "codes"}.issubset(node.keys()):
        categories = decode_array(node["categories"][:])
        codes = np.asarray(node["codes"][:], dtype=np.int64)
        values = np.empty(len(codes), dtype=object)
        valid = (codes >= 0) & (codes < len(categories))
        values[~valid] = None
        values[valid] = [categories[code] for code in codes[valid]]
        return values
    raise ValueError(f"unsupported H5AD dataframe column encoding: {encoding}")


def read_dataframe(group: h5py.Group) -> pd.DataFrame:
    index_key = decode_scalar(group.attrs.get("_index", "_index"))
    index_values = ["" if value is None else str(value) for value in read_encoded_array(group[index_key])]
    ordered = [decode_scalar(value) for value in group.attrs.get("column-order", [])]
    columns = [name for name in ordered if name in group and name != index_key]
    columns += [name for name in group.keys() if name not in columns and name != index_key]
    frame = pd.DataFrame(
        {name: read_encoded_array(group[name]) for name in columns}, index=index_values
    )
    frame.index.name = index_key
    return frame


def read_obs(path: Path) -> pd.DataFrame:
    with h5py.File(path, "r") as handle:
        return read_dataframe(handle["obs"])


def read_var(path: Path) -> pd.DataFrame:
    with h5py.File(path, "r") as handle:
        return read_dataframe(handle["var"])


def sparse_shape(group: h5py.Group) -> tuple[int, int]:
    shape = group.attrs.get("shape")
    if shape is None or len(shape) != 2:
        raise ValueError("sparse matrix group lacks a two-dimensional shape")
    return int(shape[0]), int(shape[1])


def read_sparse_group(group: h5py.Group, *, require_integer: bool = True) -> sparse.csr_matrix:
    encoding = decode_scalar(group.attrs.get("encoding-type", ""))
    shape = sparse_shape(group)
    data = np.asarray(group["data"][:])
    indices = np.asarray(group["indices"][:], dtype=np.int32)
    indptr = np.asarray(group["indptr"][:], dtype=np.int64)
    if not np.isfinite(data).all() or (data < 0).any():
        raise ValueError("Unique count matrix contains non-finite or negative values")
    if require_integer:
        rounded = np.rint(data)
        if not np.allclose(data, rounded, rtol=0, atol=1e-5):
            raise ValueError("Unique count matrix is not integer-valued")
        if rounded.max(initial=0) > np.iinfo(np.int32).max:
            raise OverflowError("count exceeds int32 range")
        data = rounded.astype(np.int32, copy=False)
    if encoding == "csc_matrix":
        matrix = sparse.csc_matrix((data, indices, indptr), shape=shape)
        return matrix.tocsr()
    if encoding == "csr_matrix":
        return sparse.csr_matrix((data, indices, indptr), shape=shape)
    raise ValueError(f"unsupported sparse encoding: {encoding}")


def read_unique_counts(path: Path) -> sparse.csr_matrix:
    with h5py.File(path, "r") as handle:
        return read_sparse_group(handle["X"], require_integer=True)


def inspect_h5ad(path: Path, *, full_hash: bool = False, scan_counts: bool = False) -> dict[str, Any]:
    report: dict[str, Any] = file_fingerprint(path, full_hash=full_hash)
    report.update({"readable": False, "errors": []})
    try:
        with h5py.File(path, "r") as handle:
            required = {"X", "obs", "var"}
            missing = sorted(required - set(handle.keys()))
            if missing:
                raise ValueError(f"missing root groups: {missing}")
            x_shape = sparse_shape(handle["X"])
            obs = handle["obs"]
            var = handle["var"]
            obs_index = decode_scalar(obs.attrs.get("_index", "_index"))
            var_index = decode_scalar(var.attrs.get("_index", "_index"))
            obs_names = [
                "" if value is None else str(value)
                for value in read_encoded_array(obs[obs_index])
            ]
            var_names = [
                "" if value is None else str(value)
                for value in read_encoded_array(var[var_index])
            ]
            n_obs = len(obs_names)
            n_vars = len(var_names)
            report.update(
                {
                    "readable": True,
                    "n_obs": n_obs,
                    "n_vars": n_vars,
                    "x_shape": list(x_shape),
                    "x_encoding": decode_scalar(handle["X"].attrs.get("encoding-type", "")),
                    "x_dtype": str(handle["X"]["data"].dtype),
                    "x_nnz": int(handle["X"]["data"].shape[0]),
                    "shape_consistent": x_shape == (n_obs, n_vars),
                    "layers_present": sorted(handle.get("layers", {}).keys()),
                    "source_cell_type_audit_only": True,
                }
            )
            report["obs_names_unique"] = len(obs_names) == len(set(obs_names))
            report["var_names_unique"] = len(var_names) == len(set(var_names))
            report["var_ensembl_mouse_fraction"] = (
                sum(name.startswith("ENSMUSG") for name in var_names) / len(var_names) if var_names else math.nan
            )
            if scan_counts:
                data = np.asarray(handle["X"]["data"][:])
                report.update(
                    {
                        "counts_nonnegative": bool((data >= 0).all()),
                        "counts_finite": bool(np.isfinite(data).all()),
                        "counts_integer_valued": bool(np.allclose(data, np.rint(data), rtol=0, atol=1e-5)),
                    }
                )
    except Exception as exc:
        report["errors"].append(f"{type(exc).__name__}: {exc}")
    return report


def resolve_source_path(project_root: Path, relative_or_absolute: str) -> Path:
    path = Path(relative_or_absolute)
    return path.resolve() if path.is_absolute() else (project_root / path).resolve()
