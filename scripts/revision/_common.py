"""Shared paths, resource limits and receipts for the round-1 revision analyses.

Import this module before numpy, pandas, scanpy or torch. It caps BLAS and
OpenMP threads through environment variables, which only take effect before
those libraries load.

Memory rules for every revision job:

* one heavy job at a time, at most 8 threads;
* refuse to start when less than ``MIN_FREE_RAM_GB`` of RAM is available;
* a watchdog stops the process as soon as its resident memory passes the cap
  (the smaller of ``MAX_RAM_GB`` and the RAM available at start minus a
  margin), so a runaway job cannot exhaust system memory;
* the atlas expression matrix is never loaded whole: read ``obs``/``obsm``
  only, or stream ``X`` in row chunks.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

MAX_THREADS = 8
MAX_RAM_GB = 12.0
MAX_GPU_GB = 12.0
MIN_FREE_RAM_GB = 6.0
RAM_MARGIN_GB = 2.0

for _variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_MAX_THREADS",
    "NUMBA_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_variable, str(MAX_THREADS))
# JAX (used by scib-metrics) otherwise reserves most of the GPU at import.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

REVISION_ROOT = ROOT / "outputs" / "cosra" / "revision" / "r1"
RELEASE_ROOT = ROOT / "outputs" / "cosra" / "publication" / "scientific_data_v1.1.0"
TABLES = RELEASE_ROOT / "tables"
FIGURE_SOURCE = RELEASE_ROOT / "figure_source_data"
ATLAS_V11 = ROOT / "outputs" / "cosra" / "atlas" / "v1.1.0" / "cosra_mouse_cochlea_atlas_v1.1.0.h5ad"
ATLAS_V10_DIR = ROOT / "outputs" / "cosra" / "atlas" / "v1.0.0"
COHORT_ROOT = ROOT / "outputs" / "cosra" / "cohorts"

FULL_HASH_LIMIT_BYTES = 512 * 1024 * 1024


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def output_dir(name: str) -> Path:
    path = REVISION_ROOT / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def fingerprint(path: Path) -> dict[str, Any]:
    """SHA-256 for files up to 512 MiB; size and modification time for larger ones."""

    stat = path.stat()
    record: dict[str, Any] = {"path": relative(path), "size_bytes": stat.st_size}
    if stat.st_size <= FULL_HASH_LIMIT_BYTES:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            while chunk := handle.read(8 * 1024 * 1024):
                digest.update(chunk)
        record["sha256"] = digest.hexdigest()
    else:
        record["mtime_ns"] = stat.st_mtime_ns
    return record


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    os.replace(partial, path)


def write_table(frame, path: Path) -> Path:
    """Write a CSV (or Parquet, by suffix) atomically."""

    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    if path.suffix == ".parquet":
        frame.to_parquet(partial, index=False)
    else:
        frame.to_csv(partial, index=False, encoding="utf-8")
    os.replace(partial, path)
    return path


def write_receipt(
    out_dir: Path,
    name: str,
    *,
    inputs: list[Path],
    outputs: list[Path],
    parameters: dict[str, Any] | None = None,
    results: dict[str, Any] | None = None,
    guard_state: dict[str, Any] | None = None,
) -> Path:
    receipt = {
        "analysis": name,
        "created_at": utc_now(),
        "python": sys.version.split()[0],
        "script": relative(Path(sys.argv[0])) if sys.argv and sys.argv[0] else "",
        "parameters": parameters or {},
        "inputs": [fingerprint(path) for path in inputs],
        "outputs": [fingerprint(path) for path in outputs],
        "results": results or {},
        "resources": guard_state or {},
    }
    path = out_dir / f"{name}_receipt.json"
    write_json(path, receipt)
    return path


def _process_tree_rss(process) -> int:
    import psutil

    total = 0
    for item in (process, *process.children(recursive=True)):
        try:
            total += item.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return total


@contextlib.contextmanager
def resource_guard(
    name: str,
    *,
    ram_gb: float = MAX_RAM_GB,
    gpu_gb: float = MAX_GPU_GB,
    min_free_gb: float = MIN_FREE_RAM_GB,
) -> Iterator[dict[str, Any]]:
    """Refuse to start on low memory and hard-stop the process above the RAM cap."""

    import psutil

    available_gb = psutil.virtual_memory().available / 1e9
    if available_gb < min_free_gb:
        raise RuntimeError(
            f"{name}: only {available_gb:.1f} GB RAM available; at least {min_free_gb:.1f} GB is required"
        )
    cap_gb = min(ram_gb, available_gb - RAM_MARGIN_GB)
    state: dict[str, Any] = {
        "job": name,
        "started_at": utc_now(),
        "available_ram_at_start_gb": round(available_gb, 2),
        "ram_cap_gb": round(cap_gb, 2),
        "gpu_cap_gb": gpu_gb,
        "threads": MAX_THREADS,
        "peak_rss_gb": 0.0,
    }
    stop = threading.Event()
    process = psutil.Process(os.getpid())

    def watch() -> None:
        while not stop.wait(0.5):
            try:
                rss_gb = _process_tree_rss(process) / 1e9
            except Exception:
                continue
            state["peak_rss_gb"] = max(state["peak_rss_gb"], round(rss_gb, 3))
            if rss_gb > cap_gb:
                sys.stderr.write(
                    f"\n[resource_guard] {name}: resident memory {rss_gb:.2f} GB passed the "
                    f"{cap_gb:.2f} GB cap; stopping the process.\n"
                )
                sys.stderr.flush()
                os._exit(3)

    watcher = threading.Thread(target=watch, name=f"guard-{name}", daemon=True)
    watcher.start()
    try:
        yield state
    finally:
        stop.set()
        watcher.join(timeout=2.0)
        state["ended_at"] = utc_now()
        torch = sys.modules.get("torch")
        if torch is not None:
            try:
                if torch.cuda.is_available() and torch.cuda.is_initialized():
                    state["peak_gpu_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 1e9, 3)
            except Exception:
                pass
        write_json(REVISION_ROOT / "resource_usage" / f"{name}.json", state)


def _attr(node, key: str, default: str = "") -> str:
    value = node.attrs.get(key, default)
    return value.decode() if isinstance(value, bytes) else str(value)


def h5_read_node(node):
    """Read one AnnData-encoded array (plain, categorical or nullable) with h5py only."""

    import h5py
    import numpy as np

    def strings(values):
        return np.asarray([v.decode() if isinstance(v, bytes) else str(v) for v in values], dtype=object)

    if isinstance(node, h5py.Dataset):
        values = node[:]
        return strings(values) if values.dtype.kind in "OSU" else values
    encoding = _attr(node, "encoding-type")
    if encoding == "categorical":
        categories = h5_read_node(node["categories"])
        codes = node["codes"][:]
        result = np.empty(len(codes), dtype=object)
        valid = codes >= 0
        result[valid] = np.asarray(categories, dtype=object)[codes[valid]]
        result[~valid] = None
        return result
    if encoding.startswith("nullable"):
        values = h5_read_node(node["values"])
        mask = node["mask"][:].astype(bool)
        if encoding == "nullable-string-array":
            values = np.asarray(values, dtype=object)
            values[mask] = None
            return values
        values = values.astype(float) if mask.any() else values
        if mask.any():
            values[mask] = np.nan
        return values
    raise ValueError(f"unsupported AnnData encoding {encoding!r} at {node.name}")


def h5_read_obs(path: Path, columns: list[str], *, group: str = "obs"):
    """Read selected obs (or var) columns of an H5AD into a DataFrame without touching X."""

    import h5py
    import pandas as pd

    with h5py.File(path, "r") as handle:
        frame = handle[group]
        index_name = _attr(frame, "_index", "_index")
        data = {column: h5_read_node(frame[column]) for column in columns}
        index = h5_read_node(frame[index_name])
    result = pd.DataFrame(data, index=pd.Index(index, name=index_name))
    return result


def cosra_functions(module: str, names: list[str]) -> dict[str, Any]:
    """Return named functions from a cosra module.

    Imports the module when the cosra package is importable (Python 3.12
    analysis environment); otherwise executes the functions' source verbatim
    from the module file, so older interpreters use the identical code.
    """

    import importlib

    try:
        imported = importlib.import_module(f"cosra.{module}")
        return {name: getattr(imported, name) for name in names}
    except Exception:
        import ast
        import math

        import numpy as np
        import pandas as pd

        source = (ROOT / "cosra" / f"{module}.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        blocks = [ast.get_source_segment(source, node) for node in tree.body
                  if isinstance(node, ast.FunctionDef) and node.name in names]
        namespace: dict[str, Any] = {"np": np, "pd": pd, "math": math, "Any": Any}
        exec("from __future__ import annotations\n" + "\n\n".join(blocks), namespace)
        missing = [name for name in names if name not in namespace]
        if missing:
            raise ImportError(f"functions not found in cosra/{module}.py: {missing}")
        return {name: namespace[name] for name in names}


def limit_torch_gpu(gpu_gb: float = MAX_GPU_GB) -> None:
    """Cap this process's share of GPU memory (no-op without CUDA)."""

    import torch

    if torch.cuda.is_available():
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, gpu_gb * 1e9 / total), 0)
