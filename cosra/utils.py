"""Small, auditable helpers shared by CoSRA stages."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import warnings
from datetime import UTC, datetime
from pathlib import Path, PureWindowsPath
from typing import Any, Iterator


def recorded_path(value: str | Path) -> Path:
    """Locate a file named in a retained manifest from an earlier checkout."""
    path = Path(value)
    recorded = PureWindowsPath(value)
    if recorded.is_absolute():
        parts = recorded.parts
        for index, part in enumerate(parts[:-1]):
            if part.casefold() == "inner-ear-scbasecount" and parts[index + 1] in {"data", "outputs"}:
                local = Path(__file__).resolve().parents[1].joinpath(*parts[index + 1:])
                if local.exists() or not path.exists():
                    return local
    return path


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_text(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


def file_fingerprint(path: Path, full_hash: bool = False) -> dict[str, Any]:
    stat = path.stat()
    result: dict[str, Any] = {
        "path": str(path.resolve()),
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }
    if full_hash:
        result["sha256"] = sha256_file(path)
    result["fingerprint"] = sha256_text(result)
    return result


def write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


@contextlib.contextmanager
def atomic_output(final_path: Path, *, suffix: str = ".partial") -> Iterator[Path]:
    """Yield an adjacent partial path and atomically promote on success."""
    final_path.parent.mkdir(parents=True, exist_ok=True)
    partial = final_path.with_name(final_path.name + suffix)
    if partial.exists():
        partial.unlink()
    try:
        yield partial
        if not partial.exists():
            raise RuntimeError(f"atomic writer did not create {partial}")
        os.replace(partial, final_path)
    except Exception:
        if partial.exists():
            partial.unlink()
        raise


def safe_remove_generated(path: Path, allowed_root: Path) -> None:
    resolved = path.resolve()
    root = allowed_root.resolve()
    if resolved == root or root not in resolved.parents:
        raise ValueError(f"refusing to remove path outside generated root: {resolved}")
    if resolved.is_dir():
        shutil.rmtree(resolved)
    elif resolved.exists():
        resolved.unlink()


def directory_size_bytes(path: Path, *, exclude_top_level: set[str] | None = None) -> int:
    if not path.exists():
        return 0
    excluded = exclude_top_level or set()
    total = 0
    for item in path.rglob("*"):
        if not item.is_file():
            continue
        relative = item.relative_to(path)
        if relative.parts and relative.parts[0] in excluded:
            continue
        total += item.stat().st_size
    return total


def assert_resource_budget(
    output_root: Path,
    hard_stop_gb: float,
    min_free_gb: float,
    warning_gb: float | None = None,
) -> dict[str, Any]:
    # Rebuildable queue caches are excluded from the persistent-output cap but
    # still consume free disk and are therefore covered by the free-space gate.
    generated_gb = directory_size_bytes(output_root, exclude_top_level={"cache"}) / 1_000_000_000
    if generated_gb >= hard_stop_gb:
        raise RuntimeError(
            f"persistent output hard stop reached: {generated_gb:.2f} GB >= {hard_stop_gb:.2f} GB"
        )
    free_gb = shutil.disk_usage(output_root.parent if output_root.parent.exists() else output_root).free / 1_000_000_000
    if free_gb < min_free_gb:
        raise RuntimeError(f"insufficient free disk: {free_gb:.2f} GB < {min_free_gb:.2f} GB")
    warning_active = warning_gb is not None and generated_gb >= warning_gb
    if warning_active:
        warnings.warn(
            f"persistent output warning: {generated_gb:.2f} GB >= {warning_gb:.2f} GB",
            ResourceWarning,
            stacklevel=2,
        )
    return {
        "checked_at": utc_now(),
        "persistent_output_gb": generated_gb,
        "persistent_warning_gb": warning_gb,
        "persistent_hard_stop_gb": hard_stop_gb,
        "persistent_warning_active": warning_active,
        "free_disk_gb": free_gb,
        "minimum_free_disk_gb": min_free_gb,
        "rebuildable_cache_excluded_from_persistent_total": True,
    }


class ResourceMonitor:
    """Sample process-tree RSS and persist a compact per-invocation resource record."""

    def __init__(
        self,
        report_path: Path,
        output_root: Path,
        *,
        max_ram_gb: float,
        max_gpu_gb: float,
        interval_seconds: float = 0.5,
    ) -> None:
        self.report_path = report_path
        self.output_root = output_root
        self.max_ram_bytes = int(max_ram_gb * 1_000_000_000)
        self.max_gpu_bytes = int(max_gpu_gb * 1_000_000_000)
        self.interval_seconds = interval_seconds
        self.started_at = utc_now()
        self.peak_rss_bytes = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _sample(self) -> None:
        try:
            import psutil

            root = psutil.Process(os.getpid())
            processes = [root, *root.children(recursive=True)]
            rss = 0
            for process in processes:
                try:
                    rss += process.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            self.peak_rss_bytes = max(self.peak_rss_bytes, rss)
        except Exception:
            # Monitoring must never make a scientific stage fail. A missing
            # sample is visible as zero/partial coverage in the saved record.
            return

    def _run(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            self._sample()

    @staticmethod
    def _gpu_peak_bytes() -> int:
        torch = sys.modules.get("torch")
        if torch is None:
            return 0
        try:
            if torch.cuda.is_available() and torch.cuda.is_initialized():
                return int(torch.cuda.max_memory_reserved())
        except Exception:
            return 0
        return 0

    def _persist(self) -> dict[str, Any]:
        gpu_peak = self._gpu_peak_bytes()
        run = {
            "started_at": self.started_at,
            "ended_at": utc_now(),
            "pid": os.getpid(),
            "peak_process_tree_rss_bytes": self.peak_rss_bytes,
            "peak_process_tree_rss_gb": self.peak_rss_bytes / 1_000_000_000,
            "peak_torch_gpu_reserved_bytes": gpu_peak,
            "peak_torch_gpu_reserved_gb": gpu_peak / 1_000_000_000,
            "ram_limit_gb": self.max_ram_bytes / 1_000_000_000,
            "gpu_limit_gb": self.max_gpu_bytes / 1_000_000_000,
            "ram_limit_exceeded": self.peak_rss_bytes > self.max_ram_bytes,
            "gpu_limit_exceeded": gpu_peak > self.max_gpu_bytes,
        }
        try:
            existing = json.loads(self.report_path.read_text(encoding="utf-8"))
            runs = list(existing.get("runs", []))
        except (FileNotFoundError, json.JSONDecodeError, TypeError):
            runs = []
        runs.append(run)
        report = {
            "schema_version": 1,
            "runs": runs,
            "aggregate_peak_process_tree_rss_bytes": max(
                item.get("peak_process_tree_rss_bytes", 0) for item in runs
            ),
            "aggregate_peak_torch_gpu_reserved_bytes": max(
                item.get("peak_torch_gpu_reserved_bytes", 0) for item in runs
            ),
            "output_tree_bytes_at_last_check": directory_size_bytes(self.output_root),
        }
        write_json_atomic(self.report_path, report)
        return run

    def __enter__(self) -> "ResourceMonitor":
        self._sample()
        self._thread = threading.Thread(target=self._run, name="cosra-resource-monitor", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, traceback) -> bool:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(2.0, self.interval_seconds * 4))
        self._sample()
        run = self._persist()
        if exc_type is None and run["ram_limit_exceeded"]:
            raise RuntimeError(
                f"RAM budget exceeded: {run['peak_process_tree_rss_gb']:.2f} GB > "
                f"{run['ram_limit_gb']:.2f} GB"
            )
        if exc_type is None and run["gpu_limit_exceeded"]:
            raise RuntimeError(
                f"GPU budget exceeded: {run['peak_torch_gpu_reserved_gb']:.2f} GB > "
                f"{run['gpu_limit_gb']:.2f} GB"
            )
        return False


def slugify(value: str, max_length: int = 96) -> str:
    text = re.sub(r"[^A-Za-z0-9._-]+", "-", value.strip()).strip("-._").lower()
    return (text or "item")[:max_length]


@contextlib.contextmanager
def task_tempdir(root: Path, prefix: str) -> Iterator[Path]:
    root.mkdir(parents=True, exist_ok=True)
    path = Path(tempfile.mkdtemp(prefix=f"{slugify(prefix)}-", dir=root))
    try:
        yield path
    finally:
        if path.exists():
            safe_remove_generated(path, root)
