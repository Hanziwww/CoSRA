"""Inspect the structure of the GSE234926 Seurat object without running R.

Uses the pure-Python reader in rds_reader.py (no R code is executed; the file is untrusted input) and
prints the object's class, slots, assays with their matrix dimensions, and the metadata columns with their
most frequent values, so the mapping script can name the counts matrix and the author-label column.

Run from the repository root: python -I scripts/revision/a7_probe_seurat.py <path to .rds.gz>
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import rds_reader as R  # noqa: E402


def summarize(obj, depth: int = 0, name: str = "root", max_depth: int = 3) -> None:
    pad = "  " * depth
    if isinstance(obj, R.RObject):
        classes = R.r_class(obj)
        if obj.type == R.S4SXP:
            print(f"{pad}{name}: S4 {classes} slots={[k for k in obj.attributes if k != 'class']}")
            if depth < max_depth:
                for key, value in obj.attributes.items():
                    if key != "class":
                        summarize(value, depth + 1, f"@{key}", max_depth)
        elif obj.type in (R.VECSXP, R.EXPRSXP):
            keys = R.names(obj)
            print(f"{pad}{name}: list len={len(obj.value)} classes={classes} names={keys[:15]}")
            if depth < max_depth and "data.frame" not in classes:
                for key, value in zip(keys or [str(i) for i in range(len(obj.value))], obj.value[:15]):
                    summarize(value, depth + 1, f"${key}", max_depth)
        else:
            size = len(obj.value) if obj.value is not None else 0
            preview = obj.value[:3] if isinstance(obj.value, list) else (obj.value[:3] if size else "")
            print(f"{pad}{name}: type={obj.type} len={size} classes={classes} preview={preview}")
    else:
        print(f"{pad}{name}: {type(obj).__name__} {str(obj)[:80]}")


def main() -> None:
    from _common import resource_guard

    with resource_guard("a7_probe_seurat", ram_gb=7.0):
        obj = R.read_rds(Path(sys.argv[1]), skip_tags={"scale.data"})
        report(obj)


def report(obj) -> None:
    summarize(obj)
    meta = R.slot(obj, "meta.data")
    if meta is not None:
        frame = R.to_frame(meta)
        print("\nmeta.data:", frame.shape)
        for column in frame.columns:
            counts = frame[column].astype(str).value_counts()
            print(f"  {column}: {len(counts)} values; top {dict(list(counts.items())[:8])}")


if __name__ == "__main__":
    main()
