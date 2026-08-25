"""Download the h5ad matrices listed in data/processed/download_manifest.csv.

Parallel, resumable, and checksum-verified. The MD5 is computed while the bytes
are being written, so verification costs nothing on a fresh download.

Run with --help for the full option list, or --list-options to see the filter
values available in the current manifest.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from common import DATA_PROCESSED, PRIMARY_FEATURE_TYPE, PROJECT_ROOT, make_session

CHUNK = 8 << 20
_local = threading.local()


def session():
    if not hasattr(_local, "session"):
        _local.session = make_session()
    return _local.session


def hash_prefix(path: Path, upto: int | None = None):
    """MD5 over the first `upto` bytes of a file, so a resumed download can keep hashing."""
    digest = hashlib.md5()
    with open(path, "rb") as fh:
        remaining = upto
        while remaining is None or remaining > 0:
            block = fh.read(CHUNK if remaining is None else min(CHUNK, remaining))
            if not block:
                break
            digest.update(block)
            if remaining is not None:
                remaining -= len(block)
    return digest


def md5_b64(path: Path) -> str:
    return base64.b64encode(hash_prefix(path).digest()).decode()


def human(num_bytes: float) -> str:
    """Decimal units, to stay consistent with the manifest's size_mb column."""
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(num_bytes) < 1000 or unit == "TB":
            return f"{num_bytes:,.1f} {unit}"
        num_bytes /= 1000
    return f"{num_bytes:.1f} TB"


class Progress:
    def __init__(self, total_files: int, total_bytes: int) -> None:
        self.total_files = total_files
        self.total_bytes = total_bytes
        self.done_files = 0
        self.done_bytes = 0
        self.started = time.monotonic()
        self.lock = threading.Lock()

    def report(self, label: str, srx: str, feature_type: str, size: int, note: str = "") -> None:
        with self.lock:
            self.done_files += 1
            self.done_bytes += size
            elapsed = max(time.monotonic() - self.started, 0.001)
            rate = self.done_bytes / elapsed
            left = self.total_bytes - self.done_bytes
            eta = left / rate if rate > 0 else 0
            print(
                f"[{self.done_files:>4}/{self.total_files}] {label:<9} {srx:<13} {feature_type:<24}"
                f" {human(size):>10}  {human(rate)}/s  ETA {eta / 60:5.1f} min"
                + (f"  {note}" if note else ""),
                flush=True,
            )


def fetch(row: dict, verify: bool, overwrite: bool) -> dict:
    dest = Path(row["dest_path"])
    expected = int(row["size_bytes"])
    expected_md5 = row.get("md5") or ""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    # aria2c writes straight into the target and tracks progress in a sibling
    # control file; drop both together so the two engines cannot half-resume
    # each other's work.
    aria2_control = dest.with_suffix(dest.suffix + ".aria2")

    def discard_target() -> None:
        dest.unlink(missing_ok=True)
        aria2_control.unlink(missing_ok=True)

    if dest.exists() and not overwrite:
        if dest.stat().st_size == expected and not aria2_control.exists():
            if verify and expected_md5 and md5_b64(dest) != expected_md5:
                discard_target()
            else:
                return {"status": "skipped", "bytes": expected, "row": row}
        else:
            discard_target()
    elif dest.exists():
        discard_target()

    offset = 0
    digest = hashlib.md5()
    if part.exists():
        if overwrite:
            part.unlink()
        else:
            offset = min(part.stat().st_size, expected)
            if offset:
                digest = hash_prefix(part, offset)

    headers = {"Range": f"bytes={offset}-"} if offset else {}
    mode = "ab" if offset else "wb"
    last_error = ""
    for attempt in range(4):
        try:
            with session().get(row["https_url"], headers=headers, stream=True, timeout=600) as response:
                if offset and response.status_code == 200:
                    # Server ignored the range request, so start over.
                    offset, mode, digest = 0, "wb", hashlib.md5()
                elif offset and response.status_code != 206:
                    response.raise_for_status()
                else:
                    response.raise_for_status()
                with open(part, mode) as fh:
                    for block in response.iter_content(chunk_size=CHUNK):
                        if block:
                            fh.write(block)
                            digest.update(block)
            break
        except Exception as exc:  # network flakiness: retry from wherever the file got to
            last_error = f"{type(exc).__name__}: {exc}"
            time.sleep(2 * (attempt + 1))
            offset = part.stat().st_size if part.exists() else 0
            headers = {"Range": f"bytes={offset}-"} if offset else {}
            mode = "ab" if offset else "wb"
            digest = hash_prefix(part, offset) if offset else hashlib.md5()
    else:
        return {"status": "failed", "bytes": 0, "row": row, "error": last_error}

    actual = part.stat().st_size
    if actual != expected:
        return {"status": "failed", "bytes": 0, "row": row,
                "error": f"size mismatch: got {actual}, expected {expected}"}
    if verify and expected_md5 and base64.b64encode(digest.digest()).decode() != expected_md5:
        part.unlink()
        return {"status": "failed", "bytes": 0, "row": row, "error": "md5 mismatch"}
    part.replace(dest)
    return {"status": "downloaded", "bytes": expected, "row": row}


def apply_filters(manifest: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    frame = manifest.copy()

    def keep(column: str, values: list[str], exclude: bool = False) -> pd.DataFrame:
        nonlocal frame
        if not values:
            return frame
        pattern = "|".join(v.strip() for v in values if v.strip())
        hit = frame[column].fillna("").astype(str).str.contains(pattern, case=False, regex=True)
        frame = frame[~hit] if exclude else frame[hit]
        return frame

    if args.feature_type and "all" not in [f.lower() for f in args.feature_type]:
        frame = frame[frame["feature_type"].isin(args.feature_type)]
    keep("organism", args.organism)
    keep("mapped_region", args.region)
    keep("mapped_region", args.exclude_region, exclude=True)
    keep("sample_kind", args.kind)
    keep("sample_kind", args.exclude_kind, exclude=True)
    keep("study_accession", args.study)

    srx = list(args.srx)
    if args.srx_file:
        srx += [ln.strip() for ln in Path(args.srx_file).read_text(encoding="utf-8").splitlines() if ln.strip()]
    if srx:
        frame = frame[frame["srx_accession"].isin(srx)]

    frame = frame.sort_values(["feature_type", "size_mb"], ascending=[True, False])
    if args.limit:
        frame = frame.head(args.limit)
    return frame


def list_options(manifest: pd.DataFrame) -> None:
    print(f"manifest: {len(manifest)} objects, {manifest['srx_accession'].nunique()} samples, "
          f"{manifest['size_mb'].sum() / 1000:.1f} GB total\n")
    for column in ("feature_type", "organism", "mapped_region", "sample_kind"):
        print(f"--{column.replace('_', '-').replace('mapped-region', 'region').replace('sample-kind', 'kind')}")
        grouped = manifest.groupby(column).agg(objects=("srx_accession", "size"), gb=("size_mb", "sum"))
        for value, row in grouped.sort_values("objects", ascending=False).iterrows():
            print(f"    {str(value):<28} {int(row['objects']):>5} objects  {row['gb'] / 1000:>6.2f} GB")
        print()
    studies = manifest.groupby("study_accession")["srx_accession"].nunique().sort_values(ascending=False)
    print(f"--study  ({len(studies)} studies) e.g. " + ", ".join(studies.head(6).index))


def pending(frame: pd.DataFrame) -> pd.DataFrame:
    """Rows whose target file is not already present, complete, and free of a
    leftover aria2 control file (which means the transfer never finished)."""
    def missing(row: dict) -> bool:
        target = Path(row["dest_path"])
        control = target.with_suffix(target.suffix + ".aria2")
        return not (target.exists() and target.stat().st_size == int(row["size_bytes"])
                    and not control.exists())

    return frame[[missing(row) for row in frame.to_dict("records")]]


def write_list(frame: pd.DataFrame, kind: str, out: Path) -> Path:
    lines: list[str] = []
    if kind == "aria2":
        for row in frame.to_dict("records"):
            target = Path(row["dest_path"])
            lines += [row["https_url"], f"  out={target.name}", f"  dir={target.parent}"]
    else:
        lines = [row["https_url"] for row in frame.to_dict("records")]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def aria2_flags(workers: int, connections: int) -> list[str]:
    """Transfer tuning. workers x connections is the total socket count; past roughly
    32 sockets Google starts resetting handshakes, which costs more time in retries
    than the extra parallelism buys."""
    return [
        f"--max-concurrent-downloads={workers}",
        f"--max-connection-per-server={connections}",
        f"--split={connections}",
        "--continue=true",
        "--min-split-size=4M",
        "--file-allocation=none",
        "--auto-file-renaming=false",
        "--allow-overwrite=true",
        "--max-tries=10",
        "--retry-wait=5",
        "--timeout=60",
        "--connect-timeout=30",
        "--lowest-speed-limit=32K",
        "--summary-interval=30",
        "--console-log-level=warn",
        "--show-console-readout=true",
    ]


def run_aria2(frame: pd.DataFrame, out: Path, workers: int, connections: int) -> int:
    if shutil.which("aria2c") is None:
        sys.exit("aria2c not found on PATH. Install it with:  winget install aria2.aria2\n"
                 "(then open a new terminal, or drop --aria2 to use the built-in downloader)")
    write_list(frame, "aria2", out)
    command = ["aria2c", "-i", str(out), *aria2_flags(workers, connections)]
    print(f"$ aria2c -i {out.name} --max-concurrent-downloads={workers} "
          f"--split={connections} ...\n", flush=True)
    return subprocess.run(command).returncode


def verify_files(frame: pd.DataFrame) -> tuple[int, list[str]]:
    ok, bad = 0, []
    for row in frame.to_dict("records"):
        target = Path(row["dest_path"])
        if not target.exists():
            bad.append(f"{row['srx_accession']}: missing")
        elif target.stat().st_size != int(row["size_bytes"]):
            bad.append(f"{row['srx_accession']}: size {target.stat().st_size} != {row['size_bytes']}")
        elif row.get("md5") and md5_b64(target) != row["md5"]:
            bad.append(f"{row['srx_accession']}: md5 mismatch")
        else:
            ok += 1
    return ok, bad


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="07_download_h5ad.py",
        description="Download the inner-ear h5ad matrices from the final manifest.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  # the recommended set via aria2c, then verify (fastest)\n"
            "  python scripts/07_download_h5ad.py --aria2\n\n"
            "  # same thing without aria2c installed\n"
            "  python scripts/07_download_h5ad.py -w 8\n\n"
            "  # cochlea side only, primary tissue\n"
            "  python scripts/07_download_h5ad.py --aria2 --region cochlea organ_of_Corti --kind primary_tissue\n\n"
            "  # see what is available, download nothing\n"
            "  python scripts/07_download_h5ad.py --list-options\n"
        ),
    )
    parser.add_argument("--manifest", type=Path, default=DATA_PROCESSED / "download_manifest.csv")
    parser.add_argument("--dest", type=Path, default=PROJECT_ROOT / "data" / "h5ad",
                        help="output directory (default: data/h5ad)")
    parser.add_argument("-f", "--feature-type", nargs="+", default=[PRIMARY_FEATURE_TYPE],
                        help=f"feature types to fetch, or 'all' (default: {PRIMARY_FEATURE_TYPE})")
    parser.add_argument("--organism", nargs="+", default=[], help="substring match, e.g. Mus or Homo")
    parser.add_argument("--region", nargs="+", default=[], help="mapped_region values to keep")
    parser.add_argument("--exclude-region", nargs="+", default=[], help="mapped_region values to drop")
    parser.add_argument("--kind", nargs="+", default=[], help="sample_kind values to keep")
    parser.add_argument("--exclude-kind", nargs="+", default=[], help="sample_kind values to drop")
    parser.add_argument("--study", nargs="+", default=[], help="study accessions to keep")
    parser.add_argument("--srx", nargs="+", default=[], help="specific SRX accessions")
    parser.add_argument("--srx-file", type=Path, help="file with one SRX accession per line")
    parser.add_argument("--limit", type=int, help="stop after N objects (largest first)")
    parser.add_argument("-w", "--workers", type=int, default=6, help="parallel downloads (default: 6)")
    parser.add_argument("--layout", choices=["flat", "tree"], default="flat",
                        help="flat: all files in one directory; tree: feature_type/organism subdirectories")
    parser.add_argument("--no-verify", action="store_true", help="skip MD5 verification")
    parser.add_argument("--overwrite", action="store_true", help="re-download files that already exist")
    parser.add_argument("-n", "--dry-run", action="store_true", help="show the plan and exit")
    parser.add_argument("--list-options", action="store_true", help="print the filter values in this manifest")
    parser.add_argument("--aria2", action="store_true",
                        help="use aria2c as the transfer engine (multi-connection per file, fastest)")
    parser.add_argument("-c", "--connections", type=int, default=4,
                        help="aria2c connections per file (default: 4; workers x connections is the "
                             "total socket count, keep it at or below ~32)")
    parser.add_argument("--emit", choices=["aria2", "urls"],
                        help="only write a download list for aria2c or wget, do not transfer")
    args = parser.parse_args()

    if not args.manifest.exists():
        sys.exit(f"Missing {args.manifest}. Run scripts/06_build_report.py first.")
    manifest = pd.read_csv(args.manifest, encoding="utf-8-sig")
    if "size_bytes" not in manifest.columns:
        sys.exit("Manifest has no size_bytes column. Rerun scripts/06_build_report.py.")

    if args.list_options:
        list_options(manifest)
        return

    frame = apply_filters(manifest, args)
    if frame.empty:
        sys.exit("No objects match those filters. Try --list-options.")

    frame["dest_path"] = frame.apply(
        lambda r: str(args.dest / Path(r["local_path"]).name) if args.layout == "flat"
        else str(args.dest / r["local_path"]),
        axis=1,
    )

    total_bytes = int(frame["size_bytes"].sum())
    print(f"selected {len(frame)} objects / {frame['srx_accession'].nunique()} samples / {human(total_bytes)}")
    print(f"feature types : {', '.join(sorted(frame['feature_type'].unique()))}")
    print(f"regions       : {', '.join(sorted(frame['mapped_region'].dropna().unique()))}")
    print(f"destination   : {args.dest}  (layout={args.layout})")

    if args.emit:
        todo = frame if args.overwrite else pending(frame)
        out = write_list(todo, args.emit, args.dest.parent / f"download_list.{'txt' if args.emit == 'urls' else 'aria2'}")
        print(f"\nwrote {out} ({len(todo)} of {len(frame)} objects still needed)")
        if args.emit == "aria2":
            print(f"run:  aria2c -i {out} {' '.join(aria2_flags(args.workers, args.connections))}")
        else:
            print(f"run:  wget -c -P {args.dest} -i {out}")
        return

    if args.dry_run:
        print("\nfirst 10 objects:")
        for row in frame.head(10).to_dict("records"):
            print(f"  {row['srx_accession']:<13} {row['feature_type']:<24} {row['size_mb']:>8.1f} MB  "
                  f"{row['mapped_region']:<22} {str(row['tissue'])[:40]}")
        print("\ndry run: nothing downloaded")
        return

    args.dest.mkdir(parents=True, exist_ok=True)
    verify = not args.no_verify

    if args.aria2:
        todo = frame if args.overwrite else pending(frame)
        if todo.empty:
            print("\nall selected files are already present")
        else:
            print(f"\naria2c: {len(todo)} of {len(frame)} objects still needed "
                  f"({human(int(todo['size_bytes'].sum()))}), "
                  f"{args.workers} files x {args.connections} connections\n")
            started = time.monotonic()
            code = run_aria2(todo, args.dest.parent / "download_list.aria2", args.workers, args.connections)
            print(f"\naria2c finished in {(time.monotonic() - started) / 60:.1f} min (exit {code})")
        if verify:
            print("verifying sizes and MD5 ...")
            ok, bad = verify_files(frame)
            print(f"verified {ok}/{len(frame)} files in {args.dest}")
            if bad:
                print(f"{len(bad)} problems - rerun the same command to repair:")
                for line in bad[:20]:
                    print(f"  {line}")
                sys.exit(1)
        return

    progress = Progress(len(frame), total_bytes)
    failures: list[dict] = []
    started = time.monotonic()

    print(f"\nstarting {args.workers} parallel downloads"
          f"{' with MD5 verification' if verify else ''}\n")
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(fetch, row, verify, args.overwrite) for row in frame.to_dict("records")]
            for future in as_completed(futures):
                result = future.result()
                row = result["row"]
                if result["status"] == "failed":
                    failures.append(result)
                    progress.report("FAILED", row["srx_accession"], row["feature_type"], 0,
                                    result.get("error", ""))
                else:
                    progress.report(result["status"], row["srx_accession"], row["feature_type"], result["bytes"])
    except KeyboardInterrupt:
        print("\ninterrupted - partial files are kept as .part and will resume on the next run")
        sys.exit(130)

    elapsed = time.monotonic() - started
    print(f"\ndone in {elapsed / 60:.1f} min, {human(progress.done_bytes)} written to {args.dest}")
    if failures:
        print(f"{len(failures)} failed - rerun the same command to retry:")
        for result in failures[:20]:
            print(f"  {result['row']['srx_accession']}  {result.get('error', '')}")
        sys.exit(1)


if __name__ == "__main__":
    main()
