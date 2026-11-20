"""Record the public scBaseCount bucket metadata of the 47 selected source matrices and check the local copies.

For each selected experiment the object metadata (size, MD5, CRC32C, generation, update time) is read from the public
Google Cloud Storage JSON API of the Arc Virtual Cell Atlas bucket (no credentials), and the local file in data/h5ad
is hashed (SHA-256 and MD5). Output: outputs/cosra/revision/r1/release/source_files_47.csv with one row per file and
a match flag. Network failures are retried; objects that cannot be read are reported, not guessed.

Run from the repository root: python scripts/revision/fetch_source_metadata.py
"""

from __future__ import annotations

import base64
import hashlib
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _common as C  # noqa: E402,I001
import pandas as pd  # noqa: E402

BUCKET = "arc-institute-virtual-cell-atlas"
PREFIX = "scbasecount/2026-01-12/h5ad/GeneFull_Ex50pAS/Mus_musculus/"
API = "https://storage.googleapis.com/storage/v1/b/{bucket}/o/{name}"
DOWNLOAD = "https://storage.googleapis.com/{bucket}/{name}"


def object_metadata(name: str, attempts: int = 6) -> dict:
    url = API.format(bucket=BUCKET, name=urllib.parse.quote(name, safe=""))
    request = urllib.request.Request(url, headers={"User-Agent": "cosra-release-check/1.2"})
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.loads(response.read().decode("utf-8"))
        except Exception as error:  # noqa: BLE001 - network errors are retried, then reported
            if attempt == attempts - 1:
                return {"error": f"{type(error).__name__}: {error}"}
            time.sleep(3 * (attempt + 1))
    return {}


def local_hashes(path: Path) -> tuple[int, str, str]:
    sha, md5 = hashlib.sha256(), hashlib.md5()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            sha.update(chunk)
            md5.update(chunk)
    return path.stat().st_size, sha.hexdigest(), base64.b64encode(md5.digest()).decode("ascii")


def main() -> None:
    selected = pd.read_csv(C.TABLES / "selected_sra_samples_47.csv", keep_default_na=False)
    included = set(pd.read_csv(C.TABLES / "included_samples_46.csv", keep_default_na=False)["sample_id"])
    rows = []
    for record in selected.itertuples(index=False):
        name = f"{PREFIX}{record.sample_id}.h5ad"
        meta = object_metadata(name)
        size, sha256, md5 = local_hashes(C.ROOT / "data" / "h5ad" / f"{record.sample_id}.h5ad")
        rows.append({
            "sample_id": record.sample_id,
            "study_accession": record.study_accession,
            "in_atlas": record.sample_id in included,
            "gcs_uri": f"gs://{BUCKET}/{name}",
            "download_url": DOWNLOAD.format(bucket=BUCKET, name=name),
            "bytes": size,
            "sha256": sha256,
            "md5_base64": md5,
            "gcs_bytes": int(meta["size"]) if "size" in meta else None,
            "gcs_md5_base64": meta.get("md5Hash"),
            "gcs_crc32c": meta.get("crc32c"),
            "gcs_generation": meta.get("generation"),
            "gcs_updated": meta.get("updated"),
            "gcs_error": meta.get("error", ""),
        })
        print(f"{record.sample_id}: {'ok' if 'md5Hash' in meta else meta.get('error')}", flush=True)
    table = pd.DataFrame(rows)
    table["matches_bucket"] = (table["bytes"] == table["gcs_bytes"]) & (table["md5_base64"] == table["gcs_md5_base64"])
    out = C.output_dir("release")
    C.write_table(table, out / "source_files_47.csv")
    print(f"{int(table['matches_bucket'].sum())}/{len(table)} local files match the bucket (size and MD5)")


if __name__ == "__main__":
    main()
