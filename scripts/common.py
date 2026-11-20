"""Shared helpers for the inner-ear scBaseCount collection pipeline.

Covers anonymous Google Cloud Storage access to the Arc Virtual Cell Atlas
bucket, throttled NCBI E-utilities access, and the project path layout.
"""

from __future__ import annotations

import io
import json
import os
import sys
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any, Iterator

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_INTERIM = PROJECT_ROOT / "data" / "interim"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
CONFIG_DIR = PROJECT_ROOT / "config"
REPORTS_DIR = PROJECT_ROOT / "docs" / "reports"

BUCKET = "arc-institute-virtual-cell-atlas"
RELEASE = "2026-01-12"
GCS_ROOT = f"scbasecount/{RELEASE}"
FEATURE_TYPES = [
    "Gene",
    "GeneFull",
    "GeneFull_Ex50pAS",
    "GeneFull_ExonOverIntron",
    "Velocyto",
]
PRIMARY_FEATURE_TYPE = "GeneFull_Ex50pAS"
TARGET_ORGANISMS = ["Homo_sapiens", "Mus_musculus"]
TARGET_TAXA = ["Homo sapiens", "Mus musculus"]

_GCS_API = f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o"
_EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

# efetch rettype=runinfo currently returns headerless CSV when driven from a
# history server, so the canonical column order has to be supplied by hand.
RUNINFO_COLUMNS = [
    "Run", "ReleaseDate", "LoadDate", "spots", "bases", "spots_with_mates", "avgLength", "size_MB",
    "AssemblyName", "download_path", "Experiment", "LibraryName", "LibraryStrategy", "LibrarySelection",
    "LibrarySource", "LibraryLayout", "InsertSize", "InsertDev", "Platform", "Model", "SRAStudy",
    "BioProject", "Study_Pubmed_id", "ProjectID", "Sample", "BioSample", "SampleType", "TaxID",
    "ScientificName", "SampleName", "g1k_pop_code", "source", "g1k_analysis_group", "Subject_ID", "Sex",
    "Disease", "Tumor", "Affection_Status", "Analyte_Type", "Histological_Type", "Body_Site", "CenterName",
    "Submission", "dbgap_study_accession", "Consent", "RunHash", "ReadHash",
]


def workbook_theme() -> bytes:
    """Use portable font family names for Excel's script-specific defaults."""
    from xml.etree import ElementTree as ET
    from openpyxl.writer.theme import theme_xml

    theme = ET.fromstring(theme_xml)
    tag = "{http://schemas.openxmlformats.org/drawingml/2006/main}font"
    for group in theme.iter():
        for font in group.findall(tag):
            if not font.get("typeface", "").isascii():
                group.remove(font)
    return ET.tostring(theme, encoding="utf-8", xml_declaration=True)


def ensure_dirs() -> None:
    for d in (DATA_RAW, DATA_INTERIM, DATA_PROCESSED, CONFIG_DIR, REPORTS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def make_session(total_retries: int = 5) -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=total_retries,
        backoff_factor=1.5,
        status_forcelist=(408, 429, 500, 502, 503, 504),
        allowed_methods=frozenset(["GET", "POST"]),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_maxsize=16)
    session.mount("https://", adapter)
    session.headers.update({"User-Agent": "inner-ear-scbasecount/1.0 (research metadata collection)"})
    return session


# --------------------------------------------------------------------------
# Google Cloud Storage (anonymous, JSON API)
# --------------------------------------------------------------------------


def gcs_list(session: requests.Session, prefix: str, delimiter: str | None = None) -> tuple[list[dict], list[str]]:
    """Return (objects, common prefixes) for a bucket prefix, following pagination."""
    objects: list[dict] = []
    prefixes: list[str] = []
    page_token: str | None = None
    while True:
        params: dict[str, Any] = {"prefix": prefix, "maxResults": 1000}
        if delimiter:
            params["delimiter"] = delimiter
        if page_token:
            params["pageToken"] = page_token
        resp = session.get(_GCS_API, params=params, timeout=120)
        resp.raise_for_status()
        payload = resp.json()
        objects.extend(payload.get("items", []))
        prefixes.extend(payload.get("prefixes", []))
        page_token = payload.get("nextPageToken")
        if not page_token:
            break
    return objects, prefixes


def gcs_object_meta(session: requests.Session, obj: str) -> dict | None:
    """Object metadata (size, md5, generation) or None when the object is absent."""
    url = f"{_GCS_API}/{urllib.parse.quote(obj, safe='')}"
    resp = session.get(url, timeout=60)
    if resp.status_code == 404:
        return None
    resp.raise_for_status()
    return resp.json()


def gcs_media_url(obj: str) -> str:
    return f"{_GCS_API}/{urllib.parse.quote(obj, safe='')}?alt=media"


def gcs_download(session: requests.Session, obj: str, dest: Path) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with session.get(gcs_media_url(obj), stream=True, timeout=600) as resp:
        resp.raise_for_status()
        written = 0
        with open(tmp, "wb") as fh:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                if chunk:
                    fh.write(chunk)
                    written += len(chunk)
    tmp.replace(dest)
    return written


def gs_uri(obj: str) -> str:
    return f"gs://{BUCKET}/{obj}"


# --------------------------------------------------------------------------
# NCBI E-utilities
# --------------------------------------------------------------------------


class NCBIClient:
    """Throttled E-utilities client. Honours NCBI_API_KEY when present."""

    def __init__(self, session: requests.Session | None = None) -> None:
        self.session = session or make_session()
        self.api_key = os.environ.get("NCBI_API_KEY", "").strip()
        self.email = os.environ.get("NCBI_EMAIL", "").strip()
        # NCBI allows 3 requests/second anonymously, 10/second with a key.
        self.min_interval = 0.11 if self.api_key else 0.36
        self._last_call = 0.0
        self._lock = threading.Lock()

    def _throttle(self) -> None:
        with self._lock:
            wait = self.min_interval - (time.monotonic() - self._last_call)
            if wait > 0:
                time.sleep(wait)
            self._last_call = time.monotonic()

    def _base_params(self) -> dict[str, str]:
        params = {"tool": "inner-ear-scbasecount"}
        if self.api_key:
            params["api_key"] = self.api_key
        if self.email:
            params["email"] = self.email
        return params

    def post(self, endpoint: str, params: dict[str, Any]) -> requests.Response:
        merged = self._base_params()
        merged.update({k: str(v) for k, v in params.items()})
        for attempt in range(5):
            self._throttle()
            resp = self.session.post(f"{_EUTILS}/{endpoint}.fcgi", data=merged, timeout=180)
            if resp.status_code == 200:
                return resp
            time.sleep(2.0 * (attempt + 1))
        resp.raise_for_status()
        return resp

    def esearch_history(self, db: str, term: str) -> dict:
        """Run esearch with usehistory and return {count, webenv, query_key}."""
        resp = self.post(
            "esearch",
            {"db": db, "term": term, "usehistory": "y", "retmax": 0, "retmode": "json"},
        )
        payload = resp.json()["esearchresult"]
        return {
            "count": int(payload.get("count", 0)),
            "webenv": payload.get("webenv"),
            "query_key": payload.get("querykey"),
        }

    def efetch_history(self, db: str, history: dict, rettype: str, retmode: str, retstart: int, retmax: int) -> str:
        resp = self.post(
            "efetch",
            {
                "db": db,
                "WebEnv": history["webenv"],
                "query_key": history["query_key"],
                "rettype": rettype,
                "retmode": retmode,
                "retstart": retstart,
                "retmax": retmax,
            },
        )
        return resp.text

    def esummary_history(self, db: str, history: dict, retstart: int, retmax: int) -> str:
        resp = self.post(
            "esummary",
            {
                "db": db,
                "WebEnv": history["webenv"],
                "query_key": history["query_key"],
                "retstart": retstart,
                "retmax": retmax,
                "retmode": "xml",
            },
        )
        return resp.text


def chunked(items: list, size: int) -> Iterator[list]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False, default=str)


def read_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def require(path: Path, produced_by: str) -> Path:
    if not path.exists():
        sys.exit(f"Missing {path}. Run {produced_by} first.")
    return path


# --------------------------------------------------------------------------
# Manual review decisions
# --------------------------------------------------------------------------

REVIEW_DECISIONS = CONFIG_DIR / "review_decisions.csv"


def load_review_decisions() -> dict[str, dict]:
    """Read the human verdict on every weak-evidence (Tier B) sample.

    The file is the record of the manual pass: samples marked `reject` are
    dropped from every downstream table, so the deliverables only ever contain
    confirmed inner-ear material.
    """
    if not REVIEW_DECISIONS.exists():
        return {}
    import csv as _csv

    decisions: dict[str, dict] = {}
    with open(REVIEW_DECISIONS, encoding="utf-8-sig", newline="") as fh:
        for row in _csv.DictReader(fh):
            srx = (row.get("srx_accession") or "").strip()
            verdict = (row.get("decision") or "").strip().lower()
            if srx and verdict:
                decisions[srx] = {"decision": verdict, "reason": (row.get("reason") or "").strip()}
    return decisions


def apply_review_decisions(frame, decisions: dict[str, dict], label: str = "rows"):
    """Drop rejected samples and record the verdict on the ones that remain.

    Rows absent from the decisions file come back as `not_reviewed`; the caller
    decides whether that means "accepted on strong evidence" or "still pending".
    """
    if frame.empty:
        return frame, 0
    verdict = frame["srx_accession"].map(lambda s: decisions.get(s, {}).get("decision", "not_reviewed"))
    rejected = int((verdict == "reject").sum())
    kept = frame[verdict != "reject"].copy()
    kept["review_decision"] = verdict[verdict != "reject"]
    kept["review_note"] = kept["srx_accession"].map(lambda s: decisions.get(s, {}).get("reason", ""))
    if rejected:
        log(f"review decisions: dropped {rejected} rejected {label}, kept {len(kept)}")
    return kept, rejected
