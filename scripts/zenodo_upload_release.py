"""Create and populate the CoSRA Zenodo draft without persisting credentials.

The access token is requested through a hidden terminal prompt and is never
written to disk. Publishing requires an explicit ``publish --confirm-doi``.

``--release`` selects the release folder (default 1.1.0). For release 1.2.0,
``new-version`` opens a new-version draft of the published 1.1.0 record (Zenodo
copies the previous files into the draft), applies the 1.2.0 metadata and
reserves a DOI; ``upload --release 1.2.0`` then keeps unchanged files that
match by size and MD5, uploads new or changed files and removes files that are
not in the 1.2.0 manifest.
"""

from __future__ import annotations

import argparse
import csv
import getpass
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RELEASE_ROOT = PROJECT_ROOT / "outputs" / "cosra" / "publication" / "scientific_data_v1.1.0"
METADATA_PATH = PROJECT_ROOT / "docs" / "release" / "zenodo_metadata.json"
INVENTORY_PATH = RELEASE_ROOT / "zenodo_upload_manifest.csv"
STATE_PATH = RELEASE_ROOT / "zenodo_draft_state.json"
RECEIPT_PATH = RELEASE_ROOT / "zenodo_upload_receipt.json"
PUBLISH_RECEIPT_PATH = RELEASE_ROOT / "zenodo_publish_receipt.json"
PUBLIC_VERIFICATION_PATH = RELEASE_ROOT / "zenodo_public_verification.json"
PRE_CORRECTION_SNAPSHOT_PATH = RELEASE_ROOT / "zenodo_pre_correction_snapshot.json"
EDIT_RECEIPT_PATH = RELEASE_ROOT / "zenodo_edit_receipt.json"
FILE_EDIT_RECEIPT_PATH = RELEASE_ROOT / "zenodo_file_edit_receipt.json"
CORRECTION_PUBLIC_VERIFICATION_PATH = (
    RELEASE_ROOT / "zenodo_correction_public_verification.json"
)
API_ROOT = "https://zenodo.org/api"
RELEASE = "1.1.0"
PREVIOUS_STATE_PATH = STATE_PATH


def _configure(release: str) -> None:
    """Point every path at the folder and metadata of the selected release."""

    global RELEASE, RELEASE_ROOT, METADATA_PATH, INVENTORY_PATH, STATE_PATH, RECEIPT_PATH, PUBLISH_RECEIPT_PATH
    global PUBLIC_VERIFICATION_PATH, PRE_CORRECTION_SNAPSHOT_PATH, EDIT_RECEIPT_PATH, FILE_EDIT_RECEIPT_PATH
    global CORRECTION_PUBLIC_VERIFICATION_PATH, PREVIOUS_STATE_PATH
    RELEASE = release
    RELEASE_ROOT = PROJECT_ROOT / "outputs" / "cosra" / "publication" / f"scientific_data_v{release}"
    METADATA_PATH = PROJECT_ROOT / "docs" / "release" / (
        "zenodo_metadata.json" if release == "1.1.0" else f"zenodo_metadata_v{release}.json"
    )
    INVENTORY_PATH = RELEASE_ROOT / "zenodo_upload_manifest.csv"
    STATE_PATH = RELEASE_ROOT / "zenodo_draft_state.json"
    RECEIPT_PATH = RELEASE_ROOT / "zenodo_upload_receipt.json"
    PUBLISH_RECEIPT_PATH = RELEASE_ROOT / "zenodo_publish_receipt.json"
    PUBLIC_VERIFICATION_PATH = RELEASE_ROOT / "zenodo_public_verification.json"
    PRE_CORRECTION_SNAPSHOT_PATH = RELEASE_ROOT / "zenodo_pre_correction_snapshot.json"
    EDIT_RECEIPT_PATH = RELEASE_ROOT / "zenodo_edit_receipt.json"
    FILE_EDIT_RECEIPT_PATH = RELEASE_ROOT / "zenodo_file_edit_receipt.json"
    CORRECTION_PUBLIC_VERIFICATION_PATH = RELEASE_ROOT / "zenodo_correction_public_verification.json"
    PREVIOUS_STATE_PATH = (PROJECT_ROOT / "outputs" / "cosra" / "publication" / "scientific_data_v1.1.0"
                           / "zenodo_draft_state.json")


class ApiResponse:
    def __init__(self, status_code: int, content: bytes) -> None:
        self.status_code = status_code
        self.content = content

    @property
    def text(self) -> str:
        return self.content.decode("utf-8", errors="replace")

    def json(self) -> Any:
        return json.loads(self.content.decode("utf-8"))


def _request(
    method: str,
    url: str,
    *,
    headers: dict[str, str],
    params: dict[str, Any] | None = None,
    json_payload: dict[str, Any] | None = None,
    timeout: int = 120,
) -> ApiResponse:
    if params:
        separator = "&" if "?" in url else "?"
        url = f"{url}{separator}{urlencode(params)}"
    data = None
    if json_payload is not None:
        data = json.dumps(json_payload, ensure_ascii=False).encode("utf-8")
    request = Request(url, data=data, headers=headers, method=method)
    retryable = {429, 500, 502, 503, 504}
    for attempt in range(5):
        try:
            with urlopen(request, timeout=timeout) as response:
                return ApiResponse(response.status, response.read())
        except HTTPError as exc:
            result = ApiResponse(exc.code, exc.read())
            if exc.code not in retryable or attempt == 4:
                return result
        except (URLError, TimeoutError, OSError):
            if attempt == 4:
                raise
        delay = min(2 ** (attempt + 1), 20)
        print(f"Zenodo request retry {attempt + 1}/4 after {delay}s", flush=True)
        time.sleep(delay)
    raise RuntimeError("Zenodo request retry loop exited unexpectedly")


def _put_file(upload_url: str, path: Path, token: str) -> ApiResponse:
    retryable = {429, 500, 502, 503, 504}
    for attempt in range(5):
        progress = ProgressFile(path)
        try:
            request = Request(
                upload_url,
                data=progress,
                headers={
                    **_headers(token),
                    "Content-Type": "application/octet-stream",
                    "Content-Length": str(path.stat().st_size),
                },
                method="PUT",
            )
            try:
                with urlopen(request, timeout=7200) as raw_response:
                    result = ApiResponse(raw_response.status, raw_response.read())
            except HTTPError as exc:
                result = ApiResponse(exc.code, exc.read())
        except (URLError, TimeoutError, OSError):
            if attempt == 4:
                raise
            result = ApiResponse(503, b"")
        finally:
            progress.close()
        if result.status_code not in retryable or attempt == 4:
            return result
        delay = min(2 ** (attempt + 1), 20)
        print(f"  upload retry {attempt + 1}/4 after {delay}s", flush=True)
        time.sleep(delay)
    raise RuntimeError("Zenodo upload retry loop exited unexpectedly")


def _token() -> str:
    token = getpass.getpass("Zenodo access token: ").strip()
    if not token:
        raise RuntimeError("Zenodo access token was empty")
    return token


def _headers(token: str, *, json_content: bool = False) -> dict[str, str]:
    headers = {"Authorization": f"Bearer {token}"}
    if json_content:
        headers["Content-Type"] = "application/json"
    return headers


def _response_json(response: ApiResponse, expected: set[int]) -> dict[str, Any] | list[Any]:
    if response.status_code not in expected:
        body = response.text[:2000]
        raise RuntimeError(f"Zenodo API {response.status_code}: {body}")
    if not response.content:
        return {}
    return response.json()


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".partial")
    partial.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(partial, path)


def _load_metadata() -> dict[str, Any]:
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    creators = metadata.get("creators", [])
    names = [str(creator.get("name", "")).strip().casefold() for creator in creators]
    if not names or not all(names) or len(set(names)) != len(names):
        raise RuntimeError("Zenodo metadata requires a nonempty, distinct name for every creator")
    metadata["prereserve_doi"] = True
    return metadata


def _reserved_doi(deposition: dict[str, Any]) -> str:
    metadata = deposition.get("metadata") or {}
    value = metadata.get("prereserve_doi") or {}
    if isinstance(value, dict):
        reserved = str(value.get("doi", "")).strip()
        if reserved:
            return reserved
    return str(deposition.get("doi", "")).strip()


def _state_from_deposition(deposition: dict[str, Any]) -> dict[str, Any]:
    links = deposition.get("links") or {}
    state = str(deposition.get("state", ""))
    return {
        "schema_version": 1,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "deposition_id": int(deposition["id"]),
        "state": state,
        "submitted": bool(deposition.get("submitted", False)),
        "editing": state == "inprogress",
        "reserved_doi": _reserved_doi(deposition),
        "html_url": str(links.get("html") or links.get("latest_draft_html") or ""),
        "bucket_url": str(links.get("bucket", "")),
        "api_url": str(links.get("self", "")),
    }


def create_or_reuse_draft(token: str) -> dict[str, Any]:
    metadata = _load_metadata()
    response = _request(
        "GET",
        f"{API_ROOT}/deposit/depositions",
        params={"status": "draft", "sort": "-mostrecent", "size": 100},
        headers=_headers(token),
        timeout=120,
    )
    drafts = _response_json(response, {200})
    matches = [item for item in drafts if (item.get("metadata") or {}).get("title") == metadata["title"]]
    if len(matches) > 1:
        raise RuntimeError("Multiple matching Zenodo drafts exist; refusing to choose implicitly")
    if matches:
        deposition = matches[0]
        print(f"Reusing matching draft deposition {deposition['id']}", flush=True)
    else:
        response = _request(
            "POST",
            f"{API_ROOT}/deposit/depositions",
            json_payload={"metadata": metadata},
            headers=_headers(token, json_content=True),
            timeout=120,
        )
        deposition = _response_json(response, {201})
        print(f"Created draft deposition {deposition['id']}", flush=True)

    deposition_id = int(deposition["id"])
    response = _request(
        "PUT",
        f"{API_ROOT}/deposit/depositions/{deposition_id}",
        json_payload={"metadata": metadata},
        headers=_headers(token, json_content=True),
        timeout=120,
    )
    deposition = _response_json(response, {200})
    state = _state_from_deposition(deposition)
    if not state["reserved_doi"]:
        raise RuntimeError("Zenodo did not return a reserved DOI")
    if not state["bucket_url"]:
        raise RuntimeError("Zenodo draft did not return a file bucket URL")
    _atomic_json(STATE_PATH, state)
    print(json.dumps(state, indent=2, ensure_ascii=False), flush=True)
    return state


def _load_state() -> dict[str, Any]:
    if not STATE_PATH.exists():
        raise FileNotFoundError("Zenodo draft state is missing; run create (or new-version) first")
    return json.loads(STATE_PATH.read_text(encoding="utf-8"))


def new_version(token: str) -> dict[str, Any]:
    """Open a new-version draft of the published previous release and apply this release's metadata."""

    if RELEASE == "1.1.0":
        raise RuntimeError("new-version applies to a later release; pass --release 1.2.0")
    if STATE_PATH.exists():
        existing = json.loads(STATE_PATH.read_text(encoding="utf-8"))
        if existing.get("state") == "inprogress" or not existing.get("submitted"):
            print("Reusing the recorded new-version draft", flush=True)
            return status(token)
    previous = json.loads(PREVIOUS_STATE_PATH.read_text(encoding="utf-8"))
    previous_id = int(previous["deposition_id"])
    if not previous.get("submitted"):
        raise RuntimeError("The previous release is not published; a new version needs a published record")
    response = _request(
        "POST",
        f"{API_ROOT}/deposit/depositions/{previous_id}/actions/newversion",
        headers=_headers(token),
        timeout=300,
    )
    created = _response_json(response, {200, 201})
    draft_url = str((created.get("links") or {}).get("latest_draft", ""))
    if not draft_url:
        raise RuntimeError("Zenodo did not return a latest_draft link for the new version")
    response = _request("GET", draft_url, headers=_headers(token), timeout=120)
    draft = _response_json(response, {200})
    deposition_id = int(draft["id"])
    metadata = _load_metadata()
    response = _request(
        "PUT",
        f"{API_ROOT}/deposit/depositions/{deposition_id}",
        json_payload={"metadata": metadata},
        headers=_headers(token, json_content=True),
        timeout=120,
    )
    draft = _response_json(response, {200})
    state = _state_from_deposition(draft)
    state["previous_deposition_id"] = previous_id
    if not state["reserved_doi"]:
        raise RuntimeError("Zenodo did not return a reserved DOI for the new version")
    _atomic_json(STATE_PATH, state)
    print(json.dumps(state, indent=2, ensure_ascii=False), flush=True)
    return state


def edit_published_release(token: str) -> dict[str, Any]:
    """Unlock the published record, preserve a snapshot, and apply local metadata."""

    state = _load_state()
    deposition_id = int(state["deposition_id"])
    expected_doi = str(state.get("reserved_doi", "")).strip()
    response = _request(
        "GET",
        f"{API_ROOT}/deposit/depositions/{deposition_id}",
        headers=_headers(token),
        timeout=120,
    )
    deposition = _response_json(response, {200})
    if str(deposition.get("state", "")) != "inprogress":
        public_response = _request(
            "GET",
            f"{API_ROOT}/records/{deposition_id}",
            headers={},
            timeout=120,
        )
        public_record = _response_json(public_response, {200})
        public_metadata = public_record.get("metadata") or {}
        public_doi = str(public_metadata.get("doi") or "").strip()
        if expected_doi and public_doi != expected_doi:
            raise RuntimeError(
                f"Public DOI differs from the locked local state: {public_doi} != {expected_doi}"
            )
        snapshot = {
            "schema_version": 1,
            "captured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "record_id": deposition_id,
            "doi": public_doi,
            "creators": public_metadata.get("creators") or [],
            "files": [
                {
                    "filename": _remote_filename(item),
                    "size_bytes": _remote_size(item),
                    "checksum": str(item.get("checksum") or ""),
                }
                for item in public_record.get("files") or []
            ],
        }
        _atomic_json(PRE_CORRECTION_SNAPSHOT_PATH, snapshot)
        response = _request(
            "POST",
            f"{API_ROOT}/deposit/depositions/{deposition_id}/actions/edit",
            headers=_headers(token),
            timeout=300,
        )
        deposition = _response_json(response, {200, 201, 202})
    elif PRE_CORRECTION_SNAPSHOT_PATH.exists():
        snapshot = json.loads(PRE_CORRECTION_SNAPSHOT_PATH.read_text(encoding="utf-8"))
    else:
        raise RuntimeError("An active Zenodo edit session exists without a pre-correction snapshot")
    response = _request(
        "PUT",
        f"{API_ROOT}/deposit/depositions/{deposition_id}",
        json_payload={"metadata": _load_metadata()},
        headers=_headers(token, json_content=True),
        timeout=120,
    )
    deposition = _response_json(response, {200})
    edited_state = _state_from_deposition(deposition)
    if not edited_state.get("editing"):
        raise RuntimeError("Zenodo edit action did not expose an active editing session")
    if expected_doi and edited_state.get("reserved_doi") != expected_doi:
        raise RuntimeError("Zenodo edit action changed or lost the reserved DOI")
    if not edited_state.get("bucket_url"):
        raise RuntimeError("Zenodo edit response did not expose a writable file bucket")
    _atomic_json(STATE_PATH, edited_state)
    receipt = {
        "schema_version": 1,
        "edited_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "deposition_id": deposition_id,
        "doi": expected_doi,
        "previous_creator_count": len(snapshot["creators"]),
        "updated_creator_count": len((deposition.get("metadata") or {}).get("creators") or []),
        "n_files_before_edit": len(snapshot["files"]),
        "state": edited_state["state"],
        "submitted": edited_state["submitted"],
    }
    _atomic_json(EDIT_RECEIPT_PATH, receipt)
    print(json.dumps(receipt, indent=2, ensure_ascii=False), flush=True)
    return receipt


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class ProgressFile:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.handle = path.open("rb")
        self.size = path.stat().st_size
        self.sent = 0
        self.last_report = 0.0

    def __len__(self) -> int:
        return self.size

    def read(self, size: int = -1) -> bytes:
        chunk = self.handle.read(size)
        self.sent += len(chunk)
        now = time.monotonic()
        if now - self.last_report >= 20 or self.sent == self.size:
            percent = 100.0 * self.sent / self.size if self.size else 100.0
            print(
                f"  progress {self.path.name}: {self.sent}/{self.size} bytes ({percent:.1f}%)",
                flush=True,
            )
            self.last_report = now
        return chunk

    def close(self) -> None:
        self.handle.close()


def _remote_filename(item: dict[str, Any]) -> str:
    return str(item.get("filename") or item.get("key") or item.get("name") or "")


def _remote_size(item: dict[str, Any]) -> int:
    return int(item.get("filesize") or item.get("size") or 0)


def _remote_md5(item: dict[str, Any]) -> str:
    value = str(item.get("checksum") or "")
    return value.split(":", 1)[-1].lower()


def _remote_files(token: str, deposition_id: int) -> list[dict[str, Any]]:
    response = _request(
        "GET",
        f"{API_ROOT}/deposit/depositions/{deposition_id}",
        headers=_headers(token),
        timeout=120,
    )
    deposition = _response_json(response, {200})
    return list(deposition.get("files") or [])


def _delete_remote(token: str, item: dict[str, Any]) -> None:
    self_url = str((item.get("links") or {}).get("self") or "")
    if not self_url:
        raise RuntimeError(f"Cannot replace remote file without a self link: {_remote_filename(item)}")
    response = _request("DELETE", self_url, headers=_headers(token), timeout=120)
    if response.status_code not in {200, 204, 404}:
        raise RuntimeError(
            f"Could not remove stale draft file {_remote_filename(item)}: "
            f"{response.status_code} {response.text[:1000]}"
        )


def enable_published_file_editing(token: str) -> dict[str, Any]:
    """Use Zenodo's grace-period request to unlock the published file bucket."""

    state = _load_state()
    if not state.get("editing"):
        raise RuntimeError("The published record must first be unlocked for metadata editing")
    deposition_id = int(state["deposition_id"])
    response = _request(
        "POST",
        f"{API_ROOT}/records/{deposition_id}/file-modification",
        json_payload={
            "reason": "",
            "comment": (
                "Minor authorship correction: synchronize the manuscript metadata files "
                "and release checksum manifests with the corrected creator list."
            ),
        },
        headers=_headers(token, json_content=True),
        timeout=300,
    )
    request_record = _response_json(response, {200, 201})
    receipt = {
        "schema_version": 1,
        "enabled_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "deposition_id": deposition_id,
        "doi": str(state.get("reserved_doi", "")),
        "request_id": str(request_record.get("id") or ""),
        "request_status": str(request_record.get("status") or ""),
        "request_is_open": bool(request_record.get("is_open", False)),
        "file_editing_enabled": True,
    }
    _atomic_json(FILE_EDIT_RECEIPT_PATH, receipt)
    print(json.dumps(receipt, indent=2, ensure_ascii=False), flush=True)
    return receipt


def _candidate_files() -> list[dict[str, Any]]:
    with INVENTORY_PATH.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    candidates: list[dict[str, Any]] = []
    for row in rows:
        relative = Path(row["relative_release_path"].replace("\\\\", "/"))
        local = RELEASE_ROOT / relative
        if relative.parts[0] == "atlas" and not local.is_file():
            # The unchanged count atlas and its records stay in the atlas build folder.
            local = PROJECT_ROOT / "outputs" / "cosra" / "atlas" / "v1.1.0" / relative.name
        candidates.append(
            {
                "relative_release_path": row["relative_release_path"],
                "local_path": local,
                "size_bytes": int(row["size_bytes"]),
                "sha256": row["sha256"].lower(),
            }
        )
    extras = [INVENTORY_PATH, RELEASE_ROOT / "release_manifest.json"]
    for path in extras:
        candidates.append(
            {
                "relative_release_path": path.name,
                "local_path": path,
                "size_bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
        )
    names = [Path(item["relative_release_path"]).name for item in candidates]
    if len(names) > 100:
        raise RuntimeError(f"Zenodo file count exceeds 100: {len(names)}")
    if len(names) != len(set(names)):
        raise RuntimeError("Zenodo upload basenames are not unique")
    for item in candidates:
        path = item["local_path"]
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.stat().st_size != item["size_bytes"]:
            raise RuntimeError(f"Size changed after manifest creation: {path}")
    return candidates


def upload_release(token: str) -> dict[str, Any]:
    state = _load_state()
    if state.get("submitted") and not state.get("editing"):
        raise RuntimeError("The Zenodo record is already submitted; upload refused")
    deposition_id = int(state["deposition_id"])
    bucket_url = str(state["bucket_url"]).rstrip("/")
    candidates = _candidate_files()
    total_bytes = sum(item["size_bytes"] for item in candidates)
    print(f"Uploading {len(candidates)} files ({total_bytes} bytes) to draft {deposition_id}", flush=True)

    remote = {_remote_filename(item): item for item in _remote_files(token, deposition_id)}
    receipts: list[dict[str, Any]] = []
    for index, item in enumerate(candidates, start=1):
        path = item["local_path"]
        filename = Path(item["relative_release_path"]).name
        existing = remote.get(filename)
        local_md5 = ""
        if existing and _remote_size(existing) == item["size_bytes"]:
            local_md5 = _md5(path)
            if _remote_md5(existing) == local_md5:
                print(f"[{index}/{len(candidates)}] verified existing {filename}", flush=True)
                observed_sha = _sha256(path)
                if observed_sha != item["sha256"]:
                    raise RuntimeError(f"SHA256 mismatch for local file: {path}")
                receipts.append(
                    {
                        "filename": filename,
                        "size_bytes": item["size_bytes"],
                        "sha256": observed_sha,
                        "md5": local_md5,
                        "status": "verified_existing",
                    }
                )
                continue
        if existing:
            print(f"[{index}/{len(candidates)}] replacing stale {filename}", flush=True)
            _delete_remote(token, existing)
        else:
            print(f"[{index}/{len(candidates)}] uploading {filename}", flush=True)

        upload_url = f"{bucket_url}/{quote(filename, safe='')}"
        response = _put_file(upload_url, path, token)
        uploaded = _response_json(response, {200, 201})
        observed_sha = _sha256(path)
        if observed_sha != item["sha256"]:
            try:
                _delete_remote(token, uploaded)
            finally:
                raise RuntimeError(f"SHA256 mismatch after upload: {path}")
        local_md5 = _md5(path)
        if _remote_size(uploaded) != item["size_bytes"] or _remote_md5(uploaded) != local_md5:
            raise RuntimeError(f"Zenodo size/checksum mismatch: {filename}")
        receipts.append(
            {
                "filename": filename,
                "size_bytes": item["size_bytes"],
                "sha256": observed_sha,
                "md5": local_md5,
                "status": "uploaded",
            }
        )

    remote_final = {_remote_filename(item): item for item in _remote_files(token, deposition_id)}
    expected_names = {Path(item["relative_release_path"]).name for item in candidates}
    stale_names = sorted(set(remote_final) - expected_names)
    for filename in stale_names:
        print(f"Removing stale draft file {filename}", flush=True)
        _delete_remote(token, remote_final[filename])
    if stale_names:
        remote_final = {_remote_filename(item): item for item in _remote_files(token, deposition_id)}
    missing = sorted(expected_names - set(remote_final))
    if missing:
        raise RuntimeError(f"Remote files missing after upload: {missing}")
    receipt = {
        "schema_version": 1,
        "verified_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "deposition_id": deposition_id,
        "reserved_doi": state["reserved_doi"],
        "html_url": state["html_url"],
        "published": False,
        "n_files": len(receipts),
        "total_size_bytes": total_bytes,
        "files": receipts,
        "verified": len(receipts) == len(candidates),
    }
    _atomic_json(RECEIPT_PATH, receipt)
    print(json.dumps({key: value for key, value in receipt.items() if key != "files"}, indent=2), flush=True)
    return receipt


def publish_release(token: str, *, confirm_doi: str) -> dict[str, Any]:
    """Publish only an exactly synchronized, checksum-verified draft."""

    state = _load_state()
    receipt = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    reserved_doi = str(state.get("reserved_doi", "")).strip()
    if confirm_doi.strip() != reserved_doi:
        raise RuntimeError("Publish confirmation DOI does not match the reserved DOI")
    if state.get("submitted") and not state.get("editing"):
        raise RuntimeError("The Zenodo record is already submitted")
    if not receipt.get("verified") or int(receipt.get("deposition_id", -1)) != int(state["deposition_id"]):
        raise RuntimeError("A verified upload receipt for this deposition is required")

    candidates = _candidate_files()
    expected = {Path(item["relative_release_path"]).name: item for item in candidates}
    remote = {_remote_filename(item): item for item in _remote_files(token, int(state["deposition_id"]))}
    if set(remote) != set(expected):
        raise RuntimeError(
            f"Draft file set differs from the local release: missing={sorted(set(expected)-set(remote))}, "
            f"extra={sorted(set(remote)-set(expected))}"
        )
    for filename, item in expected.items():
        path = item["local_path"]
        local_md5 = _md5(path)
        if _remote_size(remote[filename]) != item["size_bytes"] or _remote_md5(remote[filename]) != local_md5:
            raise RuntimeError(f"Remote file failed final size/MD5 verification: {filename}")
        if _sha256(path) != item["sha256"]:
            raise RuntimeError(f"Local file failed final SHA256 verification: {filename}")

    deposition_id = int(state["deposition_id"])
    response = _request(
        "POST",
        f"{API_ROOT}/deposit/depositions/{deposition_id}/actions/publish",
        headers=_headers(token),
        timeout=300,
    )
    deposition = _response_json(response, {200, 201, 202})
    published_state = _state_from_deposition(deposition)
    if not published_state.get("submitted"):
        raise RuntimeError("Zenodo publish response did not report a submitted record")
    _atomic_json(STATE_PATH, published_state)
    publish_receipt = {
        "schema_version": 1,
        "published_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "deposition_id": deposition_id,
        "doi": reserved_doi,
        "record_url": str((deposition.get("links") or {}).get("record_html") or published_state["html_url"]),
        "n_files": len(expected),
        "total_size_bytes": sum(item["size_bytes"] for item in expected.values()),
        "submitted": True,
    }
    _atomic_json(PUBLISH_RECEIPT_PATH, publish_receipt)
    print(json.dumps(publish_receipt, indent=2, ensure_ascii=False), flush=True)
    return publish_receipt


def verify_public_release() -> dict[str, Any]:
    """Re-download the public record without credentials and verify every file."""

    state = _load_state()
    deposition_id = int(state["deposition_id"])
    response = _request("GET", f"{API_ROOT}/records/{deposition_id}", headers={}, timeout=120)
    record = _response_json(response, {200})
    candidates = _candidate_files()
    expected = {Path(item["relative_release_path"]).name: item for item in candidates}
    remote = {_remote_filename(item): item for item in record.get("files") or []}
    if set(remote) != set(expected):
        raise RuntimeError("Public record file set differs from the local release")

    temp_root = PROJECT_ROOT / "tmp" / "zenodo_public_verification"
    temp_root.mkdir(parents=True, exist_ok=True)
    h5ad_name = "cosra_mouse_cochlea_atlas_v1.1.0.h5ad"
    h5ad_temp = temp_root / h5ad_name
    verified_files: list[dict[str, Any]] = []
    try:
        for index, (filename, item) in enumerate(expected.items(), start=1):
            remote_item = remote[filename]
            download_url = str((remote_item.get("links") or {}).get("self") or "")
            if not download_url:
                raise RuntimeError(f"Public download link is missing: {filename}")
            print(f"[{index}/{len(expected)}] public verification {filename}", flush=True)
            digest = hashlib.sha256()
            observed_size = 0
            destination = h5ad_temp.with_suffix(".h5ad.partial") if filename == h5ad_name else None
            output = destination.open("wb") if destination else None
            try:
                request = Request(download_url, headers={"User-Agent": "CoSRA-public-verification-1.0"})
                with urlopen(request, timeout=7200) as stream:
                    while True:
                        chunk = stream.read(8 * 1024 * 1024)
                        if not chunk:
                            break
                        digest.update(chunk)
                        observed_size += len(chunk)
                        if output is not None:
                            output.write(chunk)
            finally:
                if output is not None:
                    output.close()
            observed_sha = digest.hexdigest()
            if observed_size != item["size_bytes"] or observed_sha != item["sha256"]:
                raise RuntimeError(f"Public SHA256/size verification failed: {filename}")
            if destination is not None:
                os.replace(destination, h5ad_temp)
            verified_files.append(
                {"filename": filename, "size_bytes": observed_size, "sha256": observed_sha}
            )

        import anndata as ad

        atlas = ad.read_h5ad(h5ad_temp, backed="r")
        try:
            layer_keys = [str(key) for key in atlas.layers.keys() if key is not None]
            backed_checks = {
                "shape": [int(atlas.n_obs), int(atlas.n_vars)],
                "shape_valid": (int(atlas.n_obs), int(atlas.n_vars)) == (321_152, 32_285),
                "no_raw": atlas.raw is None,
                "layer_keys": layer_keys,
                "no_layers": not layer_keys,
            }
        finally:
            atlas.file.close()
        if not all(
            value for key, value in backed_checks.items() if key not in {"shape", "layer_keys"}
        ):
            raise RuntimeError(f"Public H5AD backed-mode verification failed: {backed_checks}")
    finally:
        for path in (h5ad_temp, h5ad_temp.with_suffix(".h5ad.partial")):
            if path.exists():
                path.unlink()
        if temp_root.exists() and not any(temp_root.iterdir()):
            temp_root.rmdir()

    result = {
        "schema_version": 1,
        "verified_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "record_id": deposition_id,
        "doi": str((record.get("metadata") or {}).get("doi") or state.get("reserved_doi", "")),
        "record_url": str((record.get("links") or {}).get("html") or ""),
        "unauthenticated": True,
        "n_files": len(verified_files),
        "total_size_bytes": sum(item["size_bytes"] for item in verified_files),
        "files": verified_files,
        "h5ad_backed_checks": backed_checks,
        "verified": True,
    }
    _atomic_json(PUBLIC_VERIFICATION_PATH, result)
    print(json.dumps({key: value for key, value in result.items() if key != "files"}, indent=2), flush=True)
    return result


def verify_public_correction() -> dict[str, Any]:
    """Verify corrected creators and files publicly without re-downloading the 2-GB atlas."""

    state = _load_state()
    deposition_id = int(state["deposition_id"])
    response = _request("GET", f"{API_ROOT}/records/{deposition_id}", headers={}, timeout=120)
    record = _response_json(response, {200})
    expected_creators = [item["name"] for item in _load_metadata()["creators"]]
    observed_creators = [
        str(item.get("name") or "")
        for item in (record.get("metadata") or {}).get("creators") or []
    ]
    if observed_creators != expected_creators:
        raise RuntimeError(
            f"Public creator order is stale or incorrect: {observed_creators}"
        )

    candidates = _candidate_files()
    expected = {Path(item["relative_release_path"]).name: item for item in candidates}
    remote = {
        _remote_filename(item): item for item in (record.get("files") or [])
    }
    if set(remote) != set(expected):
        raise RuntimeError("Public correction file set differs from the local release")

    receipt = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    changed_names = {
        str(item["filename"])
        for item in receipt.get("files", [])
        if item.get("status") == "uploaded"
    }
    verified_files: list[dict[str, Any]] = []
    for filename, item in expected.items():
        local_path = item["local_path"]
        local_md5 = _md5(local_path)
        remote_item = remote[filename]
        if (
            _remote_size(remote_item) != item["size_bytes"]
            or _remote_md5(remote_item) != local_md5
        ):
            raise RuntimeError(f"Public size/MD5 verification failed: {filename}")
        verification = "public_metadata_size_md5"
        if filename in changed_names:
            download_url = str((remote_item.get("links") or {}).get("self") or "")
            if not download_url:
                raise RuntimeError(f"Public download link is missing: {filename}")
            digest = hashlib.sha256()
            observed_size = 0
            request = Request(
                download_url,
                headers={"User-Agent": "CoSRA-correction-verification-1.0"},
            )
            with urlopen(request, timeout=7200) as stream:
                for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                    digest.update(chunk)
                    observed_size += len(chunk)
            if observed_size != item["size_bytes"] or digest.hexdigest() != item["sha256"]:
                raise RuntimeError(f"Public SHA256 verification failed: {filename}")
            verification = "public_redownload_sha256"
        verified_files.append(
            {
                "filename": filename,
                "size_bytes": item["size_bytes"],
                "sha256": item["sha256"],
                "verification": verification,
            }
        )

    snapshot = json.loads(PRE_CORRECTION_SNAPSHOT_PATH.read_text(encoding="utf-8"))
    atlas_name = "cosra_mouse_cochlea_atlas_v1.1.0.h5ad"
    prior_atlas = next(item for item in snapshot["files"] if item["filename"] == atlas_name)
    atlas_unchanged = str(prior_atlas["checksum"]).split(":", 1)[-1].lower() == _remote_md5(
        remote[atlas_name]
    )
    if not atlas_unchanged:
        raise RuntimeError("The public atlas checksum changed during the authorship correction")

    result = {
        "schema_version": 1,
        "verified_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "record_id": deposition_id,
        "doi": str((record.get("metadata") or {}).get("doi") or ""),
        "record_url": str((record.get("links") or {}).get("html") or ""),
        "unauthenticated": True,
        "creator_count": len(observed_creators),
        "creators": observed_creators,
        "corresponding_authors": ["Junfeng Hao", "Yusu Ni", "Chunjie Tian"],
        "n_files": len(verified_files),
        "changed_files_redownloaded": sorted(changed_names),
        "atlas_checksum_unchanged": atlas_unchanged,
        "files": verified_files,
        "verified": True,
    }
    _atomic_json(CORRECTION_PUBLIC_VERIFICATION_PATH, result)
    print(
        json.dumps({key: value for key, value in result.items() if key != "files"}, indent=2),
        flush=True,
    )
    return result


def status(token: str) -> dict[str, Any]:
    state = _load_state()
    response = _request(
        "GET",
        f"{API_ROOT}/deposit/depositions/{int(state['deposition_id'])}",
        headers=_headers(token),
        timeout=120,
    )
    deposition = _response_json(response, {200})
    summary = _state_from_deposition(deposition)
    summary["n_remote_files"] = len(deposition.get("files") or [])
    summary["remote_size_bytes"] = sum(_remote_size(item) for item in deposition.get("files") or [])
    _atomic_json(STATE_PATH, summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action",
        choices=[
            "create",
            "new-version",
            "edit",
            "enable-file-editing",
            "upload",
            "status",
            "publish",
            "verify-public",
            "verify-correction",
        ],
    )
    parser.add_argument("--confirm-doi", default="")
    parser.add_argument("--release", default="1.1.0", choices=["1.1.0", "1.2.0"])
    args = parser.parse_args()
    _configure(args.release)
    if args.action == "verify-public":
        verify_public_release()
        return
    if args.action == "verify-correction":
        verify_public_correction()
        return
    token = _token()
    if args.action == "create":
        create_or_reuse_draft(token)
    elif args.action == "new-version":
        new_version(token)
    elif args.action == "edit":
        edit_published_release(token)
    elif args.action == "enable-file-editing":
        enable_published_file_editing(token)
    elif args.action == "upload":
        upload_release(token)
    elif args.action == "publish":
        publish_release(token, confirm_doi=args.confirm_doi)
    else:
        status(token)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        raise
