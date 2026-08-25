"""SQLite state for the single global CoSRA atlas job."""

from __future__ import annotations

import json
import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .utils import canonical_json, utc_now


ATLAS_STATUSES = {
    "pending",
    "preparing",
    "prepared",
    "training",
    "cross_validating",
    "building_graph",
    "needs_review",
    "finalizing",
    "succeeded",
    "failed",
    "stale",
}


ATLAS_SCHEMA = """
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS atlas_jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    atlas_id TEXT NOT NULL UNIQUE,
    atlas_version TEXT NOT NULL,
    stage TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN (
        'pending','preparing','prepared','training','cross_validating',
        'building_graph','needs_review','finalizing','succeeded','failed','stale'
    )),
    config_hash TEXT NOT NULL,
    catalog_version TEXT NOT NULL,
    catalog_hash TEXT NOT NULL,
    input_manifest_hash TEXT NOT NULL DEFAULT '',
    selected_batch_key TEXT,
    payload_json TEXT NOT NULL DEFAULT '{}',
    pid INTEGER,
    error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    started_at TEXT,
    completed_at TEXT
);
CREATE TABLE IF NOT EXISTS atlas_artifacts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    atlas_job_id INTEGER NOT NULL REFERENCES atlas_jobs(id),
    kind TEXT NOT NULL,
    path TEXT NOT NULL,
    sha256 TEXT,
    size_bytes INTEGER,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    UNIQUE(atlas_job_id, kind, path)
);
CREATE TABLE IF NOT EXISTS atlas_decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    atlas_job_id INTEGER NOT NULL REFERENCES atlas_jobs(id),
    decision_hash TEXT NOT NULL,
    decision_json TEXT NOT NULL,
    reviewer TEXT NOT NULL,
    catalog_version TEXT NOT NULL,
    catalog_hash TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_atlas_jobs_status ON atlas_jobs(status, id);
"""


@dataclass(frozen=True)
class AtlasJob:
    id: int
    atlas_id: str
    atlas_version: str
    stage: str
    status: str
    config_hash: str
    catalog_version: str
    catalog_hash: str
    input_manifest_hash: str
    selected_batch_key: str | None
    payload: dict[str, Any]
    error: str | None


class AtlasStateDB:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as connection:
            connection.executescript(ATLAS_SCHEMA)

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        return connection

    @staticmethod
    def _job(row: sqlite3.Row) -> AtlasJob:
        return AtlasJob(
            id=int(row["id"]),
            atlas_id=str(row["atlas_id"]),
            atlas_version=str(row["atlas_version"]),
            stage=str(row["stage"]),
            status=str(row["status"]),
            config_hash=str(row["config_hash"]),
            catalog_version=str(row["catalog_version"]),
            catalog_hash=str(row["catalog_hash"]),
            input_manifest_hash=str(row["input_manifest_hash"]),
            selected_batch_key=row["selected_batch_key"],
            payload=json.loads(row["payload_json"]),
            error=row["error"],
        )

    def ensure_job(
        self,
        *,
        atlas_id: str,
        atlas_version: str,
        config_hash: str,
        catalog_version: str,
        catalog_hash: str,
    ) -> AtlasJob:
        now = utc_now()
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                """
                INSERT INTO atlas_jobs
                (atlas_id, atlas_version, stage, status, config_hash, catalog_version,
                 catalog_hash, created_at, updated_at)
                VALUES (?, ?, 'prepare', 'pending', ?, ?, ?, ?, ?)
                ON CONFLICT(atlas_id) DO UPDATE SET
                    atlas_version=excluded.atlas_version,
                    status=CASE
                        WHEN atlas_jobs.config_hash<>excluded.config_hash
                          OR atlas_jobs.catalog_version<>excluded.catalog_version
                          OR atlas_jobs.catalog_hash<>excluded.catalog_hash
                        THEN 'stale' ELSE atlas_jobs.status END,
                    error=CASE
                        WHEN atlas_jobs.config_hash<>excluded.config_hash
                          OR atlas_jobs.catalog_version<>excluded.catalog_version
                          OR atlas_jobs.catalog_hash<>excluded.catalog_hash
                        THEN 'configuration or catalog version changed' ELSE atlas_jobs.error END,
                    config_hash=excluded.config_hash,
                    catalog_version=excluded.catalog_version,
                    catalog_hash=excluded.catalog_hash,
                    updated_at=excluded.updated_at
                """,
                (
                    atlas_id,
                    atlas_version,
                    config_hash,
                    catalog_version,
                    catalog_hash,
                    now,
                    now,
                ),
            )
            row = connection.execute(
                "SELECT * FROM atlas_jobs WHERE atlas_id=?", (atlas_id,)
            ).fetchone()
            connection.commit()
        return self._job(row)

    def get(self, atlas_id: str) -> AtlasJob:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT * FROM atlas_jobs WHERE atlas_id=?", (atlas_id,)
            ).fetchone()
        if row is None:
            raise KeyError(f"unknown atlas job: {atlas_id}")
        return self._job(row)

    def list(self) -> list[dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute("SELECT * FROM atlas_jobs ORDER BY id").fetchall()
        return [dict(row) | {"payload": json.loads(row["payload_json"])} for row in rows]

    def recover_orphaned(self) -> int:
        try:
            import psutil
        except ImportError:
            return 0
        with self.connect() as connection:
            rows = connection.execute(
                """SELECT id, pid FROM atlas_jobs
                   WHERE status IN ('preparing','training','cross_validating','building_graph','finalizing')"""
            ).fetchall()
            ids = [
                int(row["id"])
                for row in rows
                if row["pid"] is None or not psutil.pid_exists(int(row["pid"]))
            ]
            if not ids:
                return 0
            now = utc_now()
            connection.executemany(
                """UPDATE atlas_jobs SET status='stale', pid=NULL,
                   error='recorded worker PID is absent', updated_at=? WHERE id=?""",
                [(now, job_id) for job_id in ids],
            )
        return len(ids)

    def set_state(
        self,
        job_id: int,
        *,
        stage: str,
        status: str,
        payload: dict[str, Any] | None = None,
        input_manifest_hash: str | None = None,
        selected_batch_key: str | None = None,
        error: str | None = None,
    ) -> None:
        if status not in ATLAS_STATUSES:
            raise ValueError(f"invalid atlas status: {status}")
        now = utc_now()
        running = status in {
            "preparing",
            "training",
            "cross_validating",
            "building_graph",
            "finalizing",
        }
        completed_at = now if status == "succeeded" else None
        with self.connect() as connection:
            row = connection.execute(
                "SELECT payload_json, input_manifest_hash, selected_batch_key FROM atlas_jobs WHERE id=?",
                (job_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"unknown atlas job id: {job_id}")
            payload_json = canonical_json(payload) if payload is not None else row["payload_json"]
            manifest_hash = (
                input_manifest_hash
                if input_manifest_hash is not None
                else str(row["input_manifest_hash"])
            )
            batch_key = (
                selected_batch_key
                if selected_batch_key is not None
                else row["selected_batch_key"]
            )
            connection.execute(
                """
                UPDATE atlas_jobs
                SET stage=?, status=?, payload_json=?, input_manifest_hash=?,
                    selected_batch_key=?, pid=?, error=?, updated_at=?,
                    started_at=CASE WHEN ? THEN COALESCE(started_at, ?) ELSE started_at END,
                    completed_at=COALESCE(?, completed_at)
                WHERE id=?
                """,
                (
                    stage,
                    status,
                    payload_json,
                    manifest_hash,
                    batch_key,
                    os.getpid() if running else None,
                    error,
                    now,
                    int(running),
                    now,
                    completed_at,
                    job_id,
                ),
            )
    def add_artifact(
        self,
        job_id: int,
        *,
        kind: str,
        path: Path,
        sha256: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        with self.connect() as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO atlas_artifacts
                (atlas_job_id, kind, path, sha256, size_bytes, metadata_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    kind,
                    str(path.resolve()),
                    sha256,
                    path.stat().st_size if path.exists() and path.is_file() else None,
                    canonical_json(metadata or {}),
                    utc_now(),
                ),
            )

    def record_decision(
        self,
        job: AtlasJob,
        *,
        decision_hash: str,
        decision: dict[str, Any],
        reviewer: str,
    ) -> None:
        if job.status != "needs_review":
            raise RuntimeError(f"atlas job is not awaiting review: {job.status}")
        with self.connect() as connection:
            connection.execute(
                """
                INSERT INTO atlas_decisions
                (atlas_job_id, decision_hash, decision_json, reviewer, catalog_version,
                 catalog_hash, config_hash, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job.id,
                    decision_hash,
                    canonical_json(decision),
                    reviewer,
                    job.catalog_version,
                    job.catalog_hash,
                    job.config_hash,
                    utc_now(),
                ),
            )
