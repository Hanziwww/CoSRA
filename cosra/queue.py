"""SQLite-backed, single-heavy-job CoSRA execution queue."""

from __future__ import annotations

import json
import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from .utils import canonical_json, utc_now


JOB_STATUSES = {"pending", "running", "needs_review", "succeeded", "failed", "stale", "skipped"}
REVIEW_STAGES = {"integration", "clustering", "annotation"}


@dataclass(frozen=True)
class Job:
    id: int
    cohort_id: str
    stage: str
    status: str
    attempts: int
    max_attempts: int
    payload: dict[str, Any]
    config_hash: str
    catalog_version: str
    catalog_hash: str
    artifact_dir: str
    review_stage: str | None


SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    cohort_id TEXT NOT NULL UNIQUE,
    priority INTEGER NOT NULL,
    stage TEXT NOT NULL DEFAULT 'qc',
    status TEXT NOT NULL CHECK(status IN ('pending','running','needs_review','succeeded','failed','stale','skipped')),
    attempts INTEGER NOT NULL DEFAULT 0,
    max_attempts INTEGER NOT NULL DEFAULT 1,
    payload_json TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    catalog_version TEXT NOT NULL,
    catalog_hash TEXT NOT NULL DEFAULT '',
    artifact_dir TEXT NOT NULL,
    review_stage TEXT,
    pid INTEGER,
    error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    started_at TEXT,
    completed_at TEXT
);
CREATE TABLE IF NOT EXISTS artifacts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id INTEGER NOT NULL REFERENCES jobs(id),
    kind TEXT NOT NULL,
    path TEXT NOT NULL,
    sha256 TEXT,
    size_bytes INTEGER,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    UNIQUE(job_id, kind, path)
);
CREATE TABLE IF NOT EXISTS decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id INTEGER NOT NULL REFERENCES jobs(id),
    review_stage TEXT NOT NULL CHECK(review_stage IN ('integration','clustering','annotation')),
    decision_json TEXT NOT NULL,
    reviewer TEXT NOT NULL,
    catalog_version TEXT NOT NULL,
    catalog_hash TEXT NOT NULL DEFAULT '',
    config_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_jobs_status_priority ON jobs(status, priority, id);
CREATE INDEX IF NOT EXISTS idx_decisions_job_stage ON decisions(job_id, review_stage, id);
"""


class QueueDB:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        return connection

    def initialize(self) -> None:
        with self.connect() as connection:
            connection.executescript(SCHEMA)
            job_columns = {row[1] for row in connection.execute("PRAGMA table_info(jobs)")}
            decision_columns = {row[1] for row in connection.execute("PRAGMA table_info(decisions)")}
            if "catalog_hash" not in job_columns:
                connection.execute("ALTER TABLE jobs ADD COLUMN catalog_hash TEXT NOT NULL DEFAULT ''")
            if "catalog_hash" not in decision_columns:
                connection.execute(
                    "ALTER TABLE decisions ADD COLUMN catalog_hash TEXT NOT NULL DEFAULT ''"
                )

    def add_jobs(
        self,
        cohorts: Iterable[dict[str, Any]],
        *,
        config_hash: str,
        catalog_version: str,
        catalog_hash: str,
        output_root: Path,
        max_attempts: int,
    ) -> int:
        added = 0
        now = utc_now()
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            existing = {
                str(row[0]) for row in connection.execute("SELECT cohort_id FROM jobs").fetchall()
            }
            for priority, cohort in enumerate(cohorts):
                cohort_id = str(cohort["cohort_id"])
                payload = canonical_json(cohort)
                connection.execute(
                    """
                    INSERT INTO jobs
                    (cohort_id, priority, status, payload_json, config_hash, catalog_version,
                     catalog_hash, artifact_dir, max_attempts, created_at, updated_at)
                    VALUES (?, ?, 'pending', ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(cohort_id) DO UPDATE SET
                        priority=excluded.priority,
                        status=CASE
                            WHEN jobs.payload_json<>excluded.payload_json
                              OR jobs.config_hash<>excluded.config_hash
                              OR jobs.catalog_version<>excluded.catalog_version
                              OR jobs.catalog_hash<>excluded.catalog_hash
                            THEN 'stale' ELSE jobs.status END,
                        payload_json=excluded.payload_json,
                        config_hash=excluded.config_hash,
                        catalog_version=excluded.catalog_version,
                        catalog_hash=excluded.catalog_hash,
                        artifact_dir=excluded.artifact_dir,
                        max_attempts=excluded.max_attempts,
                        updated_at=excluded.updated_at
                    """,
                    (
                        cohort_id,
                        priority,
                        payload,
                        config_hash,
                        catalog_version,
                        catalog_hash,
                        str((output_root / "cohorts" / cohort_id).resolve()),
                        max_attempts,
                        now,
                        now,
                    ),
                )
                added += int(cohort_id not in existing)
            connection.commit()
        return added

    @staticmethod
    def _job(row: sqlite3.Row) -> Job:
        return Job(
            id=int(row["id"]),
            cohort_id=str(row["cohort_id"]),
            stage=str(row["stage"]),
            status=str(row["status"]),
            attempts=int(row["attempts"]),
            max_attempts=int(row["max_attempts"]),
            payload=json.loads(row["payload_json"]),
            config_hash=str(row["config_hash"]),
            catalog_version=str(row["catalog_version"]),
            catalog_hash=str(row["catalog_hash"]),
            artifact_dir=str(row["artifact_dir"]),
            review_stage=row["review_stage"],
        )

    def list_jobs(self) -> list[dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT * FROM jobs ORDER BY priority, id"
            ).fetchall()
        return [dict(row) | {"payload": json.loads(row["payload_json"])} for row in rows]

    def get_job(self, cohort_id: str) -> Job:
        with self.connect() as connection:
            row = connection.execute("SELECT * FROM jobs WHERE cohort_id=?", (cohort_id,)).fetchone()
        if row is None:
            raise KeyError(f"unknown cohort: {cohort_id}")
        return self._job(row)

    def recover_orphaned_running(self) -> int:
        """Convert running jobs whose recorded worker process no longer exists to stale."""
        try:
            import psutil
        except ImportError:
            return 0
        with self.connect() as connection:
            rows = connection.execute("SELECT id, pid FROM jobs WHERE status='running'").fetchall()
            orphaned = [
                int(row["id"])
                for row in rows
                if row["pid"] is None or not psutil.pid_exists(int(row["pid"]))
            ]
            if not orphaned:
                return 0
            now = utc_now()
            connection.execute("BEGIN IMMEDIATE")
            connection.executemany(
                """
                UPDATE jobs SET status='stale', pid=NULL,
                                error='recorded worker PID is absent', updated_at=?
                WHERE id=?
                """,
                [(now, job_id) for job_id in orphaned],
            )
            connection.commit()
        return len(orphaned)

    def claim_next(self, requested_cohort: str | None = None) -> Job | None:
        """Claim one job only if no earlier cohort is running or awaiting review."""
        now = utc_now()
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            blocker = connection.execute(
                "SELECT id FROM jobs WHERE status IN ('running','needs_review') LIMIT 1"
            ).fetchone()
            if blocker is not None:
                connection.rollback()
                return None
            row = connection.execute(
                "SELECT * FROM jobs WHERE status IN ('pending','stale') ORDER BY priority, id LIMIT 1"
            ).fetchone()
            if row is None:
                connection.rollback()
                return None
            if requested_cohort is not None and str(row["cohort_id"]) != requested_cohort:
                connection.rollback()
                raise RuntimeError(
                    f"requested cohort {requested_cohort} is not next; next cohort is {row['cohort_id']}"
                )
            connection.execute(
                """
                UPDATE jobs SET status='running', pid=?, error=NULL,
                                started_at=COALESCE(started_at, ?), updated_at=?
                WHERE id=?
                """,
                (os.getpid(), now, now, row["id"]),
            )
            claimed = connection.execute("SELECT * FROM jobs WHERE id=?", (row["id"],)).fetchone()
            connection.commit()
        return self._job(claimed)

    def set_stage(self, job_id: int, stage: str, status: str = "pending") -> None:
        if status not in JOB_STATUSES:
            raise ValueError(f"invalid job status: {status}")
        with self.connect() as connection:
            connection.execute(
                "UPDATE jobs SET stage=?, status=?, review_stage=NULL, pid=NULL, updated_at=? WHERE id=?",
                (stage, status, utc_now(), job_id),
            )

    def require_review(self, job_id: int, stage: str) -> None:
        if stage not in REVIEW_STAGES:
            raise ValueError(f"invalid review stage: {stage}")
        with self.connect() as connection:
            connection.execute(
                """
                UPDATE jobs SET status='needs_review', review_stage=?, pid=NULL, updated_at=?
                WHERE id=?
                """,
                (stage, utc_now(), job_id),
            )

    def record_decision(
        self,
        job: Job,
        stage: str,
        decision: dict[str, Any],
        *,
        reviewer: str,
    ) -> None:
        if job.status != "needs_review" or job.review_stage != stage:
            raise RuntimeError(
                f"job {job.cohort_id} is not awaiting {stage} review: {job.status}/{job.review_stage}"
            )
        now = utc_now()
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                """
                INSERT INTO decisions
                (job_id, review_stage, decision_json, reviewer, catalog_version, catalog_hash,
                 config_hash, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job.id,
                    stage,
                    canonical_json(decision),
                    reviewer,
                    job.catalog_version,
                    job.catalog_hash,
                    job.config_hash,
                    now,
                ),
            )
            connection.execute(
                "UPDATE jobs SET status='pending', review_stage=NULL, pid=NULL, updated_at=? WHERE id=?",
                (now, job.id),
            )
            connection.commit()

    def latest_decision(self, job_id: int, stage: str) -> dict[str, Any] | None:
        with self.connect() as connection:
            row = connection.execute(
                """
                SELECT decision_json FROM decisions
                WHERE job_id=? AND review_stage=? ORDER BY id DESC LIMIT 1
                """,
                (job_id, stage),
            ).fetchone()
        return json.loads(row["decision_json"]) if row else None

    def add_artifact(
        self,
        job_id: int,
        kind: str,
        path: Path,
        *,
        sha256: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        with self.connect() as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO artifacts
                (job_id, kind, path, sha256, size_bytes, metadata_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    kind,
                    str(path.resolve()),
                    sha256,
                    path.stat().st_size if path.exists() else None,
                    canonical_json(metadata or {}),
                    utc_now(),
                ),
            )

    def fail(self, job: Job, error: str) -> None:
        failures = job.attempts + 1
        status = "stale" if failures <= job.max_attempts else "failed"
        with self.connect() as connection:
            connection.execute(
                "UPDATE jobs SET status=?, attempts=?, pid=NULL, error=?, updated_at=? WHERE id=?",
                (status, failures, error[-8000:], utc_now(), job.id),
            )

    def succeed(self, job_id: int) -> None:
        now = utc_now()
        with self.connect() as connection:
            connection.execute(
                """
                UPDATE jobs SET status='succeeded', stage='complete', pid=NULL,
                                review_stage=NULL, completed_at=?, updated_at=? WHERE id=?
                """,
                (now, now, job_id),
            )

    def mark_stale_for_version(
        self, config_hash: str, catalog_version: str, catalog_hash: str
    ) -> int:
        with self.connect() as connection:
            cursor = connection.execute(
                """
                UPDATE jobs SET status='stale', error='configuration or catalog version changed',
                                updated_at=?
                WHERE status IN ('succeeded','needs_review','pending')
                  AND (config_hash<>? OR catalog_version<>? OR catalog_hash<>?)
                """,
                (utc_now(), config_hash, catalog_version, catalog_hash),
            )
        return cursor.rowcount

    def skip_missing_cohorts(self, cohort_ids: set[str]) -> int:
        with self.connect() as connection:
            rows = connection.execute("SELECT id, cohort_id FROM jobs").fetchall()
            missing = [(int(row["id"]), str(row["cohort_id"])) for row in rows if str(row["cohort_id"]) not in cohort_ids]
            if not missing:
                return 0
            now = utc_now()
            connection.executemany(
                """
                UPDATE jobs SET status='skipped', pid=NULL,
                                error='cohort no longer present in the v1 manifest', updated_at=?
                WHERE id=?
                """,
                [(now, job_id) for job_id, _ in missing],
            )
        return len(missing)
