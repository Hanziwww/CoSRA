from __future__ import annotations

import sqlite3

import pytest

from cosra.queue import QueueDB


def _cohort(name: str) -> dict:
    return {"cohort_id": name, "sample_ids": f"{name}-sample"}


def test_queue_is_strictly_sequential_and_requested_claim_is_atomic(tmp_path) -> None:
    queue = QueueDB(tmp_path / "queue.sqlite3")
    queue.add_jobs(
        [_cohort("first"), _cohort("second")],
        config_hash="config-a",
        catalog_version="1.0.0",
        catalog_hash="catalog-a",
        output_root=tmp_path,
        max_attempts=1,
    )
    with pytest.raises(RuntimeError, match="not next"):
        queue.claim_next("second")
    assert queue.get_job("first").status == "pending"
    first = queue.claim_next("first")
    assert first is not None and first.cohort_id == "first"
    queue.require_review(first.id, "integration")
    assert queue.claim_next() is None
    pending_review = queue.get_job("first")
    queue.record_decision(
        pending_review,
        "integration",
        {"selected_embedding": "baseline"},
        reviewer="test",
    )
    reclaimed = queue.claim_next("first")
    assert reclaimed is not None
    queue.succeed(reclaimed.id)
    assert queue.claim_next("second").cohort_id == "second"


def test_missing_pid_is_recovered_as_stale(tmp_path) -> None:
    pytest.importorskip("psutil")
    queue = QueueDB(tmp_path / "queue.sqlite3")
    queue.add_jobs(
        [_cohort("orphan")],
        config_hash="a",
        catalog_version="1",
        catalog_hash="h1",
        output_root=tmp_path,
        max_attempts=1,
    )
    job = queue.claim_next()
    assert job is not None
    with sqlite3.connect(queue.path) as connection:
        connection.execute("UPDATE jobs SET pid=? WHERE id=?", (2_147_483_000, job.id))
    assert queue.recover_orphaned_running() == 1
    assert queue.get_job("orphan").status == "stale"


def test_version_change_invalidates_results(tmp_path) -> None:
    queue = QueueDB(tmp_path / "queue.sqlite3")
    queue.add_jobs(
        [_cohort("done")],
        config_hash="a",
        catalog_version="1",
        catalog_hash="h1",
        output_root=tmp_path,
        max_attempts=1,
    )
    job = queue.claim_next()
    queue.succeed(job.id)
    assert queue.mark_stale_for_version("b", "2", "h2") == 1
    assert queue.get_job("done").status == "stale"
