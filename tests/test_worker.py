"""Tests for the queue: what happens when a worker stops halfway."""

from datetime import date, datetime, timedelta, timezone

import pytest

import app.main  # noqa: F401  (creates the tables)
from app.database import SessionLocal
from app.models import Project, Scan
from app.worker import MAX_ATTEMPTS, STUCK_AFTER, take_scan


@pytest.fixture
def db():
    """An open session with an empty queue."""
    with SessionLocal() as session:
        session.query(Scan).filter(Scan.state.in_(["pending", "processing"])).update(
            {"state": "done"}
        )
        session.commit()
        yield session


def add_scan(db, **values):
    """Save a scan in the given state and return it."""
    project = Project(name="Tower A", location="Islamabad")
    db.add(project)
    db.flush()
    scan = Scan(
        project_id=project.id, captured_on=date(2026, 12, 1), file_path="", **values
    )
    db.add(scan)
    db.commit()
    return scan


def test_oldest_scan_goes_first(db):
    first, second = add_scan(db, state="pending"), add_scan(db, state="pending")
    assert [take_scan(db), take_scan(db), take_scan(db)] == [first.id, second.id, None]


def test_unfinished_upload_is_left_alone(db):
    add_scan(db, state="uploading")
    assert take_scan(db) is None


def test_scan_of_a_stopped_worker_is_taken_again(db):
    now = datetime.now(timezone.utc)
    add_scan(
        db, state="processing", attempts=1, started_at=now
    )  # Its worker is still busy
    lost = add_scan(
        db, state="processing", attempts=1, started_at=now - 2 * STUCK_AFTER
    )
    assert take_scan(db) == lost.id
    assert lost.attempts == 2
    assert take_scan(db) is None


def test_scan_that_keeps_stopping_workers_is_given_up(db):
    long_ago = datetime.now(timezone.utc) - timedelta(days=1)
    bad = add_scan(db, state="processing", attempts=MAX_ATTEMPTS, started_at=long_ago)
    assert take_scan(db) is None
    assert bad.state == "failed"
