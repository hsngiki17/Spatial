"""The worker: takes uploaded scans from the queue and analyses them, one at a time.

The queue is the scans table itself: every scan in state "pending" is a job waiting. The worker
is a separate program, so a heavy scan can't slow the API, and jobs survive a restart.
You can run several workers at once to finish faster.

Run:  python -m app.worker
"""

import logging
import time
from datetime import datetime, timedelta, timezone

from sqlalchemy import and_, or_, select
from sqlalchemy.orm import Session

from app.database import SessionLocal
from app.models import Scan
from app.processing import process_scan

STUCK_AFTER = timedelta(
    minutes=5
)  # A scan takes seconds, so by then its worker must have stopped
MAX_ATTEMPTS = 3  # A scan that stops three workers will stop the next one too
WAIT = 2  # Seconds between looks at an empty queue


def take_scan(db: Session) -> int | None:
    """Take the oldest waiting scan and return its id, or None if the queue is empty.

    FOR UPDATE locks the row, so no other worker can take the same scan. SKIP LOCKED makes
    the others move on to the next scan instead of waiting for this one.
    """
    now = datetime.now(timezone.utc)
    stuck = and_(Scan.state == "processing", Scan.started_at < now - STUCK_AFTER)
    waiting = (
        select(Scan)
        .where(or_(Scan.state == "pending", stuck))
        .order_by(Scan.id)
        .limit(1)
        .with_for_update(skip_locked=True)
    )

    while (scan := db.scalars(waiting).first()) is not None:
        if scan.attempts < MAX_ATTEMPTS:
            scan.state, scan.started_at = "processing", now
            scan.attempts += 1
            db.commit()  # Saves it and lets go of the lock
            return scan.id
        logging.error("Scan %s stopped %s workers, giving up", scan.id, scan.attempts)
        scan.state = "failed"
        db.commit()
    return None


def work_once() -> bool:
    """Analyse one waiting scan. Returns False if there was none."""
    with SessionLocal() as db:
        scan_id = take_scan(db)
    if scan_id is None:
        return False
    logging.info("Scan %s: started", scan_id)
    process_scan(scan_id)
    logging.info("Scan %s: finished", scan_id)
    return True


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.info("Worker ready")
    while True:
        if not work_once():
            time.sleep(WAIT)
