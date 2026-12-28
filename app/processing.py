"""Compare an uploaded scan with its project's design. The worker (app/worker.py) calls this."""

import logging

from app.database import SessionLocal
from core.geometry import compare_scan, load_ply
from app.models import Element, ElementStatus, Scan


def process_scan(scan_id: int):
    """Compare one scan with the design and save a status for every element.

    A scan can be processed twice if a worker stops halfway. That is safe: results are saved
    all together at the end, and merge() overwrites a result that is already there.
    """
    db = SessionLocal()
    try:
        scan = db.get(Scan, scan_id)
        elements = db.query(Element).filter(Element.project_id == scan.project_id).order_by(Element.id).all()
        design = [{"code": e.code, "type": e.type, "x": e.x, "y": e.y, "z": e.z,
                   "width": e.width, "depth": e.depth, "height": e.height} for e in elements]
        results = compare_scan(load_ply(scan.file_path), design)

        for element, result in zip(elements, results):   # Results come back in design order
            db.merge(ElementStatus(scan_id=scan.id, element_id=element.id, status=result["status"],
                                   coverage=result["coverage"], deviation_mm=result["deviation_mm"]))
        scan.state = "done"
        db.commit()
    except Exception:
        logging.exception("Processing scan %s failed", scan_id)   # Full error in the server log
        db.rollback()                                             # Undo half-saved results
        db.get(Scan, scan_id).state = "failed"
        db.commit()
    finally:
        db.close()
