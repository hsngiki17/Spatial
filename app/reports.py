"""Read-only reports built from the database.

Used by the /summary endpoint and by the agent's tools, so both always give the same numbers.
"""

from sqlalchemy import func
from sqlalchemy.orm import Session

from app.models import Element, ElementStatus, Photo, Project, Scan
from core.cracks import THRESHOLD

STATUSES = ("built", "in_progress", "not_built", "out_of_tolerance")


# --- Progress over time ---------------------------------------------------------

def progress(db: Session, project_id: int) -> list[dict]:
    """For each processed scan, oldest first: how many elements have each status, and the % complete."""
    rows = (db.query(Scan.id, Scan.captured_on, ElementStatus.status, func.count())   # One count per status
              .join(ElementStatus, ElementStatus.scan_id == Scan.id)
              .filter(Scan.project_id == project_id, Scan.state == "done")
              .group_by(Scan.id, Scan.captured_on, ElementStatus.status)
              .order_by(Scan.captured_on)
              .all())

    by_scan = {}                                                     # scan id -> its summary
    for scan_id, captured_on, status, count in rows:
        entry = by_scan.setdefault(scan_id, {"scan_id": scan_id, "captured_on": captured_on.isoformat(),
                                             **{s: 0 for s in STATUSES}})
        entry[status] = count
    for entry in by_scan.values():
        total = sum(entry[s] for s in STATUSES)
        present = entry["built"] + entry["out_of_tolerance"]         # Physically there, even if misplaced
        entry["complete_percent"] = round(100 * present / total, 1)
    return list(by_scan.values())


# --- Photos ---------------------------------------------------------------------

def worst_photo(db: Session, element_id: int) -> Photo | None:
    """The element's photo with the highest crack score, or None if it has no photos."""
    return (db.query(Photo).filter(Photo.element_id == element_id)
              .order_by(Photo.crack_score.desc()).first())


def photo_dict(photo: Photo | None) -> dict | None:
    """A photo's crack numbers as a dictionary, or None if there is no photo."""
    if photo is None:
        return None
    return {"photo_id": photo.id, "crack_score": photo.crack_score,
            "cracked_tiles": photo.cracked_tiles, "tiles": photo.tiles, "cracked": photo.crack_score > THRESHOLD}


# --- The whole project: used by /summary and get_summary ------------------------

def summary(db: Session, project: Project) -> dict:
    """One report: progress over time, every element's latest status and worst photo, and what needs attention."""
    history = progress(db, project.id)
    latest = history[-1] if history else None

    latest_status = {}                                               # element id -> its status in the latest scan
    if latest:
        for s in db.query(ElementStatus).filter(ElementStatus.scan_id == latest["scan_id"]):
            latest_status[s.element_id] = s

    elements = []                                                    # One entry per designed element
    for e in db.query(Element).filter(Element.project_id == project.id).order_by(Element.id):
        s = latest_status.get(e.id)
        elements.append({
            "id": e.id, "code": e.code, "type": e.type,
            "status": s.status if s else None,
            "coverage": s.coverage if s else None,
            "deviation_mm": s.deviation_mm if s else None,
            "worst_photo": photo_dict(worst_photo(db, e.id)),
        })

    return {
        "project": {"id": project.id, "name": project.name, "location": project.location},
        "latest_scan": latest,
        "progress_history": history,
        "elements": elements,
        "out_of_tolerance": [{"code": e["code"], "deviation_mm": e["deviation_mm"]}
                             for e in elements if e["status"] == "out_of_tolerance"],
        "cracked": sorted(({"code": e["code"], **e["worst_photo"]}
                           for e in elements if e["worst_photo"] and e["worst_photo"]["cracked"]),
                          key=lambda c: -c["crack_score"]),
    }


# --- One element: used by get_element -------------------------------------------

def element_detail(db: Session, project_id: int, code: str) -> dict | None:
    """One element by its code: its design, its status in every processed scan, and its photos."""
    e = db.query(Element).filter(Element.project_id == project_id, Element.code == code).first()
    if e is None:
        return None
    history = (db.query(Scan.captured_on, ElementStatus)
                 .join(ElementStatus, ElementStatus.scan_id == Scan.id)
                 .filter(ElementStatus.element_id == e.id, Scan.state == "done")
                 .order_by(Scan.captured_on)
                 .all())
    photos = db.query(Photo).filter(Photo.element_id == e.id).order_by(Photo.crack_score.desc()).all()
    return {
        "code": e.code, "type": e.type,
        "design": {"x": e.x, "y": e.y, "z": e.z, "width": e.width, "depth": e.depth, "height": e.height},
        "history": [{"captured_on": d.isoformat(), "status": s.status, "coverage": s.coverage,
                     "deviation_mm": s.deviation_mm} for d, s in history],
        "photos": [photo_dict(p) for p in photos],
    }
