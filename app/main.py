"""Spatial monitoring backend: the API.

Run:  python -m uvicorn app.main:app --reload
Test: http://127.0.0.1:8000/docs
"""

import shutil
from datetime import date
from pathlib import Path
from typing import Annotated

from fastapi import (
    BackgroundTasks,
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    UploadFile,
)
from sqlalchemy.orm import Session

from app.database import Base, SessionLocal, engine
from app.models import Element, Project, Scan
from app.processing import process_scan
from app.schemas import DesignIn, ProjectCreate

# --- Startup: runs once, when the server starts ---------------------------------

UPLOADS = Path("uploads")  # Uploaded scans and photos are saved here
UPLOADS.mkdir(exist_ok=True)

Base.metadata.create_all(engine)  # Create any missing tables when the server starts

app = FastAPI(
    title="Spatial Monitoring Backend"
)  # Uvicorn finds this by name (app.main:app)


# --- Helpers shared by the endpoints --------------------------------------------


def get_db():
    """Open a database session for one request, then close it."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def find_project(db: Session, project_id: int) -> Project:
    """Return the project, or stop with 404 if it doesn't exist."""
    project = db.get(Project, project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found")
    return project


def find_scan(db: Session, scan_id: int) -> Scan:
    """Return the scan, or stop with 404 if it doesn't exist."""
    scan = db.get(Scan, scan_id)
    if scan is None:
        raise HTTPException(status_code=404, detail="Scan not found")
    return scan


# --- Health check ---------------------------------------------------------------


@app.get("/health")
def health_check():
    """Check the backend is running."""
    return {"status": "healthy"}


# --- Projects and their design --------------------------------------------------


@app.post("/projects")
def create_project(project: ProjectCreate, db: Session = Depends(get_db)):
    """Save a project to the database. Invalid data is rejected with 422."""
    row = Project(name=project.name, location=project.location)
    db.add(row)
    db.commit()  # Write it to disk
    db.refresh(row)  # Reload it to get the id the database assigned
    return {"id": row.id, "name": row.name, "location": row.location}


@app.post("/projects/{project_id}/design")
def upload_design(project_id: int, design: DesignIn, db: Session = Depends(get_db)):
    """Save a project's design: the elements that should be built."""
    find_project(db, project_id)
    if db.query(Element).filter(Element.project_id == project_id).count() > 0:
        raise HTTPException(status_code=409, detail="This project already has a design")
    for element in design.elements:
        db.add(
            Element(project_id=project_id, **element.model_dump())
        )  # One row per element
    db.commit()
    return {"project_id": project_id, "elements": len(design.elements)}


# --- Scans: saved now, analysed in the background -------------------------------


@app.post("/projects/{project_id}/scans", status_code=202)
def upload_scan(
    project_id: int,
    background: BackgroundTasks,
    captured_on: Annotated[date, Form()],
    file: Annotated[UploadFile, File()],
    db: Session = Depends(get_db),
):
    """Save an uploaded .ply scan and start comparing it with the design in the background."""
    find_project(db, project_id)
    if db.query(Element).filter(Element.project_id == project_id).count() == 0:
        raise HTTPException(status_code=409, detail="Upload the project's design first")
    if not file.filename.endswith(".ply"):
        raise HTTPException(status_code=400, detail="Only .ply files are accepted")

    scan = Scan(
        project_id=project_id, captured_on=captured_on, file_path="", state="pending"
    )
    db.add(scan)
    db.commit()
    db.refresh(scan)  # Get the new scan's id

    path = UPLOADS / f"scan_{scan.id}.ply"  # e.g. uploads/scan_3.ply
    with path.open("wb") as out:
        shutil.copyfileobj(file.file, out)  # Save the upload to disk
    scan.file_path = str(path)
    db.commit()

    background.add_task(process_scan, scan.id)  # Runs after this response is sent
    return {"id": scan.id, "state": scan.state}


@app.get("/scans/{scan_id}")
def read_scan(scan_id: int, db: Session = Depends(get_db)):
    """Return a scan and its processing state: pending, processing, done or failed."""
    scan = find_scan(db, scan_id)
    return {
        "id": scan.id,
        "project_id": scan.project_id,
        "captured_on": scan.captured_on,
        "state": scan.state,
    }
