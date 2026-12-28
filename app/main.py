"""Spatial: the API.

Ingest: a project, its design, scans (analysed by a separate worker, app/worker.py) and photos.
Report: one summary per project.
Ask:    plain-English questions, answered by an agent that calls the reports as tools.

Run:  python -m uvicorn app.main:app --reload
Test: http://127.0.0.1:8000/docs
"""

import logging
import os
import secrets
import shutil
from datetime import date
from pathlib import Path
from typing import Annotated

import cv2                                  # Decode uploaded photos
import numpy as np
from fastapi import Depends, FastAPI, File, Form, HTTPException, Security, UploadFile
from fastapi.security import APIKeyHeader
from sqlalchemy.orm import Session

from agent.agent import LLMUnavailable, ask, default_model
from agent.tools import make_tools
from app import reports
from app.database import Base, SessionLocal, engine
from app.models import Element, Photo, Project, Scan
from app.schemas import AskIn, DesignIn, ProjectCreate
from core.cracks import CrackDetector

# --- Startup: runs once, when the server starts ---------------------------------

UPLOADS = Path("uploads")          # Uploaded scans and photos are saved here
UPLOADS.mkdir(exist_ok=True)

CRACK_MODEL = Path("models/crack_model.onnx")
detector = CrackDetector(CRACK_MODEL) if CRACK_MODEL.exists() else None   # Loaded once, at startup
llm = default_model()              # The assistant's LLM, or None if no API key is set

Base.metadata.create_all(engine)   # Create any missing tables when the server starts

app = FastAPI(title="Spatial")  # Uvicorn finds this by name (app.main:app)


# --- Helpers shared by the endpoints --------------------------------------------

def check_key(key: str | None = Security(APIKeyHeader(name="X-API-Key", auto_error=False))):
    """On a public server, stop with 401 unless the request has the secret key.

    Without API_KEY in the environment (your own computer, tests), everything is open.
    """
    expected = os.environ.get("API_KEY")
    if expected and not secrets.compare_digest((key or "").encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="Missing or wrong X-API-Key")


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

@app.post("/projects", dependencies=[Depends(check_key)])
def create_project(project: ProjectCreate, db: Session = Depends(get_db)):
    """Save a project to the database. Invalid data is rejected with 422."""
    row = Project(name=project.name, location=project.location)
    db.add(row)
    db.commit()      # Write it to disk
    db.refresh(row)  # Reload it to get the id the database assigned
    return {"id": row.id, "name": row.name, "location": row.location}


@app.post("/projects/{project_id}/design", dependencies=[Depends(check_key)])
def upload_design(project_id: int, design: DesignIn, db: Session = Depends(get_db)):
    """Save a project's design: the elements that should be built."""
    find_project(db, project_id)
    if db.query(Element).filter(Element.project_id == project_id).count() > 0:
        raise HTTPException(status_code=409, detail="This project already has a design")
    for element in design.elements:
        db.add(Element(project_id=project_id, **element.model_dump()))   # One row per element
    db.commit()
    return {"project_id": project_id, "elements": len(design.elements)}


# --- Scans: saved now, analysed later by the worker -----------------------------

@app.post("/projects/{project_id}/scans", status_code=202, dependencies=[Depends(check_key)])
def upload_scan(project_id: int, captured_on: Annotated[date, Form()],
                file: Annotated[UploadFile, File()], db: Session = Depends(get_db)):
    """Save an uploaded .ply scan and put it in the queue, to be compared with the design."""
    find_project(db, project_id)
    if db.query(Element).filter(Element.project_id == project_id).count() == 0:
        raise HTTPException(status_code=409, detail="Upload the project's design first")
    if not file.filename.endswith(".ply"):
        raise HTTPException(status_code=400, detail="Only .ply files are accepted")

    scan = Scan(project_id=project_id, captured_on=captured_on, file_path="", state="uploading")
    db.add(scan)
    db.commit()
    db.refresh(scan)                                   # Get the new scan's id

    path = UPLOADS / f"scan_{scan.id}.ply"             # e.g. uploads/scan_3.ply
    with path.open("wb") as out:
        shutil.copyfileobj(file.file, out)             # Save the upload to disk
    scan.file_path = str(path)
    scan.state = "pending"                             # Only now may a worker take it: the file is complete
    db.commit()
    return {"id": scan.id, "state": scan.state}


@app.get("/scans/{scan_id}")
def read_scan(scan_id: int, db: Session = Depends(get_db)):
    """Return a scan and its state: uploading, pending, processing, done or failed."""
    scan = find_scan(db, scan_id)
    return {"id": scan.id, "project_id": scan.project_id,
            "captured_on": scan.captured_on, "state": scan.state}


# --- Photos: checked for cracks straight away -----------------------------------

@app.post("/elements/{element_id}/photos", dependencies=[Depends(check_key)])
def upload_photo(element_id: int, file: Annotated[UploadFile, File()],
                 is_360: Annotated[bool, Form()] = False, db: Session = Depends(get_db)):
    """Check a photo of an element (normal or 360°) for cracks and save the result."""
    element = db.get(Element, element_id)
    if element is None:
        raise HTTPException(status_code=404, detail="Element not found")
    if detector is None:
        raise HTTPException(status_code=503, detail="Crack model not loaded")

    data = file.file.read()                                            # The uploaded bytes
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="Not a readable image")

    result = detector.check(image, is_360=is_360)

    photo = Photo(element_id=element_id, file_path="", is_360=is_360, **result)
    db.add(photo)
    db.commit()
    db.refresh(photo)                                                  # Get the new photo's id

    photo.file_path = str(UPLOADS / f"photo_{photo.id}{Path(file.filename).suffix}")
    Path(photo.file_path).write_bytes(data)                            # Keep the original
    db.commit()
    return {"id": photo.id, "element": element.code, **result}


# --- Results: the summary report and the assistant ------------------------------

@app.get("/projects/{project_id}/summary")
def read_summary(project_id: int, db: Session = Depends(get_db)):
    """One report: progress over time, every element's latest status and worst photo, and what needs attention."""
    return reports.summary(db, find_project(db, project_id))


@app.post("/projects/{project_id}/ask", dependencies=[Depends(check_key)])
def ask_assistant(project_id: int, body: AskIn, db: Session = Depends(get_db)):
    """Answer a question about the project. The answer lists every tool call it made, so it can be checked."""
    project = find_project(db, project_id)
    if llm is None:
        raise HTTPException(status_code=503, detail="Assistant not configured: set GOOGLE_API_KEY (or LLM_MODEL)")
    try:
        return ask(body.question, llm, make_tools(db, project))
    except LLMUnavailable as error:
        logging.exception("The assistant's LLM failed")                # Full error in the server log
        raise HTTPException(status_code=503, detail="The assistant's LLM is busy or unreachable, try again later") from error
