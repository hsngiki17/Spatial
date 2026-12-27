"""Spatial monitoring backend: the API.

Run:  python -m uvicorn app.main:app --reload
Test: http://127.0.0.1:8000/docs
"""

from fastapi import Depends, FastAPI, HTTPException
from sqlalchemy.orm import Session

from app.database import Base, SessionLocal, engine
from app.models import Element, Project
from app.schemas import DesignIn, ProjectCreate

# --- Startup: runs once, when the server starts ---------------------------------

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
