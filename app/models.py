"""Database tables."""

from datetime import date, datetime

from sqlalchemy import Date, DateTime, ForeignKey, String
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base


class Project(Base):
    """A construction project: one row in the projects table."""

    __tablename__ = "projects"

    id: Mapped[int] = mapped_column(primary_key=True)  # Unique number, set by the database
    name: Mapped[str] = mapped_column(String(200))     # Text, up to 200 characters
    location: Mapped[str] = mapped_column(String(200))


class Element(Base):
    """One designed element of a project (column, wall or slab): a box, in metres."""

    __tablename__ = "elements"

    id: Mapped[int] = mapped_column(primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id"))  # Must match a real project
    code: Mapped[str] = mapped_column(String(20))   # e.g. "C-5"
    type: Mapped[str] = mapped_column(String(20))   # column, wall or slab
    x: Mapped[float]                                # Corner position
    y: Mapped[float]
    z: Mapped[float]
    width: Mapped[float]                            # Size
    depth: Mapped[float]
    height: Mapped[float]


class Scan(Base):
    """One uploaded scan of a project, and how far its processing has got."""

    __tablename__ = "scans"

    id: Mapped[int] = mapped_column(primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id"))
    captured_on: Mapped[date] = mapped_column(Date)            # The day the scan was taken
    file_path: Mapped[str] = mapped_column(String(300))        # Where the .ply file is saved
    state: Mapped[str] = mapped_column(String(20))             # uploading, pending, processing, done or failed
    attempts: Mapped[int] = mapped_column(default=0)           # How many times a worker has started on it
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))   # When the last worker started


class ElementStatus(Base):
    """The result for one element in one scan."""

    __tablename__ = "element_status"

    scan_id: Mapped[int] = mapped_column(ForeignKey("scans.id"), primary_key=True)
    element_id: Mapped[int] = mapped_column(ForeignKey("elements.id"), primary_key=True)
    status: Mapped[str] = mapped_column(String(20))   # built, in_progress, not_built, out_of_tolerance
    coverage: Mapped[float]                           # 0 to 1
    deviation_mm: Mapped[float]                       # Average distance from the design


class Photo(Base):
    """A photo of one element, and what the crack model found in it."""

    __tablename__ = "photos"

    id: Mapped[int] = mapped_column(primary_key=True)
    element_id: Mapped[int] = mapped_column(ForeignKey("elements.id"))
    file_path: Mapped[str] = mapped_column(String(300))      # The original photo
    is_360: Mapped[bool]                                     # Was it a 360° panorama?
    crack_score: Mapped[float]                               # Highest crack probability of any tile (0 to 1)
    cracked_tiles: Mapped[int]                               # How many tiles look cracked
    tiles: Mapped[int]                                       # How many tiles were checked
    inference_ms: Mapped[int]                                # How long the check took
