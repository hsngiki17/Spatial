"""Shapes of the data clients send, checked by Pydantic before any endpoint runs."""

from collections import Counter
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class ProjectCreate(BaseModel):
    """Data required to create a project."""
    name: str = Field(min_length=1, max_length=200)      # e.g. "Tower A"
    location: str = Field(min_length=1, max_length=200)  # e.g. "Islamabad"


class ElementIn(BaseModel):
    """One designed element: a box with its corner and size, in metres."""
    code: str = Field(min_length=1, max_length=20)   # e.g. "C-5"
    type: Literal["column", "wall", "slab"]
    x: float                     # Corner position
    y: float
    z: float
    width: float = Field(gt=0)   # Sizes must be greater than 0
    depth: float = Field(gt=0)
    height: float = Field(gt=0)


class DesignIn(BaseModel):
    """A project's design: its list of elements."""
    elements: list[ElementIn] = Field(min_length=1)

    @field_validator("elements")
    @classmethod
    def codes_are_unique(cls, elements):
        """Two elements with one code would mix up their results."""
        counts = Counter(e.code.upper() for e in elements)
        repeated = sorted(code for code, n in counts.items() if n > 1)
        if repeated:
            raise ValueError(f"Element codes must be unique, repeated: {', '.join(repeated)}")
        return elements


class AskIn(BaseModel):
    """A question for the site assistant."""
    question: str = Field(min_length=3, max_length=500)   # e.g. "Can we pour the slab?"
