"""The three tools the assistant may call. Each wraps code the backend already has.

The LLM only sees each tool's name, description and arguments; our code runs it and returns JSON.
Tools are made per request so they read the right project with that request's database session.
"""

import json

from langchain_core.tools import tool
from sqlalchemy.orm import Session

from agent.rag import spec_index
from app import reports
from app.models import Project


def make_tools(db: Session, project: Project) -> list:
    """Tools bound to one project and one database session."""

    @tool
    def get_summary() -> str:
        """Get the project's current state: % complete over time, every element's latest status
        (built, in_progress, not_built, out_of_tolerance) with coverage and deviation in mm,
        and which elements are out of tolerance or have suspected cracks. Call this first."""
        return json.dumps(reports.summary(db, project))

    @tool
    def get_element(code: str) -> str:
        """Get one element by its code, e.g. "C-5", "W-2" or "S-1": its designed size and position,
        its status in every scan over time, and its photos' crack scores."""
        detail = reports.element_detail(db, project.id, code.strip().upper())
        return json.dumps(detail if detail else {"error": f"No element with code {code}"})

    @tool
    def search_spec(query: str) -> str:
        """Search the site specification for rules: position tolerance, what counts as built,
        crack rules, slab pour conditions, sign-off conditions, remedial actions, scanning.
        Returns the most relevant sections; cite them by section heading."""
        return json.dumps(spec_index().search(query))

    return [get_summary, get_element, search_spec]
