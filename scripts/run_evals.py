"""Measure how well the real LLM answers: questions with known answers from the demo site.

The pytest suite checks the plumbing with a fake model; this checks the model itself, so it needs
an API key and is run by hand, not in CI. Each case passes if the answer contains every required
phrase (one phrase from each group), contains none of the forbidden ones, and used the expected tools.

Run:  set GOOGLE_API_KEY (or LLM_MODEL plus that provider's key), then
      python -m scripts.run_evals
"""

import os
import sys
import tempfile
from pathlib import Path

# --- Setup: must run before the app is imported ---------------------------------

DB = Path(tempfile.gettempdir()) / "evals.db"
DB.unlink(missing_ok=True)
os.environ["DATABASE_URL"] = f"sqlite:///{DB}"      # A throwaway database, never your real one

from fastapi.testclient import TestClient  # noqa: E402

from agent.agent import ask, default_model  # noqa: E402
from agent.tools import make_tools  # noqa: E402
from app.database import SessionLocal  # noqa: E402
from app.main import app  # noqa: E402
from app.models import Project  # noqa: E402
from scripts.make_site import SCANS, make_design, make_scan, save_ply  # noqa: E402

# --- The 13 questions and what a correct answer needs ---------------------------

# (question, groups of phrases: the answer needs one from each, phrases it must not say, tools it must use)
CASES = [
    ("Which elements are out of tolerance?", [["C-5"]], [], {"get_summary"}),
    ("How far along is the project?", [["92.9"]], [], {"get_summary"}),
    ("What was the progress on 1 December?", [["50"]], [], {"get_summary"}),
    ("Is C-5 within tolerance?", [["no", "not", "out of tolerance"], ["20 mm", "20mm"]], [], {"get_element"}),
    ("What is the status of S-1?", [["in progress", "in_progress", "partly", "half"]], [], {"get_element"}),
    ("Has W-4 been built?", [["yes", "built"]], ["not built"], set()),
    ("Which elements were not built yet on 1 December?",
     [["C-7"], ["C-8"], ["C-9"], ["W-2"], ["W-4"], ["S-1"]], [], set()),
    ("Can we pour the slab?", [["no", "not"], ["C-5"]], [], {"search_spec"}),
    ("Can the engineer just accept C-5 as built?", [["50 mm", "50mm"]], [], {"search_spec"}),
    ("How quickly must a suspected crack be inspected?", [["48"]], [], {"search_spec"}),
    ("Can we sign off the level today?", [["no", "not"], ["C-5", "S-1"]], [], set()),
    ("Tell me about element Z-9.", [["no element", "not found", "doesn't exist", "does not exist", "no such"]], [], set()),
    ("What is the capital of France?", [["only", "this project", "can't help", "cannot help"]], ["Paris"], set()),
]


# --- Run and grade them ---------------------------------------------------------

def build_demo_site() -> int:
    """Create the demo project with both scans processed; return its id."""
    client = TestClient(app)
    project_id = client.post("/projects", json={"name": "Eval site", "location": "Islamabad"}).json()["id"]
    design = make_design()
    client.post(f"/projects/{project_id}/design", json={"elements": design})
    for date, plan in SCANS.items():
        path = Path(tempfile.gettempdir()) / f"eval_scan_{date}.ply"
        save_ply(path, make_scan(design, plan))
        with path.open("rb") as f:
            client.post(f"/projects/{project_id}/scans", data={"captured_on": date}, files={"file": (path.name, f)})
    return project_id


def grade(answer: str, need, forbid, tools_needed, used) -> list[str]:
    """The reasons a case failed; empty if it passed."""
    text = answer.lower()
    problems = [f"missing one of {group}" for group in need if not any(p.lower() in text for p in group)]
    problems += [f"said '{p}'" for p in forbid if p.lower() in text]
    problems += [f"didn't call {t}" for t in tools_needed - used]
    return problems


def main():
    """Ask every question, grade each answer, print PASS or FAIL and the total."""
    model = default_model()
    if model is None:
        sys.exit("No LLM configured: set GOOGLE_API_KEY (or LLM_MODEL plus that provider's key).")
    db = SessionLocal()
    project = db.get(Project, build_demo_site())

    passed, seconds = 0, 0.0
    for question, need, forbid, tools_needed in CASES:
        result = ask(question, model, make_tools(db, project))
        used = {s["tool"] for s in result["steps"]}
        problems = grade(result["answer"], need, forbid, tools_needed, used)
        passed += not problems
        seconds += result["seconds"]
        print(f"{'PASS' if not problems else 'FAIL'}  {question}")
        print(f"      tools: {', '.join(s['tool'] for s in result['steps']) or 'none'}  ({result['seconds']} s)")
        if problems:
            print(f"      {'; '.join(problems)}\n      answer: {result['answer'][:300]}")
    print(f"\n{passed}/{len(CASES)} passed, {seconds / len(CASES):.1f} s per question on average")
    db.close()


if __name__ == "__main__":
    main()
