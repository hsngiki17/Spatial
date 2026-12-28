"""End-to-end tests for the API, run against a temporary SQLite database (see conftest.py)."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.worker import work_once
from scripts.make_site import SCANS, STATUS, make_design, make_scan, save_ply

client = TestClient(app)


def create_project():
    """Create a project and return its id."""
    response = client.post("/projects", json={"name": "Tower A", "location": "Islamabad"})
    assert response.status_code == 200
    return response.json()["id"]


# --- Requests that must be refused ----------------------------------------------

def test_unknown_project_is_404():
    assert client.get("/projects/9999/summary").status_code == 404


def test_scan_before_design_is_rejected(tmp_path):
    project_id = create_project()
    path = tmp_path / "scan.ply"
    save_ply(path, make_scan(make_design(), SCANS["2026-12-01"]))
    with path.open("rb") as f:
        response = client.post(f"/projects/{project_id}/scans",
                               data={"captured_on": "2026-12-01"}, files={"file": ("scan.ply", f)})
    assert response.status_code == 409


# --- The full flow: design, scans, photos, summary ------------------------------

def test_full_flow_matches_truth(tmp_path):
    project_id = create_project()
    design = make_design()
    assert client.post(f"/projects/{project_id}/design", json={"elements": design}).status_code == 200
    assert len(client.get(f"/projects/{project_id}/summary").json()["elements"]) == 14

    for date, plan in SCANS.items():
        path = tmp_path / f"scan_{date}.ply"
        save_ply(path, make_scan(design, plan))
        with path.open("rb") as f:
            response = client.post(f"/projects/{project_id}/scans",
                                   data={"captured_on": date}, files={"file": (path.name, f)})
        assert response.status_code == 202
        scan_id = response.json()["id"]

        assert client.get(f"/scans/{scan_id}").json()["state"] == "pending"   # In the queue, nobody has started
        work_once()                                                           # The worker takes one scan
        assert client.get(f"/scans/{scan_id}").json()["state"] == "done"
        summary = client.get(f"/projects/{project_id}/summary").json()     # Its elements show the latest scan
        found = {e["code"]: e["status"] for e in summary["elements"]}
        expected = {e["code"]: STATUS.get(plan.get(e["code"]), "not_built") for e in design}
        assert found == expected

    assert [p["complete_percent"] for p in summary["progress_history"]] == [50.0, 92.9]   # 7 of 14, then 13 of 14
    assert summary["latest_scan"]["captured_on"] == "2026-12-15"
    assert [e["code"] for e in summary["out_of_tolerance"]] == ["C-5"]


@pytest.mark.skipif(not Path("models/crack_model.onnx").exists(), reason="Train the model first")
def test_photo_upload_and_defects():
    project_id = create_project()
    client.post(f"/projects/{project_id}/design", json={"elements": make_design()})
    element = client.get(f"/projects/{project_id}/summary").json()["elements"][4]   # C-5
    assert element["code"] == "C-5"

    with open("tests/assets/crack.jpg", "rb") as f:
        response = client.post(f"/elements/{element['id']}/photos", files={"file": ("crack.jpg", f)})
    assert response.status_code == 200
    photo = response.json()
    assert photo["crack_score"] > 0.5

    cracked = client.get(f"/projects/{project_id}/summary").json()["cracked"]
    assert cracked[0]["code"] == "C-5" and cracked[0]["photo_id"] == photo["id"]


# --- Bad input ------------------------------------------------------------------

def test_too_long_names_are_rejected():
    assert client.post("/projects", json={"name": "a" * 201, "location": "Islamabad"}).status_code == 422


@pytest.mark.parametrize("elements", [
    [],                                                      # No elements
    [{"code": "C-1"}, {"code": "C-1"}],                      # Same code twice
    [{"code": "C" * 21}],                                    # Code too long
    [{"code": "C-1", "type": "banana"}],                     # Unknown type
])
def test_bad_designs_are_rejected(elements):
    box = {"type": "column", "x": 0, "y": 0, "z": 0, "width": 1, "depth": 1, "height": 1}
    response = client.post(f"/projects/{create_project()}/design", json={"elements": [{**box, **e} for e in elements]})
    assert response.status_code == 422


def test_broken_scan_ends_as_failed():
    project_id = create_project()
    client.post(f"/projects/{project_id}/design", json={"elements": make_design()})
    scan = client.post(f"/projects/{project_id}/scans", data={"captured_on": "2026-12-20"},
                       files={"file": ("broken.ply", b"not a ply")}).json()
    work_once()
    assert client.get(f"/scans/{scan['id']}").json()["state"] == "failed"


# --- The secret key -------------------------------------------------------------

def test_changes_need_the_key_but_reading_does_not(monkeypatch):
    project_id = create_project()
    monkeypatch.setenv("API_KEY", "secret")
    body = {"name": "Tower B", "location": "Lahore"}
    assert client.post("/projects", json=body).status_code == 401
    assert client.post("/projects", json=body, headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.post("/projects", json=body, headers={"X-API-Key": "secret"}).status_code == 200
    assert client.get(f"/projects/{project_id}/summary").status_code == 200


def test_every_change_is_behind_the_key(monkeypatch):
    monkeypatch.setenv("API_KEY", "secret")
    for path in ["/projects", "/projects/1/design", "/projects/1/scans", "/elements/1/photos", "/projects/1/ask"]:
        assert client.post(path).status_code == 401, path
