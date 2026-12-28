"""Load the demo site into a running API: the design, both scans and a photo.

Run on the server:  docker compose exec api python -m scripts.load_demo
"""

import json
import os
import sys
import time
from pathlib import Path

import httpx

from scripts import make_site

API = os.environ.get("API_URL", "http://localhost:8000")
DATES = ["2026-12-01", "2026-12-15"]


def main():
    make_site.main()                                                    # Creates the files in data/
    headers = {"X-API-Key": os.environ.get("API_KEY", "")}
    with httpx.Client(base_url=API, headers=headers, timeout=60) as api:

        def send(path, **content):
            """Send one request and stop if the API refuses it."""
            response = api.post(path, **content)
            if response.is_error:
                sys.exit(f"{path}: {response.status_code} {response.text}")
            return response.json()

        project_id = send("/projects", json={"name": "Demo site", "location": "Islamabad"})["id"]
        send(f"/projects/{project_id}/design", json=json.loads(Path("data/design.json").read_text()))

        for date in DATES:
            with open(f"data/scan_{date}.ply", "rb") as file:
                scan = send(f"/projects/{project_id}/scans", data={"captured_on": date}, files={"file": file})
            while (state := api.get(f"/scans/{scan['id']}").json()["state"]) not in ("done", "failed"):
                time.sleep(1)                                           # Wait for the worker
            print(f"Scan of {date}: {state}")

        elements = api.get(f"/projects/{project_id}/summary").json()["elements"]
        column = next(e for e in elements if e["code"] == "C-5")
        with open("tests/assets/crack.jpg", "rb") as file:
            photo = send(f"/elements/{column['id']}/photos", files={"file": file})
        print(f"Photo of C-5: crack score {photo['crack_score']:.2f}")
        print(f"Ready: /projects/{project_id}/summary")


if __name__ == "__main__":
    main()
