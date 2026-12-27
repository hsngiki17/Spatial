"""Generate a demo construction site: a design and two dated scans with known changes.

Run:     python -m scripts.make_site
Creates: data/design.json, data/scan_2026-12-01.ply, data/scan_2026-12-15.ply, data/truth.json
"""

import json  # Save the design and truth as JSON files
from pathlib import Path  # Build file paths that work on any operating system

import numpy as np  # Fast maths on large arrays of points

from core.geometry import (
    surface_points,
)  # Points on a box's sides and top (shared with geometry.py)

# --- Settings ---------------------------------------------------------------
DATA = Path("data")  # Folder for the generated files
SPACING = 0.03  # Distance between scan points: 3 cm
NOISE = 0.005  # Scanner noise: 5 mm
rng = np.random.default_rng(seed=42)  # Fixed seed: same "random" noise every run

# --- The site ---------------------------------------------------------------
# Column positions (x, y) in metres: a 3 x 3 grid, 5 m apart.
COLUMN_SPOTS = [
    (0, 0),
    (5, 0),
    (10, 0),
    (0, 5),
    (5, 5),
    (10, 5),
    (0, 10),
    (5, 10),
    (10, 10),
]

# Walls between columns: (code, x, y, width, depth).
WALLS = [
    ("W-1", 0.4, 0, 4.6, 0.2),
    ("W-2", 5.4, 0, 4.6, 0.2),
    ("W-3", 0, 0.4, 0.2, 4.6),
    ("W-4", 0, 5.4, 0.2, 4.6),
]

# How each element was built on each scan date. Elements not listed are not built yet.
SCANS = {
    "2026-12-01": {
        "C-1": "full",
        "C-2": "full",
        "C-3": "full",
        "C-4": "full",
        "C-5": "full",
        "C-6": "full",
        "W-1": "full",
        "W-3": "half",
    },
    "2026-12-15": {
        "C-1": "full",
        "C-2": "full",
        "C-3": "full",
        "C-4": "full",
        "C-5": "shifted",
        "C-6": "full",
        "C-7": "full",
        "C-8": "full",
        "C-9": "full",
        "W-1": "full",
        "W-2": "full",
        "W-3": "full",
        "W-4": "full",
        "S-1": "half",
    },
}

# The status our system should report for each way of building.
STATUS = {"full": "built", "half": "in_progress", "shifted": "out_of_tolerance"}


# --- Build the design and the scans ---------------------------------------------


def make_design():
    """Return the designed elements: 9 columns, 4 walls and 1 roof slab.

    Each element is a box: its corner (x, y, z) and size (width, depth, height), in metres.
    """
    design = []
    for number, (x, y) in enumerate(COLUMN_SPOTS, start=1):  # number = 1, 2, 3...
        design.append(
            {
                "code": f"C-{number}",
                "type": "column",
                "x": x,
                "y": y,
                "z": 0,
                "width": 0.4,
                "depth": 0.4,
                "height": 3.0,
            }
        )
    for code, x, y, width, depth in WALLS:
        design.append(
            {
                "code": code,
                "type": "wall",
                "x": x,
                "y": y,
                "z": 0,
                "width": width,
                "depth": depth,
                "height": 3.0,
            }
        )
    design.append(
        {
            "code": "S-1",
            "type": "slab",
            "x": 0,
            "y": 0,
            "z": 3.0,
            "width": 10.4,
            "depth": 10.4,
            "height": 0.25,
        }
    )
    return design


def make_scan(design, plan):
    """Return the points a scanner would see: built elements only, plus noise."""
    parts = []
    for e in design:
        how = plan.get(e["code"])  # "full", "half", "shifted", or None
        if how is None:
            continue  # Not built yet: no points
        points = surface_points(e, SPACING)
        if how == "half" and e["type"] == "slab":
            points = points[
                points[:, 0] < e["x"] + e["width"] / 2
            ]  # Keep the first half of the area
        elif how == "half":
            points = points[
                points[:, 2] < e["z"] + e["height"] / 2
            ]  # Keep the lower half
        elif how == "shifted":
            points = points + np.array([0.06, 0.06, 0.0])  # Move 6 cm in x and y
        parts.append(points)
    cloud = np.vstack(parts)  # All elements together
    return cloud + rng.normal(0, NOISE, cloud.shape)  # Add scanner noise


# --- Save the files -------------------------------------------------------------


def save_ply(path, points):
    """Save points as an ASCII .ply file: a short header, then one 'x y z' line per point."""
    header = (
        f"ply\nformat ascii 1.0\nelement vertex {len(points)}\n"
        "property float x\nproperty float y\nproperty float z\nend_header"
    )
    np.savetxt(
        path, points, fmt="%.4f", header=header, comments=""
    )  # 4 decimals = 0.1 mm


def main():
    """Create the design, both scans and the expected answers."""
    DATA.mkdir(exist_ok=True)  # Create data/ if missing
    design = make_design()
    (DATA / "design.json").write_text(json.dumps({"elements": design}, indent=2))

    truth = {}  # Correct status per element per date
    for date, plan in SCANS.items():
        cloud = make_scan(design, plan)
        save_ply(DATA / f"scan_{date}.ply", cloud)
        truth[date] = {
            e["code"]: STATUS.get(plan.get(e["code"]), "not_built") for e in design
        }
        print(f"{date}: {len(cloud):,} points")  # e.g. "2026-12-01: 84,154 points"
    (DATA / "truth.json").write_text(json.dumps(truth, indent=2))


if __name__ == "__main__":  # Run main() only when this file is run directly
    main()
