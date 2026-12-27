"""Tests for geometry.py: small hand-checked cases, plus the full demo site against its known truth."""

import numpy as np
import pytest

from core.geometry import (align, classify, compare_scan, distance_to_box, load_ply, remove_outliers,
                           voxel_downsample)
from scripts.make_site import SCANS, STATUS, make_design, make_scan

BOX = {"x": 0, "y": 0, "z": 0, "width": 1, "depth": 1, "height": 1}   # A 1 m cube at the origin


# --- Small cases checked by hand ------------------------------------------------

def test_voxel_downsample_keeps_one_average_point_per_cube():
    points = np.array([[0.01, 0.01, 0.01], [0.03, 0.03, 0.03],   # Same 5 cm cube
                       [0.51, 0.51, 0.51]])                       # A different cube
    result = voxel_downsample(points, size=0.05)
    assert len(result) == 2                                       # Two cubes -> two points
    assert np.allclose(sorted(result.tolist())[0], [0.02, 0.02, 0.02])   # Average of the first two


def test_voxel_downsample_matches_a_plain_loop():
    rng = np.random.default_rng(1)
    points = rng.uniform(-1, 1, size=(2000, 3))
    cubes = {}
    for p in points:                                              # The slow, obvious version
        cubes.setdefault(tuple((p // 0.2).astype(int)), []).append(p)
    expected = np.array([np.mean(group, axis=0) for group in cubes.values()])
    result = voxel_downsample(points, size=0.2)
    order = lambda a: a[np.lexsort(a.T)]                          # Same points, any order
    assert np.allclose(order(result), order(expected))


def test_distance_to_box():
    points = np.array([[0.5, 0.5, 1.0],    # On the top face
                       [0.5, 0.5, 1.3],    # 30 cm above the top
                       [0.5, 0.5, 0.9]])   # Inside, 10 cm below the top
    assert np.allclose(distance_to_box(points, BOX), [0.0, 0.3, 0.1])


@pytest.mark.parametrize("coverage, deviation, expected", [
    (0.05, 0.0, "not_built"),
    (0.50, 0.0, "in_progress"),
    (0.95, 0.005, "built"),
    (0.95, 0.050, "out_of_tolerance"),
])
def test_classify(coverage, deviation, expected):
    assert classify(coverage, deviation) == expected


# --- The full demo site against its known truth ---------------------------------

@pytest.mark.parametrize("date", SCANS)
def test_demo_site_matches_truth(date):
    design = make_design()
    plan = SCANS[date]
    results = compare_scan(make_scan(design, plan), design)
    found = {r["code"]: r["status"] for r in results}
    expected = {e["code"]: STATUS.get(plan.get(e["code"]), "not_built") for e in design}
    assert found == expected


# --- Reading and cleaning scan files --------------------------------------------

def test_read_ply_binary(tmp_path):
    points = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype="<f4")
    header = ("ply\nformat binary_little_endian 1.0\nelement vertex 2\n"
              "property float x\nproperty float y\nproperty float z\nend_header\n")
    path = tmp_path / "tiny.ply"
    path.write_bytes(header.encode("ascii") + points.tobytes())      # Header as text, numbers as raw bytes
    assert np.allclose(load_ply(path), points)


@pytest.mark.parametrize("content", ["not a ply", "ply\nformat ascii 1.0\nelement vertex 3\n"])
def test_read_ply_rejects_a_broken_file(tmp_path, content):
    path = tmp_path / "broken.ply"
    path.write_text(content)
    with pytest.raises(ValueError, match="PLY"):                     # Not an endless wait for the header's end
        load_ply(path)


def test_remove_outliers_drops_a_stray_point():
    rng = np.random.default_rng(0)
    cloud = rng.uniform(0, 1, size=(500, 3))                          # A dense 1 m cube of points
    stray = np.array([[10.0, 10.0, 10.0]])                            # One point far away
    kept, keep = remove_outliers(np.vstack([cloud, stray]))
    assert not keep[-1]                                               # The stray is removed
    assert keep[:-1].mean() > 0.9                                     # Almost all real points stay


# --- Alignment ------------------------------------------------------------------

def move(points, dx, dy, dz, degrees):
    """Turn points about the site centre (5, 5) and shift them, as a scanner set up elsewhere would see them."""
    a = np.radians(degrees)
    turn = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    centre = np.array([5.0, 5.0, 0.0])
    return (points - centre) @ turn.T + centre + np.array([dx, dy, dz])


def test_align_undoes_a_known_move():
    design = make_design()
    scan = voxel_downsample(make_scan(design, SCANS["2026-12-01"]))
    aligned, moved = align(move(scan, 0.15, -0.10, 0.02, 2.0), design)
    assert np.abs(aligned - scan).max() < 0.005                       # Back within 5 mm everywhere
    assert moved["turn_degrees"] == pytest.approx(-2.0, abs=0.05)


@pytest.mark.parametrize("date", SCANS)
@pytest.mark.parametrize("offset", [
    (0.15, -0.10, 0.02, 2.0), (0.30, 0.20, 0.05, 5.0),                # Shift and turn
    (0.12, 0, 0, 0), (0.30, 0, 0, 0), (0, 0.20, 0, 0), (0.30, 0.20, 0, 0)])   # Straight shifts past half a wall (10 cm)
def test_misaligned_scan_still_matches_truth(date, offset):
    design = make_design()
    plan = SCANS[date]
    results = compare_scan(move(make_scan(design, plan), *offset), design)
    found = {r["code"]: r["status"] for r in results}
    expected = {e["code"]: STATUS.get(plan.get(e["code"]), "not_built") for e in design}
    assert found == expected
