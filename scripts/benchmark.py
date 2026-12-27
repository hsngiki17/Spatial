"""Measure how fast the main steps run on this computer.

Run:  python -m scripts.make_site   (once, to create the demo scans)
      python -m scripts.benchmark
"""

import json
import time

import cv2
import numpy as np

from core.cracks import CrackDetector
from core.geometry import compare_scan, load_ply, voxel_downsample


def timed(function, *args, repeat=3):
    """Run a function a few times; return its result and the fastest time in seconds."""
    best = float("inf")
    for _ in range(repeat):
        start = time.perf_counter()
        result = function(*args)
        best = min(best, time.perf_counter() - start)
    return result, best


# --- Scan: downsample alone, then the full comparison ---------------------------

design = json.load(open("data/design.json"))["elements"]
points = load_ply("data/scan_2026-12-15.ply")

small, seconds = timed(voxel_downsample, points)
print(f"Voxel downsampling: {len(points):,} -> {len(small):,} points in {seconds * 1000:.0f} ms")

_, seconds = timed(compare_scan, points, design)
print(f"Scan vs design, {len(design)} elements: {seconds * 1000:.0f} ms")

# --- Photo: crack check ---------------------------------------------------------

detector = CrackDetector("models/crack_model.onnx")
photo = np.tile(cv2.imread("tests/assets/crack.jpg"), (14, 18, 1))[:3000, :4000]   # A 12 MP phone photo
result, seconds = timed(detector.check, photo)
print(f"Crack check, {photo.shape[1]} x {photo.shape[0]} photo, {result['tiles']} tiles: {seconds * 1000:.0f} ms")
