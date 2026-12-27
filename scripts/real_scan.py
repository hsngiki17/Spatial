"""Run a real-world scan through the point-cloud pipeline: load, remove outliers, downsample.

The scan is a living room captured with a depth camera (Redwood dataset, via Open3D's sample data).
It has no matching design, so this checks the pipeline on real sensor data, not element statuses.

Run:     python -m scripts.real_scan
Creates: data/real/fragment.ply (downloaded once) and docs/real_scan.png
"""

import time
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                  # Draw straight to an image file
import matplotlib.pyplot as plt        # noqa: E402
import numpy as np                     # noqa: E402

from core.geometry import read_ply, remove_outliers, voxel_downsample  # noqa: E402

# --- Settings -------------------------------------------------------------------
URL = "https://github.com/isl-org/open3d_downloads/releases/download/20220201-data/fragment.ply"
SCAN = Path("data/real/fragment.ply")
VOXEL = 0.02                           # 2 cm cubes: finer than the site scans, because a room is smaller


def timed(function, *args):
    """Run a function once; return its result and the time taken in milliseconds."""
    start = time.perf_counter()
    result = function(*args)
    return result, (time.perf_counter() - start) * 1000


def main():
    """Download the scan, clean it, print the numbers and draw the three stages."""
    if not SCAN.exists():                                              # Download once
        SCAN.parent.mkdir(parents=True, exist_ok=True)
        print("Downloading", URL)
        urllib.request.urlretrieve(URL, SCAN)

    data, ms_load = timed(read_ply, SCAN)                              # Binary PLY with colours
    points = np.column_stack([data["x"], data["y"], data["z"]]).astype(np.float64)
    colours = np.column_stack([data["red"], data["green"], data["blue"]]) / 255

    # Clean and downsample, timing each step.
    (clean, keep), ms_clean = timed(remove_outliers, points)
    small, ms_down = timed(voxel_downsample, clean, VOXEL)

    print(f"Format:        {len(data.dtype.names)} properties per point: {', '.join(data.dtype.names)}")
    print(f"Load:          {len(points):,} points in {ms_load:.0f} ms")
    print(f"Outliers:      {(~keep).sum():,} removed ({100 * (~keep).mean():.1f}%) in {ms_clean:.0f} ms")
    print(f"Downsample:    {len(clean):,} -> {len(small):,} points ({VOXEL * 100:.0f} cm cubes) in {ms_down:.0f} ms")

    # Draw the three stages side by side: raw, strays found, cleaned.
    fig = plt.figure(figsize=(15, 5.2))
    titles = ["Raw scan: its own colours",
              f"Outliers found: {(~keep).sum():,} (red)",
              f"Cleaned and downsampled: {len(small):,} points"]
    for i, title in enumerate(titles, start=1):
        ax = fig.add_subplot(1, 3, i, projection="3d")
        if i == 1:                                                     # The scan's real colours
            ax.scatter(*points[::3].T, s=0.4, c=colours[::3])
        elif i == 2:                                                   # Kept points grey, strays red
            ax.scatter(*points[keep][::3].T, s=0.4, color="#C8C8C8")
            ax.scatter(*points[~keep].T, s=3, color="#E24B4A")
        else:                                                          # Result, coloured by depth (z)
            ax.scatter(*small.T, s=0.8, c=small[:, 2], cmap="viridis")
        ax.set_title(title, fontsize=11)
        ax.set_box_aspect(np.ptp(points, axis=0))                      # True proportions of the room
        ax.view_init(elev=-70, azim=-90)
        ax.set_axis_off()
    Path("docs").mkdir(exist_ok=True)
    fig.savefig("docs/real_scan.png", dpi=100, bbox_inches="tight")
    print("Saved docs/real_scan.png")


if __name__ == "__main__":
    main()
