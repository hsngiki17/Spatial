"""Scan-vs-design geometry: load a scan, shrink it, align it, and give each designed element a status."""

import numpy as np  # Fast maths on large arrays of points
from scipy.spatial import cKDTree  # KD-tree: fast "nearest point" search

# --- Settings (metres) ------------------------------------------------------
VOXEL_SIZE = 0.05  # Downsampling cube size: 5 cm
CHECK_SPACING = 0.05  # Spacing of the design's check points: 5 cm
NEAR = 0.10  # A check point is "covered" if a scan point lies within 10 cm
TOLERANCE = 0.02  # Largest allowed average deviation: 2 cm
BUILT = 0.80  # Coverage needed to count as built (80%)
STARTED = 0.20  # Coverage needed to count as started (20%)


# --- Design surfaces: evenly spaced check points on a box -----------------------


def grid(a0, a1, b0, b1, spacing):
    """Return evenly spaced (a, b) pairs covering a rectangle."""
    a, b = np.meshgrid(np.arange(a0, a1, spacing), np.arange(b0, b1, spacing))
    return a.ravel(), b.ravel()  # Flatten the 2D grids into simple lists


def surface_points(e, spacing):
    """Cover a box's 4 sides and top with evenly spaced points (a scanner can't see the bottom)."""
    x0, y0, z0 = e["x"], e["y"], e["z"]  # Near corner
    x1, y1, z1 = x0 + e["width"], y0 + e["depth"], z0 + e["height"]  # Far corner
    faces = []
    for x in (x0, x1):  # Two side faces facing along x
        y, z = grid(y0, y1, z0, z1, spacing)
        faces.append(np.column_stack([np.full_like(y, x), y, z]))
    for y in (y0, y1):  # Two side faces facing along y
        x, z = grid(x0, x1, z0, z1, spacing)
        faces.append(np.column_stack([x, np.full_like(x, y), z]))
    x, y = grid(x0, x1, y0, y1, spacing)  # Top face
    faces.append(np.column_stack([x, y, np.full_like(x, z1)]))
    return np.vstack(faces)  # One (N, 3) array


# --- Step 1: Voxel downsampling ------------------------------------------------


def voxel_downsample(points, size=VOXEL_SIZE):
    """Shrink a scan: keep one average point per cube of the given size.

    Each point gets its cube's integer coordinates; np.unique groups equal cubes and
    np.add.at sums each group's points, all in NumPy with no Python loop.
    Time: O(N log N) for N points (the sort inside np.unique).
    """
    cubes = (points // size).astype(np.int64)  # Which cube each point is in
    _, group, counts = np.unique(cubes, axis=0, return_inverse=True, return_counts=True)
    sums = np.zeros((len(counts), points.shape[1]))
    np.add.at(sums, group.ravel(), points)  # Add each point to its cube's total
    return sums / counts[:, None]  # One average per cube


# --- Step 2: Nearest-element assignment ----------------------------------------


def distance_to_box(points, e):
    """Distance from each point to the surface of element e's box (0 = exactly on it)."""
    low = np.array([e["x"], e["y"], e["z"]])  # Near corner
    high = low + np.array([e["width"], e["depth"], e["height"]])  # Far corner
    outside = np.maximum(
        np.maximum(low - points, points - high), 0
    )  # How far past each side
    d_out = np.linalg.norm(outside, axis=1)  # Distance if outside the box
    d_in = np.minimum(points - low, high - points).min(
        axis=1
    )  # Distance to nearest face if inside
    return np.where(d_out > 0, d_out, d_in)


def assign_points(points, design):
    """Give each point to its nearest element: returns (element index, distance) per point.

    Time: O(N x E) for N points and E elements.
    """
    distances = np.column_stack(
        [distance_to_box(points, e) for e in design]
    )  # (N points, E elements)
    return distances.argmin(axis=1), distances.min(axis=1)


# --- Steps 3a, 3b and 4: Measure one element -----------------------------------


def measure(points, distances, e):
    """Coverage (0 to 1) and deviation (metres) of element e, from its own scan points and their distances to it."""
    if len(points) == 0:
        return 0.0, 0.0  # No points: nothing built
    deviation = float(distances.mean())  # Step 3a: deviation
    tree = cKDTree(points)  # Step 4: KD-tree
    gaps, _ = tree.query(surface_points(e, CHECK_SPACING), distance_upper_bound=NEAR)
    coverage = float(np.mean(gaps < NEAR))  # Step 3b: coverage
    return coverage, deviation


# --- Step 5: Status rules (thresholds) -----------------------------------------


def classify(coverage, deviation):
    """Turn coverage (0 to 1) and deviation (metres) into a status."""
    if coverage < STARTED:
        return "not_built"
    if coverage < BUILT:
        return "in_progress"
    if deviation > TOLERANCE:
        return "out_of_tolerance"
    return "built"


# --- All the steps together ----------------------------------------------------


def compare_scan(points, design):
    """Compare a scan with the design and return one result per element.

    1.  Downsample the scan.
    2.  Give each scan point to its nearest element (time: O(N x E)).
    3a. Deviation: the average distance of an element's points from the design.
    3b. Coverage: the share of an element's check points with one of its scan points within NEAR.
    4.  A KD-tree finds those nearest points quickly.
    5.  Turn the two numbers into a status.
    """
    points = voxel_downsample(points)
    owner, nearest = assign_points(
        points, design
    )  # Each point's nearest element, and how far

    results = []
    for i, e in enumerate(design):
        mine = (owner == i) & (nearest < NEAR)  # This element's scan points
        coverage, deviation = measure(points[mine], nearest[mine], e)
        results.append(
            {
                "code": e["code"],
                "status": classify(coverage, deviation),
                "coverage": round(coverage, 3),
                "deviation_mm": round(deviation * 1000, 1),
            }
        )
    return results
