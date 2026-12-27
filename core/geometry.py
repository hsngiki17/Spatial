"""Scan-vs-design geometry: load a scan, shrink it, align it, and give each designed element a status.

Pipeline:  load_ply -> voxel_downsample -> align (ICP) -> assign points -> coverage + deviation -> status
Extra:     remove_outliers cleans noisy real scans; only scripts/real_scan.py uses it.
"""

import numpy as np                    # Fast maths on large arrays of points
from scipy.spatial import cKDTree     # KD-tree: fast "nearest point" search

# --- Settings (metres) ------------------------------------------------------
VOXEL_SIZE = 0.05       # Downsampling cube size: 5 cm
CHECK_SPACING = 0.05    # Spacing of the design's check points: 5 cm
NEAR = 0.10             # A check point is "covered" if a scan point lies within 10 cm
TOLERANCE = 0.02        # Largest allowed average deviation: 2 cm
BUILT = 0.80            # Coverage needed to count as built (80%)
STARTED = 0.20          # Coverage needed to count as started (20%)
ALIGN_SAMPLE = 5000     # Points used to fit the alignment (the move is then applied to all)
ALIGN_KEEP = 0.80       # Align on the closest 80% of matches, so misplaced or unbuilt parts don't pull it
ALIGN_STARTS = (-0.4, -0.2, 0.0, 0.2, 0.4)   # Starting shifts tried along x and y: 5 x 5 = 25 starts
START_SAMPLE = 1000     # Points used to compare the starts (the best one is then refined on ALIGN_SAMPLE)


# --- Read a scan file -----------------------------------------------------------

PLY_TYPES = {"char": "i1", "uchar": "u1", "short": "i2", "ushort": "u2", "int": "i4", "uint": "u4",
             "float": "f4", "double": "f8", "int8": "i1", "uint8": "u1", "int16": "i2", "uint16": "u2",
             "int32": "i4", "uint32": "u4", "float32": "f4", "float64": "f8"}   # PLY type -> NumPy type


def read_ply(path):
    """Read the points of a .ply file, text or binary, with all their properties (x, y, z, colours...).

    Returns a NumPy structured array: data["x"], data["red"], and so on.
    """
    with open(path, "rb") as f:
        fmt, count, props, in_vertex = None, 0, [], False
        while True:                                            # Read the header line by line
            line = f.readline()
            if not line:                                       # End of file, but no "end_header" yet
                raise ValueError("Not a valid PLY file: the header has no end")
            words = line.decode("ascii").split()
            if not words:
                continue
            if words[0] == "format":
                fmt = words[1]                                 # ascii, binary_little_endian or binary_big_endian
            elif words[0] == "element":
                in_vertex = words[1] == "vertex"               # Only the points matter here
                if in_vertex:
                    count = int(words[2])
            elif words[0] == "property" and in_vertex:
                props.append((words[2], PLY_TYPES[words[1]]))  # e.g. ("x", "f4")
            elif words[0] == "end_header":
                break

        if fmt == "ascii":                                     # Text: one point per line
            values = np.loadtxt(f, max_rows=count, ndmin=2)
            data = np.zeros(count, dtype=props)
            for i, (name, _) in enumerate(props):
                data[name] = values[:, i]
            return data
        endian = "<" if fmt == "binary_little_endian" else ">" # Byte order of the numbers
        dtype = np.dtype([(name, endian + kind) for name, kind in props])
        return np.frombuffer(f.read(dtype.itemsize * count), dtype=dtype, count=count)


def load_ply(path):
    """Read a .ply file into an (N, 3) array of x, y, z."""
    data = read_ply(path)
    return np.column_stack([data["x"], data["y"], data["z"]]).astype(np.float64)


# --- Design surfaces: evenly spaced check points on a box -----------------------

def grid(a0, a1, b0, b1, spacing):
    """Return evenly spaced (a, b) pairs covering a rectangle."""
    a, b = np.meshgrid(np.arange(a0, a1, spacing), np.arange(b0, b1, spacing))
    return a.ravel(), b.ravel()   # Flatten the 2D grids into simple lists


def surface_points(e, spacing):
    """Cover a box's 4 sides and top with evenly spaced points (a scanner can't see the bottom)."""
    x0, y0, z0 = e["x"], e["y"], e["z"]                                  # Near corner
    x1, y1, z1 = x0 + e["width"], y0 + e["depth"], z0 + e["height"]      # Far corner
    faces = []
    for x in (x0, x1):                          # Two side faces facing along x
        y, z = grid(y0, y1, z0, z1, spacing)
        faces.append(np.column_stack([np.full_like(y, x), y, z]))
    for y in (y0, y1):                          # Two side faces facing along y
        x, z = grid(x0, x1, z0, z1, spacing)
        faces.append(np.column_stack([x, np.full_like(x, y), z]))
    x, y = grid(x0, x1, y0, y1, spacing)        # Top face
    faces.append(np.column_stack([x, y, np.full_like(x, z1)]))
    return np.vstack(faces)                     # One (N, 3) array


# --- Step 1: Voxel downsampling ------------------------------------------------

def voxel_downsample(points, size=VOXEL_SIZE):
    """Shrink a scan: keep one average point per cube of the given size.

    Each point gets its cube's integer coordinates; np.unique groups equal cubes and
    np.add.at sums each group's points, all in NumPy with no Python loop.
    Time: O(N log N) for N points (the sort inside np.unique).
    """
    cubes = (points // size).astype(np.int64)                           # Which cube each point is in
    _, group, counts = np.unique(cubes, axis=0, return_inverse=True, return_counts=True)
    sums = np.zeros((len(counts), points.shape[1]))
    np.add.at(sums, group.ravel(), points)                              # Add each point to its cube's total
    return sums / counts[:, None]                                       # One average per cube


# --- Extra: drop stray points (real scans only) ---------------------------------

def remove_outliers(points, neighbours=16, ratio=2.0):
    """Drop stray points (dust, reflections, sensor errors): returns the kept points and a keep-mask.

    A point is a stray if its average distance to its nearest neighbours is far above typical.
    Uses a KD-tree. Time: O(N log N).
    """
    tree = cKDTree(points)
    gaps, _ = tree.query(points, k=neighbours + 1)          # +1: each point's nearest point is itself
    mean_gap = gaps[:, 1:].mean(axis=1)                     # Average distance to its neighbours
    keep = mean_gap < mean_gap.mean() + ratio * mean_gap.std()
    return points[keep], keep


# --- Step 1b: Alignment (ICP) --------------------------------------------------

def closest_on_box(points, e):
    """For each point: the closest point on element e's box surface, and that surface's outward normal."""
    low = np.array([e["x"], e["y"], e["z"]])
    high = low + np.array([e["width"], e["depth"], e["height"]])
    closest = np.clip(points, low, high)                                 # Correct for points outside
    gaps = np.concatenate([points - low, high - points], axis=1)        # Distance to each of the 6 faces
    face = gaps.argmin(axis=1)                                          # Nearest face: 0-2 low side, 3-5 high
    axis = face % 3
    normal = np.zeros_like(points)
    normal[np.arange(len(points)), axis] = np.where(face < 3, -1.0, 1.0)
    inside = np.all((points >= low) & (points <= high), axis=1)
    rows = np.flatnonzero(inside)                                       # Inside: push out to the nearest face
    closest[rows, axis[rows]] = np.where(face[rows] < 3, low[axis[rows]], high[axis[rows]])
    out = ~inside                                                       # Outside: normal points at the point
    offset = points[out] - closest[out]
    normal[out] = offset / np.linalg.norm(offset, axis=1, keepdims=True)
    return closest, normal


def icp(p, design, iterations=50, stop=1e-6):
    """Fit points to the design with point-to-plane ICP (Iterative Closest Point), from where they are now.

    Repeat: match each point to the closest point on its nearest element's surface, keep the
    closest 80% of matches (so misplaced or unbuilt parts don't pull the scan), and solve for the
    small turn and shift that best close the gaps along each surface's normal. Stop when the move is tiny.

    Only a turn about the vertical axis is allowed: survey scanners level themselves, so the
    unknowns are the heading and the x, y, z offsets. Returns the rotation, the shift, and the
    average gap of the kept matches (smaller = better fit).
    """
    total_r, total_t = np.eye(3), np.zeros(3)
    for _ in range(iterations):
        owner, _ = assign_points(p, design)                               # Each point's nearest element
        target, normal = np.empty_like(p), np.empty_like(p)
        for i, e in enumerate(design):
            mine = owner == i
            if mine.any():                                                # Match them to its closest surface
                target[mine], normal[mine] = closest_on_box(p[mine], e)
        gap = np.einsum("ij,ij->i", normal, p - target)                   # Signed distance to the surface
        keep = np.abs(gap) <= np.quantile(np.abs(gap), ALIGN_KEEP)        # Ignore the worst 20% of matches
        # Linear least squares for a small turn a and shift t: n . (p + a * (-y, x, 0) + t - target) = 0
        a_matrix = np.column_stack([normal[keep, 1] * p[keep, 0] - normal[keep, 0] * p[keep, 1], normal[keep]])
        (turn, *shift), *_ = np.linalg.lstsq(a_matrix, -gap[keep], rcond=None)
        r = np.array([[np.cos(turn), -np.sin(turn), 0], [np.sin(turn), np.cos(turn), 0], [0, 0, 1]])
        p = p @ r.T + shift                                               # Move the points
        total_r, total_t = r @ total_r, r @ total_t + shift               # Add this move to the total
        if abs(turn) < stop and np.linalg.norm(shift) < stop:             # Barely moved: done
            break
    _, distance = assign_points(p, design)
    return total_r, total_t, float(np.sort(distance)[:int(np.ceil(ALIGN_KEEP * len(p)))].mean())


def align(points, design):
    """Move a scan onto the design's coordinates: run ICP from several starting shifts, keep the best fit.

    ICP alone can lock onto the wrong side of a wall: once a scan is off by more than half the
    wall's thickness, the front's points are closer to the back. Starting from 25 nearby shifts
    means at least one start is close enough. The starts are compared on 1,000 points; the best is
    refined on 5,000, then applied to every point.
    Returns the aligned points and the move: shift in mm, turn in degrees.
    """
    rng = np.random.default_rng(0)
    sample = points[rng.choice(len(points), min(ALIGN_SAMPLE, len(points)), replace=False)]
    small = sample[:START_SAMPLE]
    best = None
    for dx in ALIGN_STARTS:
        for dy in ALIGN_STARTS:
            start = np.array([dx, dy, 0.0])
            r, t, fit = icp(small + start, design)
            if best is None or fit < best[0]:
                best = (fit, r, r @ start + t)                            # Fold the start into the move
    _, r1, t1 = best
    r2, t2, _ = icp(sample @ r1.T + t1, design)
    r, t = r2 @ r1, r2 @ t1 + t2                                          # Best start, then refinement
    return points @ r.T + t, {
        "shift_mm": round(float(np.linalg.norm(t)) * 1000, 1),
        "turn_degrees": round(float(np.degrees(np.arctan2(r[1, 0], r[0, 0]))), 2)}


# --- Step 2: Nearest-element assignment ----------------------------------------

def distance_to_box(points, e):
    """Distance from each point to the surface of element e's box (0 = exactly on it)."""
    low = np.array([e["x"], e["y"], e["z"]])                             # Near corner
    high = low + np.array([e["width"], e["depth"], e["height"]])         # Far corner
    outside = np.maximum(np.maximum(low - points, points - high), 0)     # How far past each side
    d_out = np.linalg.norm(outside, axis=1)                              # Distance if outside the box
    d_in = np.minimum(points - low, high - points).min(axis=1)           # Distance to nearest face if inside
    return np.where(d_out > 0, d_out, d_in)


def assign_points(points, design):
    """Give each point to its nearest element: returns (element index, distance) per point.

    Time: O(N x E) for N points and E elements.
    """
    distances = np.column_stack([distance_to_box(points, e) for e in design])  # (N points, E elements)
    return distances.argmin(axis=1), distances.min(axis=1)


# --- Steps 3a, 3b and 4: Measure one element -----------------------------------

def measure(points, distances, e):
    """Coverage (0 to 1) and deviation (metres) of element e, from its own scan points and their distances to it."""
    if len(points) == 0:
        return 0.0, 0.0                                                # No points: nothing built
    deviation = float(distances.mean())                                # Step 3a: deviation
    tree = cKDTree(points)                                             # Step 4: KD-tree
    gaps, _ = tree.query(surface_points(e, CHECK_SPACING), distance_upper_bound=NEAR)
    coverage = float(np.mean(gaps < NEAR))                             # Step 3b: coverage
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
    1b. Align it to the design (ICP from several starts), since a scanner doesn't share the design's coordinates.
    2.  Give each scan point to its nearest element (time: O(N x E)).
    3a. Deviation: the average distance of an element's points from the design.
    3b. Coverage: the share of an element's check points with one of its scan points within NEAR.
    4.  A KD-tree finds those nearest points quickly.
    5.  Turn the two numbers into a status.
    """
    points, _ = align(voxel_downsample(points), design)
    owner, nearest = assign_points(points, design)   # Each point's nearest element, and how far

    results = []
    for i, e in enumerate(design):
        mine = (owner == i) & (nearest < NEAR)       # This element's scan points
        coverage, deviation = measure(points[mine], nearest[mine], e)
        results.append({"code": e["code"], "status": classify(coverage, deviation),
                        "coverage": round(coverage, 3), "deviation_mm": round(deviation * 1000, 1)})
    return results
