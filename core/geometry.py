"""Scan-vs-design geometry: load a scan, shrink it, align it, and give each designed element a status."""

import numpy as np  # Fast maths on large arrays of points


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
