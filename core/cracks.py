"""Crack detection on site photos: OpenCV prepares the image, an ONNX model checks each tile.

The model is loaded once (CrackDetector) and then reused for every photo.
"""

import time

import cv2                    # OpenCV: image loading, resizing, 360° conversion, drawing
import numpy as np
import onnxruntime as ort     # Runs the exported model fast on the CPU

# --- Settings -------------------------------------------------------------------
TILE = 227      # Tile size in pixels: the training images are 227 x 227 crops of large photos
INPUT = 224     # Model input size
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)   # Same normalisation as in training
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
THRESHOLD = 0.5  # A tile whose crack probability is above this counts as cracked


# --- Before step 1 (360° photos only): split into 4 normal views ----------------

def panorama_views(pano, fov_degrees=90, size=1024, yaws=(0, 90, 180, 270)):
    """Turn a 360° panorama into 4 normal (perspective) views: front, right, back, left."""
    h, w = pano.shape[:2]
    focal = 0.5 * size / np.tan(np.radians(fov_degrees) / 2)  # Focal length for the chosen field of view
    u, v = np.meshgrid(np.arange(size), np.arange(size))      # Every pixel of the output view
    x = (u - size / 2) / focal                                 # Its viewing direction, sideways...
    y = (v - size / 2) / focal                                 # ...and up/down
    views = []
    for yaw in yaws:
        lon = np.arctan2(x, 1.0) + np.radians(yaw)             # Left/right angle, turned by yaw
        lat = np.arctan2(y, np.sqrt(x ** 2 + 1.0))             # Up/down angle
        map_x = ((lon / (2 * np.pi) + 0.5) % 1.0) * w          # Where that angle sits in the panorama
        map_y = (lat / np.pi + 0.5) * h
        views.append(cv2.remap(pano, map_x.astype(np.float32), map_y.astype(np.float32),
                               cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP))
    return views


# --- Step 1: Cut the photo into tiles ------------------------------------------

def tile_starts(length):
    """Where tiles start along one side. The last tile is moved back to end at the edge, so nothing is missed."""
    starts = list(range(0, length - TILE + 1, TILE))
    if starts[-1] + TILE < length:
        starts.append(length - TILE)
    return starts


def cut_tiles(image):
    """Cut an image into TILE x TILE squares; return the tiles and their top-left corners."""
    h, w = image.shape[:2]
    tiles, corners = [], []
    for top in tile_starts(h):
        for left in tile_starts(w):
            tiles.append(image[top:top + TILE, left:left + TILE])
            corners.append((top, left))
    return tiles, corners


# --- Step 2: Score each tile with the CNN --------------------------------------

def prepare(tiles):
    """Turn OpenCV tiles into the model's input: RGB, 224 x 224, normalised, shape (N, 3, 224, 224)."""
    batch = np.stack([cv2.resize(t, (INPUT, INPUT)) for t in tiles])[..., ::-1]  # BGR -> RGB
    batch = (batch.astype(np.float32) / 255.0 - MEAN) / STD
    return np.ascontiguousarray(batch.transpose(0, 3, 1, 2))                     # (N, H, W, C) -> (N, C, H, W)


class CrackDetector:
    """Loads the crack model once; then checks any number of photos."""

    def __init__(self, model_path, batch_size=32):
        """Load the ONNX model from disk; batch_size = tiles checked at once."""
        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.batch_size = batch_size

    def tile_probabilities(self, tiles):
        """Crack probability (0 to 1) for each tile, checked in batches."""
        probabilities = []
        for start in range(0, len(tiles), self.batch_size):
            logits = self.session.run(None, {self.input_name: prepare(tiles[start:start + self.batch_size])})[0]
            e = np.exp(logits - logits.max(axis=1, keepdims=True))               # Softmax: scores -> probabilities
            probabilities.extend((e / e.sum(axis=1, keepdims=True))[:, 1])       # Column 1 = "crack"
        return np.array(probabilities)

    def check(self, image, is_360=False):
        """Check one photo (normal or 360°) and return its crack numbers."""
        start = time.perf_counter()
        views = panorama_views(image) if is_360 else [image]
        all_probabilities = []
        for view in views:
            if min(view.shape[:2]) < TILE:                                      # Too small to tile: enlarge
                view = cv2.resize(view, (max(view.shape[1], TILE), max(view.shape[0], TILE)))
            tiles, _ = cut_tiles(view)
            probabilities = self.tile_probabilities(tiles)
            all_probabilities.extend(probabilities)
        result = {
            "crack_score": round(float(max(all_probabilities)), 3),            # Most cracked tile
            "cracked_tiles": int(sum(p > THRESHOLD for p in all_probabilities)),
            "tiles": len(all_probabilities),
            "inference_ms": round((time.perf_counter() - start) * 1000),
        }
        return result
