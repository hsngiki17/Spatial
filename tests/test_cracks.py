"""Tests for cracks.py: image handling always; the model only if it has been trained."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from core.cracks import TILE, CrackDetector, cut_tiles, panorama_views

MODEL = Path("models/crack_model.onnx")
ASSETS = Path("tests/assets")


# --- Image handling -------------------------------------------------------------

def test_cut_tiles_covers_image_in_tile_sized_squares():
    image = np.zeros((TILE * 2, TILE * 3, 3), np.uint8)     # Exactly 2 rows x 3 columns of tiles
    tiles, corners = cut_tiles(image)
    assert len(tiles) == 6
    assert tiles[0].shape == (TILE, TILE, 3)
    assert corners[-1] == (TILE, TILE * 2)                  # Last tile: second row, third column


def test_cut_tiles_covers_the_right_and_bottom_edges():
    image = np.zeros((TILE + 50, TILE * 2 + 100, 3), np.uint8)   # 50 px and 100 px left over
    _, corners = cut_tiles(image)
    assert len(corners) == 6                                # 2 rows x 3 columns
    assert corners[-1] == (50, TILE + 100)                  # The last tile ends exactly at the corner


def test_panorama_gives_four_square_views():
    pano = np.zeros((500, 1000, 3), np.uint8)               # 360° panoramas are twice as wide as tall
    views = panorama_views(pano, size=256)
    assert len(views) == 4
    assert all(v.shape == (256, 256, 3) for v in views)


# --- The model ------------------------------------------------------------------

@pytest.mark.skipif(not MODEL.exists(), reason="Train the model first: python -m scripts.train_cracks")
def test_model_tells_crack_from_no_crack():
    detector = CrackDetector(MODEL)
    cracked = detector.check(cv2.imread(str(ASSETS / "crack.jpg")))
    clean = detector.check(cv2.imread(str(ASSETS / "no_crack.jpg")))
    assert cracked["crack_score"] > 0.5
    assert clean["crack_score"] < 0.5
