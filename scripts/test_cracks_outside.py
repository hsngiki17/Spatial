"""Test the crack model on photos from a different dataset than the one it was trained on.

Data: DeepCrack (Liu et al., 2019): 537 photos of cracked concrete and asphalt, every crack marked by hand.
      For non-commercial research and education only, so its photos aren't in this repo.
      Download dataset/DeepCrack.zip from https://github.com/yhlleo/DeepCrack and unpack it into data/deepcrack.
Run:  python -m scripts.test_cracks_outside
"""

from pathlib import Path

import cv2
import numpy as np

from core.cracks import THRESHOLD, TILE, CrackDetector, cut_tiles

DATA_DIR = Path("data/deepcrack")


def main():
    """Score every tile of every photo, then compare the scores with the hand-marked cracks."""
    detector = CrackDetector("models/crack_model.onnx")
    scores, crack_pixels, photos_found = [], [], []
    for path in sorted(DATA_DIR.glob("*_img/*.jpg")):
        mask_path = path.parent.with_name(path.parent.name.replace("img", "lab")) / f"{path.stem}.png"
        tiles, _ = cut_tiles(cv2.imread(str(path)))
        masks, _ = cut_tiles(cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE))   # White = crack
        photo_scores = detector.tile_probabilities(tiles)
        scores.extend(photo_scores)
        crack_pixels.extend(int((mask > 127).sum()) for mask in masks)
        photos_found.append(photo_scores.max() > THRESHOLD)                      # Every photo has a crack

    # Compare the model's answer with the hand-marked truth.
    flagged, crack_pixels = np.array(scores) > THRESHOLD, np.array(crack_pixels)
    cracked = crack_pixels >= TILE           # At least a 1 px line across the tile
    clean = crack_pixels == 0                # Tiles in between are unclear, so they're left out

    print(f"Photos: {len(photos_found)}, tiles: {len(flagged)} ({cracked.sum()} cracked, {clean.sum()} clean, "
          f"{len(flagged) - cracked.sum() - clean.sum()} unclear and left out)")
    print(f"Cracked tiles found:         {flagged[cracked].mean():.1%} ({flagged[cracked].sum()})")
    print(f"Clean tiles wrongly flagged: {flagged[clean].mean():.1%} ({flagged[clean].sum()})")
    print(f"Photos with a crack found:   {np.mean(photos_found):.1%} ({sum(photos_found)})")


if __name__ == "__main__":
    main()
