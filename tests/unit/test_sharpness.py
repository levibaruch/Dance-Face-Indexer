"""Sharpness: variance of the Laplacian over the face box."""

import numpy as np

from dance_face_indexer.detection import sharpness


def test_sharp_edges_score_higher_than_a_flat_area():
    flat = np.full((50, 50, 3), 128, dtype=np.uint8)
    stripes = flat.copy()
    stripes[:, ::2] = 0
    assert sharpness(stripes, 0, 0, 50, 50) > sharpness(flat, 0, 0, 50, 50) == 0


def test_box_outside_or_too_small_scores_zero():
    image = np.zeros((50, 50, 3), dtype=np.uint8)
    assert sharpness(image, 60, 60, 80, 80) == 0
    assert sharpness(image, 0, 0, 2, 2) == 0
