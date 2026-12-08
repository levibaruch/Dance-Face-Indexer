"""A re-detected face is matched to its existing row by box overlap, so its id survives."""

import re
from pathlib import Path

import pytest

from dance_face_indexer.faces import iou, pair_faces

MIN_IOU = 0.5
PACKAGE = Path(__file__).parents[2] / "src" / "dance_face_indexer"


def test_iou():
    assert iou((10, 10, 50, 50), (10, 10, 50, 50)) == 1.0
    assert iou((0, 0, 10, 10), (5, 0, 10, 10)) == pytest.approx(50 / 150)
    assert iou((0, 0, 10, 10), (20, 20, 10, 10)) == 0.0


def test_same_detection_keeps_every_id():
    pairs, new, vanished = pair_faces(
        {101: (10, 10, 50, 50), 102: (200, 20, 40, 40)}, [(10, 10, 50, 50), (200, 20, 40, 40)], MIN_IOU
    )
    assert (pairs, new, vanished) == ([(101, 0), (102, 1)], [], [])


def test_detection_order_does_not_matter():
    pairs, _, _ = pair_faces(
        {101: (10, 10, 50, 50), 102: (200, 20, 40, 40)}, [(200, 20, 40, 40), (10, 10, 50, 50)], MIN_IOU
    )
    assert pairs == [(101, 1), (102, 0)]


def test_slightly_moved_box_is_the_same_face():
    pairs, _, _ = pair_faces({101: (100, 100, 50, 50)}, [(102, 101, 50, 50)], MIN_IOU)
    assert pairs == [(101, 0)]


def test_new_and_vanished_faces():
    pairs, new, vanished = pair_faces(
        {101: (10, 10, 50, 50), 102: (200, 20, 40, 40)}, [(10, 10, 50, 50), (500, 500, 60, 60)], MIN_IOU
    )
    assert (pairs, new, vanished) == ([(101, 0)], [1], [102])


def test_best_overlap_wins_the_id():
    pairs, new, _ = pair_faces({101: (100, 100, 50, 50)}, [(130, 100, 50, 50), (100, 100, 50, 50)], MIN_IOU)
    assert pairs == [(101, 1)] and new == [0]


def test_first_index_and_empty_detection():
    assert pair_faces({}, [(0, 0, 50, 50)], MIN_IOU) == ([], [0], [])
    assert pair_faces({101: (0, 0, 50, 50)}, [], MIN_IOU) == ([], [], [101])


def test_no_module_rebuilds_a_photos_faces_by_deleting_them():
    """`DELETE FROM faces WHERE photo_id = %s` followed by re-inserting would give
    every face a new id and cascade away the human decisions pointing at it.
    This guards against the pattern anywhere in the package, which no runtime
    test can do. Prune's `photo_id = ANY(%s)` deletes the photos as well and is allowed.
    """
    pattern = re.compile(r"DELETE\s+FROM\s+faces[\s\"']+WHERE\s+photo_id\s*=\s*%s", re.IGNORECASE)
    sources = list(PACKAGE.glob("*.py"))
    assert sources
    offenders = [path.name for path in sources if pattern.search(path.read_text())]
    assert offenders == []
