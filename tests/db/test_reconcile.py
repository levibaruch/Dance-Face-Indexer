"""Re-indexing amends face rows: ids survive, human decisions are never cascaded away."""

import pytest

from dance_face_indexer.detection import Face
from dance_face_indexer.faces import photos_with_human_decisions, reconcile_faces
from helpers import FACE_BOX, add_face, add_human_decision, add_photo, query

MIN_IOU = 0.5


def face(box) -> Face:
    return Face(*box, sharpness=1, embedding=[0.0] * 512)


def reconcile(conn, photo_id, boxes):
    with conn.cursor() as cur:
        result = reconcile_faces(cur, photo_id, [face(box) for box in boxes], MIN_IOU)
    conn.commit()
    return result


def face_ids(conn, photo_id):
    return {row[0] for row in query(conn, "SELECT id FROM faces WHERE photo_id = %s", photo_id)}


@pytest.fixture
def photo_id(conn, library):
    return add_photo(conn, library, "a.jpg")


def test_same_face_keeps_its_id_and_gets_the_new_detection(conn, photo_id):
    face_id = add_face(conn, photo_id)  # no sharpness or embedding yet
    moved = (22, 21, 40, 40)  # re-detected a little off: still the same face

    result = reconcile(conn, photo_id, [moved])

    assert (result.updated, result.inserted, result.deleted) == (1, 0, 0)
    assert query(conn, "SELECT id, box_x, box_y, box_w, box_h, sharpness, embedding IS NOT NULL FROM faces") == [
        (face_id, *moved, 1, True)
    ]


def test_new_face_is_inserted_and_vanished_face_deleted(conn, photo_id):
    old = add_face(conn, photo_id, box=(0, 0, 10, 10))
    result = reconcile(conn, photo_id, [(50, 50, 30, 30)])
    assert old not in face_ids(conn, photo_id)
    assert (result.inserted, result.deleted) == (1, 1)


@pytest.mark.parametrize("decision", ["face_pins", "face_false_positives"])
def test_vanished_face_with_a_human_decision_is_kept(conn, photo_id, decision):
    face_id = add_face(conn, photo_id)
    add_human_decision(conn, face_id, decision)

    result = reconcile(conn, photo_id, [])

    assert face_ids(conn, photo_id) == {face_id}
    assert result.kept == 1


def test_manual_links_are_never_touched(conn, photo_id):
    manual = add_face(conn, photo_id, is_manual=True)
    reconcile(conn, photo_id, [FACE_BOX])
    assert manual in face_ids(conn, photo_id)
    assert len(face_ids(conn, photo_id)) == 2


def test_photos_with_human_decisions(conn, library):
    pinned, flagged, manual, plain = (add_photo(conn, library, f"{n}.jpg") for n in "abcd")
    add_human_decision(conn, add_face(conn, pinned), "face_pins")
    add_human_decision(conn, add_face(conn, flagged), "face_false_positives")
    add_face(conn, manual, is_manual=True)
    add_face(conn, plain)

    with conn.cursor() as cur:
        assert photos_with_human_decisions(cur, [pinned, flagged, manual, plain]) == {pinned, flagged, manual}
        assert photos_with_human_decisions(cur, []) == set()
