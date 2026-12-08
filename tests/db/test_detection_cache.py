"""The detection cache: detect once, reuse while the file and the model are unchanged."""

import hashlib

import numpy as np
import pytest

from dance_face_indexer.detection import DETECTOR_MODEL_ID, detect_faces, load_cached_boxes
from helpers import FACE_BOX, add_photo, jpeg_bytes, query


@pytest.fixture
def photo_id(conn, library, photo_bytes):
    return add_photo(conn, library, "a.jpg", photo_bytes)


def cached_rows(conn, photo_id):
    return query(
        conn,
        "SELECT bbox_x, bbox_y, bbox_w, bbox_h, detector_model, detected_at FROM photo_face_bboxes WHERE photo_id = %s",
        photo_id,
    )


def test_first_detection_fills_the_cache(conn, face_app, photo_bytes, photo_id):
    faces = detect_faces(face_app, photo_bytes, conn, photo_id)

    face_app.get.assert_called_once()
    assert [(f.x, f.y, f.w, f.h) for f in faces] == [FACE_BOX]
    assert [row[:5] for row in cached_rows(conn, photo_id)] == [(*FACE_BOX, DETECTOR_MODEL_ID)]
    assert query(conn, "SELECT sha256 FROM photos WHERE id = %s", photo_id) == [
        (hashlib.sha256(photo_bytes).hexdigest(),)
    ]


def test_second_detection_skips_the_detector_and_leaves_the_cache_alone(conn, face_app, photo_bytes, photo_id):
    first = detect_faces(face_app, photo_bytes, conn, photo_id)
    rows_before = cached_rows(conn, photo_id)
    face_app.get.reset_mock()

    second = detect_faces(face_app, photo_bytes, conn, photo_id)

    face_app.get.assert_not_called()
    assert cached_rows(conn, photo_id) == rows_before  # not rewritten
    # Same embedding from cached landmarks as from fresh ones: the round trip
    # through the database keeps the landmarks exactly.
    np.testing.assert_allclose(first[0].embedding, second[0].embedding, atol=1e-5)
    assert (second[0].x, second[0].y) == (first[0].x, first[0].y)


def test_photo_without_faces_is_cached_too(conn, face_app, photo_bytes, photo_id):
    face_app.get.return_value = []
    detect_faces(face_app, photo_bytes, conn, photo_id)
    face_app.get.reset_mock()

    assert detect_faces(face_app, photo_bytes, conn, photo_id) == []
    face_app.get.assert_not_called()
    sha256 = hashlib.sha256(photo_bytes).hexdigest()
    assert load_cached_boxes(conn, photo_id, sha256, DETECTOR_MODEL_ID) == []


def test_changed_file_is_detected_again(conn, face_app, photo_bytes, photo_id):
    detect_faces(face_app, photo_bytes, conn, photo_id)
    face_app.get.reset_mock()

    edited = jpeg_bytes(color=(255, 0, 0))
    detect_faces(face_app, edited, conn, photo_id)

    face_app.get.assert_called_once()
    assert len(cached_rows(conn, photo_id)) == 1
    assert query(conn, "SELECT sha256 FROM photos WHERE id = %s", photo_id) == [(hashlib.sha256(edited).hexdigest(),)]


def test_new_model_version_is_detected_again(conn, face_app, photo_bytes, photo_id):
    detect_faces(face_app, photo_bytes, conn, photo_id, detector_model_id="antelopev2_0.0.1")
    face_app.get.reset_mock()

    detect_faces(face_app, photo_bytes, conn, photo_id)

    face_app.get.assert_called_once()
    assert {row[4] for row in cached_rows(conn, photo_id)} == {DETECTOR_MODEL_ID}


def test_cached_face_without_embedding_fails_the_photo(conn, face_app, photo_bytes, photo_id):
    """Dropping the face instead would make the re-index delete its row."""
    detect_faces(face_app, photo_bytes, conn, photo_id)
    face_app.models["recognition"].get.side_effect = lambda image, face: None

    with pytest.raises(RuntimeError, match="no embedding"):
        detect_faces(face_app, photo_bytes, conn, photo_id)


def test_deleting_a_photo_deletes_its_cache(conn, face_app, photo_bytes, photo_id):
    detect_faces(face_app, photo_bytes, conn, photo_id)
    with conn.cursor() as cur:
        cur.execute("DELETE FROM photos WHERE id = %s", (photo_id,))
    conn.commit()
    assert cached_rows(conn, photo_id) == []


def test_cache_rows_without_landmarks_are_not_used(conn, face_app, photo_bytes, photo_id):
    """Rows from before landmarks were cached cannot be embedded from: detect again."""
    detect_faces(face_app, photo_bytes, conn, photo_id)
    with conn.cursor() as cur:
        cur.execute("UPDATE photo_face_bboxes SET kps_0_x = NULL")
    conn.commit()
    face_app.get.reset_mock()

    detect_faces(face_app, photo_bytes, conn, photo_id)

    face_app.get.assert_called_once()
