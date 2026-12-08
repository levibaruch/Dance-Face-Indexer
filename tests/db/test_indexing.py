"""Indexing photos end to end: batches, failures, re-indexing, and the `index` command."""

import pytest

from dance_face_indexer import indexing
from dance_face_indexer.cli import main
from dance_face_indexer.contract import PHOTO_ERROR, PHOTO_INDEXED, PHOTO_PENDING
from dance_face_indexer.indexing import find_pending, index_batch, reset_to_pending
from helpers import FACE_BOX, add_human_decision, add_photo, jpeg_bytes, query

MIN_IOU = 0.5


def state(conn, photo_id):
    return query(conn, "SELECT indexed, face_count, index_error FROM photos WHERE id = %s", photo_id)[0]


def pending(conn, library):
    return find_pending(conn, library, [library.local_root])


def test_batch_stores_faces_and_marks_photos_indexed(conn, library, face_app, photo_bytes):
    photo_id = add_photo(conn, library, "a.jpg", photo_bytes)

    result = index_batch(conn, face_app, pending(conn, library), library, MIN_IOU)

    assert (result.indexed, result.failed) == (1, 0)
    assert state(conn, photo_id) == (PHOTO_INDEXED, 1, None)
    assert query(conn, "SELECT box_x, box_y, box_w, box_h, embedding IS NOT NULL FROM faces") == [(*FACE_BOX, True)]


def test_failure_is_stored_and_cleared_by_a_later_success(conn, library, face_app, photo_bytes):
    photo_id = add_photo(conn, library, "a.jpg", b"not an image")
    index_batch(conn, face_app, pending(conn, library), library, MIN_IOU)
    indexed, _, error = state(conn, photo_id)
    assert indexed == PHOTO_ERROR and error.startswith("UnidentifiedImageError")

    (library.local_root / "a.jpg").write_bytes(photo_bytes)
    reset_to_pending(conn, library, [library.local_root], include_indexed=False)
    index_batch(conn, face_app, pending(conn, library), library, MIN_IOU)
    assert state(conn, photo_id) == (PHOTO_INDEXED, 1, None)


def test_missing_file_is_a_failure(conn, library, face_app):
    photo_id = add_photo(conn, library, "gone.jpg")
    index_batch(conn, face_app, pending(conn, library), library, MIN_IOU)
    assert state(conn, photo_id)[2].startswith("FileNotFoundError")


def test_long_error_is_cut(conn, library, face_app, photo_bytes, monkeypatch):
    add_photo(conn, library, "a.jpg", photo_bytes)

    def fail(*args):
        raise ValueError("x" * 2000)

    monkeypatch.setattr(indexing, "detect_faces", fail)
    index_batch(conn, face_app, pending(conn, library), library, MIN_IOU)
    assert len(query(conn, "SELECT index_error FROM photos")[0][0]) == indexing.INDEX_ERROR_MAX_CHARS


def test_reindex_rebuilds_lost_faces_from_the_cache(conn, library, face_app, photo_bytes):
    photo_id = add_photo(conn, library, "a.jpg", photo_bytes)
    index_batch(conn, face_app, pending(conn, library), library, MIN_IOU)
    with conn.cursor() as cur:
        cur.execute("DELETE FROM faces")
    conn.commit()
    face_app.get.reset_mock()

    reset_to_pending(conn, library, [library.local_root], include_indexed=True)
    index_batch(conn, face_app, pending(conn, library), library, MIN_IOU)

    face_app.get.assert_not_called()
    assert state(conn, photo_id) == (PHOTO_INDEXED, 1, None)


def test_failed_save_leaves_the_whole_batch_pending(conn, library, face_app, photo_bytes, monkeypatch):
    """If storing fails, nothing of the batch is half-saved: it is all retried next run."""
    first = add_photo(conn, library, "a.jpg", photo_bytes)
    second = add_photo(conn, library, "b.jpg", photo_bytes)

    def broken_reconcile(*args):
        raise RuntimeError("database hiccup")

    monkeypatch.setattr(indexing, "reconcile_faces", broken_reconcile)
    result = index_batch(conn, face_app, pending(conn, library), library, MIN_IOU)

    assert (result.indexed, result.failed) == (0, 2)
    assert state(conn, first)[0] == state(conn, second)[0] == PHOTO_PENDING
    assert query(conn, "SELECT count(*) FROM faces") == [(0,)]


def test_reset_only_touches_the_chosen_folder(conn, library):
    inside = add_photo(conn, library, "gala_2024/a.jpg", indexed=PHOTO_INDEXED)
    lookalike = add_photo(conn, library, "galax2024/b.jpg", indexed=PHOTO_INDEXED)  # '_' is a LIKE wildcard
    failed = add_photo(conn, library, "other/c.jpg", indexed=PHOTO_ERROR)

    count = reset_to_pending(conn, library, [library.local_root / "gala_2024"], include_indexed=True)

    assert count == 1
    assert state(conn, inside)[0] == PHOTO_PENDING
    assert state(conn, lookalike)[0] == PHOTO_INDEXED
    assert state(conn, failed)[0] == PHOTO_ERROR


@pytest.mark.parametrize("file_changed", [False, True], ids=["from-cache", "detected-again"])
def test_reindex_keeps_face_ids_and_human_decisions(conn, library, config_file, face_app, file_changed):
    """The README's promise, end to end: a confirmed face survives `index --reindex`."""
    path = library.local_root / "a.jpg"
    path.write_bytes(jpeg_bytes())
    assert main(["--config", str(config_file), "index"]) == 0
    [(face_id,)] = query(conn, "SELECT id FROM faces")
    add_human_decision(conn, face_id, "face_pins")
    if file_changed:
        path.write_bytes(jpeg_bytes(color=(200, 50, 50)))  # edited: the cache no longer applies
    detector, recogniser = face_app.get, face_app.models["recognition"].get
    detector.reset_mock()
    recogniser.reset_mock()

    assert main(["--config", str(config_file), "index", "--reindex"]) == 0

    # The re-index really ran: the detector on a changed file, only the recogniser from the cache.
    assert (detector.call_count, recogniser.call_count) == ((1, 0) if file_changed else (0, 1))
    assert query(conn, "SELECT id FROM faces") == [(face_id,)]
    assert query(conn, "SELECT face_id FROM face_pins") == [(face_id,)]


def test_index_command_registers_and_indexes_a_folder(conn, library, config_file, photo_bytes):
    (library.local_root / "gala").mkdir()
    for name in ["a.jpg", "b.jpg"]:
        (library.local_root / "gala" / name).write_bytes(photo_bytes)

    assert main(["--config", str(config_file), "index", "--workers", "2"]) == 0

    assert query(conn, "SELECT filepath, indexed, face_count, photographer FROM photos ORDER BY id") == [
        ("/app/data/photos/gala/a.jpg", PHOTO_INDEXED, 1, "Unknown"),
        ("/app/data/photos/gala/b.jpg", PHOTO_INDEXED, 1, "Unknown"),
    ]
    assert main(["--config", str(config_file), "index"]) == 0  # second run: nothing to do
    assert query(conn, "SELECT count(*) FROM faces") == [(2,)]
