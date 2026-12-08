"""Prune removes rows of missing files and duplicates, but never human decisions."""

from dance_face_indexer.prune import prune
from helpers import add_face, add_human_decision, add_photo, query


def photo_ids(conn):
    return {row[0] for row in query(conn, "SELECT id FROM photos")}


def test_missing_files_are_removed_with_their_faces(conn, library, photo_bytes):
    present = add_photo(conn, library, "here.jpg", photo_bytes)
    gone = add_photo(conn, library, "gone.jpg")
    add_face(conn, gone)

    assert prune(conn, library, assume_yes=True) == 1

    assert photo_ids(conn) == {present}
    assert query(conn, "SELECT count(*) FROM faces") == [(0,)]


def test_wrong_case_counts_as_missing(conn, library, photo_bytes):
    (library.local_root / "Gala").mkdir()
    (library.local_root / "Gala" / "a.jpg").write_bytes(photo_bytes)
    add_photo(conn, library, "gala/a.jpg")  # the server would not find this spelling

    assert prune(conn, library, assume_yes=True) == 1


def test_photo_with_a_human_decision_is_kept(conn, library):
    gone = add_photo(conn, library, "gone.jpg")
    add_human_decision(conn, add_face(conn, gone))

    assert prune(conn, library, assume_yes=True) == 0
    assert photo_ids(conn) == {gone}


def test_nothing_is_deleted_without_confirmation(conn, library, monkeypatch):
    add_photo(conn, library, "gone.jpg")
    monkeypatch.setattr("builtins.input", lambda prompt: "n")
    assert prune(conn, library) == 0
    assert len(photo_ids(conn)) == 1
