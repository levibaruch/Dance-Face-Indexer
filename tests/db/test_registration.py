"""Registration adds each new file once, with the path the server will use."""

from dance_face_indexer.contract import PHOTO_PENDING
from dance_face_indexer.registration import register_new_photos
from helpers import query


def test_new_files_are_registered_once(conn, library, photo_bytes):
    gala = library.local_root / "2024 Gala"
    gala.mkdir()
    (gala / "a.jpg").write_bytes(photo_bytes)
    (gala / "notes.txt").write_text("not a photo")

    assert register_new_photos(conn, library, gala) == 1
    assert register_new_photos(conn, library, gala) == 0

    assert query(conn, "SELECT filename, filepath, indexed, photographer FROM photos") == [
        ("2024 Gala/a.jpg", "/app/data/photos/2024 Gala/a.jpg", PHOTO_PENDING, "Unknown"),
    ]
