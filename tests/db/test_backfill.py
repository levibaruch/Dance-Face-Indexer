"""Backfill fills in what is missing and never overwrites a value with 'nothing found'."""

from datetime import datetime

from PIL import Image

from dance_face_indexer.backfill import backfill_metadata
from dance_face_indexer.metadata import EXIF_ARTIST, EXIF_DATE_TIME_ORIGINAL, EXIF_SUB_IFD
from helpers import add_photo, query

DATE = datetime(2024, 6, 1, 20, 15)


def tagged_photo(library, name, artist=None, date=None):
    exif = Image.Exif()
    if artist:
        exif[EXIF_ARTIST] = artist
    if date:
        exif[EXIF_SUB_IFD] = {EXIF_DATE_TIME_ORIGINAL: date.strftime("%Y:%m:%d %H:%M:%S")}
    Image.new("RGB", (8, 8)).save(library.local_root / name, "JPEG", exif=exif)


def metadata(conn, photo_id):
    return query(conn, "SELECT photographer, capture_date FROM photos WHERE id = %s", photo_id)[0]


def test_never_read_fields_are_filled(conn, library):
    tagged_photo(library, "a.jpg", artist="Blue Toes", date=DATE)
    tagged_photo(library, "b.jpg")
    tagged = add_photo(conn, library, "a.jpg")
    untagged = add_photo(conn, library, "b.jpg")

    backfill_metadata(conn, library)

    assert metadata(conn, tagged) == ("Blue Toes", DATE)
    assert metadata(conn, untagged) == ("Unknown", None)


def test_unknown_is_only_retried_on_request(conn, library):
    tagged_photo(library, "a.jpg", artist="Blue Toes", date=DATE)
    photo_id = add_photo(conn, library, "a.jpg", photographer="Unknown", capture_date=DATE)

    backfill_metadata(conn, library)
    assert metadata(conn, photo_id)[0] == "Unknown"

    backfill_metadata(conn, library, retry_unknown=True)
    assert metadata(conn, photo_id)[0] == "Blue Toes"


def test_force_never_replaces_a_value_with_nothing(conn, library):
    tagged_photo(library, "a.jpg")  # file without metadata
    photo_id = add_photo(conn, library, "a.jpg", photographer="Red Shoes", capture_date=DATE)

    backfill_metadata(conn, library, force=True)

    assert metadata(conn, photo_id) == ("Red Shoes", DATE)


def test_missing_files_are_skipped(conn, library):
    photo_id = add_photo(conn, library, "gone.jpg")
    assert backfill_metadata(conn, library) == 0
    assert metadata(conn, photo_id) == (None, None)
