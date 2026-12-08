"""Photographer and capture date are read from the places cameras and editors put them."""

from datetime import datetime

from PIL import Image

from dance_face_indexer import metadata as metadata_module
from dance_face_indexer.contract import UNKNOWN_PHOTOGRAPHER
from dance_face_indexer.metadata import (
    EXIF_ARTIST,
    EXIF_COPYRIGHT,
    EXIF_DATE_TIME_ORIGINAL,
    EXIF_SUB_IFD,
    read_photo_metadata,
)

XMP_TEMPLATE = (
    '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
    '<rdf:Description xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:creator><rdf:Seq>'
    "<rdf:li>{name}</rdf:li></rdf:Seq></dc:creator></rdf:Description></rdf:RDF></x:xmpmeta>"
)


def photo(path, ifd0=None, sub_ifd=None, xmp=None):
    """A tiny JPEG with the given EXIF tags, laid out the way cameras write them."""
    exif = Image.Exif()
    for tag, value in (ifd0 or {}).items():
        exif[tag] = value
    if sub_ifd:
        exif[EXIF_SUB_IFD] = sub_ifd
    extra = {"xmp": xmp.encode()} if xmp else {}
    Image.new("RGB", (8, 8)).save(path, "JPEG", exif=exif, **extra)
    return path


def test_artist_and_date_from_exif(tmp_path):
    path = photo(
        tmp_path / "a.jpg", ifd0={EXIF_ARTIST: "Blue Toes"}, sub_ifd={EXIF_DATE_TIME_ORIGINAL: "2026:04:25 08:36:47"}
    )
    metadata = read_photo_metadata(path)
    assert metadata.photographer == "Blue Toes"
    assert metadata.capture_date == datetime(2026, 4, 25, 8, 36, 47)


def test_xmp_creator_when_exif_names_nobody(tmp_path):
    path = photo(tmp_path / "a.jpg", xmp=XMP_TEMPLATE.format(name="Red Shoes"))
    assert read_photo_metadata(path).photographer == "Red Shoes"


def test_copyright_is_the_last_resort(tmp_path):
    path = photo(tmp_path / "a.jpg", ifd0={EXIF_COPYRIGHT: "Studio X"})
    assert read_photo_metadata(path).photographer == "Studio X"


def test_malformed_date_is_unknown_but_photographer_still_read(tmp_path):
    path = photo(tmp_path / "a.jpg", ifd0={EXIF_ARTIST: "Blue Toes"}, sub_ifd={EXIF_DATE_TIME_ORIGINAL: "yesterday"})
    metadata = read_photo_metadata(path)
    assert metadata.photographer == "Blue Toes"
    assert metadata.capture_date is None


def test_no_metadata(tmp_path):
    metadata = read_photo_metadata(photo(tmp_path / "a.jpg"))
    assert (metadata.photographer, metadata.capture_date) == (UNKNOWN_PHOTOGRAPHER, None)


def test_unreadable_file_does_not_raise(tmp_path):
    path = tmp_path / "broken.jpg"
    path.write_bytes(b"not an image")
    assert read_photo_metadata(path).photographer == UNKNOWN_PHOTOGRAPHER


def with_iptc(monkeypatch, fields: dict):
    """Pillow cannot write IPTC, so the IPTC reader is replaced by these fields."""
    monkeypatch.setattr(metadata_module, "getiptcinfo", lambda image: fields)


def test_iptc_by_line_and_date_with_time(tmp_path, monkeypatch):
    with_iptc(monkeypatch, {(2, 80): [b"Green Heels"], (2, 55): b"20240601", (2, 60): b"201500+0200"})
    metadata = read_photo_metadata(photo(tmp_path / "a.jpg"))
    assert metadata.photographer == "Green Heels"
    assert metadata.capture_date == datetime(2024, 6, 1, 20, 15)


def test_iptc_date_without_usable_time(tmp_path, monkeypatch):
    with_iptc(monkeypatch, {(2, 55): b"20240601", (2, 60): b"late"})
    assert read_photo_metadata(photo(tmp_path / "a.jpg")).capture_date == datetime(2024, 6, 1)


def test_malformed_iptc_date_is_unknown(tmp_path, monkeypatch):
    with_iptc(monkeypatch, {(2, 55): b"June"})
    assert read_photo_metadata(photo(tmp_path / "a.jpg")).capture_date is None


def test_a_failing_reader_only_loses_its_own_field(tmp_path, monkeypatch):
    def broken(image):
        raise ValueError("corrupt IPTC block")

    monkeypatch.setattr(metadata_module, "getiptcinfo", broken)
    path = photo(tmp_path / "a.jpg", sub_ifd={EXIF_DATE_TIME_ORIGINAL: "2026:04:25 08:36:47"})
    metadata = read_photo_metadata(path)
    assert metadata.photographer == UNKNOWN_PHOTOGRAPHER
    assert metadata.capture_date == datetime(2026, 4, 25, 8, 36, 47)
