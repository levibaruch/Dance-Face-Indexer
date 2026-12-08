"""Photographer and capture date, read from a photo's EXIF, IPTC and XMP metadata.

Photographers tag their files with different tools, so each field is looked up
in several places, most reliable first. Unreadable metadata never stops the
indexer: the field is simply left unknown.
"""

import io
import xml.etree.ElementTree as ET  # noqa: S405  (parses XMP from our own photo files)
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from PIL import Image
from PIL.IptcImagePlugin import getiptcinfo

from dance_face_indexer.contract import UNKNOWN_PHOTOGRAPHER

# EXIF tags (IFD0 unless noted)
EXIF_ARTIST = 315
EXIF_COPYRIGHT = 33432
EXIF_SUB_IFD = 0x8769  # pointer to the Exif sub-IFD
EXIF_DATE_TIME_ORIGINAL = 36867  # lives in the Exif sub-IFD
EXIF_DATE_FORMAT = "%Y:%m:%d %H:%M:%S"

# IPTC (record, dataset)
IPTC_BY_LINE = (2, 80)
IPTC_DATE_CREATED = (2, 55)  # YYYYMMDD
IPTC_TIME_CREATED = (2, 60)  # HHMMSS, optionally followed by a timezone

XMP_CREATOR = "{http://purl.org/dc/elements/1.1/}creator"
XMP_NAMESPACES = {"rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#"}


@dataclass(frozen=True)
class PhotoMetadata:
    photographer: str  # UNKNOWN_PHOTOGRAPHER when no source names one
    capture_date: datetime | None


def read_photo_metadata(path: str | Path) -> PhotoMetadata:
    """Open the photo once and read both fields."""
    try:
        image = _open_image(path)
    except Exception as exc:
        print(f"\n  WARNING: cannot read metadata of {path}: {type(exc).__name__}: {exc}")
        return PhotoMetadata(UNKNOWN_PHOTOGRAPHER, None)
    return PhotoMetadata(
        photographer=_safely(read_photographer, image, path) or UNKNOWN_PHOTOGRAPHER,
        capture_date=_safely(read_capture_date, image, path),
    )


def _open_image(path: str | Path) -> Image.Image:
    # Read the bytes first: Image.open(path) resolves the path with
    # os.path.realpath, which can hang on network volumes on macOS.
    with open(path, "rb") as file:
        return Image.open(io.BytesIO(file.read()))


def _safely(reader, image, path):
    """Run one field reader; a failure leaves only that field unknown."""
    try:
        return reader(image)
    except Exception as exc:
        print(f"\n  WARNING: {reader.__name__} failed on {path}: {type(exc).__name__}: {exc}")
        return None


def read_photographer(image: Image.Image) -> str | None:
    """EXIF Artist, then IPTC By-line, then XMP dc:creator, then EXIF Copyright."""
    exif = image.getexif()
    iptc = getiptcinfo(image) or {}
    candidates = (
        lambda: exif.get(EXIF_ARTIST),
        lambda: _iptc_text(iptc, IPTC_BY_LINE),
        lambda: _xmp_creator(image),
        lambda: exif.get(EXIF_COPYRIGHT),
    )
    for candidate in candidates:
        value = (candidate() or "").strip()
        if value:
            return value
    return None


def read_capture_date(image: Image.Image) -> datetime | None:
    """EXIF DateTimeOriginal, then IPTC Date Created (+ Time Created)."""
    exif = image.getexif()
    # Pillow's getexif() only exposes IFD0; cameras write the date in the sub-IFD.
    raw = exif.get_ifd(EXIF_SUB_IFD).get(EXIF_DATE_TIME_ORIGINAL) or exif.get(EXIF_DATE_TIME_ORIGINAL)
    if raw:
        try:
            return datetime.strptime(raw.strip(), EXIF_DATE_FORMAT)
        except ValueError:
            pass  # malformed EXIF date: try IPTC

    iptc = getiptcinfo(image) or {}
    date = _iptc_text(iptc, IPTC_DATE_CREATED)
    if not date:
        return None
    time = _iptc_text(iptc, IPTC_TIME_CREATED)
    if time:
        try:
            return datetime.strptime(date + time[:6], "%Y%m%d%H%M%S")
        except ValueError:
            pass
    try:
        return datetime.strptime(date, "%Y%m%d")
    except ValueError:
        return None


def _iptc_text(iptc: dict, key: tuple[int, int]) -> str | None:
    value = iptc.get(key)
    if isinstance(value, list):
        value = value[0] if value else None
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    return str(value).strip() if value else None


def _xmp_creator(image: Image.Image) -> str | None:
    xmp = image.info.get("xmp") or image.info.get("XML:com.adobe.xmp")
    if not xmp:
        return None
    if isinstance(xmp, str):
        xmp = xmp.encode("utf-8")
    try:
        root = ET.fromstring(xmp)  # noqa: S314  (expat does not resolve external entities)
    except ET.ParseError:
        return None
    for creator in root.iter(XMP_CREATOR):
        # dc:creator is either plain text or an rdf:Seq of rdf:li entries
        item = creator.find("rdf:Seq/rdf:li", XMP_NAMESPACES)
        value = (item.text if item is not None else creator.text) or ""
        if value.strip():
            return value.strip()
    return None
