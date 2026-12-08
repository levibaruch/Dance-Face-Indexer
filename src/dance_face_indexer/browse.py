"""A local web page to look at what the indexer stored: `dance-face-indexer browse`.

Read-only. It shows every photo with the face boxes drawn on it, so you can
check the detections without the Dance-Face server. The page is served on
127.0.0.1 only; photos are read from the local library and scaled down on the fly.

    GET /                     the page (browse.html)
    GET /api/summary          counts per status, and the photographers
    GET /api/photos?...       one page of photos with their faces
    GET /image/<id>/<size>    the photo, upright, as JPEG (size: thumb or large)
"""

import io
import json
import threading
import webbrowser
from functools import lru_cache
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from PIL import Image, ImageOps

from dance_face_indexer.contract import PHOTO_ERROR, PHOTO_INDEXED, PHOTO_PENDING
from dance_face_indexer.errors import UsageError
from dance_face_indexer.library import PhotoLibrary

HOST = "127.0.0.1"  # never reachable from other machines: the photos are of real people
DEFAULT_PORT = 8765
PAGE_SIZE = 60
IMAGE_SIZES_PX = {"thumb": 480, "large": 2000}  # longest side
STATUSES = {"pending": PHOTO_PENDING, "indexed": PHOTO_INDEXED, "error": PHOTO_ERROR}
STATUS_NAMES = {code: name for name, code in STATUSES.items()}

PHOTO_COLUMNS = """
    p.id, p.filename, p.filepath, p.indexed, p.index_error, p.face_count,
    p.photographer, p.capture_date,
    COALESCE((
        SELECT json_agg(json_build_object(
            'id', f.id, 'x', f.box_x, 'y', f.box_y, 'w', f.box_w, 'h', f.box_h,
            'sharpness', f.sharpness, 'cluster', f.cluster_id, 'manual', f.is_manual,
            'pinned', EXISTS (SELECT 1 FROM face_pins fp WHERE fp.face_id = f.id),
            'rejected', EXISTS (SELECT 1 FROM face_false_positives ff WHERE ff.face_id = f.id)
        ) ORDER BY f.id)
        FROM faces f WHERE f.photo_id = p.id
    ), '[]'::json)
"""


def summary(conn) -> dict:
    """Photo counts per status, face count, and photographers with their photo counts."""
    with conn.cursor() as cur:
        cur.execute("SELECT indexed, count(*) FROM photos GROUP BY indexed")
        by_status = {STATUS_NAMES.get(code, str(code)): count for code, count in cur.fetchall()}
        cur.execute("SELECT count(*) FROM faces WHERE NOT is_manual")
        faces = cur.fetchone()[0]
        cur.execute("SELECT COALESCE(photographer, ''), count(*) FROM photos GROUP BY 1 ORDER BY 2 DESC, 1")
        photographers = [{"name": name, "photos": count} for name, count in cur.fetchall()]
    return {
        "photos": sum(by_status.values()),
        "statuses": {name: by_status.get(name, 0) for name in STATUSES},
        "faces": faces,
        "photographers": photographers,
    }


def find_photos(
    conn,
    library: PhotoLibrary,
    status: str = "",
    photographer: str | None = None,
    text: str = "",
    offset: int = 0,
    limit: int = PAGE_SIZE,
) -> dict:
    """One page of photos, newest capture date first, each with its faces and pixel size."""
    conditions, params = [], []
    if status in STATUSES:
        conditions.append("p.indexed = %s")
        params.append(STATUSES[status])
    if photographer is not None:  # '' selects photos whose photographer was not read yet
        conditions.append("COALESCE(p.photographer, '') = %s")
        params.append(photographer)
    if text:
        conditions.append("p.filepath ILIKE %s")
        params.append("%" + text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%")
    where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    with conn.cursor() as cur:
        cur.execute(f"SELECT count(*) FROM photos p {where}", params)  # noqa: S608  (fixed text, values are parameters)
        total = cur.fetchone()[0]
        cur.execute(
            f"SELECT {PHOTO_COLUMNS} FROM photos p {where} "  # noqa: S608
            "ORDER BY p.capture_date DESC NULLS LAST, p.filepath LIMIT %s OFFSET %s",
            [*params, limit, offset],
        )
        rows = cur.fetchall()
    return {"total": total, "photos": [_photo(row, library) for row in rows]}


def _photo(row, library: PhotoLibrary) -> dict:
    photo_id, filename, filepath, indexed, error, face_count, photographer, captured, faces = row
    size = image_size(library, filepath)
    return {
        "id": photo_id,
        "filename": filename,
        "folder": _folder(library, filepath),
        "status": STATUS_NAMES.get(indexed, str(indexed)),
        "error": error,
        "face_count": face_count,
        "photographer": photographer,
        "captured": captured.isoformat(timespec="minutes") if captured else None,
        "width": size[0] if size else None,
        "height": size[1] if size else None,
        "faces": faces,
    }


def _folder(library: PhotoLibrary, stored_path: str) -> str:
    """The photo's folder relative to the library root ('' at the root)."""
    relative = stored_path.removeprefix(library.server_root).lstrip("/")
    return relative.rpartition("/")[0]


def local_file(library: PhotoLibrary, stored_path: str) -> Path | None:
    """The photo's file, only when it exists inside the library root."""
    path = library.local_path(stored_path).resolve()
    if not path.is_relative_to(library.local_root.resolve()) or not path.is_file():
        return None
    return path


def image_size(library: PhotoLibrary, stored_path: str) -> tuple[int, int] | None:
    """Upright width and height: the space the face boxes are in. None when the file is missing."""
    path = local_file(library, stored_path)
    return _image_size(path, path.stat().st_mtime_ns) if path else None


@lru_cache(maxsize=20_000)
def _image_size(path: Path, _mtime_ns: int) -> tuple[int, int] | None:
    try:
        with Image.open(path) as image:
            width, height = image.size
            if image.getexif().get(0x0112) in {5, 6, 7, 8}:  # EXIF Orientation: rotated a quarter turn
                width, height = height, width
            return width, height
    except OSError:
        return None


def render_image(library: PhotoLibrary, stored_path: str, longest_side_px: int) -> bytes | None:
    """The photo upright and scaled down, as JPEG. None when the file is missing or unreadable."""
    path = local_file(library, stored_path)
    return _render_image(path, path.stat().st_mtime_ns, longest_side_px) if path else None


@lru_cache(maxsize=600)  # roughly ten pages of thumbnails
def _render_image(path: Path, _mtime_ns: int, longest_side_px: int) -> bytes | None:
    try:
        with Image.open(path) as image:
            upright = ImageOps.exif_transpose(image).convert("RGB")
    except OSError:
        return None
    upright.thumbnail((longest_side_px, longest_side_px))
    buffer = io.BytesIO()
    upright.save(buffer, "JPEG", quality=85)
    return buffer.getvalue()


class BrowseServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, conn, library: PhotoLibrary, port: int):
        super().__init__((HOST, port), BrowseHandler)
        self.conn = conn
        self.library = library
        self.db_lock = threading.Lock()  # one query at a time on the shared connection


class BrowseHandler(BaseHTTPRequestHandler):
    server: BrowseServer

    def do_GET(self):  # noqa: N802  (name required by BaseHTTPRequestHandler)
        url = urlparse(self.path)
        query = {key: values[0] for key, values in parse_qs(url.query, keep_blank_values=True).items()}
        parts = url.path.strip("/").split("/")
        if url.path == "/":
            self._send(HTTPStatus.OK, "text/html; charset=utf-8", _page())
        elif url.path == "/api/summary":
            with self.server.db_lock:
                self._send_json(summary(self.server.conn))
        elif url.path == "/api/photos":
            self._photos(query)
        elif len(parts) == 3 and parts[0] == "image" and parts[1].isdigit() and parts[2] in IMAGE_SIZES_PX:
            self._image(int(parts[1]), IMAGE_SIZES_PX[parts[2]])
        else:
            self._send(HTTPStatus.NOT_FOUND, "text/plain", b"Not found")

    def _photos(self, query: dict) -> None:
        try:
            offset = max(0, int(query.get("offset", 0)))
        except ValueError:
            self._send(HTTPStatus.BAD_REQUEST, "text/plain", b"offset must be a number")
            return
        with self.server.db_lock:
            page = find_photos(
                self.server.conn,
                self.server.library,
                status=query.get("status", ""),
                photographer=query.get("photographer"),
                text=query.get("q", ""),
                offset=offset,
            )
        self._send_json(page)

    def _image(self, photo_id: int, longest_side_px: int) -> None:
        with self.server.db_lock, self.server.conn.cursor() as cur:
            cur.execute("SELECT filepath FROM photos WHERE id = %s", (photo_id,))
            row = cur.fetchone()
        image = render_image(self.server.library, row[0], longest_side_px) if row else None
        if image is None:
            self._send(HTTPStatus.NOT_FOUND, "text/plain", b"No readable file for this photo")
        else:
            self._send(HTTPStatus.OK, "image/jpeg", image, cache=True)

    def _send_json(self, data) -> None:
        self._send(HTTPStatus.OK, "application/json", json.dumps(data).encode())

    def _send(self, status: HTTPStatus, content_type: str, body: bytes, cache: bool = False) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "max-age=300" if cache else "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):  # noqa: A002  (signature of the base class)
        pass  # quiet: one line per thumbnail is noise


def _page() -> bytes:
    return files("dance_face_indexer").joinpath("browse.html").read_bytes()


def browse(conn, library: PhotoLibrary, port: int = DEFAULT_PORT, open_browser: bool = True) -> None:
    """Serve the page until Ctrl-C."""
    conn.autocommit = True  # every request sees the latest rows, also while an index runs
    try:
        server = BrowseServer(conn, library, port)
    except OSError as exc:
        raise UsageError(f"cannot serve on port {port}: {exc.strerror}; choose another with --port") from exc
    with server:
        url = f"http://{HOST}:{server.server_address[1]}/"
        print(f"Browsing the index at {url}  (Ctrl-C to stop)", flush=True)
        if open_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print()
