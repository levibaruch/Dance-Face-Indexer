"""The browse page against the test database, through real HTTP requests."""

import json
import socket
import threading
import urllib.error
import urllib.request

import pytest

from dance_face_indexer import browse
from dance_face_indexer.cli import main
from helpers import add_face, add_human_decision, add_photo, jpeg_bytes


@pytest.fixture
def server(conn, library):
    """A running browse server on a free port. Yields a function that GETs a path."""
    with browse.BrowseServer(conn, library, port=0) as running:
        thread = threading.Thread(target=running.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{running.server_address[1]}"

        def get(path):
            try:
                with urllib.request.urlopen(base + path) as response:  # noqa: S310  (local test server)
                    return response.status, response.headers["Content-Type"], response.read()
            except urllib.error.HTTPError as error:
                return error.code, error.headers["Content-Type"], error.read()

        yield get
        running.shutdown()
        thread.join()


def get_json(get, path):
    status, content_type, body = get(path)
    assert (status, content_type) == (200, "application/json")
    return json.loads(body)


def test_page_is_served(server):
    status, content_type, body = server("/")
    assert (status, content_type) == (200, "text/html; charset=utf-8")
    assert b"<title>Dance-Face index</title>" in body


def test_summary_counts_photos_per_status_and_faces(conn, library, server):
    indexed = add_photo(conn, library, "a.jpg", indexed=1, photographer="Ana")
    add_photo(conn, library, "b.jpg", indexed=2, index_error="cannot decode", photographer="Ana")
    add_photo(conn, library, "c.jpg")
    add_face(conn, indexed)
    add_face(conn, indexed, is_manual=True)  # a person linked by hand: not a detected face

    assert get_json(server, "/api/summary") == {
        "photos": 3,
        "statuses": {"pending": 1, "indexed": 1, "error": 1},
        "faces": 1,
        "photographers": [{"name": "Ana", "photos": 2}, {"name": "", "photos": 1}],
    }


def test_photos_come_with_faces_size_and_human_decisions(conn, library, server):
    photo_id = add_photo(conn, library, "gala/a.jpg", jpeg_bytes(size=(120, 90)), indexed=1, face_count=2)
    pinned = add_face(conn, photo_id, box=(10, 10, 20, 20))
    rejected = add_face(conn, photo_id, box=(50, 10, 20, 20))
    add_human_decision(conn, pinned, "face_pins")
    add_human_decision(conn, rejected, "face_false_positives")

    page = get_json(server, "/api/photos")

    assert page["total"] == 1
    photo = page["photos"][0]
    assert {key: photo[key] for key in ("filename", "folder", "status", "width", "height")} == {
        "filename": "gala/a.jpg",
        "folder": "gala",
        "status": "indexed",
        "width": 120,
        "height": 90,
    }
    assert [(f["x"], f["pinned"], f["rejected"]) for f in photo["faces"]] == [(10, True, False), (50, False, True)]


def test_photos_are_filtered_and_paged(conn, library, server):
    add_photo(conn, library, "gala/a.jpg", indexed=1, photographer="Ana")
    add_photo(conn, library, "gala/b.jpg", indexed=2, photographer="Ben")
    add_photo(conn, library, "party/100%_c.jpg", indexed=1)

    def names(query):
        return [photo["filename"] for photo in get_json(server, "/api/photos?" + query)["photos"]]

    assert names("status=indexed") == ["gala/a.jpg", "party/100%_c.jpg"]
    assert names("photographer=Ben") == ["gala/b.jpg"]
    assert names("photographer=") == ["party/100%_c.jpg"]  # photographer not read yet
    assert names("q=GALA") == ["gala/a.jpg", "gala/b.jpg"]
    assert names("q=0%_") == ["party/100%_c.jpg"]  # % and _ are searched for, not wildcards
    assert names("q=a%25") == []
    assert names("offset=2") == ["party/100%_c.jpg"]
    assert server("/api/photos?offset=two")[0] == 400


def test_images_are_served_only_for_existing_photos(conn, library, server):
    with_file = add_photo(conn, library, "a.jpg", jpeg_bytes(size=(3000, 1500)))
    without_file = add_photo(conn, library, "gone.jpg")

    status, content_type, body = server(f"/image/{with_file}/thumb")
    assert (status, content_type) == (200, "image/jpeg")
    assert server(f"/image/{with_file}/large")[0] == 200
    assert server(f"/image/{without_file}/thumb")[0] == 404
    assert server("/image/999/thumb")[0] == 404
    assert server(f"/image/{with_file}/huge")[0] == 404
    assert server("/elsewhere")[0] == 404


def test_browse_command_serves_until_interrupted(conn, config_file, monkeypatch, capsys):
    opened = []
    monkeypatch.setattr(browse.webbrowser, "open", opened.append)
    monkeypatch.setattr(browse.BrowseServer, "serve_forever", lambda self: (_ for _ in ()).throw(KeyboardInterrupt))

    assert main(["--config", str(config_file), "browse", "--port", "0"]) == 0

    url = capsys.readouterr().out.split()[4]
    assert url.startswith("http://127.0.0.1:")
    assert opened == [url]


def test_browse_command_reports_a_port_in_use(conn, config_file, capsys):
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        port = taken.getsockname()[1]
        assert main(["--config", str(config_file), "browse", "--port", str(port), "--no-open"]) == 1
    assert f"cannot serve on port {port}" in capsys.readouterr().err
