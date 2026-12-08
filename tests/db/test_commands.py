"""The maintenance commands through the command line, against the test database."""

from dance_face_indexer.cli import main
from helpers import add_photo, query


def test_prune_command(conn, library, config_file):
    add_photo(conn, library, "gone.jpg")
    assert main(["--config", str(config_file), "prune", "--yes"]) == 0
    assert query(conn, "SELECT count(*) FROM photos") == [(0,)]


def test_backfill_command(conn, library, config_file, photo_bytes):
    photo_id = add_photo(conn, library, "a.jpg", photo_bytes)
    assert main(["--config", str(config_file), "backfill"]) == 0
    assert query(conn, "SELECT photographer FROM photos WHERE id = %s", photo_id) == [("Unknown",)]


def test_index_refuses_a_folder_outside_the_library(conn, config_file, tmp_path, capsys):
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    assert main(["--config", str(config_file), "index", str(outside)]) == 1
    assert "not inside the library" in capsys.readouterr().err


def test_index_one_subfolder(conn, library, config_file, photo_bytes):
    for name in ["gala/a.jpg", "party/b.jpg"]:
        (library.local_root / name).parent.mkdir(exist_ok=True)
        (library.local_root / name).write_bytes(photo_bytes)

    assert main(["--config", str(config_file), "index", str(library.local_root / "gala")]) == 0

    assert query(conn, "SELECT filepath, indexed FROM photos") == [("/app/data/photos/gala/a.jpg", 1)]


def test_register_only_detects_nothing(conn, library, config_file, photo_bytes):
    (library.local_root / "a.jpg").write_bytes(photo_bytes)
    assert main(["--config", str(config_file), "index", "--register-only"]) == 0
    assert query(conn, "SELECT indexed FROM photos") == [(0,)]
