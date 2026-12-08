"""Command line parsing, and the `stats` command, which needs no database."""

import subprocess
import sys

import pytest
from PIL import Image

from dance_face_indexer.cli import USE_CONFIG, build_parser, main
from dance_face_indexer.metadata import EXIF_ARTIST


def test_index_arguments():
    args = build_parser().parse_args(["index", "a", "b", "--reindex", "--workers", "auto"])
    assert [str(f) for f in args.folders] == ["a", "b"]
    assert args.reindex and args.workers is None
    assert build_parser().parse_args(["index"]).workers is USE_CONFIG


def test_retry_failed_and_reindex_exclude_each_other():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["index", "--reindex", "--retry-failed"])


def test_bad_worker_count_is_refused():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["index", "--workers", "0"])


def test_missing_library_root_is_a_clear_error(tmp_path, capsys):
    config = tmp_path / "indexer.toml"
    config.write_text("")
    assert main(["--config", str(config), "prune"]) == 1
    assert "root is not set" in capsys.readouterr().err


def test_stats_reports_photographers_and_unknown_folders(tmp_path, capsys):
    for name, artist in [("gala/a.jpg", "Blue Toes"), ("gala/b.jpg", None), ("c.jpg", "Blue Toes")]:
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        exif = Image.Exif()
        if artist:
            exif[EXIF_ARTIST] = artist
        Image.new("RGB", (8, 8)).save(path, "JPEG", exif=exif)

    assert main(["stats", str(tmp_path)]) == 0

    out = capsys.readouterr().out
    assert "Blue Toes" in out and "Unknown" in out
    assert "gala" in out and "(50%)" in out


def test_stats_on_empty_and_fully_tagged_folders(tmp_path, capsys):
    assert main(["stats", str(tmp_path)]) == 0
    assert "No photos found" in capsys.readouterr().out

    exif = Image.Exif()
    exif[EXIF_ARTIST] = "Blue Toes"
    Image.new("RGB", (8, 8)).save(tmp_path / "a.jpg", "JPEG", exif=exif)
    assert main(["stats", str(tmp_path)]) == 0
    assert "Every photo names its photographer" in capsys.readouterr().out


def test_stats_on_a_missing_folder(tmp_path, capsys):
    assert main(["stats", str(tmp_path / "nope")]) == 1
    assert "not a folder" in capsys.readouterr().err


def test_runs_as_python_module():
    result = subprocess.run(
        [sys.executable, "-m", "dance_face_indexer", "--help"], capture_output=True, text=True, check=True
    )
    assert "index" in result.stdout
