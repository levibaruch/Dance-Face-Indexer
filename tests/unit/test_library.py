"""Path translation between this machine and the server, and finding photo files."""

from pathlib import Path

import pytest

from dance_face_indexer.library import PhotoLibrary, exists_case_sensitive, find_image_files

LIBRARY = PhotoLibrary(local_root=Path("/Volumes/nas/photos"), server_root="/app/data/photos")


def test_local_and_stored_paths_translate_both_ways():
    local = Path("/Volumes/nas/photos/2024 Gala/a.jpg")
    assert LIBRARY.stored_path(local) == "/app/data/photos/2024 Gala/a.jpg"
    assert LIBRARY.local_path("/app/data/photos/2024 Gala/a.jpg") == local


def test_only_the_leading_server_root_is_translated():
    stored = "/app/data/photos/app/data/photos/a.jpg"
    assert LIBRARY.local_path(stored) == Path("/Volumes/nas/photos/app/data/photos/a.jpg")


def test_like_pattern_escapes_wildcards_in_folder_names():
    """'_' and '%' are SQL LIKE wildcards; a folder named 'a_b' must not match 'axb'."""
    assert LIBRARY.like_pattern(Path("/Volumes/nas/photos/a_b 100%")) == r"/app/data/photos/a\_b 100\%/%"
    assert LIBRARY.like_pattern(LIBRARY.local_root) == "/app/data/photos/%"


def test_find_image_files_by_extension_any_case(tmp_path):
    for name in ["a.jpg", "b.JPEG", "sub/c.png", "notes.txt", "d.jpg.part"]:
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_bytes(b"x")
    assert [p.relative_to(tmp_path).as_posix() for p in find_image_files(tmp_path)] == [
        "a.jpg",
        "b.JPEG",
        "sub/c.png",
    ]


@pytest.fixture
def folder_with_file(tmp_path):
    (tmp_path / "Anna").mkdir()
    (tmp_path / "Anna" / "a.jpg").write_bytes(b"x")
    return tmp_path


def test_exact_spelling_exists(folder_with_file):
    assert exists_case_sensitive(folder_with_file / "Anna" / "a.jpg")


@pytest.mark.parametrize("wrong", ["anna/a.jpg", "Anna/A.JPG", "Anna/missing.jpg"])
def test_other_spelling_does_not_exist(folder_with_file, wrong):
    """macOS finds 'anna/a.jpg' too, but the server's Linux disk does not."""
    assert not exists_case_sensitive(folder_with_file / wrong)
