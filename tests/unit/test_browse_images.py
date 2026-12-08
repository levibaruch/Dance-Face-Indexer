"""The browse page's photo files: only files inside the library, upright, scaled down."""

import io

from PIL import Image

from dance_face_indexer.browse import _folder, image_size, local_file, render_image


def save_rotated_jpeg(path, size=(80, 40)):
    """A landscape pixel array with EXIF Orientation 6: shown upright, it is portrait."""
    exif = Image.Exif()
    exif[0x0112] = 6
    Image.new("RGB", size, "white").save(path, "JPEG", exif=exif)


def test_folder_is_relative_to_the_library(library):
    assert _folder(library, "/app/data/photos/2024 Gala/day 1/a.jpg") == "2024 Gala/day 1"
    assert _folder(library, "/app/data/photos/a.jpg") == ""


def test_only_existing_files_inside_the_library_are_served(library, tmp_path):
    (library.local_root / "a.jpg").write_bytes(b"x")
    (tmp_path / "secret.jpg").write_bytes(b"x")

    assert local_file(library, "/app/data/photos/a.jpg") == (library.local_root / "a.jpg").resolve()
    assert local_file(library, "/app/data/photos/gone.jpg") is None
    assert local_file(library, "/app/data/photos/../secret.jpg") is None
    assert local_file(library, str(tmp_path / "secret.jpg")) is None  # a path outside the server root


def test_size_is_the_upright_size(library):
    """Face boxes are in upright coordinates, so the page needs the upright size to place them."""
    save_rotated_jpeg(library.local_root / "turned.jpg")
    Image.new("RGB", (80, 40)).save(library.local_root / "plain.png")

    assert image_size(library, "/app/data/photos/turned.jpg") == (40, 80)
    assert image_size(library, "/app/data/photos/plain.png") == (80, 40)
    assert image_size(library, "/app/data/photos/gone.jpg") is None


def test_rendered_image_is_upright_and_scaled_down(library):
    save_rotated_jpeg(library.local_root / "turned.jpg", size=(800, 400))

    rendered = render_image(library, "/app/data/photos/turned.jpg", 100)

    with Image.open(io.BytesIO(rendered)) as image:
        assert (image.format, image.size) == ("JPEG", (50, 100))


def test_unreadable_files_give_nothing(library):
    (library.local_root / "broken.jpg").write_bytes(b"not a photo")

    assert image_size(library, "/app/data/photos/broken.jpg") is None
    assert render_image(library, "/app/data/photos/broken.jpg", 100) is None
    assert render_image(library, "/app/data/photos/gone.jpg", 100) is None
