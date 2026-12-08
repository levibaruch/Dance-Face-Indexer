"""The real face model on a real photo: checks what the fake model in the other tests stands in for.

The photo is NASA's portrait of astronaut Eileen Collins that ships with
scikit-image (public domain), so no photo is stored in this repository. The
first run downloads the model (~350 MB) to ~/.insightface; loading it takes
seconds. `pytest --no-model` skips these tests.
"""

import io

import numpy as np
import pytest
from PIL import Image
from skimage.data import astronaut

from dance_face_indexer import indexing
from dance_face_indexer.cli import main
from dance_face_indexer.config import ModelSettings
from dance_face_indexer.detection import detect_faces
from dance_face_indexer.face_model import decode_upright_bgr, load_face_model
from helpers import add_human_decision, add_photo, query

pytestmark = pytest.mark.model

# Where the model finds the face in astronaut(), measured once. CoreML (Mac)
# and the CPU (CI) may differ by a pixel or two, hence the tolerance.
EXPECTED_BOX = (180, 58, 90, 120)  # x, y, w, h
BOX_TOLERANCE_PX = 6


@pytest.fixture(scope="module")
def real_app():
    """The real FaceAnalysis, loaded once for this file."""
    return load_face_model(ModelSettings().dir)


def astronaut_jpeg(phone_rotated: bool = False) -> bytes:
    """The portrait as a JPEG. Phone-rotated: stored sideways with EXIF Orientation 6, as phones do."""
    image = Image.fromarray(astronaut())
    exif = Image.Exif()
    if phone_rotated:
        image = image.transpose(Image.Transpose.ROTATE_90)
        exif[0x0112] = 6
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=95, exif=exif)
    return buffer.getvalue()


@pytest.mark.parametrize("phone_rotated", [False, True], ids=["upright", "phone-rotated"])
def test_the_face_is_found_in_upright_coordinates(real_app, phone_rotated):
    """Boxes are stored in upright coordinates, where the server draws them."""
    faces = real_app.get(decode_upright_bgr(astronaut_jpeg(phone_rotated)))

    assert len(faces) == 1
    x1, y1, x2, y2 = faces[0].bbox
    assert (x1, y1, x2 - x1, y2 - y1) == pytest.approx(EXPECTED_BOX, abs=BOX_TOLERANCE_PX)
    assert faces[0].embedding.shape == (512,)


def test_cached_landmarks_give_the_same_embedding_as_detection(conn, library, real_app, monkeypatch):
    """The detection cache is only sound if the recogniser, fed the cached
    landmarks, embeds the face exactly as it did right after detection."""
    image = astronaut_jpeg()
    photo_id = add_photo(conn, library, "a.jpg", image)
    detector_runs = []
    run_detector = real_app.get
    monkeypatch.setattr(real_app, "get", lambda img: detector_runs.append(img) or run_detector(img))

    cold = detect_faces(real_app, image, conn, photo_id)
    warm = detect_faces(real_app, image, conn, photo_id)

    assert len(detector_runs) == 1  # the second call came from the cache
    assert [(f.x, f.y, f.w, f.h) for f in warm] == [(f.x, f.y, f.w, f.h) for f in cold]
    np.testing.assert_allclose(warm[0].embedding, cold[0].embedding, atol=1e-4)


def test_index_and_reindex_with_the_real_model_keep_the_pinned_face(conn, library, config_file, real_app, monkeypatch):
    monkeypatch.setattr(indexing, "load_face_model", lambda model_dir: real_app)  # load once, not per run
    (library.local_root / "a.jpg").write_bytes(astronaut_jpeg())

    assert main(["--config", str(config_file), "index"]) == 0
    [(face_id, sharpness, dimensions)] = query(conn, "SELECT id, sharpness, vector_dims(embedding) FROM faces")
    assert sharpness > 0 and dimensions == 512
    add_human_decision(conn, face_id, "face_pins")

    assert main(["--config", str(config_file), "index", "--reindex"]) == 0

    assert query(conn, "SELECT id FROM faces") == [(face_id,)]
    assert query(conn, "SELECT face_id FROM face_pins") == [(face_id,)]
