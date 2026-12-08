"""The model is set up exactly as the server sets it up, and photos are decoded upright.

The server is not in this repository, so these tests pin the shared values
(contract.py) and check that the indexer really passes them to InsightFace.
"""

import io

import insightface.app
import pytest
from PIL import Image

from dance_face_indexer import contract
from dance_face_indexer.face_model import decode_upright_bgr, flatten_nested_model_dir, load_face_model


def test_contract_values_are_unchanged():
    """Changing any of these silently breaks the server: it needs a full re-index
    and selfie re-embed on both sides, never a quiet edit."""
    assert (contract.FACE_MODEL_NAME, contract.FACE_DETECTION_SIZE_PX) == ("antelopev2", 640)
    assert (contract.PHOTO_PENDING, contract.PHOTO_INDEXED, contract.PHOTO_ERROR) == (0, 1, 2)
    assert contract.UNKNOWN_PHOTOGRAPHER == "Unknown"


class RecordingFaceAnalysis:
    """Stands in for insightface's FaceAnalysis and remembers how it was set up."""

    last = None

    def __init__(self, name, root, providers, allowed_modules):
        self.name, self.modules, self.models, self.det_size = name, allowed_modules, {}, None
        RecordingFaceAnalysis.last = self

    def prepare(self, ctx_id, det_size):
        self.det_size = det_size


def test_model_is_loaded_with_the_contract_name_and_size(monkeypatch, tmp_path):
    monkeypatch.setattr(insightface.app, "FaceAnalysis", RecordingFaceAnalysis)
    (tmp_path / "models" / "antelopev2").mkdir(parents=True)  # "already downloaded"
    load_face_model(tmp_path)
    loaded = RecordingFaceAnalysis.last
    assert (loaded.name, loaded.det_size) == ("antelopev2", (640, 640))
    assert loaded.modules == ["detection", "recognition"]  # no gender/age estimation


def test_nested_model_download_is_flattened(tmp_path):
    nested = tmp_path / "models" / "antelopev2" / "antelopev2"
    nested.mkdir(parents=True)
    (nested / "det.onnx").write_bytes(b"x")
    flatten_nested_model_dir(tmp_path)
    assert (tmp_path / "models" / "antelopev2" / "det.onnx").exists()
    assert not nested.exists()


# EXIF orientation -> how the camera turned the upright picture into raw pixels.
RAW_FROM_UPRIGHT = {
    1: None,
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_90,
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_270,
}


@pytest.mark.parametrize("orientation", sorted(RAW_FROM_UPRIGHT))
def test_every_exif_orientation_decodes_upright(orientation):
    upright = Image.new("RGB", (80, 120), (0, 0, 0))
    upright.paste((255, 0, 0), (0, 0, 30, 30))  # red block in the upright top-left corner
    transpose = RAW_FROM_UPRIGHT[orientation]
    raw = upright if transpose is None else upright.transpose(transpose)
    exif = Image.Exif()
    exif[274] = orientation  # Orientation tag
    buffer = io.BytesIO()
    raw.save(buffer, "JPEG", quality=95, exif=exif)

    array = decode_upright_bgr(buffer.getvalue())

    assert array.shape == (120, 80, 3)
    blue, green, red = array[10, 10]
    assert red > 200 and green < 60 and blue < 60
    assert array[110, 70].max() < 60
