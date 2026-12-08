"""Loading the InsightFace model and decoding photos for it.

InsightFace's antelopev2 pack holds a face detector (SCRFD) and a
recogniser (ArcFace, 512-number embeddings). On Apple Silicon both run on the
Neural Engine through onnxruntime's CoreML provider; elsewhere on the CPU.
"""

import contextlib
import io
import os
import warnings
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from dance_face_indexer.contract import FACE_DETECTION_SIZE_PX, FACE_MODEL_NAME

PROVIDERS = ["CoreMLExecutionProvider", "CPUExecutionProvider"]

# The pack also holds landmark and gender/age models. They are not needed
# (boxes and embeddings come out identical without them), so they are not loaded:
# faster, and no gender or age is estimated for anyone.
MODULES = ["detection", "recognition"]

# CoreML options, as a bit mask:
#   0x02 ENABLE_ON_SUBGRAPH  run the operations CoreML supports there and the rest on
#                            the CPU, instead of moving the whole model to the CPU
#   0x10 CREATE_MLPROGRAM    newer model format with better Neural Engine support
COREML_FLAGS = str(0x02 | 0x10)

# albumentations (an insightface dependency) checks online for updates on import.
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

# insightface 0.7.3 calls a scikit-image function that is deprecated but still works.
warnings.filterwarnings("ignore", message="`estimate` is deprecated", category=FutureWarning)

# Inference runs on the Neural Engine; few CPU threads leave cores free for
# reading and decoding the next photos.
CPU_THREADS = "4"


def load_face_model(model_dir: Path):
    """Return a prepared insightface FaceAnalysis. Takes several seconds."""
    import onnxruntime as ort  # heavy imports: only when a model is really needed
    from insightface.app import FaceAnalysis
    from insightface.utils import ensure_available

    os.environ["OMP_NUM_THREADS"] = CPU_THREADS
    ensure_available("models", FACE_MODEL_NAME, root=str(model_dir))  # downloads on first use
    flatten_nested_model_dir(model_dir)

    # FaceAnalysis drops provider options, so it gets plain provider names here
    # and its sessions are recreated with the CoreML flags below.
    with contextlib.redirect_stdout(io.StringIO()):  # InsightFace prints a line per model file
        app = FaceAnalysis(name=FACE_MODEL_NAME, root=str(model_dir), providers=PROVIDERS, allowed_modules=MODULES)
        app.prepare(ctx_id=0, det_size=(FACE_DETECTION_SIZE_PX, FACE_DETECTION_SIZE_PX))

    for model in app.models.values():
        model.session = ort.InferenceSession(
            model.model_file,
            providers=[("CoreMLExecutionProvider", {"coreml_flags": COREML_FLAGS}), "CPUExecutionProvider"],
        )
    runs_on = sorted({model.session.get_providers()[0] for model in app.models.values()})
    print(f"  Face model loaded, running on {', '.join(runs_on)}.")
    return app


def flatten_nested_model_dir(model_dir: Path) -> None:
    """Fix a known InsightFace download quirk.

    The antelopev2 zip unpacks to models/antelopev2/antelopev2/*.onnx, but
    FaceAnalysis looks in models/antelopev2/. Move the files up one level.
    """
    target = Path(model_dir) / "models" / FACE_MODEL_NAME
    nested = target / FACE_MODEL_NAME
    if not nested.is_dir():
        return
    for model_file in nested.iterdir():
        model_file.rename(target / model_file.name)
    nested.rmdir()


def decode_upright_bgr(image_bytes: bytes) -> np.ndarray:
    """The photo as an upright height x width x 3 array in BGR order (what InsightFace expects).

    Phones store raw sensor pixels plus an EXIF Orientation tag. Face boxes in
    the database are in upright coordinates, as the server draws them, so the
    tag is applied before detection.
    """
    with Image.open(io.BytesIO(image_bytes)) as image:
        rgb = np.array(ImageOps.exif_transpose(image).convert("RGB"))
    return rgb[:, :, ::-1].copy()
