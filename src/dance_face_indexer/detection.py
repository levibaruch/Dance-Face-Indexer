"""Find and embed the faces in one photo, reusing earlier detections when possible.

Detection (where are the faces?) is the slow step. Its result, a box plus five
landmarks (eyes, nose, mouth corners) per face, is cached in photo_face_bboxes.
The cache is valid while both the file bytes (SHA-256) and the detector
version are unchanged. On a valid cache the detector is skipped and the
recogniser builds embeddings straight from the cached landmarks.

    cold path:  decode -> detect -> cache boxes -> embed      (first index, changed file, new model)
    warm path:  decode -> read cached boxes     -> embed      (re-index)
"""

import hashlib
import types
from dataclasses import dataclass
from importlib.metadata import version

import numpy as np

from dance_face_indexer.contract import FACE_MODEL_NAME
from dance_face_indexer.face_model import decode_upright_bgr

# Boxes from another insightface version are not reused.
DETECTOR_MODEL_ID = f"{FACE_MODEL_NAME}_{version('insightface')}"

SELECT_CACHED_BOXES = """
    SELECT bbox_x, bbox_y, bbox_w, bbox_h,
           kps_0_x, kps_0_y, kps_1_x, kps_1_y, kps_2_x, kps_2_y, kps_3_x, kps_3_y, kps_4_x, kps_4_y
    FROM photo_face_bboxes
    WHERE photo_id = %s AND detector_model = %s
"""
INSERT_CACHED_BOX = """
    INSERT INTO photo_face_bboxes
        (photo_id, bbox_x, bbox_y, bbox_w, bbox_h, detector_model,
         kps_0_x, kps_0_y, kps_1_x, kps_1_y, kps_2_x, kps_2_y, kps_3_x, kps_3_y, kps_4_x, kps_4_y)
    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
"""


@dataclass
class CachedBox:
    x: int
    y: int
    w: int
    h: int
    landmarks: np.ndarray  # shape (5, 2), float32, upright image coordinates


@dataclass
class Face:
    """One detected face, ready to store in the faces table."""

    x: int
    y: int
    w: int
    h: int
    sharpness: int
    embedding: list[float]


def detect_faces(
    app, image_bytes: bytes, conn, photo_id: int, detector_model_id: str = DETECTOR_MODEL_ID
) -> list[Face]:
    """Faces of one photo. Writes and commits the detection cache itself; the caller writes the faces."""
    sha256 = hashlib.sha256(image_bytes).hexdigest()
    cached = load_cached_boxes(conn, photo_id, sha256, detector_model_id)
    if cached == []:
        return []  # detected before, no faces: no need to decode

    image = decode_upright_bgr(image_bytes)
    if cached is None:
        return _detect_and_cache(app, image, conn, photo_id, sha256, detector_model_id)
    return [_embed_cached(app, image, box, photo_id) for box in cached]


def _detect_and_cache(app, image, conn, photo_id, sha256, detector_model_id) -> list[Face]:
    detections = app.get(image)
    boxes, faces = [], []
    for detection in detections:
        x1, y1, x2, y2 = (int(v) for v in detection.bbox.astype(int))
        boxes.append(CachedBox(x1, y1, x2 - x1, y2 - y1, detection.kps.copy()))
        faces.append(
            Face(
                x1,
                y1,
                x2 - x1,
                y2 - y1,
                sharpness=sharpness(image, x1, y1, x2, y2),
                embedding=detection.embedding.tolist(),
            )
        )
    write_cached_boxes(conn, photo_id, sha256, boxes, detector_model_id)
    return faces


def _embed_cached(app, image, box: CachedBox, photo_id: int) -> Face:
    # The recogniser only needs the landmarks: it aligns the face from them.
    embedding = app.models["recognition"].get(image, types.SimpleNamespace(kps=box.landmarks))
    if embedding is None:
        # Dropping the face instead would make the re-index delete its row.
        raise RuntimeError(f"no embedding for cached face of photo {photo_id}")
    return Face(
        box.x,
        box.y,
        box.w,
        box.h,
        sharpness=sharpness(image, box.x, box.y, box.x + box.w, box.y + box.h),
        embedding=embedding.tolist(),
    )


def load_cached_boxes(conn, photo_id: int, sha256: str, detector_model_id: str) -> list[CachedBox] | None:
    """Cached boxes for this photo, or None when the cache cannot be used.

    An empty list is a valid hit: the photo was detected before and has no faces.
    """
    with conn.cursor() as cur:
        cur.execute("SELECT sha256 FROM photos WHERE id = %s", (photo_id,))
        row = cur.fetchone()
        if row is None or row[0] is None or row[0].strip() != sha256:
            return None  # never detected, or the file changed

        cur.execute(SELECT_CACHED_BOXES, (photo_id, detector_model_id))
        rows = cur.fetchall()
        if not rows:
            cur.execute("SELECT 1 FROM photo_face_bboxes WHERE photo_id = %s LIMIT 1", (photo_id,))
            other_model_rows = cur.fetchone() is not None
            return None if other_model_rows else []

    if any(row[4] is None for row in rows):
        return None  # written before landmarks were cached
    return [CachedBox(*row[:4], landmarks=np.array(row[4:], dtype=np.float32).reshape(5, 2)) for row in rows]


def write_cached_boxes(conn, photo_id: int, sha256: str, boxes: list[CachedBox], detector_model_id: str) -> None:
    """Replace this photo's cached boxes and remember which file bytes they belong to."""
    with conn.cursor() as cur:
        cur.execute("DELETE FROM photo_face_bboxes WHERE photo_id = %s", (photo_id,))
        for box in boxes:
            cur.execute(
                INSERT_CACHED_BOX,
                (photo_id, box.x, box.y, box.w, box.h, detector_model_id, *box.landmarks.flatten().tolist()),
            )
        cur.execute("UPDATE photos SET sha256 = %s WHERE id = %s", (sha256, photo_id))
    conn.commit()


def sharpness(image: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> int:
    """Variance of the Laplacian over the face box: higher is sharper.

    The server uses it to pick the best face of a person to show.
    """
    height, width = image.shape[:2]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(width, x2), min(height, y2)
    if x2 - x1 < 3 or y2 - y1 < 3:
        return 0
    crop = image[y1:y2, x1:x2]
    gray = (0.114 * crop[:, :, 0] + 0.587 * crop[:, :, 1] + 0.299 * crop[:, :, 2]).astype(np.float32)
    laplacian = -4 * gray[1:-1, 1:-1] + gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:]
    return int(np.var(laplacian))
