"""Helpers for building test data.

Synthetic images only: never photos of real people. The one exception is
tests/model, which needs a real face and uses a public-domain NASA portrait
that ships with scikit-image.
"""

import io
import os

import numpy as np
from PIL import Image

from dance_face_indexer.library import PhotoLibrary

# The database from docker-compose.yml; its tables are emptied before every test.
TEST_DATABASE_URL = os.environ.get("TEST_DATABASE_URL", "postgresql://photouser:demo@localhost:5544/photodb_test")

# The fake detector (conftest.face_app) finds one face at this box.
FACE_BOX = (20, 20, 40, 40)  # x, y, w, h
FACE_LANDMARKS = np.array([[30, 30], [50, 30], [40, 40], [30, 50], [50, 50]], dtype=np.float32)


def jpeg_bytes(color=(128, 128, 128), size=(100, 100)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, "JPEG")
    return buffer.getvalue()


def embedding_from_landmarks(landmarks: np.ndarray) -> np.ndarray:
    """Fake embedding that depends only on the landmarks, so a test can check
    that cached landmarks come back from the database unchanged."""
    vector = np.zeros(512, dtype=np.float32)
    vector[:10] = landmarks.flatten()
    return vector


def add_photo(conn, library: PhotoLibrary, name: str, image: bytes | None = None, **columns) -> int:
    """Insert a photos row for `name` (and write the file when `image` is given). Returns its id."""
    path = library.local_root / name
    if image is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(image)
    values = {"filename": name, "filepath": library.stored_path(path), **columns}
    with conn.cursor() as cur:
        cur.execute(
            f"INSERT INTO photos ({', '.join(values)}) VALUES ({', '.join(['%s'] * len(values))}) RETURNING id",
            list(values.values()),
        )
        photo_id = cur.fetchone()[0]
    conn.commit()
    return photo_id


def add_face(conn, photo_id: int, box=FACE_BOX, is_manual=False) -> int:
    with conn.cursor() as cur:
        if is_manual:
            cur.execute("INSERT INTO faces (photo_id, is_manual) VALUES (%s, true) RETURNING id", (photo_id,))
        else:
            cur.execute(
                "INSERT INTO faces (photo_id, box_x, box_y, box_w, box_h) VALUES (%s, %s, %s, %s, %s) RETURNING id",
                (photo_id, *box),
            )
        face_id = cur.fetchone()[0]
    conn.commit()
    return face_id


def add_human_decision(conn, face_id: int, table: str = "face_pins") -> None:
    """Mark `face_id` as confirmed (face_pins) or rejected (face_false_positives) by a person."""
    with conn.cursor() as cur:
        cur.execute("INSERT INTO registrants DEFAULT VALUES RETURNING id")
        registrant_id = cur.fetchone()[0]
        cur.execute(
            f"INSERT INTO {table} (face_id, registrant_id) VALUES (%s, %s)",  # noqa: S608
            (face_id, registrant_id),
        )
    conn.commit()


def query(conn, sql: str, *params) -> list[tuple]:
    with conn.cursor() as cur:
        cur.execute(sql, params)
        return cur.fetchall()
