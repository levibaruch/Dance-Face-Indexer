"""Shared test fixtures.

Unit tests (tests/unit) need nothing. Database tests (tests/db) need the
PostgreSQL from docker-compose.yml; they are skipped when it is not running.
Model tests (tests/model) run the real face model; `--no-model` skips them.
"""

import os
from urllib.parse import urlparse

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")  # before anything imports insightface

import types
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import psycopg2
import pytest

from dance_face_indexer import indexing
from dance_face_indexer.library import PhotoLibrary
from helpers import FACE_BOX, FACE_LANDMARKS, TEST_DATABASE_URL, embedding_from_landmarks, jpeg_bytes

SCHEMA = Path(__file__).parents[1] / "db" / "schema.sql"
TABLES = "photo_face_bboxes, face_false_positives, face_pins, registrants, faces, photos"


def pytest_addoption(parser):
    parser.addoption("--no-model", action="store_true", help="skip the tests that run the real face model")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--no-model"):
        skip = pytest.mark.skip(reason="--no-model")
        for item in items:
            if "model" in item.keywords:
                item.add_marker(skip)


@pytest.fixture
def photo_bytes() -> bytes:
    return jpeg_bytes()


@pytest.fixture
def face_app():
    """Stands in for insightface's FaceAnalysis: always finds one face at FACE_BOX."""
    x, y, w, h = FACE_BOX
    detection = types.SimpleNamespace(
        bbox=np.array([x, y, x + w, y + h], dtype=np.float32),
        kps=FACE_LANDMARKS.copy(),
        embedding=embedding_from_landmarks(FACE_LANDMARKS),
    )
    app = MagicMock()
    app.get.return_value = [detection]
    app.models = {"recognition": MagicMock()}
    app.models["recognition"].get.side_effect = lambda _image, face: embedding_from_landmarks(face.kps)
    return app


@pytest.fixture(scope="session")
def _database():
    try:
        conn = psycopg2.connect(TEST_DATABASE_URL, connect_timeout=3)
    except psycopg2.OperationalError:
        pytest.skip("test database not running (docker compose up -d)")
    with conn.cursor() as cur:
        cur.execute(f"DROP TABLE IF EXISTS {TABLES} CASCADE")
        cur.execute(SCHEMA.read_text())
    conn.commit()
    yield conn
    conn.close()


@pytest.fixture
def conn(_database):
    """A connection to an empty test database."""
    _database.rollback()
    with _database.cursor() as cur:
        cur.execute(f"TRUNCATE {TABLES} RESTART IDENTITY CASCADE")
    _database.commit()
    return _database


@pytest.fixture
def library(tmp_path) -> PhotoLibrary:
    root = tmp_path / "library"
    root.mkdir()
    return PhotoLibrary(local_root=root, server_root="/app/data/photos")


@pytest.fixture
def config_file(tmp_path, library, monkeypatch, face_app):
    """A config file for the test database, and the fake model instead of the real one."""
    url = urlparse(TEST_DATABASE_URL)
    monkeypatch.setenv("DANCE_FACE_DB_PASSWORD", url.password or "")
    monkeypatch.setattr(indexing, "load_face_model", lambda model_dir: face_app)
    config = tmp_path / "indexer.toml"
    config.write_text(
        f'[library]\nroot = "{library.local_root}"\n'
        f'[database]\nhost = "{url.hostname}"\nport = {url.port}\nname = "{url.path[1:]}"\nuser = "{url.username}"\n'
    )
    return config
