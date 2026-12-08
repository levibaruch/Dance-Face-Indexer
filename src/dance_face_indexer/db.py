"""Database connection.

The database belongs to the Dance-Face server. In production it is reached
through an SSH tunnel; in the demo it runs locally in Docker.
"""

import psycopg2

from dance_face_indexer.config import DatabaseSettings

CONNECT_TIMEOUT_S = 10


def connect(settings: DatabaseSettings):
    """Open a psycopg2 connection. Raises psycopg2.OperationalError when unreachable."""
    return psycopg2.connect(
        host=settings.host,
        port=settings.port,
        dbname=settings.name,
        user=settings.user,
        password=settings.password,
        connect_timeout=CONNECT_TIMEOUT_S,
    )
