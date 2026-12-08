"""Index pending photos: detect faces and store them, in parallel worker threads.

Each worker thread owns one face model and one database connection and handles
photos in batches. A batch is detected photo by photo, then its faces and
statuses are written in a single transaction, so one commit covers many photos.
The exception is the detection cache: a photo detected for the first time has
its boxes committed straight away by detect_faces. That is safe, because the
cache is valid on its own: if the batch then fails, the photos stay pending
and the next run reuses the cached boxes.
"""

import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from dance_face_indexer import db
from dance_face_indexer.config import Settings
from dance_face_indexer.contract import PHOTO_ERROR, PHOTO_INDEXED, PHOTO_PENDING
from dance_face_indexer.detection import Face, detect_faces
from dance_face_indexer.face_model import load_face_model
from dance_face_indexer.faces import reconcile_faces
from dance_face_indexer.library import PhotoLibrary
from dance_face_indexer.progress import Progress

INDEX_ERROR_MAX_CHARS = 500  # longest failure reason stored in photos.index_error


@dataclass(frozen=True)
class PendingPhoto:
    id: int
    stored_path: str


@dataclass
class BatchResult:
    indexed: int = 0
    failed: int = 0


def reset_to_pending(conn, library: PhotoLibrary, folders: list[Path], include_indexed: bool) -> int:
    """Put failed photos (and with include_indexed also indexed ones) under `folders` back to pending."""
    statuses = [PHOTO_ERROR, PHOTO_INDEXED] if include_indexed else [PHOTO_ERROR]
    with conn.cursor() as cur:
        cur.execute(
            "UPDATE photos SET indexed = %s, index_error = NULL WHERE indexed = ANY(%s) AND filepath LIKE ANY(%s)",
            (PHOTO_PENDING, statuses, [library.like_pattern(f) for f in folders]),
        )
        count = cur.rowcount
    conn.commit()
    return count


def find_pending(conn, library: PhotoLibrary, folders: list[Path]) -> list[PendingPhoto]:
    with conn.cursor() as cur:
        cur.execute(
            "SELECT id, filepath FROM photos WHERE indexed = %s AND filepath LIKE ANY(%s) ORDER BY id",
            (PHOTO_PENDING, [library.like_pattern(f) for f in folders]),
        )
        return [PendingPhoto(*row) for row in cur.fetchall()]


def plan_workers(total: int, requested: int | None, settings: Settings) -> tuple[int, int]:
    """(workers, batch size) for `total` pending photos.

    Every worker loads its own model, which takes seconds and about 1 GB, so
    "auto" (requested=None) adds a worker per `photos_per_worker` photos, up to
    `max_auto_workers`. The batch size shrinks when there would otherwise be
    fewer batches than workers, so no worker sits idle.
    """
    config = settings.indexing
    if requested is None:
        workers = min(config.max_auto_workers, -(-total // config.photos_per_worker))
    else:
        workers = min(requested, total)
    workers = max(1, workers)
    batch_size = max(1, min(config.commit_batch, -(-total // workers)))
    return workers, batch_size


def index_photos(
    pending: list[PendingPhoto], library: PhotoLibrary, settings: Settings, workers: int | None = None
) -> BatchResult:
    """Index `pending` with a pool of worker threads. Returns the totals."""
    worker_count, batch_size = plan_workers(len(pending), workers, settings)
    batches = [pending[i : i + batch_size] for i in range(0, len(pending), batch_size)]
    print(f"Indexing {len(pending)} photo(s) with {worker_count} worker(s), {batch_size} per batch.")
    print("Loading the face model...")

    pool = _WorkerPool(library, settings, total=len(pending))
    with ThreadPoolExecutor(max_workers=worker_count, initializer=pool.start_worker) as executor:
        for future in [executor.submit(pool.run_batch, batch) for batch in batches]:
            future.result()
    seconds = pool.progress.finish() if pool.progress else 0
    print(f"Done in {seconds:.0f}s: {pool.totals.indexed} indexed, {pool.totals.failed} failed.")
    return pool.totals


class _WorkerPool:
    """State shared by the worker threads: totals, progress line, and per-thread model and connection."""

    def __init__(self, library: PhotoLibrary, settings: Settings, total: int):
        self.library = library
        self.settings = settings
        self.total = total
        self.totals = BatchResult()
        self.progress: Progress | None = None  # started once the first model is loaded, so loading is not timed
        self._lock = threading.Lock()
        # CoreML cannot build two models at the same time (they share a temp file).
        self._model_load_lock = threading.Lock()
        self._thread = threading.local()

    def start_worker(self) -> None:
        with self._model_load_lock:
            self._thread.app = load_face_model(self.settings.model.dir)
            if self.progress is None:
                self.progress = Progress(self.total)
        self._thread.conn = db.connect(self.settings.database)
        with self._thread.conn.cursor() as cur:
            # A crash can lose the last commits; those photos stay pending and are redone.
            cur.execute("SET synchronous_commit = OFF")
        self._thread.conn.commit()

    def run_batch(self, batch: list[PendingPhoto]) -> None:
        result = index_batch(
            self._thread.conn, self._thread.app, batch, self.library, self.settings.indexing.same_face_min_iou
        )
        with self._lock:
            self.totals.indexed += result.indexed
            self.totals.failed += result.failed
            self.progress.update(self.totals.indexed + self.totals.failed, f"{self.totals.failed} failed")


def index_batch(conn, app, batch: list[PendingPhoto], library: PhotoLibrary, min_iou: float) -> BatchResult:
    """Detect the faces of every photo in `batch`, then store all results in one transaction.

    Only the detection cache of newly detected photos is committed earlier, by detect_faces.
    """
    outcomes: list[tuple[int, list[Face] | None, str | None]] = []
    for photo in batch:
        local_path = library.local_path(photo.stored_path)
        try:
            faces = detect_faces(app, local_path.read_bytes(), conn, photo.id)
            outcomes.append((photo.id, faces, None))
        except Exception as exc:
            outcomes.append((photo.id, None, describe_failure(exc)))

    try:
        with conn.cursor() as cur:
            for photo_id, faces, error in outcomes:
                if error is not None:
                    cur.execute(
                        "UPDATE photos SET indexed = %s, index_error = %s WHERE id = %s", (PHOTO_ERROR, error, photo_id)
                    )
                    continue
                result = reconcile_faces(cur, photo_id, faces, min_iou)
                if result.kept:
                    print(
                        f"\n  Kept {result.kept} face(s) of photo {photo_id} that were not found again "
                        "but carry a human decision."
                    )
                cur.execute(
                    "UPDATE photos SET indexed = %s, face_count = %s, index_error = NULL WHERE id = %s",
                    (PHOTO_INDEXED, len(faces), photo_id),
                )
        conn.commit()
    except Exception as exc:
        conn.rollback()  # the whole batch stays pending and is retried next run
        print(f"\n  Batch of {len(batch)} photo(s) could not be saved: {exc}")
        return BatchResult(failed=len(batch))

    failed = sum(1 for _, _, error in outcomes if error is not None)
    return BatchResult(indexed=len(batch) - failed, failed=failed)


def describe_failure(exc: Exception) -> str:
    """The text stored in photos.index_error."""
    return f"{type(exc).__name__}: {exc}"[:INDEX_ERROR_MAX_CHARS]
