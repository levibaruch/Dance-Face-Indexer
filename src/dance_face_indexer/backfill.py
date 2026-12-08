"""Re-read photographer and capture date for photos already in the database.

Registration reads both fields, so this is only needed for rows that were
registered before a field existed, or after the metadata reader improved.

Which rows are read:
    default          photographer or capture_date is NULL (never read)
    retry_unknown    also photographer = 'Unknown' (read, but nothing found)
    force            every row

A value that is found replaces the stored one. A value that is not found never
overwrites a stored value; a never-read photographer becomes 'Unknown'.
"""

from dance_face_indexer.contract import UNKNOWN_PHOTOGRAPHER
from dance_face_indexer.library import PhotoLibrary
from dance_face_indexer.metadata import read_photo_metadata
from dance_face_indexer.progress import Progress

COMMIT_EVERY = 100  # rows per transaction, so an interrupted run keeps its work


def backfill_metadata(conn, library: PhotoLibrary, retry_unknown: bool = False, force: bool = False) -> int:
    """Returns the number of rows updated."""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT id, filepath, photographer, capture_date FROM photos "
            "WHERE %s OR photographer IS NULL OR capture_date IS NULL OR (%s AND photographer = %s) "
            "ORDER BY id",
            (force, retry_unknown, UNKNOWN_PHOTOGRAPHER),
        )
        rows = cur.fetchall()
    if not rows:
        print("Nothing to backfill.")
        return 0

    print(f"Reading metadata of {len(rows)} photo(s)...")
    progress = Progress(len(rows))
    updated = missing = 0
    with conn.cursor() as cur:
        for done, (photo_id, stored_path, photographer, capture_date) in enumerate(rows, 1):
            progress.update(done)
            local_path = library.local_path(stored_path)
            if not local_path.exists():
                missing += 1
                continue
            found = read_photo_metadata(local_path)
            if found.photographer != UNKNOWN_PHOTOGRAPHER or photographer is None:
                photographer = found.photographer
            capture_date = found.capture_date or capture_date
            cur.execute(
                "UPDATE photos SET photographer = %s, capture_date = %s WHERE id = %s",
                (photographer, capture_date, photo_id),
            )
            updated += 1
            if updated % COMMIT_EVERY == 0:
                conn.commit()
    conn.commit()
    progress.finish()
    print(f"Updated {updated} photo(s); {missing} skipped because the file is not on disk.")
    return updated
