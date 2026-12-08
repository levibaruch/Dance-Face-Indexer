"""Register new photo files in the photos table, as pending."""

from pathlib import Path

from dance_face_indexer.contract import PHOTO_PENDING
from dance_face_indexer.library import PhotoLibrary, find_image_files
from dance_face_indexer.metadata import read_photo_metadata
from dance_face_indexer.progress import Progress


def register_new_photos(conn, library: PhotoLibrary, folder: Path) -> int:
    """Add a photos row for every file under `folder` that has none. Returns how many were added.

    Photographer and capture date are read now, while the file is at hand.
    """
    files = find_image_files(folder)
    print(f"Found {len(files)} photo(s) in {folder}")
    with conn.cursor() as cur:
        cur.execute("SELECT filepath FROM photos")
        known = {row[0] for row in cur.fetchall()}

    new_files = [path for path in files if library.stored_path(path) not in known]
    progress = Progress(len(new_files))
    registered = 0
    with conn.cursor() as cur:
        for done, path in enumerate(new_files, 1):
            metadata = read_photo_metadata(path)
            cur.execute(
                "INSERT INTO photos (filename, filepath, indexed, photographer, capture_date) "
                "VALUES (%s, %s, %s, %s, %s) ON CONFLICT DO NOTHING",
                (
                    path.relative_to(library.local_root).as_posix(),  # the same whichever folder is indexed
                    library.stored_path(path),
                    PHOTO_PENDING,
                    metadata.photographer,
                    metadata.capture_date,
                ),
            )
            registered += cur.rowcount
            progress.update(done, path.name)
    conn.commit()
    if new_files:
        progress.finish()
    print(f"Registered {registered} new photo(s).")
    return registered
