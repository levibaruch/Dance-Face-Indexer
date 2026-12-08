"""Remove photo rows whose file is gone, and duplicate rows for one file.

A photo whose faces carry a human decision (pin, "not me" flag, manual link)
is never removed: a missing file may only be an unmounted disk or a renamed
folder, and deleting the row would cascade those decisions away.
"""

from collections import defaultdict

from dance_face_indexer.faces import photos_with_human_decisions
from dance_face_indexer.library import PhotoLibrary, exists_case_sensitive

SHOWN_EXAMPLES = 20  # rows listed per category before "... and N more"


def prune(conn, library: PhotoLibrary, assume_yes: bool = False) -> int:
    """Show what would be removed, ask for confirmation, delete. Returns photos removed."""
    with conn.cursor() as cur:
        cur.execute("SELECT id, filepath FROM photos ORDER BY id")
        rows = cur.fetchall()
        missing = find_missing(rows, library)
        duplicates = find_duplicates(rows)
        protected = photos_with_human_decisions(cur, list(missing) + duplicates)

    missing = {photo_id: path for photo_id, path in missing.items() if photo_id not in protected}
    duplicates = [photo_id for photo_id in duplicates if photo_id not in protected]

    _show(
        f"Keeping {len(protected)} photo(s) whose faces carry a human decision:",
        [f"photo id={photo_id}" for photo_id in sorted(protected)],
    )
    _show(f"{len(missing)} photo(s) have no file on disk:", [str(path) for path in missing.values()])
    _show(
        f"{len(duplicates)} duplicate row(s) (the lowest id per file is kept):",
        [f"photo id={photo_id}" for photo_id in duplicates],
    )

    to_delete = list(missing) + duplicates
    if not to_delete:
        print("Nothing to prune.")
        return 0
    if not assume_yes:
        answer = input(f"\nDelete {len(to_delete)} photo row(s) and their faces? [y/N] ")
        if answer.strip().lower() != "y":
            print("Aborted.")
            return 0

    with conn.cursor() as cur:
        cur.execute("DELETE FROM faces WHERE photo_id = ANY(%s)", (to_delete,))
        faces_deleted = cur.rowcount
        cur.execute("DELETE FROM photos WHERE id = ANY(%s)", (to_delete,))
        photos_deleted = cur.rowcount
    conn.commit()
    print(f"Removed {photos_deleted} photo(s) and {faces_deleted} face(s).")
    return photos_deleted


def find_missing(rows, library: PhotoLibrary) -> dict:
    """photo id -> local path, for rows whose file does not exist with exactly that spelling."""
    listings = {}
    missing = {}
    for photo_id, stored_path in rows:
        local_path = library.local_path(stored_path)
        if not exists_case_sensitive(local_path, listings):
            missing[photo_id] = local_path
    return missing


def find_duplicates(rows) -> list[int]:
    """Ids of rows that repeat an earlier row's filepath (all but the lowest id)."""
    ids_by_path = defaultdict(list)
    for photo_id, stored_path in rows:
        ids_by_path[stored_path].append(photo_id)
    return sorted(photo_id for ids in ids_by_path.values() for photo_id in sorted(ids)[1:])


def _show(title: str, lines: list[str]) -> None:
    if not lines:
        return
    print(f"\n{title}")
    for line in lines[:SHOWN_EXAMPLES]:
        print(f"  {line}")
    if len(lines) > SHOWN_EXAMPLES:
        print(f"  ... and {len(lines) - SHOWN_EXAMPLES} more")
