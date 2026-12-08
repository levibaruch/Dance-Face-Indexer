"""Photographer report for a folder, straight from the files (no database).

Shows how many photos each photographer took, and which subfolders hold
photos without a photographer, so they can be tagged before indexing.
"""

from collections import Counter
from pathlib import Path

from dance_face_indexer.contract import UNKNOWN_PHOTOGRAPHER
from dance_face_indexer.library import find_image_files
from dance_face_indexer.metadata import read_photo_metadata
from dance_face_indexer.progress import Progress


def photographer_report(folder: Path) -> tuple[Counter, dict[str, tuple[int, int]]]:
    """(photos per photographer, subfolder -> (unknown, total)) for every photo under `folder`.

    Subfolders are the direct children of `folder`; photos directly in it count as ".".
    """
    files = find_image_files(folder)
    per_photographer: Counter = Counter()
    unknown_per_subfolder: Counter = Counter()
    total_per_subfolder: Counter = Counter()
    progress = Progress(len(files))
    for done, path in enumerate(files, 1):
        photographer = read_photo_metadata(path).photographer
        relative = path.relative_to(folder)
        subfolder = relative.parts[0] if len(relative.parts) > 1 else "."
        per_photographer[photographer] += 1
        total_per_subfolder[subfolder] += 1
        unknown_per_subfolder[subfolder] += photographer == UNKNOWN_PHOTOGRAPHER
        progress.update(done)
    if files:
        progress.finish()
    unknown = {
        subfolder: (count, total_per_subfolder[subfolder])
        for subfolder, count in unknown_per_subfolder.items()
        if count
    }
    return per_photographer, unknown


def print_photographer_report(folder: Path) -> None:
    per_photographer, unknown = photographer_report(folder)
    if not per_photographer:
        print(f"No photos found in {folder}")
        return

    width = max(len("Photographer"), *(len(name) for name in per_photographer))
    print(f"\n{'Photographer':<{width}}  Photos")
    for name, count in per_photographer.most_common():
        print(f"{name:<{width}}  {count}")
    print(f"{'Total':<{width}}  {sum(per_photographer.values())}")

    if not unknown:
        print("\nEvery photo names its photographer.")
        return
    width = max(len("Subfolder"), *(len(name) for name in unknown))
    print(f"\nSubfolders with photos of an unknown photographer:\n\n  {'Subfolder':<{width}}  Unknown  Total")
    for subfolder, (count, total) in sorted(unknown.items(), key=lambda item: -item[1][0]):
        print(f"  {subfolder:<{width}}  {count:<7}  {total}  ({count / total:.0%})")
