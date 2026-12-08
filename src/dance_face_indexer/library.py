"""The photo library: finding photo files and translating their paths.

The same folder has two names. On this machine it is `local_root`; inside the
server container it is `server_root`. The database stores the server name, so
the server can open the file, and the indexer translates back to read it here.

    local   /Volumes/nas/photos/2024 Gala/a.jpg
    stored  /app/data/photos/2024 Gala/a.jpg
"""

import os
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from dance_face_indexer.contract import SUPPORTED_IMAGE_EXTENSIONS


@dataclass(frozen=True)
class PhotoLibrary:
    local_root: Path
    server_root: str

    def stored_path(self, local_path: Path) -> str:
        """Path the database stores for a local file inside the library."""
        relative = local_path.relative_to(self.local_root).as_posix()
        return self.server_root if relative == "." else f"{self.server_root}/{relative}"

    def local_path(self, stored_path: str) -> Path:
        """File on the machine running the indexer, for a path stored in the database."""
        if stored_path == self.server_root or stored_path.startswith(self.server_root + "/"):
            return self.local_root / stored_path[len(self.server_root) :].lstrip("/")
        return Path(stored_path)

    def like_pattern(self, folder: Path) -> str:
        """SQL LIKE pattern matching every stored path under `folder`.

        `%` and `_` are wildcards in LIKE, and folder names may contain them,
        so they are escaped.
        """
        prefix = self.stored_path(folder)
        escaped = prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        return escaped + "/%"


def find_image_files(folder: Path) -> list[Path]:
    """Every photo file under `folder`, sorted."""
    return sorted(
        path for path in folder.rglob("*") if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    )


def exists_case_sensitive(path: Path, listings: dict[Path, frozenset[str]] | None = None) -> bool:
    """True only if `path` exists with exactly this spelling.

    macOS disks ignore case, so Path.exists() finds 'levi/a.jpg' when the
    folder is 'Levi/'. The server's Linux disk does not, so each part of the path
    is looked up in its folder's listing. Accents are compared in composed (NFC)
    form because macOS may store them decomposed. Pass one `listings` dict for
    many paths so every folder is listed only once.
    """
    if not path.exists():
        return False
    if listings is None:
        listings = {}
    path = path.absolute()
    for part in [path, *path.parents]:
        parent = part.parent
        if parent == part:
            break  # filesystem root
        if parent not in listings:
            listings[parent] = frozenset(unicodedata.normalize("NFC", name) for name in os.listdir(parent))
        if unicodedata.normalize("NFC", part.name) not in listings[parent]:
            return False
    return True
