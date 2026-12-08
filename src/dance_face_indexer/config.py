"""Settings, read from a TOML file (see indexer.example.toml).

Every tunable value lives here with its default. The database password is the
one exception: it is read from the DANCE_FACE_DB_PASSWORD environment variable
so it never ends up in a file.
"""

import os
import tomllib
from dataclasses import dataclass, field, fields, replace
from pathlib import Path

from dance_face_indexer.errors import UsageError

PASSWORD_ENV_VAR = "DANCE_FACE_DB_PASSWORD"  # noqa: S105  (the variable's name, not a password)
DEFAULT_CONFIG_PATH = Path("indexer.toml")
PATH_KEYS = {("library", "root"), ("model", "dir")}


class ConfigError(UsageError):
    """The config file is missing a value or contains a wrong one."""


@dataclass(frozen=True)
class LibrarySettings:
    root: Path | None = None  # local photo folder; the server sees it as server_root
    server_root: str = "/app/data/photos"  # same folder inside the server container


@dataclass(frozen=True)
class DatabaseSettings:
    host: str = "localhost"
    port: int = 5433
    name: str = "photodb"
    user: str = "photouser"
    password: str = field(default="", repr=False)


@dataclass(frozen=True)
class ModelSettings:
    dir: Path = Path("~/.insightface").expanduser()


@dataclass(frozen=True)
class IndexingSettings:
    workers: int | None = None  # None = "auto": sized to the job
    max_auto_workers: int = 8  # each worker holds its own model (~1 GB)
    photos_per_worker: int = 1000  # a worker only pays off its model load after this many
    commit_batch: int = 50  # photos per database transaction
    same_face_min_iou: float = 0.5  # box overlap above which a re-detected face is the same face


@dataclass(frozen=True)
class Settings:
    library: LibrarySettings = LibrarySettings()
    database: DatabaseSettings = DatabaseSettings()
    model: ModelSettings = ModelSettings()
    indexing: IndexingSettings = IndexingSettings()

    def require_library_root(self) -> Path:
        if self.library.root is None:
            raise ConfigError("[library] root is not set in the config file.")
        if not self.library.root.is_dir():
            raise ConfigError(f"[library] root is not a folder: {self.library.root}")
        return self.library.root


def load_settings(path: Path | None = None) -> Settings:
    """Settings from `path` (default ./indexer.toml), falling back to the defaults.

    A missing default file is fine (all defaults); a missing explicit file is an error.
    """
    if path is None:
        path = DEFAULT_CONFIG_PATH
        data = _read_toml(path) if path.exists() else {}
    elif path.exists():
        data = _read_toml(path)
    else:
        raise ConfigError(f"config file not found: {path}")

    settings = Settings()
    for section_name, values in data.items():
        if section_name not in {f.name for f in fields(Settings)}:
            raise ConfigError(f"unknown section [{section_name}] in {path}")
        current = getattr(settings, section_name)
        updated = replace(current, **_parse_section(section_name, current, values, path.resolve().parent))
        settings = replace(settings, **{section_name: updated})

    password = os.environ.get(PASSWORD_ENV_VAR, "")
    return replace(settings, database=replace(settings.database, password=password))


def _read_toml(path: Path) -> dict:
    try:
        with path.open("rb") as file:
            return tomllib.load(file)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{path} is not valid TOML: {exc}") from exc


def _parse_section(section_name: str, current, values: dict, config_dir: Path) -> dict:
    """Check each key of one TOML section and convert it to the field's type.

    Relative paths are relative to the folder of the config file.
    """
    parsed = {}
    for key, value in values.items():
        if key == "password":
            raise ConfigError(f"the password may not be in the config file: set {PASSWORD_ENV_VAR}")
        if key not in {f.name for f in fields(current)}:
            raise ConfigError(f"unknown key '{key}' in [{section_name}]")
        if (section_name, key) in PATH_KEYS:
            parsed[key] = config_dir / Path(value).expanduser()
        elif (section_name, key) == ("indexing", "workers"):
            parsed[key] = parse_workers(value)
        else:
            expected = type(getattr(current, key))
            if expected is float and type(value) is int:
                value = float(value)
            if not isinstance(value, expected) or isinstance(value, bool) != (expected is bool):
                raise ConfigError(f"[{section_name}] {key} must be of type {expected.__name__}, got {value!r}")
            parsed[key] = value
    return parsed


def parse_workers(value) -> int | None:
    """'auto' -> None (size to the job), otherwise a positive int."""
    if isinstance(value, str) and value.lower() == "auto":
        return None
    try:
        workers = int(value)
    except (TypeError, ValueError):
        raise ConfigError(f"workers must be 'auto' or a positive integer, got {value!r}") from None
    if workers < 1:
        raise ConfigError("workers must be at least 1")
    return workers
