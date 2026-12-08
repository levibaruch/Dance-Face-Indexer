"""Command line: `dance-face-indexer <command>`.

index     register new photos and detect their faces
prune     remove rows whose photo file is gone
backfill  re-read photographer and capture date
browse    look at the stored photos and faces in a web browser
stats     photographer report for a folder (no database)
"""

import argparse
import sys
from pathlib import Path

import psycopg2

from dance_face_indexer import db
from dance_face_indexer.backfill import backfill_metadata
from dance_face_indexer.browse import DEFAULT_PORT, browse
from dance_face_indexer.config import ConfigError, Settings, load_settings, parse_workers
from dance_face_indexer.errors import UsageError
from dance_face_indexer.indexing import find_pending, index_photos, reset_to_pending
from dance_face_indexer.library import PhotoLibrary
from dance_face_indexer.prune import prune
from dance_face_indexer.registration import register_new_photos
from dance_face_indexer.stats import print_photographer_report

USE_CONFIG = object()  # --workers not given: take it from the config file


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "stats":
            print_photographer_report(_existing_folder(args.folder))
            return 0
        settings = load_settings(args.config)
        library = PhotoLibrary(settings.require_library_root(), settings.library.server_root)
        conn = db.connect(settings.database)
    except (UsageError, psycopg2.OperationalError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    try:
        if args.command == "index":
            run_index(conn, library, settings, args)
        elif args.command == "prune":
            prune(conn, library, assume_yes=args.yes)
        elif args.command == "backfill":
            backfill_metadata(conn, library, retry_unknown=args.retry_unknown, force=args.force)
        elif args.command == "browse":
            browse(conn, library, port=args.port, open_browser=not args.no_open)
    except UsageError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    finally:
        conn.close()
    return 0


def run_index(conn, library: PhotoLibrary, settings: Settings, args) -> None:
    folders = [_folder_in_library(folder, library) for folder in args.folders] or [library.local_root]

    if args.reindex or args.retry_failed:
        count = reset_to_pending(conn, library, folders, include_indexed=args.reindex)
        print(f"Put {count} photo(s) back to pending.")

    for folder in folders:
        register_new_photos(conn, library, folder)
    if args.register_only:
        return

    pending = find_pending(conn, library, folders)
    if not pending:
        print("No pending photos.")
        return
    workers = settings.indexing.workers if args.workers is USE_CONFIG else args.workers
    index_photos(pending, library, settings, workers)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dance-face-indexer",
        description="Index the faces in a photo library for the Dance-Face server.",
    )
    parser.add_argument("--config", type=Path, default=None, help="settings file (default: ./indexer.toml)")
    commands = parser.add_subparsers(dest="command", required=True)

    index = commands.add_parser("index", help="register new photos and detect their faces")
    index.add_argument(
        "folders",
        nargs="*",
        type=Path,
        metavar="FOLDER",
        help="only these folders inside the library (default: the whole library)",
    )
    index.add_argument("--register-only", action="store_true", help="register new photos but do not detect faces")
    redo = index.add_mutually_exclusive_group()
    redo.add_argument("--retry-failed", action="store_true", help="index photos that failed before again")
    redo.add_argument(
        "--reindex", action="store_true", help="index every photo again (cached detections make this fast)"
    )
    index.add_argument(
        "--workers",
        type=_workers_argument,
        default=USE_CONFIG,
        help="worker threads: a number or 'auto' (default: from the config file)",
    )

    prune_command = commands.add_parser("prune", help="remove rows whose photo file is gone")
    prune_command.add_argument("--yes", action="store_true", help="do not ask for confirmation")

    backfill = commands.add_parser("backfill", help="re-read photographer and capture date")
    backfill.add_argument(
        "--retry-unknown", action="store_true", help="also re-read photos whose photographer is 'Unknown'"
    )
    backfill.add_argument("--force", action="store_true", help="re-read every photo")

    browse_command = commands.add_parser("browse", help="look at the stored photos and faces in a web browser")
    browse_command.add_argument(
        "--port", type=int, default=DEFAULT_PORT, help=f"port on 127.0.0.1 (default: {DEFAULT_PORT})"
    )
    browse_command.add_argument("--no-open", action="store_true", help="do not open a browser window")

    stats = commands.add_parser("stats", help="photographer report for a folder (no database)")
    stats.add_argument("folder", type=Path)
    return parser


def _workers_argument(value: str):
    try:
        return parse_workers(value)
    except ConfigError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def _existing_folder(path: Path) -> Path:
    folder = path.expanduser().resolve()
    if not folder.is_dir():
        raise UsageError(f"not a folder: {folder}")
    return folder


def _folder_in_library(path: Path, library: PhotoLibrary) -> Path:
    folder = _existing_folder(path)
    if not folder.is_relative_to(library.local_root.resolve()):
        raise UsageError(f"{folder} is not inside the library root {library.local_root}")
    return library.local_root / folder.relative_to(library.local_root.resolve())
