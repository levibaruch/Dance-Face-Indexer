# Dance-Face indexer

Finds the faces in a photo library and stores them in a PostgreSQL database,
so a web server can later match them to a selfie ("show me every photo I am in").

This repository is the indexer of Dance-Face, a self-hosted
photo search for a dance community. It runs on a Mac with Apple Silicon, where
the face model uses the Neural Engine. The web server is not part of this
repository.

## How it fits

```
 Mac (this repository)                         Server (not in this repository)
 ┌──────────────────────────────┐              ┌─────────────────────────────┐
 │ photo library on disk        │              │ web app: selfie -> matches   │
 │   │                          │  SQL over    │                              │
 │   ▼                          │  SSH tunnel  │  PostgreSQL + pgvector       │
 │ dance-face-indexer index ────┼─────────────►│   photos, faces (512-d       │
 │   register -> detect -> store│              │   embeddings), detection cache│
 └──────────────────────────────┘              └─────────────────────────────┘
```

Indexing a photo:

1. **Register**: add a `photos` row (status *pending*) with photographer and capture date from EXIF/IPTC/XMP.
2. **Detect**: find faces with InsightFace *antelopev2* (SCRFD detector + ArcFace recogniser), and
   compute a 512-number embedding and a sharpness score per face. Detections are cached per file
   (SHA-256) and model version, so a re-index skips the slow detector.
3. **Store**: update the photo's `faces` rows in place, so face ids, and the human decisions
   that point at them ("this is me", "this is not me"), survive a re-index.

## Quick start (local demo)

Needs:

- **Python 3.11** exactly: the face libraries are pinned to the versions the server
  runs, so both compute the same embeddings. uv installs it when it is missing.
- **[uv](https://docs.astral.sh/uv/)** for the Python environment.
- **Docker** for the demo database.
- A Mac with Apple Silicon to run the face model on the Neural Engine. Other machines
  run it on the CPU, which is slower.

```bash
uv sync                                   # install
docker compose up -d                      # PostgreSQL + pgvector on localhost:5544
cp ~/some/photos/*.jpg demo/photos/       # optional: one sample photo is already there

export DANCE_FACE_DB_PASSWORD=demo
uv run dance-face-indexer --config demo/indexer.toml index
```

The first run downloads the antelopev2 model (~350 MB) to `~/.insightface`.

## Browse the results

```bash
uv run dance-face-indexer --config demo/indexer.toml browse
```

This opens <http://127.0.0.1:8765/> in your browser: a contact sheet of every
photo in the database, with the faces the indexer found drawn as red boxes.

- **Filter** by clicking a count in the header (indexed, pending, failed),
  by photographer, or by typing part of a file or folder name.
- **Open a photo** to see it large, with each face cropped out beside it:
  its sharpness, box size, and what people decided about it (blue box:
  someone confirmed "this is me"; dashed: "not me"). Failed photos show why.
- **Keys**: `←` `→` previous and next photo, `B` hides the boxes, `Esc` closes.

The page only reads: it changes nothing in the database. It listens on
127.0.0.1 only, so no other machine can see the photos; `--port` picks
another port and `--no-open` skips opening the browser. You can keep it open
while `index` runs: reload to see the newly indexed photos. Stop it with Ctrl-C.

Prefer SQL? The demo database is also open to `psql`:

```bash
docker compose exec db psql -U photouser -d photodb \
  -c "SELECT filepath, indexed, face_count, photographer FROM photos"
```

## Commands

| Command | What it does |
|---|---|
| `index [FOLDER ...]` | Register new photos, then detect faces in every pending photo. Folders default to the whole library. |
| `index --retry-failed` | Also retry photos that failed before. |
| `index --reindex` | Index every photo again (fast: cached detections are reused). |
| `index --register-only` | Register new photos, detect nothing. |
| `prune [--yes]` | Remove rows whose file is gone, and duplicate rows. Never removes a photo with a human decision on one of its faces. |
| `backfill [--retry-unknown] [--force]` | Re-read photographer and capture date for photos that miss them. |
| `browse [--port N] [--no-open]` | Look at the stored photos and face boxes in a web browser (read-only). |
| `stats FOLDER` | Photographer report for a folder, straight from the files (no database). |

Every command except `stats` reads `--config FILE` (default `./indexer.toml`).

## Configuration

Copy [indexer.example.toml](indexer.example.toml) to `indexer.toml`. It lists
every setting with its default; all are optional except `[library] root`.
The database password is never in the file: set `DANCE_FACE_DB_PASSWORD`.

Values that must stay equal to the server's (model name, detection size,
status codes) are not settings: they are constants in
[contract.py](src/dance_face_indexer/contract.py).

## Code map

Each module does one thing. To read them in order, see the
[reading guide](#reading-guide-for-contributors) below.

| Module | Responsibility |
|---|---|
| `cli.py` | Command line; wires the steps together |
| `config.py` | Settings from the TOML file |
| `contract.py` | Values shared with the server |
| `library.py` | Finding photo files; local path ⇄ server path |
| `metadata.py` | Photographer and capture date from EXIF/IPTC/XMP |
| `registration.py` | Step 1: add new photos to the database |
| `face_model.py` | Loading the model (CoreML); decoding photos upright |
| `detection.py` | Step 2: detect and embed faces, with the detection cache |
| `faces.py` | Step 3: update face rows in place, keeping ids |
| `indexing.py` | Worker threads and batches that run steps 2 and 3 |
| `prune.py`, `backfill.py`, `stats.py` | Maintenance commands |
| `browse.py`, `browse.html` | Local read-only web page over the database |
| `db.py`, `progress.py`, `errors.py` | Database connection; progress line; the error shown without a traceback |

The database tables are in [db/schema.sql](db/schema.sql) (the part of the
server's schema this indexer uses).

## Reading guide for contributors

The package is about 1,600 lines of Python, much of it docstrings. Read it in
this order, which follows one photo through the indexer.

1. **[db/schema.sql](db/schema.sql)**: the tables, and which ones the server
   writes. Everything else reads or writes these.
2. **[contract.py](src/dance_face_indexer/contract.py)**: the values the
   server depends on. These are not settings: changing one means changing the
   server too.
3. **`run_index` in [cli.py](src/dance_face_indexer/cli.py)**: the whole
   `index` command in fifteen lines: reset, register, find pending, index.
4. **[library.py](src/dance_face_indexer/library.py)**: why every path has a
   local name and a server name, and why the database holds the server name.
5. **[registration.py](src/dance_face_indexer/registration.py)**: step 1, short.
6. **[detection.py](src/dance_face_indexer/detection.py)**: step 2. The module
   docstring shows the cold and warm paths through the detection cache.
7. **[faces.py](src/dance_face_indexer/faces.py)**: step 3, and the most
   important rule in the repository: face ids survive a re-index, so human
   decisions are never lost.
8. **[indexing.py](src/dance_face_indexer/indexing.py)**: worker threads,
   batches, and what happens when a photo or a whole batch fails.


The tests double as a specification: their names state the rules. For the
core, read [test_reconcile.py](tests/db/test_reconcile.py),
[test_detection_cache.py](tests/db/test_detection_cache.py) and
[test_indexing.py](tests/db/test_indexing.py).

Rules that are easy to break:

- **Never rebuild a photo's faces by deleting them.** Pins and "not me" flags
  are deleted along with their face. Use `reconcile_faces`;
  [test_face_pairing.py](tests/unit/test_face_pairing.py) fails on the pattern.
- **A change in `contract.py` needs the same change on the server**, and a
  full re-index. The tests pin these values so a change is never accidental.
- **The database stores server paths.** Translate with `PhotoLibrary`, never by
  hand.
- **The password only comes from `DANCE_FACE_DB_PASSWORD`.** The config
  loader refuses a password in the file.

Before you open a pull request, run `./run_tests.sh` and enable the secret
check once with `git config core.hooksPath scripts/git-hooks`.

## Checks and tests

```bash
./run_tests.sh             # every check below; stops at the first failure
./run_tests.sh --no-model  # the same, without the tests that run the real face model (faster)
./run_tests.sh -k prune    # only matching tests (extra arguments go to pytest)
```

| Check | Tool | Fails when |
|---|---|---|
| Dependencies | `uv lock --check` | `uv.lock` does not match `pyproject.toml` |
| Lint | ruff, with the Bandit security rules; `ruff format` | style, bug or security finding, or unformatted code |
| Secrets | gitleaks, files and full git history | a password, key or token is found |
| Audit | pip-audit, every locked package | a pinned version has a known vulnerability |
| Tests | pytest with coverage | a test fails, or coverage drops below 95% |

The database tests run against their own `photodb_test` database in the
Docker container (started by the script); without Docker they are skipped.
Most tests use generated images and a fake face model, so they run in
seconds. The tests in `tests/model` check the real model on a public-domain
photo that ships with scikit-image: the face is found where expected, and the
detection cache gives the same embeddings as a fresh detection. Their first run
downloads the model (~350 MB); `--no-model` skips them. CI ([checks.yml](.github/workflows/checks.yml))
runs the same script on every push and weekly.

## Maintainer and help

Maintained by Levi Baruch ([@levibaruch](https://github.com/levibaruch)). For a
question or a bug, open an issue in this repository.

## License

[MIT](LICENSE). The sample photo in `demo/photos/` is a still from the TV series
*Friends* and is not covered by this license.
