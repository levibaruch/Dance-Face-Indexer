#!/usr/bin/env bash
# Every check this repository has, in one go. Stops at the first failure.
#
#   ./run_tests.sh             all checks
#   ./run_tests.sh --no-model  all checks, without the slow tests that run the real face model
#   ./run_tests.sh -k prune    only tests matching "prune" (extra arguments go to pytest;
#                              the coverage minimum is then not enforced)
#
# Checks:
#   1. dependencies  uv.lock matches pyproject.toml; install exactly the lockfile
#   2. lint          ruff, including the "S" security rules (ruff.toml), and ruff format
#   3. secrets       gitleaks: no passwords, keys or tokens in the files or git history
#   4. audit         pip-audit: no installed package version has a known vulnerability
#   5. tests         pytest with coverage; fails below the minimum in pyproject.toml
#
# The database tests need the PostgreSQL from docker-compose.yml. It is started
# here when Docker runs; without Docker those tests are skipped. A full run then
# still fails: the code only they cover drops coverage below the minimum.
set -euo pipefail
cd "$(dirname "$0")"

GITLEAKS_IMAGE="zricethezav/gitleaks:v8.24.0@sha256:2bcceac45179b3a91bff11a824d0fb952585b429e54fc928728b1d4d5c3e5176"

step() { printf '\n== %s\n' "$1"; }

docker_running() { command -v docker >/dev/null && docker info >/dev/null 2>&1; }

# A local gitleaks when installed, otherwise the pinned Docker image (as in CI).
run_gitleaks() {
  if command -v gitleaks >/dev/null; then
    gitleaks "$@"
  else
    docker run --rm -v "$PWD:/repo" -w /repo --entrypoint sh "$GITLEAKS_IMAGE" \
      -c 'git config --global --add safe.directory /repo && gitleaks "$@"' gitleaks "$@"
  fi
}

if ! command -v uv >/dev/null; then
  echo "uv is not installed: https://docs.astral.sh/uv/" >&2
  exit 1
fi

step "1/5 dependencies"
uv lock --check
uv sync --frozen --quiet

step "2/5 lint"
uv run ruff check .
uv run ruff format --check .

step "3/5 secrets"
if command -v gitleaks >/dev/null || docker_running; then
  run_gitleaks dir . --redact --no-banner --verbose
  if git rev-parse HEAD >/dev/null 2>&1; then
    run_gitleaks git . --redact --no-banner --verbose  # every commit: a deleted secret stays in history
  fi
else
  echo "gitleaks not installed and Docker not running: secret scan skipped (brew install gitleaks)."
fi

step "4/5 audit"
requirements="$(mktemp)"
trap 'rm -f "$requirements"' EXIT
uv export --frozen --no-emit-project --quiet -o "$requirements"  # exact versions with hashes
uvx pip-audit==2.10.1 --progress-spinner off --disable-pip --require-hashes -r "$requirements"

step "5/5 tests"
if docker_running; then
  docker compose up -d --wait db
else
  echo "Docker is not running: database tests will be skipped."
fi
if [ $# -eq 0 ] || [ "$*" = "--no-model" ]; then
  uv run pytest --cov "$@"
else
  uv run pytest "$@"
fi
