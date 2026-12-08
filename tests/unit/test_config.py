"""Settings come from a TOML file with defaults; the password only from the environment."""

from pathlib import Path

import pytest

from dance_face_indexer.config import PASSWORD_ENV_VAR, ConfigError, Settings, load_settings

REPO = Path(__file__).parents[2]


def write(tmp_path, text: str) -> Path:
    path = tmp_path / "indexer.toml"
    path.write_text(text)
    return path


def test_defaults_without_a_config_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(PASSWORD_ENV_VAR, raising=False)
    assert load_settings() == Settings()


def test_file_overrides_defaults_and_password_comes_from_env(tmp_path, monkeypatch):
    monkeypatch.setenv(PASSWORD_ENV_VAR, "secret")
    settings = load_settings(write(tmp_path, "[database]\nport = 6000\n[indexing]\nworkers = 3\n"))
    assert settings.database.port == 6000
    assert settings.database.password == "secret"
    assert settings.indexing.workers == 3
    assert settings.indexing.commit_batch == Settings().indexing.commit_batch


def test_relative_library_root_is_relative_to_the_config_file(tmp_path):
    settings = load_settings(write(tmp_path, '[library]\nroot = "photos"\n'))
    assert settings.library.root == tmp_path / "photos"


def test_password_in_the_file_is_refused(tmp_path):
    with pytest.raises(ConfigError, match="password"):
        load_settings(write(tmp_path, '[database]\npassword = "oops"\n'))


@pytest.mark.parametrize(
    "text, message",
    [
        ("[databse]\n", "unknown section"),
        ("[database]\nprot = 1\n", "unknown key"),
        ("[indexing]\nworkers = 0\n", "at least 1"),
        ("[indexing]\nworkers = 'many'\n", "auto"),
        ("[database]\nport = '5433'\n", "must be of type int"),
        ("not toml", "not valid TOML"),
    ],
)
def test_mistakes_are_reported(tmp_path, text, message):
    with pytest.raises(ConfigError, match=message):
        load_settings(write(tmp_path, text))


def test_missing_explicit_file_is_an_error(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_settings(tmp_path / "nope.toml")


@pytest.mark.parametrize("name", ["indexer.example.toml", "demo/indexer.toml"])
def test_shipped_config_files_load(name):
    load_settings(REPO / name)


def test_example_file_shows_the_real_defaults(monkeypatch):
    monkeypatch.delenv(PASSWORD_ENV_VAR, raising=False)
    example = load_settings(REPO / "indexer.example.toml")
    defaults = Settings()
    assert example.database == defaults.database
    assert example.indexing == defaults.indexing
    assert example.library.server_root == defaults.library.server_root
