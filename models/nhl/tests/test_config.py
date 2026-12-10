import subprocess
from pathlib import Path

import pytest

import core.config as config_module
from core.config import PROJECT_ROOT, ConfigError, git_short_hash, load_config, model_version, pins_code

DEFAULT_CONFIG = PROJECT_ROOT / "config" / "nhl.yaml"


def write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_default_config_meets_hard_spec_requirements() -> None:
    config = load_config(DEFAULT_CONFIG)
    assert config["season_sim.n_sims"] >= 10_000  # "at least 10,000 seasons"
    assert config["score_model.max_goals"] == 10  # "0-10 goals each"
    assert config["ingest.game_types"] == [2, 3]  # regular season and playoffs only
    assert config["goalie.gsax_prior_shots"] == 1500  # "shrinkage equivalent to about 1,500 shots"
    assert config["backtest.ece_target"] == 0.03  # "ECE < 0.03"
    assert all(config[f"{part}.enabled"] for part in ("goalie", "situational", "calibration"))


def test_digest_ignores_comments_layout_and_key_order(tmp_path: Path) -> None:
    a = load_config(write(tmp_path / "a.yaml", "x: 1\ny: {a: 1, b: 2}\n"))
    b = load_config(write(tmp_path / "b.yaml", "# note\ny:\n  b: 2\n  a: 1\nx: 1\n"))
    assert a.digest == b.digest


def test_digest_changes_with_any_value(tmp_path: Path) -> None:
    a = load_config(write(tmp_path / "a.yaml", "y: {a: 1}\n"))
    b = load_config(write(tmp_path / "b.yaml", "y: {a: 2}\n"))
    assert a.digest != b.digest


def test_override_returns_a_changed_copy_with_a_new_digest() -> None:
    config = load_config(DEFAULT_CONFIG)
    changed = config.override({"ratings.xg_weight": 0.0})
    assert changed["ratings.xg_weight"] == 0.0
    assert config["ratings.xg_weight"] == 0.6  # the original is untouched
    assert changed["ratings.half_life_games"] == config["ratings.half_life_games"]
    assert changed.digest != config.digest
    assert config.override({}).digest == config.digest


def test_override_rejects_unknown_keys() -> None:
    with pytest.raises(KeyError, match="ratings.no_such_key"):
        load_config(DEFAULT_CONFIG).override({"ratings.no_such_key": 1})


def test_missing_key_is_an_error() -> None:
    with pytest.raises(KeyError, match="ratings.no_such_key"):
        load_config(DEFAULT_CONFIG)["ratings.no_such_key"]


def test_config_must_be_a_mapping(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        load_config(write(tmp_path / "list.yaml", "- 1\n- 2\n"))


def test_relative_paths_resolve_against_project_root(tmp_path: Path) -> None:
    absolute = tmp_path / "abs.sqlite"
    config = load_config(write(tmp_path / "c.yaml", f"paths: {{rel: data/x.sqlite, abs: '{absolute}'}}\n"))
    assert config.path("paths.rel") == PROJECT_ROOT / "data" / "x.sqlite"
    assert config.path("paths.abs") == absolute


def test_git_short_hash_follows_only_the_models_own_folder(tmp_path: Path) -> None:
    def git(*args: str) -> None:
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=tmp_path, check=True,
                       capture_output=True)

    model = tmp_path / "models" / "nhl"
    model.mkdir(parents=True)
    git("init", "-q")
    (model / "code.py").write_text("a = 1", encoding="utf-8")
    git("add", "."), git("commit", "-q", "-m", "the model")
    first = git_short_hash(model)
    (tmp_path / "site.json").write_text("{}", encoding="utf-8")  # a commit elsewhere in the monorepo
    git("add", "."), git("commit", "-q", "-m", "site data")
    assert git_short_hash(model) == first
    (tmp_path / "site.json").write_text("[]", encoding="utf-8")  # uncommitted, but not the model's
    assert git_short_hash(model) == first
    (model / "code.py").write_text("a = 2", encoding="utf-8")
    assert git_short_hash(model) == first + "-dirty"
    git("add", "."), git("commit", "-q", "-m", "the model changes")
    assert git_short_hash(model) not in (first, first + "-dirty")


def test_git_short_hash_outside_a_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    assert git_short_hash(tmp_path) == "nogit"


def test_model_version_is_git_hash_plus_config_digest(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config_module, "git_short_hash", lambda: "abc1234")
    config = load_config(DEFAULT_CONFIG)
    assert model_version(config) == f"abc1234+{config.digest}"


@pytest.mark.parametrize(
    ("version", "pinned"),
    [("abc1234+cafe0000", True), ("abc1234-dirty+cafe0000", False), ("nogit+cafe0000", False)],
)
def test_only_a_clean_commit_pins_the_code(version: str, pinned: bool) -> None:
    assert pins_code(version) is pinned
