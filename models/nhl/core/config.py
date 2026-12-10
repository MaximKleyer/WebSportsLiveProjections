"""Model configuration (config/*.yaml) and the model_version stamped on every prediction."""

import copy
import hashlib
import json
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DIGEST_CHARS = 8
DIRTY_SUFFIX = "-dirty"  # marks a git hash taken with uncommitted changes to tracked files
NO_GIT = "nogit"  # stands in for the git hash when there is no repository or no commit


class ConfigError(ValueError):
    """The config file is malformed."""


@dataclass(frozen=True)
class Config:
    """Parsed config, read with dotted keys: ``config["ratings.half_life_games"]``.

    Lookups never fall back to defaults; a missing key is an error.
    """

    values: Mapping[str, Any]
    source: Path

    def __getitem__(self, dotted_key: str) -> Any:
        node: Any = self.values
        for part in dotted_key.split("."):
            if not isinstance(node, Mapping) or part not in node:
                raise KeyError(f"{dotted_key!r} is not set in {self.source}")
            node = node[part]
        return node

    def path(self, dotted_key: str) -> Path:
        """A path setting; relative paths resolve against the project root."""
        path = Path(self[dotted_key])
        return path if path.is_absolute() else PROJECT_ROOT / path

    def override(self, changes: Mapping[str, Any]) -> "Config":
        """A copy with the dotted keys in `changes` replaced. Its digest differs, so does its model_version."""
        values = copy.deepcopy(dict(self.values))
        for dotted_key, value in changes.items():
            self[dotted_key]  # only existing settings can be overridden
            *parents, leaf = dotted_key.split(".")
            node = values
            for part in parents:
                node = node[part]
            node[leaf] = value
        return Config(values=values, source=self.source)

    @property
    def digest(self) -> str:
        """Hash of the parsed values, so comments, layout and key order do not change it."""
        canonical = json.dumps(self.values, sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:DIGEST_CHARS]


def load_config(path: Path) -> Config:
    with path.open(encoding="utf-8") as handle:
        values = yaml.safe_load(handle)
    if not isinstance(values, dict):
        raise ConfigError(f"{path} must contain a YAML mapping")
    return Config(values=values, source=path.resolve())


def git_short_hash(repo: Path = PROJECT_ROOT) -> str:
    """Short hash of the last commit that changed the model's own folder, suffixed '-dirty' if its
    tracked files have uncommitted changes; 'nogit' without such a commit.

    The model lives in a monorepo beside the site: a commit elsewhere (the site's data, another
    model) is not a new version of this one, so it must not change the hash."""
    try:
        head = _git(repo, "log", "-1", "--format=%h", "--", ".")
        changes = _git(repo, "status", "--porcelain", "--untracked-files=no", "--", ".")
    except (OSError, subprocess.CalledProcessError):
        return NO_GIT
    if not head:
        return NO_GIT
    return f"{head}{DIRTY_SUFFIX}" if changes else head


def _git(repo: Path, *args: str) -> str:
    done = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True)
    return done.stdout.strip()


def model_version(config: Config) -> str:
    """'<git short hash>+<config digest>', recorded on every prediction (CLAUDE.md rule 3)."""
    return f"{git_short_hash()}+{config.digest}"


def pins_code(version: str) -> bool:
    """Whether a model_version names one exact state of the code: a commit with nothing uncommitted.

    Predictions stored under any other version may have been made by different code.
    """
    code = version.partition("+")[0]
    return code != NO_GIT and not code.endswith(DIRTY_SUFFIX)
