"""Data versioning: dated snapshots of a model's data, tracked with DVC.

    uv run snapshot nhl          # copy the model's database, version it, push it to the remote

A model's results depend on its data as much as on its code. Git versions the code; the data is
too big for git and changes every day, so DVC versions it instead: the snapshot goes to a remote
store, and git keeps only a small pointer file (data/nhl.dvc) holding the snapshot's hash. A git
commit therefore names one exact version of the data, and `dvc checkout` brings it back.

A snapshot is a consistent copy of the model's SQLite database, taken with SQLite's own backup
(safe while the model is running), plus a small manifest saying what it holds. It lives outside
the model's folder, in data/<model>/ at the repo root, so taking one never touches the model.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
DATA = REPO / "data"


def snapshot_dir(model: str) -> Path:
    return DATA / model


def pointer(model: str) -> Path:
    return DATA / f"{model}.dvc"


def data_version(model: str) -> str | None:
    """The hash of the snapshot git points at (from data/<model>.dvc), or None before the first one."""
    path = pointer(model)
    if not path.exists():
        return None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("- md5:") or line.strip().startswith("md5:"):
            return line.split("md5:")[1].strip()
    return None


def _dvc(*args: str) -> str:
    done = subprocess.run([sys.executable, "-m", "dvc", *args], cwd=REPO, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"dvc {' '.join(args)} failed:\n{done.stdout}{done.stderr}")
    return done.stdout


def _copy_database(source: Path, target: Path) -> None:
    """A consistent copy, even while another process is writing: SQLite's online backup."""
    target.parent.mkdir(parents=True, exist_ok=True)
    target.unlink(missing_ok=True)
    src = sqlite3.connect(f"{source.as_uri()}?mode=ro", uri=True, timeout=60)
    dst = sqlite3.connect(target)
    try:
        src.backup(dst)
    finally:
        dst.close()
        src.close()


def snapshot(model, push: bool = True) -> str:
    """Take a snapshot of `model`'s data, version it with DVC and push it. Returns its hash."""
    folder = snapshot_dir(model.NAME)
    source = model.database_path()
    target = folder / source.name
    _copy_database(source, target)
    manifest = {"model": model.NAME, "taken": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "source": source.name, "bytes": target.stat().st_size, **model.describe_data(target)}
    (folder / "snapshot.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    _dvc("add", str(folder.relative_to(REPO)).replace("\\", "/"))
    if push:
        _dvc("push", str(pointer(model.NAME).relative_to(REPO)).replace("\\", "/"))
    version = data_version(model.NAME)
    print(f"Snapshot of {model.NAME}: {manifest['bytes'] / 1e6:.0f} MB, {manifest.get('games_final', '?')} finished games"
          f" through {manifest.get('through', '?')}; version {version}" + (" (pushed)" if push else ""))
    print(f"Commit {pointer(model.NAME).relative_to(REPO)} to record it.")
    return version


def main() -> None:
    from sports_pipeline.track import MODELS

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", choices=sorted(MODELS))
    parser.add_argument("--no-push", action="store_true", help="version it locally without pushing to the remote")
    args = parser.parse_args()
    snapshot(MODELS[args.model], push=not args.no_push)


if __name__ == "__main__":
    main()
