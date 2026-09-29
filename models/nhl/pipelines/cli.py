"""The `nhl` command-line interface."""

from contextlib import closing
from pathlib import Path
from typing import Annotated

import typer

from core.config import PROJECT_ROOT, Config, load_config, model_version
from core.data import db

DEFAULT_CONFIG = PROJECT_ROOT / "config" / "nhl.yaml"

app = typer.Typer(no_args_is_help=True, add_completion=False)


@app.callback()
def main(
    ctx: typer.Context,
    config: Annotated[
        Path,
        typer.Option("--config", "-c", exists=True, dir_okay=False, help="Model config file."),
    ] = DEFAULT_CONFIG,
) -> None:
    """NHL game and season projections, market edges and CLV tracking."""
    ctx.obj = load_config(config)


@app.command()
def migrate(ctx: typer.Context) -> None:
    """Create the database, or apply any pending migrations to it."""
    config: Config = ctx.obj
    path = config.path("paths.db")
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(db.connect(path)) as conn:
        applied = db.migrate(conn)
    for migration in applied:
        typer.echo(f"applied {migration.filename}")
    typer.echo(f"database up to date: {path}")


@app.command("model-version")
def show_model_version(ctx: typer.Context) -> None:
    """Print the model_version stamped on predictions: git short hash + config digest."""
    typer.echo(model_version(ctx.obj))
