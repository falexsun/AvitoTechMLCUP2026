"""Проверить сабмит перед отправкой на лидерборд.

uv run python scripts/validate_submission.py outputs/submissions/<name>.parquet
"""

from pathlib import Path

import click
import polars as pl

from avito_cup.submission import validate_submission


@click.command()
@click.argument("path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
def main(path: Path):
    sub = pl.read_parquet(path)
    validate_submission(sub)
    click.echo(f"OK: {path} — {len(sub):,} rows, {sub['feed_id'].n_unique():,} feeds, dtypes={dict(sub.schema)}")


if __name__ == "__main__":
    main()
