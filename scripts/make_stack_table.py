"""Скоры нейросети -> таблица признаков для CatBoost (stacking): data/processed/<name>/<split>/scores.parquet.

uv run python scripts/make_stack_table.py --model-dir outputs/models/<nn_half> --name nn_stack

Модель должна быть обучена с --half complement --score-train --predict: тогда скоры для train посчитаны
на файлах, которых нейросеть не видела. Признаки — ранг и z-оценка внутри ленты (логиты плывут между сплитами).
"""

from pathlib import Path

import click
import polars as pl

from avito_cup.paths import CACHE_DIR

STACK_FEATURES = ["nn_rank", "nn_z"]


@click.command()
@click.option("--model-dir", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--name", default="nn_stack")
def main(model_dir: Path, name: str):
    for split in ("train", "val", "test"):
        s = pl.read_parquet(model_dir / f"{split}_scores.parquet")
        x = pl.col("score")
        s = s.select(
            "feed_id",
            "item_id",
            nn_rank=(x.rank("average").over("feed_id") / pl.len().over("feed_id")).cast(pl.Float32),
            nn_z=((x - x.mean().over("feed_id")) / (x.std().over("feed_id") + 1e-6))
            .fill_nan(0)
            .fill_null(0)
            .cast(pl.Float32),
        ).unique(["feed_id", "item_id"])
        out = CACHE_DIR / name / split
        out.mkdir(parents=True, exist_ok=True)
        s.write_parquet(out / "scores.parquet")
        print(split, len(s))


if __name__ == "__main__":
    main()
