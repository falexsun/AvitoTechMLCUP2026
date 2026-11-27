"""Парное сравнение моделей на val по лентам: Δ NDCG = B − A, ± стандартная ошибка, z; по группам лент.

Шум между сидами одной настройки на e12 — до 0.0024 (0.3872–0.3896), поэтому разницу видно только парой по лентам.
Аргументы — папки моделей (val_scores.parquet) или пути к parquet со скорами (feed_id, item_id, score).
Первый — эталон A, остальные сравниваются с ним.
uv run python scripts/compare_val.py outputs/models/<эталон> outputs/models/<модель1> outputs/models/<модель2>
"""

from pathlib import Path

import click
import numpy as np
import polars as pl
from loguru import logger

from avito_cup.data import impression_files
from avito_cup.metrics import ndcg_per_feed


def scores(spec: str, keys: pl.DataFrame) -> np.ndarray:
    p = Path(spec)
    p = p / "val_scores.parquet" if p.is_dir() else p
    s = pl.read_parquet(p, columns=["feed_id", "item_id", "score"]).unique(["feed_id", "item_id"])
    s = s.with_columns(pl.col("feed_id").cast(pl.Int64), pl.col("item_id").cast(pl.Int64))
    col = keys.join(s, on=["feed_id", "item_id"], how="left")["score"]
    if col.null_count():
        raise ValueError(f"{spec}: нет скоров для {col.null_count():,} кандидатов val")
    return col.to_numpy()


@click.command()
@click.argument("models", nargs=-1, required=True)
def main(models: tuple[str, ...]):
    val = (
        pl.read_parquet(impression_files("val"), columns=["feed_id", "item_id", "target"])
        .explode(["item_id", "target"])
        .with_columns(pl.col("feed_id").cast(pl.Int64), pl.col("item_id").cast(pl.Int64))
        .sort("feed_id", maintain_order=True)
    )
    keys, fid, tgt = val.select("feed_id", "item_id"), val["feed_id"].to_numpy(), val["target"].to_numpy()
    m = val.group_by("feed_id", maintain_order=True).len()["len"].to_numpy()
    groups = {"M < 50": m < 50, "M ≥ 50": m >= 50}
    jit = 1e-9 * np.random.default_rng(0).random(len(fid))  # ничьи — в случайном, но одинаковом порядке
    base = ndcg_per_feed(fid, tgt, scores(models[0], keys) + jit)
    logger.info(f"A = {Path(models[0]).name}: {base.mean():.5f} ({len(base):,} лент)")
    for spec in models[1:]:
        n = ndcg_per_feed(fid, tgt, scores(spec, keys) + jit)
        d = n - base
        se = d.std(ddof=1) / np.sqrt(len(d))
        parts = []
        for g, mask in groups.items():
            dg = d[mask]
            parts.append(f"{g}: {dg.mean():+.5f} ± {dg.std(ddof=1) / np.sqrt(len(dg)):.5f}")
        logger.info(
            f"{Path(spec).name}: {n.mean():.5f}, Δ {d.mean():+.5f} ± {se:.5f} (z {d.mean() / se:+.2f}); "
            + "; ".join(parts)
        )


if __name__ == "__main__":
    main()
