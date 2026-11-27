"""Сабмит со смесью веток у участников r20: 0.5 · z(дообученная на val) + 0.5 · z(только train), как у hivaze.

У hivaze эта смесь дала на Public +0.0005 против любой одной ветки (на val её не измерить: дообученная ветка видела val).
Сейчас r20 берёт у каждого участника только test_scores_ft.parquet. Здесь:
  r20_ft = Σ w · z(test_scores_ft), r20_tr = Σ w · z(test_scores) по весам r20,
  r20mix = 0.5 · z(r20_ft) + 0.5 · z(r20_tr),
  итог  = (1 − a) · z(r20mix) + a · z(X), X — финал (по умолчанию d192 на train + val, как в лучшем сабмите 0.38447).
Пишет outputs/submissions/<name>.parquet; печатает корреляции, чтобы видеть, насколько ветки различаются.
uv run python scripts/branch_mix.py --x outputs/models/20261124-0805_fa_nn_final4_d192_trval32 --name ab_r20mix_d192_w20
"""

import json
from pathlib import Path

import click
import numpy as np
import polars as pl
from loguru import logger

BASE = "blend_r20_full_ft"


def zcol(path: str | Path, name: str) -> pl.DataFrame:
    x = pl.col("score")
    return (
        pl.read_parquet(path, columns=["feed_id", "item_id", "score"])
        .unique(["feed_id", "item_id"])
        .select(
            pl.col("feed_id").cast(pl.Int32),
            pl.col("item_id").cast(pl.Int32),
            ((x - x.mean().over("feed_id")) / (x.std().over("feed_id") + 1e-6)).fill_nan(0).alias(name),
        )
    )


def zin(col: str) -> pl.Expr:
    x = pl.col(col)
    return ((x - x.mean().over("feed_id")) / (x.std().over("feed_id") + 1e-6)).fill_nan(0).alias(col)


def corr(t: pl.DataFrame, a: str, b: str) -> float:
    return float(np.corrcoef(t[a].to_numpy(), t[b].to_numpy())[0, 1])


def r20_cfg() -> dict:
    return next(
        json.loads(s)["config"]
        for s in Path("reports/experiments.jsonl").read_text().splitlines()
        if json.loads(s)["name"] == BASE
    )


def r20mix(ft_share: float = 0.5) -> pl.DataFrame:
    """test: feed_id, item_id, r20_ft, r20_tr, ref и r20mix = z(ft_share · z(r20_ft) + (1 − ft_share) · z(r20_tr))."""
    cfg = r20_cfg()
    ref = zcol(f"outputs/submissions/{BASE}.parquet", "ref")
    t = ref.select("feed_id", "item_id")
    for branch in ("ft", "tr"):
        acc = None
        for m, w in cfg["weights"].items():
            if w <= 0:
                continue
            ft_path = Path(cfg["members"][m][1])
            path = ft_path if branch == "ft" else ft_path.with_name("test_scores.parquet")
            col = t.select("feed_id", "item_id").join(zcol(path, "s"), on=["feed_id", "item_id"], how="left")["s"]
            if col.null_count():
                raise ValueError(f"{path}: нет скоров для {col.null_count():,} кандидатов")
            acc = col.to_numpy() * w if acc is None else acc + col.to_numpy() * w
        t = t.with_columns(pl.Series(f"r20_{branch}", acc)).with_columns(zin(f"r20_{branch}"))
    t = t.join(ref, on=["feed_id", "item_id"], how="left")
    return t.with_columns(
        (ft_share * pl.col("r20_ft") + (1 - ft_share) * pl.col("r20_tr")).alias("r20mix")
    ).with_columns(zin("r20mix"))


@click.command()
@click.option("--x", "x_dir", default="outputs/models/20261124-0805_fa_nn_final4_d192_trval32")
@click.option("--x-file", default="test_scores.parquet")
@click.option("--a", type=float, default=0.2)
@click.option("--ft-share", type=float, default=0.5, help="Доля дообученной ветки в r20.")
@click.option("--name", default="ab_r20mix_d192_w20")
def main(x_dir: str, x_file: str, a: float, ft_share: float, name: str):
    t = r20mix(ft_share)
    logger.info(
        f"корр.: пересобранный r20_ft с blend_r20_full_ft {corr(t, 'r20_ft', 'ref'):.5f}, "
        f"ветки ft и train-only {corr(t, 'r20_ft', 'r20_tr'):.4f}"
    )
    t = t.join(zcol(Path(x_dir) / x_file, "x"), on=["feed_id", "item_id"], how="left")
    if t["x"].null_count():
        raise ValueError(f"{x_dir}: не совпали строки test")
    out = Path(f"outputs/submissions/{name}.parquet")
    t.select(
        "feed_id", "item_id", ((1 - a) * pl.col("r20mix") + a * pl.col("x")).cast(pl.Float32).alias("score")
    ).write_parquet(out)
    logger.info(f"корр. r20mix с X {corr(t, 'r20mix', 'x'):.4f}; {len(t):,} строк -> {out}")


if __name__ == "__main__":
    main()
