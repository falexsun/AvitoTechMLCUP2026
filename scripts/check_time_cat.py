"""Время ленты × категория: нейросеть не видит timestamp ленты вообще.

По train: CTR категории в данный час суток (МСК) и день недели относительно её CTR в целом, со сглаживанием.
Скор кандидата — log-лифт его категории во время ленты. Смотрим один и в добавку к r20 на val.
uv run python scripts/check_time_cat.py --train-files 128
"""

import json
import sys
from pathlib import Path

import click
import numpy as np
import polars as pl
from loguru import logger

from avito_cup.data import impression_files
from avito_cup.metrics import ndcg_per_feed

sys.path.insert(0, str(Path(__file__).parent))
from val_testlike import blend_scores  # noqa: E402

BASE = "blend_r20_full_ft"
NC = 256


def explode(split: str, n: int | None) -> pl.DataFrame:
    files = impression_files(split)
    cols = ["feed_id", "timestamp", "item_id", "category_id", "target"]
    return (
        pl.read_parquet(files[:n] if n else files, columns=cols)
        .sort("feed_id")
        .explode(["item_id", "category_id", "target"])
        .with_columns(
            (((pl.col("timestamp") + 3 * 3600) // 3600) % 24).alias("hour"),
            (((pl.col("timestamp") + 3 * 3600) // 86400 + 3) % 7).alias("dow"),  # 0 — понедельник
            (pl.col("category_id").cast(pl.Int64) + 128).alias("c"),
        )
    )


def lift(tr: pl.DataFrame, key: str, k: int, a: float = 200.0) -> np.ndarray:
    c, g, t = tr["c"].to_numpy(), tr[key].to_numpy().astype(np.int64), tr["target"].to_numpy().astype(np.float64)
    clk = np.zeros((k, NC)), np.zeros((k, NC))
    np.add.at(clk[0], (g, c), t)
    np.add.at(clk[1], (g, c), 1.0)
    base = clk[0].sum(0) / np.maximum(clk[1].sum(0), 1)
    ctr = (clk[0] + a * base) / (clk[1] + a)
    return np.log(np.maximum(ctr, 1e-6) / np.maximum(base, 1e-6))


@click.command()
@click.option("--train-files", type=int, default=128)
def main(train_files: int):
    tr = explode("train", train_files)
    lh, ld = lift(tr, "hour", 24), lift(tr, "dow", 7)
    logger.info(f"train {tr['feed_id'].n_unique():,} лент; разброс лифта час: {lh.std():.3f}, день: {ld.std():.3f}")
    va = explode("val", None)
    fid, tgt = va["feed_id"].to_numpy(), va["target"].to_numpy()
    c, h, d = va["c"].to_numpy(), va["hour"].to_numpy(), va["dow"].to_numpy()
    cfg = next(
        json.loads(s)["config"]
        for s in Path("reports/experiments.jsonl").read_text().splitlines()
        if json.loads(s)["name"] == BASE
    )
    s = blend_scores(
        va.select(pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32)), cfg["members"], cfg["weights"]
    )

    def z(x):
        return (
            pl.DataFrame({"f": fid, "x": x})
            .select(((pl.col("x") - pl.col("x").mean().over("f")) / (pl.col("x").std().over("f") + 1e-6)).fill_nan(0))[
                "x"
            ]
            .to_numpy()
        )

    zs = z(s)
    logger.info(f"r20: {ndcg_per_feed(fid, tgt, zs).mean():.5f}")
    for name, x in [("час × категория", lh[h, c]), ("день × категория", ld[d, c]), ("оба", lh[h, c] + ld[d, c])]:
        zx = z(x)
        res = [f"{w}: {ndcg_per_feed(fid, tgt, zs + w * zx).mean():.5f}" for w in [0.02, 0.05, 0.1, 0.2]]
        logger.info(
            f"{name}: один {ndcg_per_feed(fid, tgt, x + 1e-9 * np.random.default_rng(0).random(len(x))).mean():.5f}; r20 + "
            + ", ".join(res)
        )


if __name__ == "__main__":
    main()
