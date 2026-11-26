"""Экран признака без обучения (протокол ТЗ reports/spec_hivaze_features.md, п. 1): на val — NDCG одной колонки
(лучший знак) и прибавка к ансамблю r20 по z-оценке внутри ленты: z(r20) + a · z(признак), a по сетке обоих знаков.

uv run python scripts/screen_feature.py --table histcnt/v1 --base outputs/teachers/r20_s1_val.parquet
"""

import json

import click
import numpy as np
import polars as pl
from loguru import logger

from avito_cup.data import impression_files
from avito_cup.metrics import ndcg_per_feed
from avito_cup.paths import CACHE_DIR, ROOT

GRID = (0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3)


def zscore(col: str) -> pl.Expr:
    x = pl.col(col).cast(pl.Float64)
    return ((x - x.mean().over("feed_id")) / (x.std().over("feed_id") + 1e-6)).fill_nan(0).fill_null(0)


@click.command()
@click.option("--table", required=True, help="CACHE_DIR/<table>/val.parquet")
@click.option(
    "--base", default="outputs/teachers/r20_s1_val.parquet", help="Скоры r20 на val (feed_id, item_id, score)."
)
@click.option("--cols", default=None, help="Колонки через запятую (по умолчанию все).")
def main(table, base, cols):
    val = pl.read_parquet(impression_files("val"), columns=["feed_id", "item_id", "target"]).explode(
        "item_id", "target"
    )
    feats = pl.read_parquet(CACHE_DIR / table / "val.parquet").unique(["feed_id", "item_id"])
    names = cols.split(",") if cols else [c for c in feats.columns if c not in ("feed_id", "item_id")]
    b = pl.read_parquet(ROOT / base if not base.startswith("/") else base, columns=["feed_id", "item_id", "score"])
    b = b.unique(["feed_id", "item_id"]).with_columns(pl.col("feed_id", "item_id").cast(pl.Int32))
    df = (
        val.with_columns(pl.col("feed_id", "item_id").cast(pl.Int32))
        .join(b, on=["feed_id", "item_id"], how="left")
        .join(feats.with_columns(pl.col("feed_id", "item_id").cast(pl.Int32)), on=["feed_id", "item_id"], how="left")
        .sort("feed_id")
        .with_columns(zscore("score").alias("z_base"), *[zscore(n).alias(f"z_{n}") for n in names])
    )
    fid, tgt = df["feed_id"].to_numpy(), df["target"].to_numpy()
    zb = df["z_base"].to_numpy()
    noise = np.random.default_rng(0).random(len(df)) * 1e-6
    ref = float(ndcg_per_feed(fid, tgt, zb).mean())
    logger.info(f"база r20 на val: {ref:.5f}")
    res = {"base": round(ref, 5)}
    for n in names:
        x = df[n].fill_null(0).fill_nan(0).to_numpy()
        alone = max(float(ndcg_per_feed(fid, tgt, s * x + noise).mean()) for s in (1, -1))
        zx = df[f"z_{n}"].to_numpy()
        best, best_a, per_feed_best = ref, 0.0, None
        for a in (*GRID, *(-g for g in GRID)):
            nd = ndcg_per_feed(fid, tgt, zb + a * zx)
            if nd.mean() > best:
                best, best_a, per_feed_best = float(nd.mean()), a, nd
        se = 0.0
        if per_feed_best is not None:  # SE парной разницы по лентам
            d = per_feed_best - ndcg_per_feed(fid, tgt, zb)
            se = float(d.std() / np.sqrt(len(d)))
        res[n] = {"alone": round(alone, 4), "blend_gain": round(best - ref, 5), "a": best_a, "se": round(se, 5)}
        logger.info(f"{n}: один {alone:.4f}; к r20 {best - ref:+.5f} ± {se:.5f} при a={best_a}")
    out = CACHE_DIR / table / "screen.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    logger.info(f"-> {out}")


if __name__ == "__main__":
    main()
