"""CTR объявления по train без смещения позиции.

В train порядок продовый, и сырой CTR объявления (it_ctr в v2) в основном говорит, как высоко его ставит прод.
В val / test порядок случайный. Оценка «привлекательности»: клики / ожидаемые клики при его позициях,
ожидание = CTR позиции по всему train. Смотрим один и в добавку к r20 на val, отдельно по покрытию.
uv run python scripts/check_debiased_ctr.py --train-files 512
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


@click.command()
@click.option("--train-files", type=int, default=512)
@click.option("--a", type=float, default=2.0, help="Сглаживание в ожидаемых кликах.")
def main(train_files: int, a: float):
    files = impression_files("train")[:train_files]
    lf = pl.scan_parquet(files).select("item_id", "pos", "target").explode(["item_id", "pos", "target"])
    pos_ctr = lf.group_by("pos").agg(pl.col("target").cast(pl.Float64).mean().alias("p")).collect(streaming=True)
    logger.info(
        "CTR по позициям: "
        + ", ".join(f"{r['pos']}: {r['p']:.4f}" for r in pos_ctr.sort("pos").head(8).iter_rows(named=True))
    )
    items = (
        lf.join(pos_ctr.lazy(), on="pos")
        .group_by("item_id")
        .agg(
            pl.col("target").cast(pl.Float64).sum().alias("clk"),
            pl.col("p").sum().alias("exp"),
            pl.len().alias("n"),
            pl.col("target").cast(pl.Float64).mean().alias("raw"),
        )
        .collect(streaming=True)
    )
    logger.info(f"объявлений в train: {len(items):,}")
    items = items.with_columns(
        ((pl.col("clk") + a) / (pl.col("exp") + a)).log().alias("deb"),
        ((pl.col("clk") + 1) / (pl.col("n") + 1 / 0.05)).log().alias("rawc"),
    )

    va = pl.read_parquet(impression_files("val"), columns=["feed_id", "item_id", "target"]).sort("feed_id")
    rows = va.explode(["item_id", "target"]).with_columns(
        pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32)
    )
    rows = rows.join(items.select(pl.col("item_id").cast(pl.Int32), "deb", "rawc", "n"), on="item_id", how="left")
    fid, tgt = rows["feed_id"].to_numpy(), rows["target"].to_numpy()
    logger.info(f"покрытие кандидатов val: {rows['n'].is_not_null().mean():.3f}")
    cfg = next(
        json.loads(s)["config"]
        for s in Path("reports/experiments.jsonl").read_text().splitlines()
        if json.loads(s)["name"] == BASE
    )
    s = blend_scores(rows.select("feed_id", "item_id"), cfg["members"], cfg["weights"])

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
    jitter = 1e-9 * np.random.default_rng(0).random(len(fid))
    for col in ["deb", "rawc"]:
        x = rows[col].fill_null(0.0).to_numpy()  # холодные — нейтрально (0 = средний лифт для deb)
        if col == "rawc":
            x = rows[col].fill_null(rows[col].mean()).to_numpy()
        zx = z(x)
        res = [f"{w}: {ndcg_per_feed(fid, tgt, zs + w * zx).mean():.5f}" for w in [0.02, 0.05, 0.1, 0.2]]
        logger.info(f"{col}: один {ndcg_per_feed(fid, tgt, x + jitter).mean():.5f}; r20 + " + ", ".join(res))


if __name__ == "__main__":
    main()
