"""Отдельная модель категории клика (блок из разбора 1-го места весеннего AvitoTech ML Cup 2026).

Строка — (лента, категория, которая есть среди кандидатов); метка — есть ли клик в этой категории. CatBoost YetiRank
внутри ленты по признакам категории: доли в истории (вся, свежие 8 / 32, действия), позиция первого появления,
доля и число кандидатов, остаток состава кандидатов, сходства кандидатов категории с историей, длина ленты и истории.
Скор кандидата на val — z-оценка скора его категории; смотрим один и в добавку к r20.
uv run python scripts/check_cat_model.py --train-files 32
"""

import json
import sys
from pathlib import Path

import click
import numpy as np
import polars as pl
from catboost import CatBoost, Pool
from loguru import logger

from avito_cup.data import impression_files
from avito_cup.metrics import ndcg_per_feed
from avito_cup.paths import CACHE_DIR

sys.path.insert(0, str(Path(__file__).parent))
from val_testlike import blend_scores  # noqa: E402

BASE = "blend_r20_full_ft"
ACT = (1,)  # тип 1 — просмотр, остальные — действия


def cat_rows(split: str, files: list[Path]) -> pl.DataFrame:
    cols = ["feed_id", "category_id", "item_id", "history__category_id", "history__event_type"]
    if split != "test":
        cols.append("target")
    f = pl.read_parquet(files, columns=cols)
    h = (
        f.select("feed_id", pl.col("history__category_id").alias("c"), pl.col("history__event_type").alias("t"))
        .with_columns(pl.int_ranges(0, pl.col("c").list.len()).alias("i"))
        .explode(["c", "t", "i"])
        .drop_nulls("c")
    )
    hn = h.group_by("feed_id").agg(pl.len().alias("hn"), (~pl.col("t").is_in(ACT)).sum().alias("hn_act"))
    hc = h.group_by("feed_id", "c").agg(
        pl.len().alias("h_cnt"),
        (pl.col("i") < 8).sum().alias("h8"),
        (pl.col("i") < 32).sum().alias("h32"),
        (~pl.col("t").is_in(ACT)).sum().alias("h_act"),
        pl.col("i").min().alias("h_first"),
    )
    c = f.select("feed_id", "category_id", *(["target"] if "target" in f.columns else [])).explode(
        ["category_id", *(["target"] if "target" in f.columns else [])]
    )
    m = c.group_by("feed_id").agg(pl.len().alias("M"), pl.col("category_id").n_unique().alias("n_cats"))
    agg = [pl.len().alias("c_cnt")]
    if "target" in c.columns:
        agg.append((pl.col("target").max() > 0).cast(pl.Int8).alias("y"))
    cc = c.group_by("feed_id", "category_id").agg(agg)
    # сходства кандидатов с историей из кэша v1: среднее и максимум по категории
    tab = pl.read_parquet(
        [CACHE_DIR / "v1" / split / p.name for p in files], columns=["feed_id", "item_id", "h_cos_max", "h_prof_cos"]
    )
    cats = f.select("feed_id", "item_id", "category_id").explode(["item_id", "category_id"])
    sims = (
        cats.join(
            tab.select(pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32), "h_cos_max", "h_prof_cos"),
            on=["feed_id", "item_id"],
            how="left",
        )
        .group_by("feed_id", "category_id")
        .agg(
            pl.col("h_cos_max").max().alias("s_max"),
            pl.col("h_cos_max").mean().alias("s_mean"),
            pl.col("h_prof_cos").max().alias("p_max"),
        )
    )
    r = (
        cc.join(m, on="feed_id")
        .join(hn, on="feed_id", how="left")
        .join(hc, left_on=["feed_id", "category_id"], right_on=["feed_id", "c"], how="left")
        .join(sims, on=["feed_id", "category_id"], how="left")
        .with_columns(pl.col("hn", "hn_act", "h_cnt", "h8", "h32", "h_act").fill_null(0))
        .with_columns(
            (pl.col("h_cnt") / pl.col("hn").clip(1)).alias("h_share"),
            (pl.col("h8") / pl.col("hn").clip(1, 8)).alias("h8_share"),
            (pl.col("h32") / pl.col("hn").clip(1, 32)).alias("h32_share"),
            (pl.col("h_act") / pl.col("hn_act").clip(1)).alias("act_share"),
            pl.col("h_first").fill_null(999),
            (pl.col("c_cnt") / pl.col("M")).alias("c_share"),
        )
        .sort("feed_id", "category_id")
    )
    return r


FEATS = ["category_id", "c_cnt", "M", "n_cats", "hn", "hn_act", "h_cnt", "h8", "h32", "h_act", "h_first", "h_share",
         "h8_share", "h32_share", "act_share", "c_share", "s_max", "s_mean", "p_max"]  # fmt: skip


@click.command()
@click.option("--train-files", type=int, default=32)
def main(train_files: int):
    files = impression_files("train")
    files = [files[i] for i in np.linspace(0, len(files) - 1, train_files).round().astype(int)]
    tr = cat_rows("train", files)
    logger.info(f"train: {tr['feed_id'].n_unique():,} лент, {len(tr):,} строк, доля положительных {tr['y'].mean():.3f}")
    va = cat_rows("val", impression_files("val"))

    def pool(d):
        return Pool(
            d.select(FEATS).to_pandas(),
            label=d["y"].to_numpy(),
            group_id=d["feed_id"].to_numpy(),  # noqa: E731
            cat_features=["category_id"],
        )

    model = CatBoost({"loss_function": "YetiRank", "iterations": 800, "learning_rate": 0.08, "depth": 6,
                      "task_type": "GPU", "verbose": 200})  # fmt: skip
    model.fit(pool(tr))
    va = va.with_columns(pl.Series("cs", model.predict(pool(va))))
    imp = sorted(zip(model.get_feature_importance(pool(tr)), FEATS, strict=False), reverse=True)[:8]
    logger.info("важность: " + ", ".join(f"{n} {v:.1f}" for v, n in imp))
    # NDCG по категориям (на уровне лент × категорий) и признак для кандидатов
    rows = (
        pl.read_parquet(impression_files("val"), columns=["feed_id", "item_id", "category_id", "target"])
        .sort("feed_id")
        .explode(["item_id", "category_id", "target"])
    )
    rows = rows.join(va.select("feed_id", "category_id", "cs", "h_share"), on=["feed_id", "category_id"], how="left")
    fid, tgt = rows["feed_id"].to_numpy(), rows["target"].to_numpy()
    cfg = next(
        json.loads(s)["config"]
        for s in Path("reports/experiments.jsonl").read_text().splitlines()
        if json.loads(s)["name"] == BASE
    )
    s = blend_scores(
        rows.select(pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32)), cfg["members"], cfg["weights"]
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
    fu = np.unique(fid)
    rare = rows.filter(pl.col("target") > 0).group_by("feed_id").agg(pl.col("h_share").max())
    g = np.isin(fu, rare.filter(pl.col("h_share") <= 0.1)["feed_id"].to_numpy())
    base = ndcg_per_feed(fid, tgt, zs)
    jit = 1e-7 * np.random.default_rng(0).random(len(fid))
    x = rows["cs"].fill_null(rows["cs"].min()).to_numpy()
    one = ndcg_per_feed(fid, tgt, x + jit)
    logger.info(
        f"r20 {base.mean():.5f} (редк. {base[g].mean():.4f}); модель категории одна {one.mean():.4f} (редк. {one[g].mean():.4f})"
    )
    zx = z(x)
    for w in [0.05, 0.1, 0.2, 0.3, 0.5]:
        n = ndcg_per_feed(fid, tgt, zs + w * zx)
        logger.info(f"r20 + {w} · категория: {n.mean():.5f} (редк. {n[g].mean():.4f}, остальные {n[~g].mean():.4f})")


if __name__ == "__main__":
    main()
