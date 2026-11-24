"""Переходы между категориями: клики в категории, которой мало в истории пользователя.

По разбору потерь треть лент val (позитив в категории с долей истории ≤ 10% или без неё) ранжируется почти как случайно.
Признак: по train считаем P(категория клика | категория события истории) с поправкой на долю категории среди кандидатов,
скор кандидата — Σ_h доля_h · log(P(c | h) / P(c)). Смотрим его один и в добавку к r20 на val.
uv run python scripts/check_cat_transition.py --train-files 64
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
NC = 256  # category_id — Int8, сдвигаем на +128


def hist_share(feeds: pl.DataFrame) -> np.ndarray:
    """Матрица [лент, NC] — доля событий истории по категориям."""
    h = feeds.select(pl.int_range(pl.len()).alias("r"), "history__category_id").explode("history__category_id")
    h = h.drop_nulls()
    m = np.zeros((len(feeds), NC), dtype=np.float32)
    np.add.at(m, (h["r"].to_numpy(), h["history__category_id"].to_numpy().astype(np.int64) + 128), 1.0)
    return m / np.maximum(m.sum(1, keepdims=True), 1.0)


@click.command()
@click.option("--train-files", type=int, default=64)
def main(train_files: int):
    cols = ["feed_id", "category_id", "target", "history__category_id"]
    tr = pl.read_parquet(impression_files("train")[:train_files], columns=cols)
    share = hist_share(tr)
    # Для каждой ленты: доля кандидатов по категориям и доля кликов по категориям.
    c = tr.select(pl.int_range(pl.len()).alias("r"), "category_id", "target").explode(["category_id", "target"])
    r, cat, t = c["r"].to_numpy(), c["category_id"].to_numpy().astype(np.int64) + 128, c["target"].to_numpy()
    cand = np.zeros((len(tr), NC), dtype=np.float32)
    np.add.at(cand, (r, cat), 1.0)
    clk = np.zeros((len(tr), NC), dtype=np.float32)
    np.add.at(clk, (r[t > 0], cat[t > 0]), 1.0)
    # CTR категории c при событиях истории в h: Σ share_h · клики_c / Σ share_h · кандидаты_c.
    num, den = share.T @ clk, share.T @ cand  # [h, c]
    a = 5.0
    base = clk.sum(0) / np.maximum(cand.sum(0), 1)  # CTR категории без учёта истории
    ctr = (num + a * base) / (den + a)
    lift = np.log(np.maximum(ctr, 1e-6) / np.maximum(base, 1e-6))
    logger.info(f"train: {len(tr):,} лент, категорий с кандидатами {(cand.sum(0) > 0).sum()}")

    va = pl.read_parquet(impression_files("val"), columns=[*cols, "item_id"]).sort("feed_id")
    sv = hist_share(va)
    rows = va.select("feed_id", pl.int_range(pl.len()).alias("r"), "item_id", "category_id", "target").explode(
        ["item_id", "category_id", "target"]
    )
    vr, vc = rows["r"].to_numpy(), rows["category_id"].to_numpy().astype(np.int64) + 128
    feat = (sv[vr] * lift[:, vc].T).sum(1)  # Σ_h share_h · lift[h, c]
    fid, tgt = rows["feed_id"].to_numpy(), rows["target"].to_numpy()
    own = sv[vr, vc]  # доля истории в категории кандидата

    cfg = next(
        json.loads(s)["config"]
        for s in Path("reports/experiments.jsonl").read_text().splitlines()
        if json.loads(s)["name"] == BASE
    )
    base_df = rows.select(pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32))
    s = blend_scores(base_df, cfg["members"], cfg["weights"])

    def z(x):
        return (
            pl.DataFrame({"f": fid, "x": x})
            .select(((pl.col("x") - pl.col("x").mean().over("f")) / (pl.col("x").std().over("f") + 1e-6)).fill_nan(0))[
                "x"
            ]
            .to_numpy()
        )

    zs, zf, zo = z(s), z(feat), z(own)
    # Группа «редкая категория позитива»: доля истории в категории первого позитива ≤ 10%.
    pos_own = pl.DataFrame({"f": fid, "o": own, "t": tgt}).filter(pl.col("t") > 0).group_by("f").agg(pl.col("o").max())
    rare = set(pos_own.filter(pl.col("o") <= 0.1)["f"].to_list())
    fu = np.unique(fid)
    g = np.isin(fu, list(rare))
    for name, x in [("r20", zs), ("переходы один", zf), ("доля истории в категории один", zo)]:
        n = ndcg_per_feed(fid, tgt, x)
        logger.info(f"{name}: все {n.mean():.5f}, редкая категория {n[g].mean():.5f}, остальные {n[~g].mean():.5f}")
    for w in [0.02, 0.05, 0.1, 0.2]:
        n = ndcg_per_feed(fid, tgt, zs + w * zf)
        logger.info(f"r20 + {w} · переходы: все {n.mean():.5f}, редкая {n[g].mean():.5f}, остальные {n[~g].mean():.5f}")


if __name__ == "__main__":
    main()
