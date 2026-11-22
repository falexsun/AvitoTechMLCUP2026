"""Val, перевзвешенный под test: веса лент p_test / p_val по корзинам (доля холодных кандидатов × длина ленты).

Холодный кандидат — объявления нет среди кандидатов train (item_stats/train_freq.parquet). Метки test не нужны:
корзины считаются по самим лентам. Затем для каждого сабмита из leaderboard.md, у которого есть скоры на val
(одиночная модель или ансамбль из reports/experiments.jsonl), — обычный и взвешенный NDCG рядом с Public.
Вопрос: предсказывает ли взвешенный val Public лучше обычного.

uv run python scripts/val_testlike.py
"""

import json
import re
from pathlib import Path

import numpy as np
import polars as pl
from loguru import logger

from avito_cup.data import impression_files
from avito_cup.metrics import ndcg_per_feed
from avito_cup.paths import CACHE_DIR

COLD_BINS = np.linspace(0, 1, 11)[1:-1]
LEN_BINS = [30, 60, 100, 200]
SINGLE = {  # сабмиты одиночных моделей -> папка со скорами val
    "catboost-baseline-01": "20261116-1703_fa_catboost_baseline",
    "20261116-1703_fa_catboost_history_v1": "20261116-1703_fa_catboost_history_v1",
    "20261116-1758_fa_catboost_history_v1_gpu": "20261116-1758_fa_catboost_history_v1_gpu",
}


def feeds(split: str, warm: set) -> pl.DataFrame:
    d = pl.read_parquet(impression_files(split), columns=["feed_id", "item_id"])
    ex = d.explode("item_id").with_columns(pl.col("item_id").is_in(list(warm)).not_().alias("cold"))
    return ex.group_by("feed_id").agg(pl.col("cold").mean().alias("cold"), pl.len().alias("m"))


def bins(f: pl.DataFrame) -> np.ndarray:
    c = np.digitize(f["cold"].to_numpy(), COLD_BINS)
    m = np.digitize(f["m"].to_numpy(), LEN_BINS)
    return c * (len(LEN_BINS) + 1) + m


def zs(s: pl.DataFrame, name: str) -> pl.DataFrame:
    x = pl.col("score")
    return s.select(
        pl.col("feed_id").cast(pl.Int32),
        pl.col("item_id").cast(pl.Int32),
        ((x - x.mean().over("feed_id")) / (x.std().over("feed_id") + 1e-6)).fill_nan(0).alias(name),
    )


def blend_scores(base: pl.DataFrame, members: dict, weights: dict) -> np.ndarray | None:
    df, total = base, None
    for name, w in weights.items():
        if w <= 0:
            continue
        path = members[name][0]
        try:
            s = zs(pl.read_parquet(path, columns=["feed_id", "item_id", "score"]), name)
        except FileNotFoundError:
            logger.warning(f"нет {path}")
            return None
        df = df.join(s, on=["feed_id", "item_id"], how="left")
        col = df[name].fill_null(0).to_numpy() * w
        total = col if total is None else total + col
        df = df.drop(name)
    return total


def main():
    warm = set(pl.read_parquet(CACHE_DIR / "item_stats" / "train_freq.parquet", columns=["item_id"])["item_id"])
    fv, ft = feeds("val", warm), feeds("test", warm)
    logger.info(f"доля холодных кандидатов: val {fv['cold'].mean():.3f}, test {ft['cold'].mean():.3f} (по лентам)")
    k = (len(COLD_BINS) + 1) * (len(LEN_BINS) + 1)
    bv, bt = bins(fv), bins(ft)
    pv, pt = np.bincount(bv, minlength=k) / len(bv), np.bincount(bt, minlength=k) / len(bt)
    ratio = np.where(pv > 0, pt / np.maximum(pv, 1e-12), 0.0)
    w_feed = dict(zip(fv["feed_id"].to_list(), np.clip(ratio[bv], 0, 10), strict=False))
    w = np.array(list(w_feed.values()))
    logger.info(
        f"веса лент val: min {w.min():.2f}, max {w.max():.2f}, эфф. доля {w.sum() ** 2 / (w**2).sum() / len(w):.2f}"
    )

    val = pl.read_parquet(impression_files("val"), columns=["feed_id", "item_id", "target"]).explode(
        ["item_id", "target"]
    )
    fid = val["feed_id"].to_numpy()
    tgt = val["target"].to_numpy()
    base = val.select("feed_id", "item_id")
    uf = np.unique(fid)  # ndcg_per_feed возвращает ленты в порядке возрастания feed_id
    wf = np.array([w_feed[f] for f in uf])

    lb = {}
    for line in Path("reports/leaderboard.md").read_text().splitlines():
        cells = [c.strip() for c in line.split("|")]
        if len(cells) > 6 and re.match(r"0[.,]\d+", cells[5] or ""):
            lb[cells[3]] = float(cells[5].replace(",", "."))
    runs = {}
    for line in Path("reports/experiments.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["name"] in lb and "weights" in r.get("config", {}):
            runs[r["name"]] = r["config"]

    rows = []
    for name, pub in lb.items():
        sp = f"outputs/models/{SINGLE.get(name)}/val_scores.parquet"
        if name in SINGLE and Path(sp).exists():
            s = zs(pl.read_parquet(f"outputs/models/{SINGLE[name]}/val_scores.parquet"), "s")
            sc = base.join(s, on=["feed_id", "item_id"], how="left")["s"].fill_null(0).to_numpy()
        elif name in runs:
            sc = blend_scores(base, runs[name]["members"], runs[name]["weights"])
        else:
            sc = None
        if sc is None:
            logger.info(f"{name}: нет скоров val, пропуск")
            continue
        per = ndcg_per_feed(fid, tgt, sc)
        rows.append({"name": name, "val": per.mean(), "val_w": (per * wf).sum() / wf.sum(), "public": pub})
        logger.info(f"{name}: val {rows[-1]['val']:.4f}, взвеш. {rows[-1]['val_w']:.4f}, Public {pub:.4f}")

    t = pl.DataFrame(rows).sort("public")
    print(t)
    for col in ("val", "val_w"):
        x, y = t[col].to_numpy(), t["public"].to_numpy()
        a, b = np.polyfit(x, y, 1)
        res = y - (a * x + b)
        rs = pl.DataFrame({"x": x, "y": y}).select(pl.corr("x", "y", method="spearman")).item()
        print(f"{col}: Spearman {rs:.3f}, ост. ст. откл. линейной подгонки {res.std():.5f}")
        top = t.filter(pl.col("public") > 0.38)
        if len(top) > 2:
            print(
                f"  только Public > 0.38 ({len(top)}): Spearman {top.select(pl.corr(col, 'public', method='spearman')).item():.3f}"
            )


if __name__ == "__main__":
    main()
