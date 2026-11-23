"""Стекер на метках val: CatBoost (YetiRank) поверх скоров участников ансамбля и простых признаков кандидата.

Участники учились на train (порядок прода, другой период); val — случайный порядок и ближе к test. Стекер может
поправить сдвиг (например, другой знак связи f4 с кликом). Честная оценка — K фолдов по пользователям val,
сравнение с ансамблем r20 на тех же лентах. С --predict обучает на всём val и пишет сабмит для test.

uv run python scripts/stack_val.py --folds 4 --repeats 2
"""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from catboost import CatBoostRanker, Pool
from loguru import logger

from avito_cup.data import impression_files
from avito_cup.metrics import ndcg_per_feed
from avito_cup.paths import CACHE_DIR

BLEND = "blend_r20_full_ft"


def zcol(c: str) -> pl.Expr:
    x = pl.col(c)
    return ((x - x.mean().over("feed_id")) / (x.std().over("feed_id") + 1e-6)).fill_nan(0).fill_null(0)


def load(split: str, members: dict, weights: dict, warm: set) -> pl.DataFrame:
    cols = ["feed_id", "user_id", "item_id", "category_id", "f1", "f2", "f3", "f4", "f5", "history__item_id"]
    if split == "val":
        cols.append("target")
    d = pl.read_parquet(impression_files(split), columns=cols)
    d = d.with_columns(pl.col("history__item_id").list.len().alias("H"), pl.col("item_id").list.len().alias("M"))
    lists = ["item_id", "category_id", "f1", "f2", "f3", "f4", "f5"] + (["target"] if split == "val" else [])
    ex = d.drop("history__item_id").explode(lists)
    ex = ex.with_columns(pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32))
    idx = 0 if split == "val" else 1
    names = [n for n, w in weights.items() if w > 0]
    for n in names:
        s = pl.read_parquet(members[n][idx], columns=["feed_id", "item_id", "score"]).unique(["feed_id", "item_id"])
        s = s.select(pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32), pl.col("score").alias(n))
        ex = ex.join(s, on=["feed_id", "item_id"], how="left").with_columns(zcol(n).alias(n))
    ex = ex.with_columns(sum(pl.col(n) * weights[n] for n in names).alias("blend"))
    ex = ex.with_columns(
        zcol("blend").alias("blend_z"),
        (pl.col("blend").rank().over("feed_id") / pl.col("M")).alias("blend_pct"),
        *[zcol(f).alias(f"{f}_z") for f in ("f1", "f2", "f3", "f4", "f5")],
        pl.col("item_id").is_in(list(warm)).not_().cast(pl.Int8).alias("cold"),
        pl.len().over(["feed_id", "category_id"]).alias("n_same_cat"),
        (pl.col("user_id") == 0).cast(pl.Int8).alias("u0"),
    )
    ex = ex.with_columns(
        pl.col("cold").mean().over("feed_id").alias("cold_share"),
        (pl.col("n_same_cat") / pl.col("M")).alias("same_cat_share"),
    )
    return ex.sort(["feed_id", "item_id"])


def feats(names: list[str]) -> list[str]:
    return [
        *names,
        "blend_z",
        "blend_pct",
        "f1",
        "f2",
        "f3",
        "f4",
        "f5",
        "f1_z",
        "f2_z",
        "f3_z",
        "f4_z",
        "f5_z",
        "category_id",
        "cold",
        "cold_share",
        "n_same_cat",
        "same_cat_share",
        "M",
        "H",
        "u0",
    ]


def pool(df: pl.DataFrame, fs: list[str], label: bool = True) -> Pool:
    x = df.select(fs).to_pandas()
    x["category_id"] = x["category_id"].astype(int)
    return Pool(
        x,
        label=df["target"].to_numpy() if label else None,
        group_id=df["feed_id"].to_numpy(),
        cat_features=["category_id"],
    )


def model(args, seed: int) -> CatBoostRanker:
    return CatBoostRanker(
        loss_function="YetiRank",
        iterations=args.iters,
        learning_rate=args.lr,
        depth=args.depth,
        l2_leaf_reg=10,
        random_seed=seed,
        task_type="GPU" if args.gpu else "CPU",
        thread_count=16,
        verbose=0,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--iters", type=int, default=400)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--mix", type=float, nargs="+", default=[0.3, 0.5, 1.0], help="доля стекера в смеси с ансамблем")
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--predict", action="store_true")
    args = ap.parse_args()

    cfg = next(
        json.loads(s)["config"]
        for s in Path("reports/experiments.jsonl").read_text().splitlines()
        if json.loads(s)["name"] == BLEND
    )
    members, weights = cfg["members"], cfg["weights"]
    names = [n for n, w in weights.items() if w > 0]
    warm = set(pl.read_parquet(CACHE_DIR / "item_stats" / "train_freq.parquet", columns=["item_id"])["item_id"])
    val = load("val", members, weights, warm)
    fs = feats(names)
    fid, tgt = val["feed_id"].to_numpy(), val["target"].to_numpy()
    base = ndcg_per_feed(fid, tgt, val["blend"].to_numpy()).mean()
    logger.info(f"val: {len(val)} строк, ансамбль {BLEND} {base:.5f}; признаков {len(fs)}")

    users = val.group_by("feed_id").agg(pl.col("user_id").first()).sort("feed_id")
    res = {m: [] for m in args.mix}
    for rep in range(args.repeats):
        rng = np.random.default_rng(rep)
        uids = users["user_id"].to_numpy().copy()
        z = uids == 0  # неизвестный пользователь — каждая лента сама по себе
        uids[z] = -users["feed_id"].to_numpy()[z]
        uniq = np.unique(uids)
        fold_of = dict(zip(uniq, rng.integers(0, args.folds, len(uniq)), strict=True))
        feed_fold = dict(zip(users["feed_id"].to_list(), [fold_of[u] for u in uids], strict=True))
        ff = np.array([feed_fold[f] for f in fid])
        oof = np.zeros(len(val))
        for k in range(args.folds):
            tr, te = ff != k, ff == k
            m = model(args, rep * 100 + k)
            m.fit(pool(val.filter(pl.Series(tr)), fs))
            oof[te] = m.predict(pool(val.filter(pl.Series(te)), fs))
        oz = pl.DataFrame({"feed_id": fid, "s": oof}).select(zcol("s"))["s"].to_numpy()
        bz = val["blend_z"].to_numpy()
        for mix in args.mix:
            res[mix].append(ndcg_per_feed(fid, tgt, (1 - mix) * bz + mix * oz).mean())
        logger.info(f"повтор {rep}: " + ", ".join(f"доля {m} {res[m][-1]:.5f}" for m in args.mix))
    for mix in args.mix:
        print(f"доля стекера {mix}: {np.mean(res[mix]):.5f} ± {np.std(res[mix]):.5f} (ансамбль {base:.5f})")
    m = model(args, 0)
    full = pool(val, fs)
    m.fit(full)
    imp = sorted(zip(fs, m.get_feature_importance(full), strict=True), key=lambda x: -x[1])[:12]
    print("важность:", ", ".join(f"{a} {b:.1f}" for a, b in imp))

    if args.predict:
        mix = max(args.mix, key=lambda x: np.mean(res[x]))
        test = load("test", members, weights, warm)
        p = m.predict(pool(test, fs, label=False))
        tz = pl.DataFrame({"feed_id": test["feed_id"], "s": p}).select(zcol("s"))["s"].to_numpy()
        out = test.select("feed_id", "item_id").with_columns(
            pl.Series("score", (1 - mix) * test["blend_z"].to_numpy() + mix * tz).cast(pl.Float32)
        )
        path = Path(f"outputs/submissions/stack_val_r20_m{int(mix * 100)}.parquet")
        out.write_parquet(path)
        logger.info(f"сабмит {path} (доля стекера {mix})")


if __name__ == "__main__":
    main()
