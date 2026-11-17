"""Мета-ансамбль (stacking второго уровня): CatBoost-ранкер на val поверх скоров моделей.

Честное сравнение с линейным ансамблем — 5-фолдовая кросс-валидация по лентам val:
- линейный: веса подбираются по сетке на 4 фолдах, оценка на пятом;
- мета: YetiRank на z-оценках и рангах скоров + длина ленты, обучение на 4 фолдах, оценка на пятом.
Итоговая мета-модель обучается на всём val и делает сабмит на test.

uv run python scripts/meta_blend.py --member a=val.parquet,test.parquet --member b=... --name meta_x
"""

import itertools

import click
import numpy as np
import polars as pl
from catboost import CatBoostRanker, Pool
from loguru import logger

from avito_cup.data import impression_files
from avito_cup.metrics import ndcg_per_feed
from avito_cup.paths import SUBMISSIONS_DIR
from avito_cup.submission import save_submission
from avito_cup.utils import log_experiment

KEYS = ["feed_id", "item_id"]
FOLDS = 5
META_PARAMS = dict(
    loss_function="YetiRank", iterations=400, learning_rate=0.05, depth=4, l2_leaf_reg=10, verbose=0, thread_count=12
)


def load(base: pl.DataFrame, paths: dict[str, str]) -> pl.DataFrame:
    df = base
    for name, path in paths.items():
        s = pl.read_parquet(path).select(
            pl.col("feed_id").cast(base["feed_id"].dtype),
            pl.col("item_id").cast(base["item_id"].dtype),
            pl.col("score").alias(name),
        )
        df = df.join(s.unique(KEYS), on=KEYS, how="left")
        assert df[name].null_count() == 0, name
    feats = []
    for n in paths:
        x = pl.col(n)
        feats += [
            ((x - x.mean().over("feed_id")) / (x.std().over("feed_id") + 1e-6))
            .fill_nan(0)
            .fill_null(0)
            .alias(f"{n}_z"),
            (x.rank("average").over("feed_id") / pl.len().over("feed_id")).alias(f"{n}_r"),
        ]
    return df.with_columns(*feats, M=pl.len().over("feed_id").cast(pl.Float32))


def feat_cols(names):
    return [f"{n}_{s}" for n in names for s in ("z", "r")] + ["M"]


def fit_meta(df: pl.DataFrame, names) -> CatBoostRanker:
    m = CatBoostRanker(**META_PARAMS)
    m.fit(
        Pool(df.select(feat_cols(names)).to_numpy(), label=df["target"].to_numpy(), group_id=df["feed_id"].to_numpy())
    )
    return m


def linear_weights(df: pl.DataFrame, names, step: float):
    grid = np.round(np.arange(0, 1 + 1e-9, step), 4)
    z = np.stack([df[f"{n}_z"].to_numpy() for n in names], 1)
    f, t = df["feed_id"].to_numpy(), df["target"].to_numpy()
    best = (-1, None)
    for w in itertools.product(grid, repeat=len(names) - 1):
        if sum(w) > 1 + 1e-9:
            continue
        w = np.array([*w, 1 - sum(w)])
        r = ndcg_per_feed(f, t, z @ w).mean()
        if r > best[0]:
            best = (r, w)
    return best[1]


@click.command()
@click.option("--member", "members", multiple=True, required=True, help="name=val_scores,test_scores")
@click.option("--name", required=True)
@click.option("--step", type=float, default=0.2)
def main(members, name, step):
    val_paths, test_paths = {}, {}
    for m in members:
        n, paths = m.split("=", 1)
        val_paths[n], test_paths[n] = paths.split(",")
    names = list(val_paths)
    val = pl.read_parquet(impression_files("val"), columns=[*KEYS, "target"]).explode("item_id", "target")
    val = load(val, val_paths).sort("feed_id", maintain_order=True)
    feeds = val["feed_id"].unique().sort().to_numpy()
    fold_of = dict(zip(feeds, np.random.default_rng(0).permutation(len(feeds)) % FOLDS, strict=True))
    val = val.with_columns(fold=pl.col("feed_id").replace_strict(fold_of, return_dtype=pl.Int8))

    lin, meta = [], []
    for k in range(FOLDS):
        tr, te = val.filter(pl.col("fold") != k), val.filter(pl.col("fold") == k)
        f, t = te["feed_id"].to_numpy(), te["target"].to_numpy()
        w = linear_weights(tr, names, step)
        z = np.stack([te[f"{n}_z"].to_numpy() for n in names], 1)
        lin.append(ndcg_per_feed(f, t, z @ w))
        meta.append(ndcg_per_feed(f, t, fit_meta(tr, names).predict(te.select(feat_cols(names)).to_numpy())))
        logger.info(f"фолд {k}: линейный {lin[-1].mean():.4f}, мета {meta[-1].mean():.4f}, веса {w.round(2)}")
    lin_cv, meta_cv = np.concatenate(lin).mean(), np.concatenate(meta).mean()
    logger.info(f"CV по лентам val: линейный {lin_cv:.4f}, мета {meta_cv:.4f} (Δ {meta_cv - lin_cv:+.4f})")

    test = pl.read_parquet(impression_files("test"), columns=KEYS).explode("item_id")
    test = load(test, test_paths)
    model = fit_meta(val, names)
    sub = test.select(*KEYS).with_columns(score=pl.Series(model.predict(test.select(feat_cols(names)).to_numpy())))
    path = save_submission(sub, SUBMISSIONS_DIR / f"{name}.parquet")
    log_experiment(name, {"members": names, "meta": META_PARAMS}, {"ndcg_cv_meta": meta_cv, "ndcg_cv_linear": lin_cv})
    logger.info(f"сабмит мета-ансамбля -> {path}")


if __name__ == "__main__":
    main()
