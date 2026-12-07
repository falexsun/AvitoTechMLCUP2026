"""Добавка новой модели к сильному ансамблю. Подбор доли только на tune.
Входные val-скоры должны быть train-only или OOF (для FT); test — соответствующие ветки.
"""

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from avito_cup.data import impression_files
from avito_cup.metrics import ndcg_per_feed

KEYS = ["feed_id", "item_id"]
GRID = [0.0, 0.025, 0.05, 0.1, 0.15, 0.2, 0.3]


def align(rows, path):
    s = pl.read_parquet(path, columns=KEYS + ["score"]).with_columns([pl.col(k).cast(rows.schema[k]) for k in KEYS])
    if s.select(KEYS).n_unique() != len(s):
        raise ValueError(f"{path}: duplicate keys")
    t = rows.select(KEYS).join(s, on=KEYS, how="left").sort(KEYS)
    if len(t) != len(rows) or t["score"].null_count() or not np.isfinite(t["score"].to_numpy()).all():
        raise ValueError(f"{path}: incomplete or non-finite scores")
    x = pl.col("score").cast(pl.Float64)
    return t.select(((x - x.mean().over("feed_id")) / (x.std().over("feed_id") + 1e-6)).fill_nan(0).fill_null(0))[
        "score"
    ].to_numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ["base-val", "new-val"]:
        p.add_argument("--" + arg, required=True)
    for arg in ["base-test", "new-test", "out"]:
        p.add_argument("--" + arg)
    p.add_argument("--weight", type=float, default=None, help="Фиксированная доля для test после проверки")
    a = p.parse_args()
    v = (
        pl.read_parquet(impression_files("val"), columns=["feed_id", "user_id", "item_id", "target"])
        .explode("item_id", "target")
        .sort(KEYS)
    )
    assert v.select(KEYS).n_unique() == len(v)
    f, t, u = (v[c].to_numpy() for c in ("feed_id", "target", "user_id"))
    g = np.where(u == 0, -f.astype(np.int64) - 1, u.astype(np.int64))
    uniq, inv = np.unique(g, return_inverse=True)
    tune = (np.random.default_rng(42).random(len(uniq)) < 0.6)[inv]
    assert tune.any() and (~tune).any()
    b, n = align(v, a.base_val), align(v, a.new_val)

    def per(x, m):
        return ndcg_per_feed(f[m], t[m], x[m])

    def s(w):
        return (1 - w) * b + w * n

    chosen = max(GRID, key=lambda w: per(s(w), tune).mean())
    print("weight\ttune_NDCG")
    for w in GRID:
        print(f"{w:.3f}\t{per(s(w), tune).mean():.6f}")
    w = chosen if a.weight is None else a.weight
    if not 0 <= w <= 1:
        p.error("weight должен быть от 0 до 1")
    d = per(s(w), ~tune) - per(b, ~tune)
    se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
    print(
        f"weight={w:.3f}; holdout base={per(b, ~tune).mean():.6f}; new={per(s(w), ~tune).mean():.6f}; delta={d.mean():+.6f}; SE per feed={se:.6f}"
    )
    if any((a.base_test, a.new_test, a.out)):
        if not all((a.base_test, a.new_test, a.out)) or a.weight is None:
            p.error("Для test нужны --base-test --new-test --out --weight (явно после анализа)")
        path = Path(a.out)
        if path.exists():
            raise FileExistsError(path)
        rows = pl.read_parquet(impression_files("test"), columns=KEYS).explode("item_id").sort(KEYS)
        assert rows.select(KEYS).n_unique() == len(rows)
        scores = ((1 - w) * align(rows, a.base_test) + w * align(rows, a.new_test)).astype(np.float32)
        path.parent.mkdir(parents=True, exist_ok=True)
        rows.with_columns(pl.Series("score", scores)).write_parquet(path)
        print(f"Сабмит-кандидат: {path}; проверьте штатным validate_submission.py")


if __name__ == "__main__":
    main()
