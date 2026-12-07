"""Сравнение FT/KD с контролями и с ens19. Одна val, один user split, фиксированная сетка весов."""

import argparse
import csv
from pathlib import Path

import numpy as np
import polars as pl
from blend_fa_scores import align

from avito_cup.data import impression_files
from avito_cup.metrics import ndcg_per_feed

GRID = (0.0, 0.025, 0.05, 0.1, 0.15, 0.2)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-val", required=True)
    for name in ("ft-val", "kd-val", "ft-control-val", "kd-control-val"):
        p.add_argument("--" + name)
    p.add_argument("--out", default="reports/fa_final_comparison.csv")
    for name in ("base-test", "ft-test", "kd-test", "submission"):
        p.add_argument("--" + name)
    p.add_argument("--weights", nargs=2, type=float, metavar=("FT", "KD"))
    a = p.parse_args()
    if not (a.ft_val or a.kd_val):
        p.error("Нужен FT или KD")
    keys = ["feed_id", "item_id"]
    v = (
        pl.read_parquet(impression_files("val"), columns=keys + ["user_id", "target"])
        .explode("item_id", "target")
        .sort(keys)
    )
    if v.select(keys).n_unique() != len(v):
        raise ValueError("duplicate val keys")
    f, t, u = (v[c].to_numpy() for c in ("feed_id", "target", "user_id"))
    starts = np.r_[True, f[1:] != f[:-1]]
    g = np.where(u == 0, -f.astype(np.int64) - 1, u.astype(np.int64))
    gu, inv = np.unique(g[starts], return_inverse=True)
    tune = (np.random.default_rng(42).random(len(gu)) < 0.6)[inv]
    if not tune.any() or tune.all():
        raise ValueError("empty tune or holdout")

    def per(x):
        return ndcg_per_feed(f, t, x)

    def se(d, groups):
        _, ix = np.unique(groups, return_inverse=True)
        G = ix.max() + 1
        if G < 2:
            return float("nan")
        sums = np.bincount(ix, weights=d - d.mean())
        return float(np.sqrt(G / (G - 1) * np.sum(sums * sums)) / len(d))

    b = align(v, a.base_val)
    base = per(b)
    rows = []

    def record(name, score, ref, weight_ft=0.0, weight_kd=0.0):
        n = per(score)
        d = (n - ref)[~tune]
        row = dict(
            experiment=name,
            weight_ft=weight_ft,
            weight_kd=weight_kd,
            tune=float(n[tune].mean()),
            holdout=float(n[~tune].mean()),
            delta_holdout=float(d.mean()),
            cluster_se=se(d, gu[inv][~tune]),
        )
        rows.append(row)
        print(row, flush=True)

    record("ENS0", b, base)
    candidates = {}
    for label, new, old in [("FT", a.ft_val, a.ft_control_val), ("KD", a.kd_val, a.kd_control_val)]:
        if not new:
            continue
        x = align(v, new)
        candidates[label] = x
        if old:
            c = align(v, old)
            record(label + "0", c, per(c))
            record(label + "1_vs_control", x, per(c))
        else:
            record(label + "1_vs_ens19", x, base)
        # Подбор веса исключительно на tune, включая 0 (не добавлять модель).
        w = max(GRID, key=lambda w: per((1 - w) * b + w * x)[tune].mean())
        record("ENS_" + label, (1 - w) * b + w * x, base, w if label == "FT" else 0, w if label == "KD" else 0)
    if len(candidates) == 2:
        x, y = candidates["FT"], candidates["KD"]
        grid = [(w1, w2) for w1 in GRID for w2 in GRID if w1 + w2 <= 0.2 + 1e-8]
        w1, w2 = max(grid, key=lambda w: per((1 - sum(w)) * b + w[0] * x + w[1] * y)[tune].mean())
        record("ENS_FT_KD", (1 - w1 - w2) * b + w1 * x + w2 * y, base, w1, w2)
    path = Path(a.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("Отчёт:", path, "; holdout ранее использовался в проекте, SE описательная, не корректирует выбор модели.")
    if any((a.base_test, a.ft_test, a.kd_test, a.submission, a.weights)):
        if not (a.base_test and a.submission and a.weights is not None):
            p.error("Для test нужны --base-test --submission --weights FT KD")
        wf, wk = a.weights
        if (
            min(wf, wk) < 0
            or wf + wk > 1
            or (wf and not (a.ft_test and a.ft_val))
            or (wk and not (a.kd_test and a.kd_val))
        ):
            p.error("Некорректные веса или отсутствует соответствующая ветка")
        path = Path(a.submission)
        if path.exists():
            raise FileExistsError(path)
        test = pl.read_parquet(impression_files("test"), columns=keys).explode("item_id").sort(keys)
        if test.select(keys).n_unique() != len(test):
            raise ValueError("duplicate test keys")
        score = (1 - wf - wk) * align(test, a.base_test)
        if wf:
            score += wf * align(test, a.ft_test)
        if wk:
            score += wk * align(test, a.kd_test)
        path.parent.mkdir(parents=True, exist_ok=True)
        test.with_columns(pl.Series("score", score.astype(np.float32))).write_parquet(path)
        print("Сабмит-кандидат:", path)


if __name__ == "__main__":
    main()
