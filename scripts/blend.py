"""Ансамбль моделей: z-нормировка скоров внутри ленты и взвешенная сумма; веса подбираются по сетке на val.

uv run python scripts/blend.py \\
    --member cb=outputs/models/<cb>/val_scores.parquet,outputs/submissions/<cb>.parquet \\
    --member nn=outputs/models/<nn>/val_scores.parquet,outputs/models/<nn>/test_scores.parquet \\
    --name blend_cb_nn

Файлы скоров: feed_id, item_id, score. Веса — неотрицательные, сумма 1, шаг --step.
Сетка перебирается целиком и параллельно (--workers), затем лучшие веса уточняются локальным поиском:
переносим долю веса между парами моделей (шаги 0.05 → 0.02 → 0.01, не мельче --refine-step), пока NDCG растёт.
"""

import itertools
import json
import multiprocessing as mp

import click
import numpy as np
import polars as pl
from loguru import logger

from avito_cup.data import impression_files
from avito_cup.metrics import ndcg
from avito_cup.paths import SUBMISSIONS_DIR
from avito_cup.submission import save_submission
from avito_cup.utils import log_experiment

KEYS = ["feed_id", "item_id"]
_CTX: dict = {}


def zscore(c: str) -> pl.Expr:
    x = pl.col(c)
    return ((x - x.mean().over("feed_id")) / (x.std().over("feed_id") + 1e-6)).fill_nan(0).fill_null(0)


def load(base: pl.DataFrame, paths: dict[str, str]) -> pl.DataFrame:
    df = base
    for name, path in paths.items():
        s = pl.read_parquet(path).select(
            pl.col("feed_id").cast(base["feed_id"].dtype),
            pl.col("item_id").cast(base["item_id"].dtype),
            pl.col("score").alias(name),
        )
        df = df.join(s.unique(KEYS), on=KEYS, how="left")
        if df[name].null_count():
            raise ValueError(f"{name}: нет скоров для {df[name].null_count():,} кандидатов ({path})")
    return df.with_columns(zscore(n).alias(n) for n in paths)


def _eval(weights) -> float:
    return ndcg(_CTX["f"], _CTX["t"], _CTX["x"] @ np.asarray(weights, dtype=np.float32))


def grid_weights(n: int, step: float) -> list[list[float]]:
    grid = np.round(np.arange(0, 1 + 1e-9, step), 4)
    out = []
    for w in itertools.product(grid, repeat=n - 1):
        if sum(w) <= 1 + 1e-9:
            out.append([*map(float, w), round(1 - float(sum(w)), 4)])
    return out


def refine(pool, best: float, weights: list[float], steps: list[float], names) -> tuple[float, list[float]]:
    """Жадный локальный поиск: перенос доли d веса от модели i к модели j, берём лучшее улучшение."""
    for d in steps:
        while True:
            cands = []
            for i, j in itertools.permutations(range(len(weights)), 2):
                if weights[i] >= d - 1e-9:
                    w = list(weights)
                    w[i], w[j] = round(w[i] - d, 4), round(w[j] + d, 4)
                    cands.append(w)
            scores = pool.map(_eval, cands)
            k = int(np.argmax(scores))
            if scores[k] <= best + 1e-7:
                break
            best, weights = scores[k], cands[k]
            logger.info(f"уточнение (шаг {d}): val {best:.5f} при весах {dict(zip(names, weights, strict=True))}")
    return best, weights


@click.command()
@click.option("--member", "members", multiple=True, required=True, help="name=val_scores,test_scores")
@click.option("--name", required=True)
@click.option("--step", type=float, default=0.05)
@click.option("--refine-step", type=float, default=0.01, help="Самый мелкий шаг уточнения; 0 — без уточнения.")
@click.option("--workers", type=int, default=max(1, mp.cpu_count() - 2))
def main(members, name, step, refine_step, workers):
    val_paths, test_paths = {}, {}
    for m in members:
        n, paths = m.split("=", 1)
        val_paths[n], test_paths[n] = paths.split(",")
    names = list(val_paths)

    val = pl.read_parquet(impression_files("val"), columns=[*KEYS, "target"]).explode("item_id", "target")
    val = load(val, val_paths)
    f, t = val["feed_id"].to_numpy(), val["target"].to_numpy()
    for n in names:
        logger.info(f"{n}: val ndcg {ndcg(f, t, val[n].to_numpy()):.4f}")

    _CTX.update(f=f, t=t, x=np.stack([val[n].to_numpy().astype(np.float32) for n in names], axis=1))
    combos = grid_weights(len(names), step)
    logger.info(f"сетка: {len(combos):,} наборов весов, {workers} процессов")
    with mp.get_context("fork").Pool(workers) as pool:
        scores = pool.map(_eval, combos, chunksize=4)
        results = sorted(zip(scores, combos, strict=True), key=lambda r: -r[0])
        for r, w in results[:5]:
            logger.info(f"val {r:.5f} при весах {dict(zip(names, w, strict=True))}")
        best, weights = results[0]
        if refine_step > 0:
            steps = [d for d in (0.05, 0.02, 0.01, 0.005) if refine_step - 1e-9 <= d < step - 1e-9]
            best, weights = refine(pool, best, weights, steps, names)

    test = pl.read_parquet(impression_files("test"), columns=KEYS).explode("item_id")
    test = load(test, test_paths)
    sub = test.select(*KEYS, score=sum(wi * pl.col(n) for wi, n in zip(weights, names, strict=True)))
    path = save_submission(sub, SUBMISSIONS_DIR / f"{name}.parquet")
    wd = dict(zip(names, weights, strict=True))
    log_experiment(name, {"members": {n: [val_paths[n], test_paths[n]] for n in names}, "weights": wd}, {"ndcg": best})
    logger.info(f"лучший val {best:.5f}, веса {json.dumps(wd)} -> {path}")


if __name__ == "__main__":
    main()
