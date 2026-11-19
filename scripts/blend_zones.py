"""Ансамбль со своими весами для каждой зоны лент (зона определяется по ленте, поэтому скоры не нужно калибровать).

Зоны: long — лента из 100+ кандидатов; active — короче 100, но история пользователя 256+ событий; rest — остальные.
NDCG — среднее по лентам, поэтому лучший набор весов ищется в каждой зоне отдельно (тот же перебор, что в blend.py).

Честная проверка: 2 фолда по лентам val. На одной половине подбираем веса (общие и по зонам), на другой сравниваем.
Сабмит строится по весам, подобранным на всём val, — только если среднее Δ по фолдам > 0 (иначе общие веса).

uv run python scripts/blend_zones.py --member a=val,test --member b=val,test --name blend_zones
"""

import json
import multiprocessing as mp
import sys
from pathlib import Path

import click
import numpy as np
import polars as pl
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent))
import blend  # noqa: E402

from avito_cup.data import impression_files  # noqa: E402
from avito_cup.metrics import ndcg  # noqa: E402
from avito_cup.paths import SUBMISSIONS_DIR  # noqa: E402
from avito_cup.submission import save_submission  # noqa: E402
from avito_cup.utils import log_experiment  # noqa: E402

KEYS = blend.KEYS
ZONES = ["long", "active", "rest"]


def zones(split: str) -> pl.DataFrame:
    """feed_id -> номер зоны (0 long, 1 active, 2 rest)."""
    df = pl.read_parquet(impression_files(split), columns=["feed_id", "item_id", "history__item_id"])
    return df.select(
        "feed_id",
        zone=pl.when(pl.col("item_id").list.len() >= 100)
        .then(0)
        .when(pl.col("history__item_id").list.len() >= 256)
        .then(1)
        .otherwise(2),
    )


def search(mask: np.ndarray, x, f, t, step, refine_step, names, workers) -> list[float]:
    # Пул создаётся после обновления _CTX: процессы получают данные зоны при fork.
    blend._CTX.update(f=f[mask], t=t[mask], x=x[mask])
    combos = blend.grid_weights(len(names), step)
    with mp.get_context("fork").Pool(workers) as pool:
        scores = pool.map(blend._eval, combos, chunksize=4)
        k = int(np.argmax(scores))
        best, weights = scores[k], combos[k]
        if refine_step > 0:
            steps = [d for d in (0.05, 0.02, 0.01, 0.005) if refine_step - 1e-9 <= d < step - 1e-9]
            best, weights = blend.refine(pool, best, weights, steps, names)
    return weights


def fit(rows: np.ndarray, z, x, f, t, step, refine_step, names, workers, experts=None):
    """Общие веса и веса по зонам, подобранные на строках rows.

    experts (зона -> имя модели): общие веса — только по остальным моделям, а в зоне эксперта подбирается одна доля
    α: (1 − α) · общий ансамбль + α · эксперт. Один параметр на зону вместо целого набора весов — меньше подгонки под val.
    """
    if not experts:
        glob = search(rows, x, f, t, step, refine_step, names, workers)
        per = [search(rows & (z == i), x, f, t, step, refine_step, names, workers) for i in range(len(ZONES))]
        return glob, per
    base = [j for j, n in enumerate(names) if n not in experts.values()]
    wb = search(rows, x[:, base], f, t, step, refine_step, [names[j] for j in base], workers)
    glob = np.zeros(len(names))
    glob[base] = wb
    per = []
    for i, zn in enumerate(ZONES):
        if zn not in experts:
            per.append(glob.tolist())
            continue
        e = names.index(experts[zn])
        m = rows & (z == i)
        cands = []
        for a in np.round(np.arange(0, 1 + 1e-9, 0.05), 2):
            w = (1 - a) * glob
            w[e] = a
            cands.append((ndcg(f[m], t[m], x[m] @ w.astype(np.float32)), float(a), w.tolist()))
        best = max(cands, key=lambda c: c[0])
        logger.info(f"{zn}: доля эксперта {best[1]:.2f} (без эксперта {cands[0][0]:.4f}, с ним {best[0]:.4f})")
        per.append(best[2])
    return glob.tolist(), per


def zone_score(x, z, per) -> np.ndarray:
    w = np.asarray(per, dtype=np.float32)[z]  # (rows, models)
    return (x * w).sum(1)


@click.command()
@click.option("--member", "members", multiple=True, required=True, help="name=val_scores,test_scores")
@click.option("--name", required=True)
@click.option("--step", type=float, default=0.1)
@click.option("--refine-step", type=float, default=0.01)
@click.option("--workers", type=int, default=12)
@click.option("--expert", "expert_opts", multiple=True, help="zone=member: эксперт зоны (long / active / rest)")
def main(members, name, step, refine_step, workers, expert_opts):
    experts = dict(e.split("=", 1) for e in expert_opts)
    val_paths, test_paths = {}, {}
    for m in members:
        n, paths = m.split("=", 1)
        val_paths[n], test_paths[n] = paths.split(",")
    names = list(val_paths)
    if not experts:  # участник x_<зона> — эксперт этой зоны
        experts = {n[2:]: n for n in names if n.startswith("x_") and n[2:] in ZONES}
    if experts:
        logger.info(f"эксперты: {experts}")

    val = pl.read_parquet(impression_files("val"), columns=[*KEYS, "target"]).explode("item_id", "target")
    val = blend.load(val, val_paths).join(zones("val"), on="feed_id", how="left")
    f, t = val["feed_id"].to_numpy(), val["target"].to_numpy()
    z = val["zone"].to_numpy()
    x = np.stack([val[n].to_numpy().astype(np.float32) for n in names], axis=1)
    feeds = val.group_by("feed_id").agg(pl.col("zone").first())["zone"].value_counts().sort("zone")
    logger.info(f"лент по зонам: {dict(zip([ZONES[i] for i in feeds['zone']], feeds['count'], strict=True))}")

    fold = (f.astype(np.int64) * 2654435761 % 1000003) % 2
    deltas = []
    for k in range(2):
        tr, te = fold != k, fold == k
        glob, per = fit(tr, z, x, f, t, step, refine_step, names, workers, experts)
        g = ndcg(f[te], t[te], x[te] @ np.asarray(glob, dtype=np.float32))
        zs = ndcg(f[te], t[te], zone_score(x[te], z[te], per))
        line = [f"фолд {k}: общие веса {g:.5f}, по зонам {zs:.5f} (Δ {zs - g:+.5f})"]
        for i, zn in enumerate(ZONES):
            m = te & (z == i)
            gi = ndcg(f[m], t[m], x[m] @ np.asarray(glob, dtype=np.float32))
            zi = ndcg(f[m], t[m], x[m] @ np.asarray(per[i], dtype=np.float32))
            line.append(f"{zn} {gi:.4f}→{zi:.4f}")
        logger.info("; ".join(line))
        deltas.append(zs - g)
    mean_delta = float(np.mean(deltas))
    logger.info(f"среднее Δ по фолдам: {mean_delta:+.5f}")

    glob, per = fit(np.ones(len(f), dtype=bool), z, x, f, t, step, refine_step, names, workers, experts)

    g_all = ndcg(f, t, x @ np.asarray(glob, dtype=np.float32))
    z_all = ndcg(f, t, zone_score(x, z, per))
    logger.info(f"на всём val (оптимистично): общие {g_all:.5f}, по зонам {z_all:.5f}")
    logger.info(f"общие веса: {dict(zip(names, glob, strict=True))}")
    for i, zn in enumerate(ZONES):
        logger.info(f"веса {zn}: {dict(zip(names, per[i], strict=True))}")
    use_zones = mean_delta > 0
    if not use_zones:
        logger.warning("по зонам на фолдах не лучше — сабмит строится по общим весам")
        per = [glob] * len(ZONES)

    test = pl.read_parquet(impression_files("test"), columns=KEYS).explode("item_id")
    test = blend.load(test, test_paths).join(zones("test"), on="feed_id", how="left")
    xt = np.stack([test[n].to_numpy().astype(np.float32) for n in names], axis=1)
    zt = test["zone"].to_numpy()
    tz = test.group_by("feed_id").agg(pl.col("zone").first())["zone"].value_counts().sort("zone")
    logger.info(f"test, лент по зонам: {dict(zip([ZONES[i] for i in tz['zone']], tz['count'], strict=True))}")
    sub = test.select(*KEYS).with_columns(score=pl.Series(zone_score(xt, zt, per)))
    path = save_submission(sub, SUBMISSIONS_DIR / f"{name}.parquet")
    cfg = {
        "members": {n: [val_paths[n], test_paths[n]] for n in names},
        "global": dict(zip(names, glob, strict=True)),
        "zones": {zn: dict(zip(names, per[i], strict=True)) for i, zn in enumerate(ZONES)},
        "used_zones": use_zones,
    }
    log_experiment(name, cfg, {"ndcg": z_all if use_zones else g_all, "cv_delta": mean_delta})
    logger.info(f"сабмит -> {path}; {json.dumps(cfg['zones'] if use_zones else cfg['global'])}")


if __name__ == "__main__":
    main()
