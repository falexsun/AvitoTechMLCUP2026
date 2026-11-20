"""Проверка transductive-дистилляции на val по половинам лент: A — чётные feed_id, B — нечётные.

Студент дистиллировал учителя на лентах A (без меток) и не видел B. Эффект дистилляции = прирост на A минус прирост на B
(B — контроль: общая польза от более сильного учителя). Для ансамбля важнее второе число: прибавка студента
к самому учителю на A и на B.

uv run python scripts/eval_halves.py --teacher outputs/teachers/r20_s1_val.parquet \\
    --run base=outputs/models/<эталон>/val_scores.parquet --run kd=outputs/models/<студент>/val_scores.parquet
"""

import click
import numpy as np
import polars as pl

from avito_cup.data import impression_files
from avito_cup.metrics import ndcg

KEYS = ["feed_id", "item_id"]


def zscore(c: str) -> pl.Expr:
    x = pl.col(c)
    return ((x - x.mean().over("feed_id")) / (x.std().over("feed_id") + 1e-6)).fill_nan(0).fill_null(0)


@click.command()
@click.option("--teacher", required=True)
@click.option("--run", "runs", multiple=True, required=True, help="имя=val_scores.parquet")
def main(teacher, runs):
    v = pl.read_parquet(impression_files("val"), columns=[*KEYS, "target"]).explode("item_id", "target")
    paths = {"teacher": teacher, **dict(r.split("=", 1) for r in runs)}
    for n, p in paths.items():
        s = pl.read_parquet(p).select(
            pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32), pl.col("score").alias(n)
        )
        v = v.join(s.unique(KEYS), on=KEYS, how="left")
    v = v.with_columns(zscore(n).alias(n) for n in paths)
    halves = {"A": v.filter(pl.col("feed_id") % 2 == 0), "B": v.filter(pl.col("feed_id") % 2 == 1)}
    ws = np.round(np.arange(0, 0.51, 0.05), 2)
    print(f"{'модель':28s} {'A':>7s} {'B':>7s} {'A−B':>7s} | учитель+модель: A (вес) B (вес)")
    for n in paths:
        row, blend = [], []
        for h in halves.values():
            f, t = h["feed_id"].to_numpy(), h["target"].to_numpy()
            row.append(ndcg(f, t, h[n].to_numpy()))
            if n != "teacher":
                blend.append(max((ndcg(f, t, (1 - w) * h["teacher"].to_numpy() + w * h[n].to_numpy()), w) for w in ws))
        line = f"{n:28s} {row[0]:.4f} {row[1]:.4f} {row[0] - row[1]:+.4f}"
        if blend:
            line += f" | {blend[0][0]:.5f} ({blend[0][1]:.2f}) {blend[1][0]:.5f} ({blend[1][1]:.2f})"
        print(line)


if __name__ == "__main__":
    main()
