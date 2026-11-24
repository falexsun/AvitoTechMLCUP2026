"""A/B-сабмиты для Public: (1 − a) · z(r20) + a · z(модель X), z-оценки внутри ленты.

Контроль — та же схема с обычным сидом гибрида (s301): разница пары на Public показывает эффект именно изменения X,
а не «ещё одной модели в смеси». Для каждой пары печатает val той же смеси (участники r20 на val подобраны на нём же —
val тут справочно) и пишет outputs/submissions/ab_<имя>_w<a>.parquet.

uv run python scripts/ab_blend.py --a 0.2 s301=<папка модели> ptv2=<папка модели>
Несколько папок через запятую (имя=папка1,папка2) — X = среднее их z-оценок.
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


def z(path: str, name: str) -> pl.DataFrame:
    x = pl.col("score")
    return (
        pl.read_parquet(path, columns=["feed_id", "item_id", "score"])
        .unique(["feed_id", "item_id"])
        .select(
            pl.col("feed_id").cast(pl.Int32),
            pl.col("item_id").cast(pl.Int32),
            ((x - x.mean().over("feed_id")) / (x.std().over("feed_id") + 1e-6)).fill_nan(0).alias(name),
        )
    )


class ZX:
    @staticmethod
    def over_f(f: str) -> pl.Expr:
        x = pl.col("x")
        return ((x - x.mean().over(f)) / (x.std().over(f) + 1e-6)).fill_nan(0).alias("x")


@click.command()
@click.option("--a", type=float, default=0.2, help="Доля модели X.")
@click.option("--test-file", default="test_scores_ft.parquet", help="Скоры test в папке модели.")
@click.argument("models", nargs=-1, required=True)
def main(a: float, test_file: str, models: tuple[str, ...]):
    cfg = next(
        json.loads(s)["config"]
        for s in Path("reports/experiments.jsonl").read_text().splitlines()
        if json.loads(s)["name"] == BASE
    )
    val = pl.read_parquet(impression_files("val"), columns=["feed_id", "item_id", "target"]).explode(
        ["item_id", "target"]
    )
    fid, tgt = val["feed_id"].to_numpy(), val["target"].to_numpy()
    base = val.select(pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32))
    r20v = blend_scores(base, cfg["members"], cfg["weights"])
    r20v = (
        pl.DataFrame({"f": fid, "x": r20v})
        .select(((pl.col("x") - pl.col("x").mean().over("f")) / (pl.col("x").std().over("f") + 1e-6)).fill_nan(0))["x"]
        .to_numpy()
    )
    logger.info(f"{BASE}: val {ndcg_per_feed(fid, tgt, r20v).mean():.5f}")
    test = z(f"outputs/submissions/{BASE}.parquet", "r20")
    n0 = len(test)
    for spec in models:
        name, dirs = spec.split("=")
        dirs = dirs.split(",")
        v = np.mean(
            [
                base.join(z(f"{d}/val_scores.parquet", "x"), on=["feed_id", "item_id"], how="left")["x"]
                .fill_null(0)
                .to_numpy()
                for d in dirs
            ],
            axis=0,
        )
        if len(dirs) > 1:  # среднее снова в z внутри ленты, чтобы доля a значила то же, что у одной модели
            v = pl.DataFrame({"f": fid, "x": v}).select(ZX.over_f("f"))["x"].to_numpy()
        one, mix = ndcg_per_feed(fid, tgt, v).mean(), ndcg_per_feed(fid, tgt, (1 - a) * r20v + a * v).mean()
        t = test
        for i, d in enumerate(dirs):
            t = t.join(z(f"{d}/{test_file}", f"x{i}"), on=["feed_id", "item_id"], how="left")
        assert len(t) == n0 and all(
            t[f"x{i}"].null_count() == 0 for i in range(len(dirs))
        ), f"{name}: не совпали строки test"
        t = t.with_columns(pl.mean_horizontal([f"x{i}" for i in range(len(dirs))]).alias("x"))
        if len(dirs) > 1:
            t = t.with_columns(ZX.over_f("feed_id"))
        out = Path(f"outputs/submissions/ab_{name}_w{int(a * 100):02d}.parquet")
        t.select(
            "feed_id", "item_id", ((1 - a) * pl.col("r20") + a * pl.col("x")).cast(pl.Float32).alias("score")
        ).write_parquet(out)
        corr = np.corrcoef(t["r20"].to_numpy(), t["x"].to_numpy())[0, 1]
        logger.info(f"{name}: одна val {one:.5f}, смесь val {mix:.5f}, корр. z с r20 на test {corr:.3f} -> {out}")


if __name__ == "__main__":
    main()
