"""Скоры сети, обученной кодом hivaze (~/projects/hivaze-repo), -> папка модели в нашем формате (val_scores / test_scores
/ test_scores_ftk / val_scores_ftk .parquet: feed_id, item_id, score), чтобы её читали ensemble.py и compare_val.py.

Их предсказания лежат в порядке плоских массивов (`artifacts/data/flat/<split>`: ленты по fidx, кандидаты в порядке
parquet). Ветка train-only — `nn_<member>_trainonly_<split>.npy`; ветка дообучения (их 07_finetune: OOF на val,
среднее 15 моделей на test) — через --ft-val (-> val_scores_ftk, для ensemble.py --val-ft) / --ft-test (по умолчанию
-> test_scores_ft, ветка ensemble.py по умолчанию; --ft-test-suffix ftk — в test_scores_ftk). С --out в уже
существующую папку сети ветки train перезаписываются теми же скорами.

uv run python scripts/import_hivaze.py --member hvz_click_noenc_s951
"""

from datetime import datetime
from pathlib import Path

import click
import numpy as np
import polars as pl
from loguru import logger

from avito_cup.paths import MODELS_DIR

HVZ = Path.home() / "projects/hivaze-repo/artifacts"


def keys(split: str) -> pl.DataFrame:
    flat = HVZ / "data/flat" / split
    feeds = pl.read_parquet(flat / "feeds.parquet").sort("fidx")
    fidx = np.load(flat / "cand_fidx.npy")
    feed_id = feeds["feed_id"].to_numpy()[fidx]
    return pl.DataFrame(
        {"feed_id": feed_id.astype(np.int32), "item_id": np.load(flat / "cand_item_id.npy").astype(np.int32)}
    )


def write(split: str, scores: Path, out: Path) -> None:
    s = np.load(scores).astype(np.float32)
    k = keys(split)
    if len(s) != len(k):
        raise ValueError(f"{scores}: {len(s):,} скоров, а кандидатов {split} {len(k):,}")
    k.with_columns(pl.Series("score", s)).write_parquet(out)
    logger.info(f"{scores.name} -> {out}")


@click.command()
@click.option("--member", required=True)
@click.option("--runs", default=str(HVZ / "runs"), help="Папка прогонов hivaze (predictions/ внутри).")
@click.option("--ft-val", default=None, help="Файл OOF-скоров дообучения на val (.npy, порядок плоских массивов).")
@click.option("--ft-test", default=None, help="Файл скоров дообучения на test.")
@click.option("--ft-test-suffix", type=click.Choice(["ft", "ftk"]), default="ft", help="test_scores_<suffix>.parquet.")
@click.option("--out", default=None, help="Папка модели; по умолчанию outputs/models/<дата>_fa_<member>.")
def main(member, runs, ft_val, ft_test, ft_test_suffix, out):
    pred = Path(runs) / "predictions"
    out = Path(out) if out else MODELS_DIR / f"{datetime.now():%Y%m%d-%H%M}_fa_{member}"
    out.mkdir(parents=True, exist_ok=True)
    write("val", pred / f"nn_{member}_trainonly_val.npy", out / "val_scores.parquet")
    write("test", pred / f"nn_{member}_trainonly_test.npy", out / "test_scores.parquet")
    if ft_val:
        write("val", Path(ft_val), out / "val_scores_ftk.parquet")
    if ft_test:
        write("test", Path(ft_test), out / f"test_scores_{ft_test_suffix}.parquet")


if __name__ == "__main__":
    main()
