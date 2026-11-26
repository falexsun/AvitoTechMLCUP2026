"""Счётчики появлений объявления в историях всех сплитов без поздних снапшотов своего пользователя (семейство 1 ТЗ
reports/spec_hivaze_features.md) -> CACHE_DIR/<out>/<split>.parquet: feed_id, item_id, hc_all, hc_et1..hc_et4.

Сначала плоский кэш лент (avito_cup.features.flat, собирается сам при первом запуске, ~5 мин на train).
Счёт идёт по всем лентам всех сплитов; --train-files N пишет в train.parquet только N файлов train (равномерно, как
build_features.py --n-files) — локально ради места на диске; на сервере — все.

Проверки на val (в лог и в --report): NDCG одного признака; тест на утечку — ленты пользователей с более поздней
лентой (val / test) против остальных, с вычитанием и без; PSI train / val / test.

uv run python scripts/build_hist_counts.py --out histcnt/v1 --train-files 64
"""

import json

import click
import numpy as np
import polars as pl
from loguru import logger

from avito_cup.data import impression_files
from avito_cup.features.checks import has_later_feed, ndcg_groups, pick_file_ids, psi
from avito_cup.features.flat import load_flat, write_candidate_table
from avito_cup.features.hist_counts import NAMES, global_counts, hist_count_features
from avito_cup.paths import CACHE_DIR, SPLITS


@click.command()
@click.option("--out", default="histcnt/v1")
@click.option("--train-files", type=int, default=None, help="Сколько файлов train писать (по умолчанию все).")
@click.option("--report", default=None, help="JSON с проверками (по умолчанию CACHE_DIR/<out>/checks.json).")
def main(out, train_files, report):
    out_dir = CACHE_DIR / out
    out_dir.mkdir(parents=True, exist_ok=True)
    flats = {s: load_flat(s) for s in SPLITS}
    cat = {k: np.concatenate([np.asarray(flats[s][k]) for s in SPLITS]) for k in flats["train"]}
    split_of_feed = np.concatenate([np.full(len(flats[s]["feed_id"]), i, np.int8) for i, s in enumerate(SPLITS)])
    args = {k: cat[k] for k in ("user_id", "timestamp", "n_cand", "n_hist", "cand_item", "hist_item", "hist_type")}
    logger.info(
        f"лент {len(cat['feed_id']):,}, кандидатов {len(cat['cand_item']):,}, событий {len(cat['hist_item']):,}"
    )
    feats = hist_count_features(**args)
    logger.info("счётчики посчитаны")
    checks = {}
    samples = {}
    start = 0
    for split in SPLITS:
        f = flats[split]
        n = int(np.asarray(f["n_cand"]).sum())
        ids = pick_file_ids(len(impression_files(split)), train_files if split == "train" else None)
        nz = write_candidate_table(out_dir / f"{split}.parquet", f, feats[start : start + n], NAMES, ids)
        logger.info(f"{split}: доля ненулевых {nz} -> {out_dir / f'{split}.parquet'}")
        checks[f"{split}_nonzero"] = nz
        samples[split] = feats[start : start + n : max(1, n // 2_000_000), 0].copy()
        start += n

    # --- val: NDCG одного признака и тест на утечку
    n_items = int(max(cat["cand_item"].max(), cat["hist_item"].max())) + 1
    n_tr = int(np.asarray(flats["train"]["n_cand"]).sum())
    val_rows = np.arange(n_tr, n_tr + int(np.asarray(flats["val"]["n_cand"]).sum()))
    raw_val = np.log1p(global_counts(cat["hist_item"], cat["hist_type"], n_items)[cat["cand_item"][val_rows]])
    tgt = (
        pl.read_parquet(impression_files("val"), columns=["feed_id", "item_id", "target"])
        .explode("item_id", "target")["target"]
        .to_numpy()
    )
    fv = flats["val"]
    feed = np.repeat(np.asarray(fv["feed_id"]), np.asarray(fv["n_cand"]))
    later = has_later_feed(cat["user_id"], cat["timestamp"])[split_of_feed == SPLITS.index("val")]
    later_by_feed = dict(zip(np.asarray(fv["feed_id"]).tolist(), later.tolist(), strict=True))
    for k, n in enumerate(NAMES):
        for variant, x in (("sub", feats[val_rows, k]), ("raw", raw_val[:, k])):
            checks[f"val_ndcg_{n}_{variant}"] = ndcg_groups(feed, tgt, x, later_by_feed)
            logger.info(f"val NDCG {n} [{variant}]: {checks[f'val_ndcg_{n}_{variant}']}")
    checks["psi_hc_all"] = {
        "train_val": round(psi(samples["train"], samples["val"]), 4),
        "train_test": round(psi(samples["train"], samples["test"]), 4),
        "val_test": round(psi(samples["val"], samples["test"]), 4),
    }
    logger.info(f"PSI hc_all: {checks['psi_hc_all']}")
    path = report or out_dir / "checks.json"
    with open(path, "w") as fh:
        json.dump(checks, fh, ensure_ascii=False, indent=1)
    logger.info(f"проверки -> {path}")


if __name__ == "__main__":
    main()
