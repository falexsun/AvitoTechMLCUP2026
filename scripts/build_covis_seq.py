"""Co-visitation окном 20 с весом 1/d, каузально по дням (семейство 2 ТЗ reports/spec_hivaze_features.md)
-> CACHE_DIR/<out>/<split>.parquet: feed_id, item_id, cs_invd, cs_pop, cs_norm.

Проверки на val (лог и CACHE_DIR/<out>/checks.json): NDCG одного признака на лентах с более поздней лентой
пользователя и на остальных — для нашего варианта и для нарочно утекающего (свои и более поздние снапшоты не
пропускаются); для train — что источники строго раньше лент дня (assert в covis_train), доля нулей.

uv run python scripts/build_covis_seq.py --out covis_seq/w20
"""

import json
import time

import click
import numpy as np
import polars as pl
from loguru import logger

from avito_cup.data import impression_files
from avito_cup.features.checks import has_later_feed, ndcg_groups, pick_file_ids, psi
from avito_cup.features.covis_seq import NAMES, covis_eval, covis_train, offsets
from avito_cup.features.flat import load_flat, write_candidate_table
from avito_cup.paths import CACHE_DIR, SPLITS


@click.command()
@click.option("--out", default="covis_seq/w20")
@click.option("--train-files", type=int, default=None, help="Сколько файлов train писать (по умолчанию все).")
@click.option("--skip-train", is_flag=True, help="Только val / test (быстрая проверка).")
def main(out, train_files, skip_train):
    out_dir = CACHE_DIR / out
    out_dir.mkdir(parents=True, exist_ok=True)
    flats = {s: load_flat(s) for s in SPLITS}
    cat = {k: np.concatenate([np.asarray(flats[s][k]) for s in SPLITS]) for k in flats["train"]}
    split_of_feed = np.concatenate([np.full(len(flats[s]["feed_id"]), i, np.int8) for i, s in enumerate(SPLITS)])
    a = dict(
        user=cat["user_id"], ts=cat["timestamp"], hist_off=offsets(cat["n_hist"]), n_hist=cat["n_hist"],
        hist_item=cat["hist_item"], cand_off=offsets(cat["n_cand"]), n_cand=cat["n_cand"], cand_item=cat["cand_item"],
    )  # fmt: skip
    del cat["hist_type"]
    train_sel = np.flatnonzero(split_of_feed == 0)
    eval_sel = np.flatnonzero(split_of_feed > 0)
    val_sel = np.flatnonzero(split_of_feed == 1)
    out_arr = np.zeros((len(cat["cand_item"]), len(NAMES)), np.float32)
    t = time.time()
    covis_eval(train_sel, eval_sel, out=out_arr, **a)
    logger.info(f"val + test за {time.time() - t:.0f} с")
    if not skip_train:
        t = time.time()
        covis_train(train_sel, out=out_arr, log=logger.info, **a)
        logger.info(f"train за {time.time() - t:.0f} с")
    leak = np.zeros_like(out_arr)
    covis_eval(train_sel, eval_sel, out=leak, skip_own=False, ignore_time=True, query_sel=val_sel, **a)

    checks, samples = {}, {}
    start = 0
    for split in SPLITS:
        f = flats[split]
        n = int(np.asarray(f["n_cand"]).sum())
        if not (split == "train" and skip_train):
            ids = pick_file_ids(len(impression_files(split)), train_files if split == "train" else None)
            nz = write_candidate_table(out_dir / f"{split}.parquet", f, out_arr[start : start + n], NAMES, ids)
            logger.info(f"{split}: доля ненулевых {nz}")
            checks[f"{split}_nonzero"] = nz
            samples[split] = out_arr[start : start + n : max(1, n // 2_000_000), 2].copy()
        start += n

    n_tr = int(np.asarray(flats["train"]["n_cand"]).sum())
    val_rows = np.arange(n_tr, n_tr + int(np.asarray(flats["val"]["n_cand"]).sum()))
    tgt = (
        pl.read_parquet(impression_files("val"), columns=["item_id", "target"]).explode("item_id", "target")["target"]
    ).to_numpy()
    fv = flats["val"]
    feed = np.repeat(np.asarray(fv["feed_id"]), np.asarray(fv["n_cand"]))
    later = has_later_feed(cat["user_id"], cat["timestamp"])[split_of_feed == 1]
    later_by_feed = dict(zip(np.asarray(fv["feed_id"]).tolist(), later.tolist(), strict=True))
    for k, n in enumerate(NAMES):
        for variant, x in (("safe", out_arr[val_rows, k]), ("leaky", leak[val_rows, k])):
            checks[f"val_ndcg_{n}_{variant}"] = ndcg_groups(feed, tgt, x, later_by_feed)
            logger.info(f"val NDCG {n} [{variant}]: {checks[f'val_ndcg_{n}_{variant}']}")
    if "train" in samples:
        checks["psi_cs_norm"] = {
            "train_val": round(psi(samples["train"], samples["val"]), 4),
            "train_test": round(psi(samples["train"], samples["test"]), 4),
        }
    checks["psi_cs_norm_val_test"] = round(psi(samples["val"], samples["test"]), 4)
    logger.info(f"PSI: {checks.get('psi_cs_norm')} val/test {checks['psi_cs_norm_val_test']}")
    with open(out_dir / "checks.json", "w") as fh:
        json.dump(checks, fh, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
