"""Тест на утечку на train (там у пользователей много лент, val почти без повторов): NDCG одного признака на лентах,
у пользователя которых есть более поздняя лента, и на остальных — для готовой таблицы и (для histcnt) варианта без
вычитания поздних снапшотов.

uv run python scripts/check_leak_train.py --table histcnt/v1 --col hc_all --files 8 --raw-counts
uv run python scripts/check_leak_train.py --table covis_seq/w20 --col cs_norm --files 8
"""

import json

import click
import numpy as np
import polars as pl
from loguru import logger

from avito_cup.data import impression_files
from avito_cup.features.checks import has_later_feed, ndcg_groups, pick_file_ids
from avito_cup.features.flat import load_flat
from avito_cup.features.hist_counts import NAMES, global_counts
from avito_cup.paths import CACHE_DIR, SPLITS


@click.command()
@click.option("--table", required=True)
@click.option("--col", required=True)
@click.option("--files", type=int, default=8)
@click.option("--raw-counts", is_flag=True, help="Сравнить со счётчиком без вычитания (семейство 1).")
def main(table, col, files, raw_counts):
    flats = {s: load_flat(s) for s in SPLITS}
    user = np.concatenate([np.asarray(flats[s]["user_id"]) for s in SPLITS])
    ts = np.concatenate([np.asarray(flats[s]["timestamp"]) for s in SPLITS])
    n_tr = len(flats["train"]["feed_id"])
    later = has_later_feed(user, ts)[:n_tr]
    later_by_feed = dict(zip(np.asarray(flats["train"]["feed_id"]).tolist(), later.tolist(), strict=True))
    paths = [impression_files("train")[i] for i in pick_file_ids(512, files)]
    val = pl.read_parquet(paths, columns=["feed_id", "item_id", "target"]).explode("item_id", "target")
    feeds = val.select("feed_id").unique()
    tab = pl.scan_parquet(CACHE_DIR / table / "train.parquet").join(feeds.lazy(), on="feed_id", how="semi").collect()
    df = val.join(tab, on=["feed_id", "item_id"], how="left")
    fid, tgt = df["feed_id"].to_numpy(), df["target"].to_numpy()
    res = {"sub": ndcg_groups(fid, tgt, df[col].to_numpy(), later_by_feed)}
    if raw_counts:
        hist = np.concatenate([np.asarray(flats[s]["hist_item"]) for s in SPLITS])
        types = np.concatenate([np.asarray(flats[s]["hist_type"]) for s in SPLITS])
        n_items = int(max(hist.max(), df["item_id"].max())) + 1
        counts = global_counts(hist, types, n_items)[:, NAMES.index(col)]
        res["raw"] = ndcg_groups(fid, tgt, np.log1p(counts[df["item_id"].to_numpy()]), later_by_feed)
    for k, v in res.items():
        logger.info(f"train ({files} файлов) NDCG {col} [{k}]: {v}")
    out = CACHE_DIR / table / f"leak_train_{col}.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
