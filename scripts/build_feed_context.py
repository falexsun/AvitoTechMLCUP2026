"""Контекст ленты (семейства 3 и 4 ТЗ reports/spec_hivaze_features.md): почти-дубликаты nd_*, конкуренция за события
истории hn_* / hs_*, max cos по типам событий ht_* -> CACHE_DIR/<out>/<split>.parquet (feed_id, item_id, NAMES).

Функция одной ленты — считаем по файлам, без общих таблиц. На val — NDCG каждой колонки (CACHE_DIR/<out>/checks.json).

uv run python scripts/build_feed_context.py --out feedctx/v1 --splits val,test,train
"""

import json
import time

import click
import numpy as np
import polars as pl
import pyarrow.parquet as pq
from loguru import logger

from avito_cup.data import impression_files, load_item_embeddings
from avito_cup.features.checks import ndcg_groups, pick_file_ids, psi
from avito_cup.features.feed_context import NAMES, feed_context
from avito_cup.features.flat import offsets
from avito_cup.paths import CACHE_DIR

COLS = [
    "feed_id", "item_id", "item_id__embedding_idx", "f1", "user_embedding",
    "history__item_id__embedding_idx", "history__event_type",
]  # fmt: skip


def one_file(path, emb) -> pl.DataFrame:
    d = pl.read_parquet(path, columns=COLS)
    n_cand = d["item_id"].list.len().to_numpy()
    n_hist = d["history__event_type"].list.len().fill_null(0).to_numpy()
    c_emb = d["item_id__embedding_idx"].explode().to_numpy()
    h_emb = d["history__item_id__embedding_idx"].explode().drop_nulls().to_numpy()
    h_type = d["history__event_type"].explode().drop_nulls().to_numpy()
    rows = np.unique(np.r_[c_emb[c_emb >= 0], h_emb[h_emb >= 0]])
    table = np.asarray(emb[rows], np.float32)
    remap = lambda x: np.where(x >= 0, np.searchsorted(rows, x), -1)  # noqa: E731
    user = np.stack(d["user_embedding"].to_numpy()).astype(np.float32)
    f1 = d["f1"].explode().to_numpy().astype(np.float32)
    out = feed_context(offsets(n_cand), n_cand, offsets(n_hist), n_hist, remap(c_emb), remap(h_emb), h_type,
                       table, user, f1)  # fmt: skip
    df = pl.DataFrame(
        {"feed_id": np.repeat(d["feed_id"].to_numpy(), n_cand), "item_id": d["item_id"].explode().to_numpy()}
        | {n: out[:, k] for k, n in enumerate(NAMES)}
    )
    return df.unique(["feed_id", "item_id"], maintain_order=True)


@click.command()
@click.option("--out", default="feedctx/v1")
@click.option("--splits", default="val,test,train")
@click.option("--train-files", type=int, default=None, help="Сколько файлов train (по умолчанию все).")
def main(out, splits, train_files):
    out_dir = CACHE_DIR / out
    out_dir.mkdir(parents=True, exist_ok=True)
    checks_path = out_dir / "checks.json"
    checks = json.loads(checks_path.read_text()) if checks_path.exists() else {}
    for split in splits.split(","):
        files = impression_files(split)
        files = [files[i] for i in pick_file_ids(len(files), train_files if split == "train" else None)]
        emb = load_item_embeddings(split)
        tmp, writer, t0, n = out_dir / f"{split}.tmp", None, time.time(), 0
        for i, path in enumerate(files):
            tab = one_file(path, emb).to_arrow()
            writer = writer or pq.ParquetWriter(tmp, tab.schema, compression="zstd")
            writer.write_table(tab)
            n += tab.num_rows
            if (i + 1) % 16 == 0 or i + 1 == len(files):
                logger.info(f"{split}: {i + 1}/{len(files)} файлов, {n:,} строк, {time.time() - t0:.0f} с")
        writer.close()
        tmp.rename(out_dir / f"{split}.parquet")

    if "val" in splits.split(","):
        val = pl.read_parquet(impression_files("val"), columns=["feed_id", "item_id", "target"]).explode(
            "item_id", "target"
        )
        feats = val.select("feed_id", "item_id").join(
            pl.read_parquet(out_dir / "val.parquet"), on=["feed_id", "item_id"], how="left"
        )
        fid, tgt = val["feed_id"].to_numpy(), val["target"].to_numpy()
        later = {int(f): False for f in np.unique(fid)}
        test = pl.read_parquet(out_dir / "test.parquet") if (out_dir / "test.parquet").exists() else None
        for name in NAMES:
            x = feats[name].to_numpy()
            r = ndcg_groups(fid, tgt, x, later)["all"]
            r_neg = ndcg_groups(fid, tgt, -x, later)["all"]
            checks[f"val_ndcg_{name}"] = {"plus": r, "minus": r_neg}
            if test is not None:
                checks[f"psi_val_test_{name}"] = round(psi(x, test[name].to_numpy()), 4)
            logger.info(f"val NDCG {name}: +{r:.4f} / −{r_neg:.4f}")
    checks_path.write_text(json.dumps(checks, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
