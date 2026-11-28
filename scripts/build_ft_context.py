"""Признаки ветки дообучения на val (только val и test, как `finetune_extras.py` у hivaze): центральность — cos
эмбеддинга кандидата к среднему (нормированных) эмбеддингов кандидатов ленты -> CACHE_DIR/<out>/<split>.parquet
(feed_id, item_id, ft_centrality). Кандидат без эмбеддинга — 0; лента без эмбеддингов — 0.

uv run python scripts/build_ft_context.py --out ftctx/v1
"""

import click
import numpy as np
import polars as pl
from loguru import logger

from avito_cup.data import impression_files, load_item_embeddings
from avito_cup.metrics import ndcg_per_feed
from avito_cup.paths import CACHE_DIR


def unit_rows(x: np.ndarray) -> np.ndarray:  # без numba-модулей признаков: на сервере обучения numba нет
    x = np.asarray(x, np.float32)
    n = np.sqrt((x * x).sum(1, keepdims=True))
    return np.where(n > 0, x / np.maximum(n, 1e-12), 0.0).astype(np.float32)


def centrality(n_cand: np.ndarray, c_emb: np.ndarray, table: np.ndarray) -> np.ndarray:
    """cos кандидата к среднему кандидату своей ленты; c_emb — строки table (−1 — нет эмбеддинга)."""
    has = c_emb >= 0
    e = np.zeros((len(c_emb), table.shape[1]), np.float32)
    e[has] = unit_rows(table[c_emb[has]])
    n_cand = np.asarray(n_cand, np.int64)
    starts = np.r_[0, np.cumsum(n_cand)[:-1]]
    mean = unit_rows(np.add.reduceat(e, starts, axis=0))  # пустых лент нет: M ≥ 1
    return (e * np.repeat(mean, n_cand, axis=0)).sum(1).astype(np.float32)


def one_file(path, emb) -> pl.DataFrame:
    d = pl.read_parquet(path, columns=["feed_id", "item_id", "item_id__embedding_idx"])
    n_cand = d["item_id"].list.len().to_numpy()
    c_emb = d["item_id__embedding_idx"].explode().to_numpy()
    rows = np.unique(c_emb[c_emb >= 0])
    table = np.asarray(emb[rows], np.float32)
    c_loc = np.where(c_emb >= 0, np.searchsorted(rows, c_emb), -1)
    df = pl.DataFrame(
        {
            "feed_id": np.repeat(d["feed_id"].to_numpy(), n_cand),
            "item_id": d["item_id"].explode().to_numpy(),
            "ft_centrality": centrality(n_cand, c_loc, table),
        }
    )
    return df.unique(["feed_id", "item_id"], maintain_order=True)


@click.command()
@click.option("--out", default="ftctx/v1")
@click.option("--splits", default="val,test")
def main(out, splits):
    out_dir = CACHE_DIR / out
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in splits.split(","):
        emb = load_item_embeddings(split)
        df = pl.concat([one_file(p, emb) for p in impression_files(split)])
        df.write_parquet(out_dir / f"{split}.parquet")
        logger.info(f"{split}: {len(df):,} строк -> {out_dir / f'{split}.parquet'}")
    if "val" in splits.split(","):
        val = pl.read_parquet(impression_files("val"), columns=["feed_id", "item_id", "target"]).explode(
            ["item_id", "target"]
        )
        x = val.join(pl.read_parquet(out_dir / "val.parquet"), on=["feed_id", "item_id"], how="left")
        fid, tgt, c = x["feed_id"].to_numpy(), x["target"].to_numpy(), x["ft_centrality"].to_numpy()
        logger.info(
            f"val NDCG ft_centrality: +{ndcg_per_feed(fid, tgt, c).mean():.4f} / −{ndcg_per_feed(fid, tgt, -c).mean():.4f}"
        )


if __name__ == "__main__":
    main()
