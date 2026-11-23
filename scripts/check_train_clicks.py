"""Клики пользователя в его лентах train, которых нет в истории (история обрезана на 256): есть ли там сигнал для val.

Для лент val, чей пользователь есть в train: позитивы его лент train, не попавшие в history__item_id ленты val.
Признак — max cos кандидата к этим объявлениям (и ко всем кликам train). Печатает покрытие, NDCG признака одного
и прибавку его z-оценки к ансамблю blend_r20_full_ft на val.

uv run python scripts/check_train_clicks.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
from loguru import logger

from avito_cup.data import gather_embeddings, impression_files, load_item_embeddings
from avito_cup.metrics import ndcg_per_feed

sys.path.insert(0, str(Path(__file__).parent))
from val_testlike import blend_scores  # noqa: E402

BLEND = "blend_r20_full_ft"


def unit(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-6)


def main():
    val = pl.read_parquet(
        impression_files("val"),
        columns=["feed_id", "user_id", "item_id", "item_id__embedding_idx", "target", "history__item_id"],
    )
    users = val.filter(pl.col("user_id") != 0)["user_id"].unique()
    tr = (
        pl.scan_parquet(impression_files("train"))
        .select("user_id", "item_id", "item_id__embedding_idx", "target")
        .filter(pl.col("user_id").is_in(users.to_list()))
        .explode(["item_id", "item_id__embedding_idx", "target"])
        .filter(pl.col("target") == 1)
        .unique(["user_id", "item_id"])
        .collect()
    )
    logger.info(f"пользователей val в train с кликами: {tr['user_id'].n_unique()} из {len(users)}; кликов {len(tr)}")

    emb_tr, emb_val = load_item_embeddings("train"), load_item_embeddings("val")
    e, miss_e = gather_embeddings(emb_tr, tr["item_id__embedding_idx"].to_numpy())
    ok = ~miss_e
    tr = tr.filter(pl.Series(ok))
    clicks_emb = unit(e[ok])
    row_of = {}  # пользователь -> (item_id, строки clicks_emb)
    for (u,), g in tr.with_columns(pl.int_range(pl.len()).alias("k")).group_by(["user_id"]):
        row_of[u] = (g["item_id"].to_numpy(), g["k"].to_numpy())

    ex = val.explode(["item_id", "item_id__embedding_idx", "target"])
    ce, cmiss = gather_embeddings(emb_val, ex["item_id__embedding_idx"].to_numpy())
    cok = ~cmiss
    ce = unit(ce)
    fid, tgt = ex["feed_id"].to_numpy(), ex["target"].to_numpy()
    f_extra = np.full(len(ex), np.nan, dtype=np.float32)
    f_all = np.full(len(ex), np.nan, dtype=np.float32)
    starts = np.r_[0, np.cumsum(val["item_id"].list.len().to_numpy())]
    n_feeds_extra, n_extra = 0, []
    for i, (u, hist) in enumerate(zip(val["user_id"].to_list(), val["history__item_id"].to_list(), strict=True)):
        if u not in row_of:
            continue
        items, rows = row_of[u]
        a, b = starts[i], starts[i + 1]
        sims = ce[a:b] @ clicks_emb[rows].T
        sims[~cok[a:b]] = np.nan
        f_all[a:b] = sims.max(1)
        miss = ~np.isin(items, np.array(hist or [], dtype=np.int64))
        n_extra.append(miss.sum())
        if miss.any():
            n_feeds_extra += 1
            f_extra[a:b] = sims[:, miss].max(1)
    n_extra = np.array(n_extra)
    logger.info(
        f"лент val с кликами в train: {len(n_extra)} из {len(val)}; с кликами вне истории: {n_feeds_extra} "
        f"(медиана таких кликов {np.median(n_extra[n_extra > 0]) if (n_extra > 0).any() else 0})"
    )

    runs = {
        json.loads(s)["name"]: json.loads(s)["config"]
        for s in Path("reports/experiments.jsonl").read_text().splitlines()
        if json.loads(s)["name"] == BLEND
    }
    base = ex.select(pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32))
    blend = blend_scores(base, runs[BLEND]["members"], runs[BLEND]["weights"])
    rng = np.random.default_rng(0)
    for name, f in (("клики вне истории", f_extra), ("все клики train", f_all)):
        has = pl.DataFrame({"f": fid, "x": f}).group_by("f", maintain_order=True).agg(pl.col("x").is_not_nan().any())
        sel_feeds = set(has.filter(pl.col("x"))["f"].to_list())
        m = np.isin(fid, list(sel_feeds))
        x = np.nan_to_num(f, nan=-1.0)
        z = (
            pl.DataFrame({"f": fid, "x": x})
            .select(((pl.col("x") - pl.col("x").mean().over("f")) / (pl.col("x").std().over("f") + 1e-6)).fill_nan(0))[
                "x"
            ]
            .to_numpy()
        )
        one = ndcg_per_feed(fid[m], tgt[m], x[m] + rng.random(m.sum()) * 1e-6).mean()
        rnd = ndcg_per_feed(fid[m], tgt[m], rng.random(m.sum())).mean()
        b0 = ndcg_per_feed(fid[m], tgt[m], blend[m]).mean()
        line = f"{name}: лент {len(sel_feeds)}, один {one:.4f} (случайный {rnd:.4f}), ансамбль на них {b0:.4f};"
        for w in (0.02, 0.05, 0.1, 0.2):
            line += f" +{w}: {ndcg_per_feed(fid[m], tgt[m], blend[m] + w * z[m]).mean():.4f}"
        line += f" | весь val: {ndcg_per_feed(fid, tgt, blend).mean():.5f} -> " + ", ".join(
            f"{ndcg_per_feed(fid, tgt, blend + w * z).mean():.5f}" for w in (0.05, 0.1)
        )
        print(line)


if __name__ == "__main__":
    main()
