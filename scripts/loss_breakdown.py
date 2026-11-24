"""Где ансамбль r20 теряет NDCG на val: разбивка лент по истории пользователя и по позитиву.

Для каждой группы: доля лент, NDCG r20, случайного порядка, прирост над случайным и доля общей потери (1 − NDCG).
uv run python scripts/loss_breakdown.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

from avito_cup.data import impression_files
from avito_cup.metrics import ndcg_per_feed
from avito_cup.paths import CACHE_DIR

sys.path.insert(0, str(Path(__file__).parent))
from val_testlike import blend_scores  # noqa: E402

BASE = "blend_r20_full_ft"


def bucket(x: np.ndarray, edges: list[float], names: list[str]) -> np.ndarray:
    return np.array(names, dtype=object)[np.searchsorted(edges, x, side="left")]


def main():
    cfg = next(
        json.loads(s)["config"]
        for s in Path("reports/experiments.jsonl").read_text().splitlines()
        if json.loads(s)["name"] == BASE
    )
    feeds = pl.read_parquet(
        impression_files("val"),
        columns=[
            "feed_id",
            "item_id",
            "category_id",
            "target",
            "user_embedding",
            "history__item_id",
            "history__category_id",
            "history__event_type",
        ],
    ).sort("feed_id")
    rows = feeds.select("feed_id", "item_id", "category_id", "target").explode(["item_id", "category_id", "target"])
    base = rows.select(pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32))
    s = blend_scores(base, cfg["members"], cfg["weights"])
    fid, tgt = rows["feed_id"].to_numpy(), rows["target"].to_numpy()
    model = ndcg_per_feed(fid, tgt, s)
    rnd = np.mean([ndcg_per_feed(fid, tgt, np.random.default_rng(i).random(len(fid))) for i in range(5)], axis=0)

    warm = set(pl.read_parquet(CACHE_DIR / "item_stats" / "train_freq.parquet", columns=["item_id"])["item_id"])
    pos = rows.filter(pl.col("target") == 1)
    pos = pos.with_columns(pl.col("item_id").is_in(list(warm)).alias("warm"))
    f = (
        feeds.select(
            "feed_id",
            pl.col("item_id").list.len().alias("n_cand"),
            pl.col("history__item_id").list.len().alias("h_len"),
            pl.col("history__category_id").list.n_unique().alias("h_cats"),
            pl.col("user_embedding").is_null().alias("no_uemb"),
            pl.col("history__event_type"),
            pl.col("history__category_id"),
        )
        .join(
            pos.group_by("feed_id").agg(
                pl.len().alias("n_pos"),
                pl.col("warm").mean().alias("pos_warm"),
                pl.col("category_id").alias("pos_cats"),
                pl.col("category_id").n_unique().alias("pos_ncat"),
            ),
            on="feed_id",
            how="left",
        )
        .sort("feed_id")
    )
    # Доля событий истории в категории позитива (по первому позитиву) и ранг этой категории в истории.
    hc = f["history__category_id"].to_list()
    pc = f["pos_cats"].to_list()
    share, rank, last_same, first_same = [], [], [], []
    for h, p in zip(hc, pc, strict=False):
        if not p or not h:
            share.append(0.0), rank.append(99), last_same.append(False), first_same.append(False)
            continue
        h = [x for x in h if x is not None]
        cats, cnt = np.unique(h, return_counts=True) if h else (np.array([]), np.array([]))
        order = cats[np.argsort(-cnt)]
        c = p[0]
        share.append(float(np.mean(np.array(h) == c)) if h else 0.0)
        rank.append(int(np.flatnonzero(order == c)[0]) + 1 if c in order else 99)
        last_same.append(h[-1] == c if h else False)
        first_same.append(h[0] == c if h else False)
    f = f.with_columns(
        pl.Series("model", model),
        pl.Series("rnd", rnd),
        pl.Series("pos_share", share),
        pl.Series("pos_rank", rank),
        pl.Series("last_same", last_same),
        pl.Series("first_same", first_same),
    )
    assert len(f) == len(model)
    total_loss = (1 - f["model"]).sum()
    print(
        f"r20 val {f['model'].mean():.5f}, случайный {f['rnd'].mean():.5f}, лент {len(f)}, без позитива "
        f"{f['n_pos'].is_null().sum()}"
    )

    groups = {
        "длина истории": bucket(
            f["h_len"].to_numpy(), [0, 15, 63, 255], ["0", "1–15", "16–63", "64–255", "256 (обрезана)"]
        ),
        "категорий в истории": bucket(f["h_cats"].to_numpy(), [1, 3, 7], ["≤1", "2–3", "4–7", "8+"]),
        "позитивов в ленте": bucket(f["n_pos"].fill_null(0).to_numpy(), [1, 2], ["1", "2", "3+"]),
        "позитивы в разных категориях": np.where(f["pos_ncat"].fill_null(0).to_numpy() > 1, "да", "нет"),
        "позитив тёплый (есть в train)": bucket(
            f["pos_warm"].fill_null(0).to_numpy(), [0, 0.999], ["все холодные", "часть", "все тёплые"]
        ),
        "доля истории в категории позитива": bucket(
            np.array(share), [0, 0.1, 0.3, 0.6], ["0 (новая категория)", "≤10%", "10–30%", "30–60%", "60%+"]
        ),
        "ранг категории позитива в истории": bucket(np.array(rank), [1, 3, 98], ["1-я", "2–3", "4+", "нет в истории"]),
        "последний элемент истории в категории позитива": np.where(np.array(last_same), "да", "нет"),
        "первый элемент истории в категории позитива": np.where(np.array(first_same), "да", "нет"),
        "кандидатов в ленте": bucket(f["n_cand"].to_numpy(), [29, 99, 199], ["<30", "30–99", "100–199", "200+"]),
        "нет user_embedding": np.where(f["no_uemb"].to_numpy(), "да", "нет"),
    }
    m, r = f["model"].to_numpy(), f["rnd"].to_numpy()
    for title, g in groups.items():
        print(
            f"\n### {title}\n| Группа | Лент | r20 | Случайный | Прирост | Доля потери |\n|---|---:|---:|---:|---:|---:|"
        )
        for name in sorted(set(g), key=str):
            k = g == name
            print(
                f"| {name} | {k.mean():.1%} | {m[k].mean():.4f} | {r[k].mean():.4f} | {m[k].mean() - r[k].mean():+.4f} "
                f"| {(1 - m[k]).sum() / total_loss:.1%} |"
            )


if __name__ == "__main__":
    main()
