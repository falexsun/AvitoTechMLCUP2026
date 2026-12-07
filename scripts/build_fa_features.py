"""FA: признаки динамики интересов только из текущей ленты.
Запуск из корня проекта. Не читает target, pos или будущие ленты.
"""

import argparse

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from avito_cup.data import impression_files, load_item_embeddings
from avito_cup.features.embeddings import user_item_similarity
from avito_cup.paths import CACHE_DIR

KEYS = ["feed_id", "item_id"]
NAMES = [
    "fa_cat_recent",
    "fa_cat_old",
    "fa_cat_trend",
    "fa_missing_share",
    "fa_cat_emerging",
    "fa_cat_fading",
    "fa_action_trend",
    "fa_view_trend",
    "fa_has_old",
    "fa_has_action_old",
    "fa_has_view_old",
    "fa_has_history",
]
COLS = KEYS + [
    "category_id",
    "f1",
    "user_embedding",
    "item_id__embedding_idx",
    "history__category_id",
    "history__event_type",
    "history__item_id__embedding_idx",
]


def share(history, cats):
    """Доля событий каждой категории кандидата в указанной части истории."""
    if len(history) == 0:
        return np.full(len(cats), np.nan, np.float32)
    u, counts = np.unique(history, return_counts=True)
    p = np.minimum(np.searchsorted(u, cats), len(u) - 1)
    return np.where(u[p] == cats, counts[p] / len(history), 0).astype(np.float32)


def trend(history, cats):
    recent = share(history[:10], cats)
    old = share(history[10:], cats)
    return recent, old, recent - old


def category_block(cats, hist, types, idx):
    cats, hist, types, idx = map(np.asarray, (cats, hist, types, idx))
    if not (len(hist) == len(types) == len(idx)):
        raise ValueError("Несогласованные массивы истории")
    r, o, t = trend(hist, cats)
    actions, views = hist[types != 1], hist[types == 1]
    n = len(cats)

    def const(x):
        return np.full(n, x, dtype=np.float32)

    valid = len(hist) > 10
    # Нулевой флаг для неопределённого перехода; отдельный has_old различает случаи.
    return np.column_stack(
        [
            r,
            o,
            t,
            const((idx < 0).mean() if len(idx) else np.nan),
            ((r > 0) & (o == 0)).astype(np.float32),
            ((r == 0) & (o > 0)).astype(np.float32),
            trend(actions, cats)[2],
            trend(views, cats)[2],
            const(valid),
            const(len(actions) > 10),
            const(len(views) > 10),
            const(len(hist) > 0),
        ]
    ).astype(np.float32)


def one_file(path, embeddings):
    raw = pl.read_parquet(path, columns=COLS)
    blocks = []
    for r in raw.select(
        "category_id", "history__category_id", "history__event_type", "history__item_id__embedding_idx"
    ).iter_rows(named=True):
        blocks.append(
            category_block(
                r["category_id"],
                r["history__category_id"] or [],
                r["history__event_type"] or [],
                r["history__item_id__embedding_idx"] or [],
            )
        )
    rows = raw.select("feed_id", "item_id", "f1").explode("item_id", "f1")
    sims = user_item_similarity(raw, embeddings).select("emb_cosine")
    assert len(rows) == len(sims) == sum(map(len, blocks))
    rows = pl.concat([rows, sims, pl.DataFrame(np.concatenate(blocks), schema=NAMES, orient="row")], how="horizontal")

    # Та же формула разницы рангов, что в CB06; ранги по возрастанию.
    def rank(c):
        return pl.col(c).fill_nan(None).rank("average").over("feed_id") / pl.len().over("feed_id")

    rows = rows.with_columns((rank("f1") - rank("emb_cosine")).cast(pl.Float32).alias("fa_rank_diff"))
    return rows.select(*KEYS, *NAMES, "fa_rank_diff")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--splits", default="val,test,train")
    p.add_argument("--out", default="fa/v1")
    p.add_argument("--limit-files", type=int, default=None, help="Только smoke; отдельный out")
    p.add_argument("--train-files", type=int, default=None, help="Равномерная подвыборка train, как train_nn.py")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    if a.limit_files is not None and (a.limit_files < 1 or a.out == "fa/v1"):
        p.error("--limit-files требует положительное число и отдельный --out (например fa/smoke)")
    if a.train_files is not None and (a.train_files < 1 or a.out == "fa/v1"):
        p.error("--train-files требует отдельный --out (например fa/proxy)")
    dest = CACHE_DIR / a.out
    dest.mkdir(parents=True, exist_ok=True)
    for split in a.splits.split(","):
        if split not in ("train", "val", "test"):
            p.error(f"Неизвестный split: {split}")
        files = impression_files(split)
        if not files:
            raise FileNotFoundError(split)
        if split == "train" and a.train_files and a.train_files < len(files):
            files = [files[i] for i in np.linspace(0, len(files) - 1, a.train_files).round().astype(int)]
        if a.limit_files:
            files = files[: a.limit_files]
        final = dest / f"{split}.parquet"
        if final.exists() and not a.overwrite:
            raise FileExistsError(f"{final}: используйте --overwrite только осознанно")
        tmp = final.with_suffix(".tmp")
        emb = load_item_embeddings(split)
        writer, total = None, 0
        try:
            for i, path in enumerate(files, 1):
                df = one_file(path, emb)
                if df.select(KEYS).n_unique() != len(df):
                    # В train лента иногда содержит объявление дважды; признаки FA зависят только от категории
                    # и истории ленты, у повторов они одинаковые — оставляем первую строку (load_extra берёт её же).
                    if split != "train":
                        raise ValueError(f"Дубли (feed_id,item_id): {path}")
                    df = df.unique(KEYS, keep="first", maintain_order=True)
                table = df.to_arrow()
                if writer is None:
                    writer = pq.ParquetWriter(tmp, table.schema, compression="zstd")
                writer.write_table(table)
                total += len(df)
                if i % 16 == 0 or i == len(files):
                    print(f"{split}: {i}/{len(files)}, {total:,} rows", flush=True)
            writer.close()
            writer = None
            tmp.replace(final)
        finally:
            if writer is not None:
                writer.close()
            if tmp.exists():
                tmp.unlink()
        print(f"Готово: {final}", flush=True)


if __name__ == "__main__":
    main()
