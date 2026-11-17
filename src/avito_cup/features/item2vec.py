"""item2vec: поведенческие эмбеддинги объявлений (word2vec skip-gram по историям пользователей).

Обобщение co-visitation: объявления становятся близки не только при прямом соседстве в истории,
но и через общих «соседей». Признаки кандидата — сходства его вектора с векторами истории ленты.

Против утечки (клик из train попадает в более позднюю историю того же пользователя) — 2 фолда по пользователям:
модель k учится на историях пользователей с user_id % 2 == k, а признаки ленты пользователя из фолда k
считаются моделью 1 - k. Пользователи с user_id = 0 в обучение не входят, их признаки — от модели 0.
"""

from pathlib import Path

import numpy as np
import polars as pl
from loguru import logger

FOLDS = 2
DIM = 64
WINDOW = 5
MIN_COUNT = 3
EPOCHS = 3
QUERY_LEN = 64  # сколько свежих событий истории ленты сравниваем с кандидатом
I2V_FEATURES = ["i2v_max", "i2v_mean", "i2v_max_r10", "i2v_prof", "i2v_known"]


def train_models(hist: pl.DataFrame, out_dir: Path, workers: int = 12) -> None:
    """hist — build_sources() из covis: user_id, item (список, позиция 0 — свежее). Пишет vocab и векторы по фолдам."""
    from gensim.models import Word2Vec

    out_dir.mkdir(parents=True, exist_ok=True)
    for k in range(FOLDS):
        part = hist.filter(pl.col("user_id") % FOLDS == k).select(pl.col("item").list.reverse())  # в хронологии
        counts = part.select(pl.col("item").explode()).drop_nulls().group_by("item").len()
        vocab = counts.filter(pl.col("len") >= MIN_COUNT).select("item").with_row_index("idx")
        logger.info(f"item2vec фолд {k}: {len(part):,} историй, словарь {len(vocab):,} объявлений")
        mapping = dict(zip(vocab["item"].to_list(), vocab["idx"].to_list(), strict=True))
        sentences = [[mapping[i] for i in s if i in mapping] for s in part["item"].to_list()]
        sentences = [s for s in sentences if len(s) > 1]
        model = Word2Vec(
            sentences,
            vector_size=DIM,
            window=WINDOW,
            min_count=1,
            sg=1,
            negative=5,
            sample=1e-4,
            epochs=EPOCHS,
            workers=workers,
            seed=k,
        )
        idx = np.array(model.wv.index_to_key, dtype=np.int64)  # dense-индексы vocab в порядке модели
        vec = np.zeros((len(vocab), DIM), dtype=np.float32)
        vec[idx] = model.wv.vectors
        vec /= np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-6)
        np.save(out_dir / f"vectors_{k}.npy", vec)
        vocab.write_parquet(out_dir / f"vocab_{k}.parquet")
        del sentences, model


def _lookup(vocab: pl.DataFrame, items: pl.Series) -> np.ndarray:
    """dense-индекс объявления в словаре модели или -1."""
    return (
        pl.DataFrame({"item": items})
        .join(vocab, on="item", how="left")
        .select(pl.col("idx").fill_null(-1).cast(pl.Int64))
        .to_series()
        .to_numpy()
    )


def i2v_features(files: list[Path], model_dir: Path) -> pl.DataFrame:
    """Признаки I2V_FEATURES для всех кандидатов лент из files: feed_id, item_id, i2v_*."""
    feeds = pl.read_parquet(files, columns=["feed_id", "user_id", "item_id", "history__item_id"]).with_columns(
        pl.col("history__item_id").list.head(QUERY_LEN)
    )
    model_of = np.where(feeds["user_id"].to_numpy() > 0, 1 - feeds["user_id"].to_numpy() % FOLDS, 0)
    m_len = feeds["item_id"].list.len().to_numpy()
    h_len = feeds["history__item_id"].list.len().to_numpy()
    m_off, h_off = np.r_[0, np.cumsum(m_len)], np.r_[0, np.cumsum(h_len)]
    cand = feeds["item_id"].explode()
    hist = feeds["history__item_id"].explode()
    if len(hist) != h_off[-1]:
        hist = hist.drop_nulls()
    out = np.full((m_off[-1], len(I2V_FEATURES)), np.nan, dtype=np.float32)
    out[:, -1] = 0
    for k in range(FOLDS):
        vec = np.load(model_dir / f"vectors_{k}.npy", mmap_mode="r")
        vocab = pl.read_parquet(model_dir / f"vocab_{k}.parquet")
        c_idx, h_idx = _lookup(vocab, cand), _lookup(vocab, hist)
        for i in np.flatnonzero(model_of == k):
            cs, ce, hs, he = m_off[i], m_off[i + 1], h_off[i], h_off[i + 1]
            ci, hi = c_idx[cs:ce], h_idx[hs:he]
            ok_c, ok_h = ci >= 0, hi >= 0
            out[cs:ce, 4] = ok_c
            if not ok_c.any() or not ok_h.any():
                continue
            cv = np.asarray(vec[ci[ok_c]])
            hpos = np.flatnonzero(ok_h)
            hv = np.asarray(vec[hi[ok_h]])
            s = cv @ hv.T
            rows = cs + np.flatnonzero(ok_c)
            out[rows, 0] = s.max(1)
            out[rows, 1] = s.mean(1)
            r10 = hpos < 10
            if r10.any():
                out[rows, 2] = s[:, r10].max(1)
            prof = hv.mean(0)
            out[rows, 3] = cv @ (prof / max(np.linalg.norm(prof), 1e-6))
    res = pl.DataFrame(
        {"feed_id": np.repeat(feeds["feed_id"].to_numpy(), m_len), "item_id": cand.to_numpy()}
    ).with_columns(pl.Series(n, out[:, j]) for j, n in enumerate(I2V_FEATURES))
    return res.unique(["feed_id", "item_id"])
