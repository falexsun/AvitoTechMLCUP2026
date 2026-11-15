"""Признаки сходства пользователь ↔ кандидат по эмбеддингам (как в CatBoost-бейзлайне), векторизованно."""

import numpy as np
import polars as pl

from avito_cup.data import EMB_DIM, gather_embeddings


def user_item_similarity(feeds: pl.DataFrame, embeddings: np.memmap, chunk_rows: int = 1_000_000) -> pl.DataFrame:
    """feeds — НЕразвёрнутые ленты (user_embedding, item_id__embedding_idx).

    Возвращает DataFrame с emb_dot, emb_cosine, emb_missing в порядке explode() кандидатов.
    """
    lens = feeds["item_id__embedding_idx"].list.len().to_numpy()
    users = np.asarray(feeds["user_embedding"].list.to_array(EMB_DIM).to_numpy(), dtype=np.float32)
    user_rows = np.repeat(np.arange(len(feeds)), lens)
    idx = feeds["item_id__embedding_idx"].explode().to_numpy()

    dot = np.empty(len(idx), dtype=np.float32)
    cos = np.empty(len(idx), dtype=np.float32)
    user_norm = np.linalg.norm(users, axis=1)
    for start in range(0, len(idx), chunk_rows):
        sl = slice(start, start + chunk_rows)
        items, _ = gather_embeddings(embeddings, idx[sl])
        u = users[user_rows[sl]]
        d = np.einsum("ij,ij->i", items, u)
        denom = np.linalg.norm(items, axis=1) * user_norm[user_rows[sl]]
        dot[sl] = d
        cos[sl] = np.divide(d, denom, out=np.zeros_like(d), where=denom > 0)
    return pl.DataFrame({"emb_dot": dot, "emb_cosine": cos, "emb_missing": (idx < 0).astype(np.float32)})
