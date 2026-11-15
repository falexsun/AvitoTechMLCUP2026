"""NDCG, совпадающий с эталонным расчётом организаторов (scripts/baselines/calculate_metrics.py).

- gain — бинарный target, discount = 1 / log2(position + 1), position с 1;
- при равных score негативы ставятся ВЫШЕ позитивов (пессимистичные тай-брейки);
- лента без позитивов -> NDCG = 1;
- среднее по лентам с равным весом.
Основная метрика лидерборда — полный NDCG (k=None).
"""

import numpy as np
import polars as pl


def ndcg_per_feed(feed_ids: np.ndarray, targets: np.ndarray, scores: np.ndarray, k: int | None = None) -> np.ndarray:
    feed_ids = np.asarray(feed_ids)
    targets = np.asarray(targets, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)

    # Сортировка: по ленте, внутри — score по убыванию, при равенстве — target по возрастанию (негативы первыми).
    order = np.lexsort((targets, -scores, feed_ids))
    f, t = feed_ids[order], targets[order]
    starts = np.r_[0, np.flatnonzero(f[1:] != f[:-1]) + 1]
    sizes = np.diff(np.r_[starts, len(f)])
    pos = np.arange(len(f)) - np.repeat(starts, sizes)  # 0-based позиция внутри ленты
    disc = 1.0 / np.log2(pos + 2.0)
    if k is not None:
        disc = np.where(pos < k, disc, 0.0)

    dcg = np.add.reduceat(t * disc, starts)
    # Идеальный порядок: позитивы первыми.
    ideal_t = t[np.lexsort((-t, f))]
    idcg = np.add.reduceat(ideal_t * disc, starts)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(idcg > 0, dcg / idcg, 1.0)


def ndcg(feed_ids, targets, scores, k: int | None = None) -> float:
    return float(ndcg_per_feed(feed_ids, targets, scores, k).mean())


def evaluate(frame: pl.DataFrame, score_col: str = "score") -> dict[str, float]:
    """frame: feed_id, target, score (строки «лента × кандидат»)."""
    args = (frame["feed_id"].to_numpy(), frame["target"].to_numpy(), frame[score_col].to_numpy())
    return {
        "ndcg": ndcg(*args),
        "ndcg_at_30": ndcg(*args, k=30),
        "ndcg_at_10": ndcg(*args, k=10),
        "feeds": int(frame["feed_id"].n_unique()),
        "rows": len(frame),
    }
