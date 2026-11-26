"""Общие проверки новых признаков кандидата на val: NDCG одного признака, тест на утечку по «поздним лентам», PSI."""

import numpy as np
import polars as pl

from avito_cup.metrics import ndcg_per_feed


def pick_file_ids(n_all: int, n_files: int | None) -> np.ndarray:
    """Те же номера файлов, что build_features.pick_files (равномерно по списку)."""
    if not n_files or n_files >= n_all:
        return np.arange(n_all)
    return np.linspace(0, n_all - 1, n_files).round().astype(int)


def psi(ref: np.ndarray, other: np.ndarray, bins: int = 10) -> float:
    """PSI по квантилям ref (одинаковые квантили — например масса в нуле — склеиваются)."""
    ref, other = ref[np.isfinite(ref)], other[np.isfinite(other)]
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    p = np.histogram(ref, edges)[0] / len(ref) + 1e-6
    q = np.histogram(other, edges)[0] / len(other) + 1e-6
    return float(((p - q) * np.log(p / q)).sum())


def has_later_feed(user: np.ndarray, ts: np.ndarray) -> np.ndarray:
    """Для каждой ленты: есть ли у её пользователя (≠ 0) лента строго позже (по всем переданным лентам)."""
    df = pl.DataFrame({"u": np.asarray(user), "t": np.asarray(ts)})
    last = df.group_by("u").agg(pl.col("t").max().alias("tmax"))
    m = df.join(last, on="u", how="left")  # left join в polars 1.14 сохраняет порядок строк
    return ((m["u"] != 0) & (m["tmax"] > m["t"])).to_numpy()


def ndcg_groups(feed: np.ndarray, target: np.ndarray, score: np.ndarray, later: dict) -> dict:
    """NDCG одного признака (ничьи — случайно): всего, на лентах с более поздней лентой пользователя и на остальных.
    later: feed_id -> bool."""
    score = np.nan_to_num(np.asarray(score, np.float64), nan=-1e9)
    noise = np.random.default_rng(0).random(len(score)) * 1e-6
    fid = np.unique(feed)
    nd = ndcg_per_feed(feed, target, score + noise)
    lat = np.array([later[int(i)] for i in fid])
    return {
        "all": round(float(nd.mean()), 4),
        "later_feed": round(float(nd[lat].mean()), 4),
        "no_later_feed": round(float(nd[~lat].mean()), 4),
        "n_later": int(lat.sum()),
        "n_other": int((~lat).sum()),
    }
