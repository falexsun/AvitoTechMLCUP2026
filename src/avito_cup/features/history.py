"""Признаки кандидата по истории пользователя (набор v1).

Порядок истории: позиция 0 — самое свежее событие. Эмбеддинги кандидатов и истории
лежат в таблице своего сплита. Индекс -1 = эмбеддинга нет.
NaN означает «не определено» (нет истории / нет эмбеддинга) — CatBoost обрабатывает это сам.

Все расчёты для одного файла векторизованы: эмбеддинги собираются одним запросом к memmap,
дальше на ленту — одно матричное умножение кандидаты × история.
"""

import numpy as np
import polars as pl

from avito_cup.data import EMB_DIM

RECENT = (5, 20, 50)  # окна свежести по позиции в истории
DECAY = 0.97  # вес события = DECAY ** позиция
VIEW = 1  # event_type = 1 — самый частый тип (просмотр); остальные — «действия»
TYPES = (2, 3, 4)  # частые типы-действия, для которых считаем отдельный максимум
SIM_THRESHOLDS = (0.75, 0.9)  # число похожих событий в истории

EMB_FEATURES = [
    "h_cos_max",
    "h_cos_mean",
    "h_cos_top5",
    "h_cos_wmean",
    *[f"h_cos_max_r{r}" for r in RECENT],
    *[f"h_cos_mean_r{r}" for r in RECENT],
    "h_cos_max_view",
    "h_cos_max_act",
    "h_cos_mean_act",
    *[f"h_cos_max_t{t}" for t in TYPES],
    "h_argmax_pos",
    "h_prof_cos",
    "h_prof_act_cos",
    "h_prof_r20_cos",
    *[f"h_n_sim{int(t * 100)}" for t in SIM_THRESHOLDS],
]
CAT_FEATURES = [
    "h_cat_cnt",
    "h_cat_share",
    "h_cat_cnt_act",
    "h_cat_share_act",
    "h_cat_cnt_r20",
    "h_cat_first_pos",
]
FEED_FEATURES = ["M", "H", "H_emb", "h_act_share", "h_n_cats", "feed_cat_share", "ue_zero"]
FEATURES = [*EMB_FEATURES, *CAT_FEATURES, *FEED_FEATURES]  # набор v1
# v2: сходство только с событиями истории из той же категории, что и кандидат (NaN — таких событий нет)
SAMECAT_FEATURES = ["hc_cos_max", "hc_cos_mean", "hc_cos_max_r20", "hc_cos_max_act", "hc_argmax_pos"]
FEATURES_V2 = [*FEATURES, *SAMECAT_FEATURES]

# Признаки, для которых добавляем относительные версии внутри ленты (ранг и отклонение от среднего).
RELATIVE_BASE = ["emb_cosine", "h_cos_max", "h_cos_wmean", "h_cos_mean_r20", "h_prof_cos", "h_cat_share", "f1"]


def _normalize(x: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, norm, out=np.zeros_like(x), where=norm > 0)


def _gather_normalized(emb: np.memmap, idx: np.ndarray) -> np.ndarray:
    """Нормированные векторы; для idx = -1 — нулевой вектор. Чтение memmap отсортированными индексами."""
    out = np.zeros((len(idx), EMB_DIM), dtype=np.float32)
    ok = idx >= 0
    if ok.any():
        uniq, inv = np.unique(idx[ok], return_inverse=True)
        out[ok] = _normalize(np.asarray(emb[uniq], dtype=np.float32))[inv]
    return out


def _count_lookup(values: np.ndarray, keys: np.ndarray) -> np.ndarray:
    """Сколько раз каждый key встречается в values."""
    if len(values) == 0:
        return np.zeros(len(keys), dtype=np.float32)
    uniq, counts = np.unique(values, return_counts=True)
    pos = np.clip(np.searchsorted(uniq, keys), 0, len(uniq) - 1)
    return np.where(uniq[pos] == keys, counts[pos], 0).astype(np.float32)


def _first_pos_lookup(values: np.ndarray, keys: np.ndarray, missing: float) -> np.ndarray:
    """Первая (самая свежая) позиция key в values; missing — если не встречается."""
    if len(values) == 0:
        return np.full(len(keys), missing, dtype=np.float32)
    uniq, first = np.unique(values, return_index=True)
    pos = np.clip(np.searchsorted(uniq, keys), 0, len(uniq) - 1)
    return np.where(uniq[pos] == keys, first[pos], missing).astype(np.float32)


def _masked_max(s: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        return np.full(s.shape[0], np.nan, dtype=np.float32)
    return s[:, mask].max(1)


def _masked_mean(s: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        return np.full(s.shape[0], np.nan, dtype=np.float32)
    return s[:, mask].mean(1)


def _profile_cos(cn: np.ndarray, hv: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        return np.full(cn.shape[0], np.nan, dtype=np.float32)
    centroid = hv[mask].mean(0)
    norm = np.linalg.norm(centroid)
    if norm == 0:
        return np.full(cn.shape[0], np.nan, dtype=np.float32)
    return cn @ (centroid / norm)


def _feed_emb_features(cn: np.ndarray, hv: np.ndarray, hpos: np.ndarray, htype: np.ndarray):
    """cn — нормированные кандидаты (M, d); hv — нормированные события истории с эмбеддингом (K, d).

    Возвращает (признаки (M, len(EMB_FEATURES)), матрицу косинусов (M, K) или None)."""
    m, k = cn.shape[0], hv.shape[0]
    out = np.full((m, len(EMB_FEATURES)), np.nan, dtype=np.float32)
    if k == 0:
        return out, None
    s = cn @ hv.T  # (M, K) косинусы
    act = htype != VIEW
    w = DECAY ** hpos.astype(np.float32)
    cols = [
        s.max(1),
        s.mean(1),
        -np.partition(-s, min(4, k - 1), axis=1)[:, : min(5, k)].mean(1),
        s @ w / w.sum(),
        *[_masked_max(s, hpos < r) for r in RECENT],
        *[_masked_mean(s, hpos < r) for r in RECENT],
        _masked_max(s, ~act),
        _masked_max(s, act),
        _masked_mean(s, act),
        *[_masked_max(s, htype == t) for t in TYPES],
        hpos[s.argmax(1)].astype(np.float32),
        _profile_cos(cn, hv, np.ones(k, dtype=bool)),
        _profile_cos(cn, hv, act),
        _profile_cos(cn, hv, hpos < 20),
        *[(s > t).sum(1).astype(np.float32) for t in SIM_THRESHOLDS],
    ]
    for j, col in enumerate(cols):
        out[:, j] = col
    return out, s


def _feed_samecat_features(s, ccat: np.ndarray, hcat: np.ndarray, hpos: np.ndarray, htype: np.ndarray) -> np.ndarray:
    """Сходства кандидата только с событиями истории его категории. s — (M, K), hcat/hpos/htype — длины K."""
    out = np.full((len(ccat), len(SAMECAT_FEATURES)), np.nan, dtype=np.float32)
    if s is None:
        return out
    act = htype != VIEW
    for c in np.unique(ccat):
        cols = hcat == c
        if not cols.any():
            continue
        rows = np.flatnonzero(ccat == c)
        sub = s[np.ix_(rows, np.flatnonzero(cols))]
        out[rows, 0] = sub.max(1)
        out[rows, 1] = sub.mean(1)
        out[rows, 2] = _masked_max(s[rows], cols & (hpos < 20))
        out[rows, 3] = _masked_max(s[rows], cols & act)
        out[rows, 4] = hpos[cols][sub.argmax(1)]
    return out


def history_features(feeds: pl.DataFrame, emb: np.memmap, samecat: bool = False) -> pl.DataFrame:
    """feeds — НЕразвёрнутые ленты одного файла. Возвращает признаки в порядке explode() кандидатов.

    samecat=True добавляет SAMECAT_FEATURES (набор v2)."""
    m_len = feeds["item_id"].list.len().to_numpy()
    h_len = feeds["history__item_id"].list.len().to_numpy()
    m_off = np.r_[0, np.cumsum(m_len)]
    h_off = np.r_[0, np.cumsum(h_len)]

    c_idx = feeds["item_id__embedding_idx"].explode().to_numpy().astype(np.int64)
    c_cat = feeds["category_id"].explode().to_numpy()
    h_idx = feeds["history__item_id__embedding_idx"].explode().fill_null(-1).to_numpy().astype(np.int64)
    h_cat = feeds["history__category_id"].explode().fill_null(-1).to_numpy()
    h_type = feeds["history__event_type"].explode().fill_null(0).to_numpy()
    # explode пустого списка даёт null-строку: убираем такие строки, чтобы смещения совпали с длинами
    if len(h_idx) != h_off[-1]:
        keep = feeds["history__item_id"].explode().is_not_null().to_numpy()
        h_idx, h_cat, h_type = h_idx[keep], h_cat[keep], h_type[keep]

    cn_all = _gather_normalized(emb, c_idx)
    hv_all = _gather_normalized(emb, h_idx)
    users = np.asarray(feeds["user_embedding"].list.to_array(EMB_DIM).to_numpy(), dtype=np.float32)
    ue_zero = (np.abs(users).sum(1) == 0).astype(np.float32)

    emb_out = np.empty((m_off[-1], len(EMB_FEATURES)), dtype=np.float32)
    cat_out = np.empty((m_off[-1], len(CAT_FEATURES)), dtype=np.float32)
    feed_out = np.empty((m_off[-1], len(FEED_FEATURES)), dtype=np.float32)
    same_out = np.empty((m_off[-1], len(SAMECAT_FEATURES)), dtype=np.float32) if samecat else None
    for i in range(len(feeds)):
        cs, ce, hs, he = m_off[i], m_off[i + 1], h_off[i], h_off[i + 1]
        cn, ccat = cn_all[cs:ce], c_cat[cs:ce]
        hcat, htype, hidx = h_cat[hs:he], h_type[hs:he], h_idx[hs:he]
        ok = hidx >= 0
        hpos = np.flatnonzero(ok)

        block, sims = _feed_emb_features(cn, hv_all[hs:he][ok], hpos, htype[ok])
        no_emb = c_idx[cs:ce] < 0
        block[no_emb] = np.nan  # у кандидата нет эмбеддинга — сходства не определены
        emb_out[cs:ce] = block
        if samecat:
            same = _feed_samecat_features(sims, ccat, hcat[ok], hpos, htype[ok])
            same[no_emb] = np.nan
            same_out[cs:ce] = same

        n_hist = he - hs
        act = htype != VIEW
        cnt = _count_lookup(hcat, ccat)
        cnt_act = _count_lookup(hcat[act], ccat)
        cat_out[cs:ce, 0] = cnt
        cat_out[cs:ce, 1] = cnt / n_hist if n_hist else np.nan
        cat_out[cs:ce, 2] = cnt_act
        cat_out[cs:ce, 3] = cnt_act / act.sum() if act.any() else np.nan
        cat_out[cs:ce, 4] = _count_lookup(hcat[:20], ccat)
        cat_out[cs:ce, 5] = _first_pos_lookup(hcat, ccat, missing=float(max(n_hist, 256)))

        m = ce - cs
        feed_out[cs:ce, 0] = m
        feed_out[cs:ce, 1] = n_hist
        feed_out[cs:ce, 2] = ok.sum()
        feed_out[cs:ce, 3] = act.mean() if n_hist else np.nan
        feed_out[cs:ce, 4] = len(np.unique(hcat)) if n_hist else 0
        feed_out[cs:ce, 5] = _count_lookup(ccat, ccat) / m
        feed_out[cs:ce, 6] = ue_zero[i]

    parts, names = [emb_out, cat_out, feed_out], FEATURES
    if samecat:
        parts, names = [*parts, same_out], FEATURES_V2
    return pl.DataFrame(np.concatenate(parts, axis=1), schema=dict.fromkeys(names, pl.Float32))


def add_relative_features(rows: pl.DataFrame, cols: list[str] = RELATIVE_BASE) -> pl.DataFrame:
    """Ранг внутри ленты (0..1, больше = выше) и отклонение от среднего по ленте."""
    exprs = []
    for c in cols:
        x = pl.col(c).fill_nan(None)  # NaN -> null, иначе rank считает NaN наибольшим, а mean становится NaN
        exprs.append((x.rank("average").over("feed_id") / pl.len().over("feed_id")).cast(pl.Float32).alias(f"{c}_rank"))
        exprs.append((x - x.mean().over("feed_id")).cast(pl.Float32).alias(f"{c}_dmean"))
    return rows.with_columns(exprs)
