"""Счётчики появлений объявления в историях всех лент всех сплитов без поздних снапшотов своего пользователя.

По мотивам hivaze (`it_hist_all_luo`, `it_hist_et<e>_luo`), ТЗ — reports/spec_hivaze_features.md, семейство 1.

    N_e(i)       = число событий типа e с объявлением i во всех снапшотах историй всех лент train, val, test
    L_e(i, u, t) = то же только по снапшотам лент пользователя u (u != 0), снятых строго позже t
    признак      = log1p(N_e(i) - L_e(i, u, t))   для кандидата i ленты (u, t)

Типы: 0 — все события, затем 1, 2, 3, 4 (колонки hc_all, hc_et1 ... hc_et4). Снапшоты одного пользователя
пересекаются, событие считается столько раз, сколько снапшотов его содержат (как у hivaze, без дедупликации).

Зачем вычитание: ~92% позитивов ленты лежат в следующей истории того же пользователя — без него признак
выдаёт метку. Чужие более поздние снапшоты остаются (каузальный вариант у hivaze хуже на 0.002).
`user_id = 0` — пул анонимов: не связываем ленты, вычитать нечего. Меток не читаем; код одинаков для всех сплитов.
"""

import numba as nb
import numpy as np

TYPES = (0, 1, 2, 3, 4)  # 0 — все события
CHUNK = 1 << 24
NAMES = ["hc_all", "hc_et1", "hc_et2", "hc_et3", "hc_et4"]


def global_counts(hist_item: np.ndarray, hist_type: np.ndarray, n_items: int) -> np.ndarray:
    """(n_items, len(TYPES)) int32: N_e(i) по всем переданным событиям."""
    out = np.zeros((n_items, len(TYPES)), np.int32)
    for k, e in enumerate(TYPES):
        items = hist_item if e == 0 else hist_item[hist_type == e]
        out[:, k] = np.bincount(items, minlength=n_items)[:n_items]
    return out


@nb.njit(parallel=True, cache=True)
def _subtract_later(
    order, grp_start, grp_end, ts, cand_off, n_cand, hist_off, n_hist, cand_item, hist_item, hist_type, counts, out
):
    """Для каждой группы (лент одного пользователя, по возрастанию времени) идём от поздних лент к ранним,
    копим вхождения из уже пройденных (более поздних) снапшотов и вычитаем их из N у кандидатов."""
    n_types = counts.shape[1]
    for g in nb.prange(len(grp_start)):
        a, b = grp_start[g], grp_end[g]
        tot = 0
        for q in range(a, b):
            tot += n_hist[order[q]]
        if tot == 0:
            continue
        items = np.empty(tot, np.int32)
        p = 0
        for q in range(a, b):
            f = order[q]
            for j in range(n_hist[f]):
                items[p] = hist_item[hist_off[f] + j]
                p += 1
        uniq = np.unique(items)
        later = np.zeros((len(uniq), n_types), np.int32)
        j = b - 1
        while j >= a:
            k = j  # блок лент с одинаковым временем: «позже» строго, поэтому сначала запросы, потом добавления
            while k - 1 >= a and ts[order[k - 1]] == ts[order[j]]:
                k -= 1
            for q in range(k, j + 1):
                f = order[q]
                for r in range(cand_off[f], cand_off[f] + n_cand[f]):
                    c = cand_item[r]
                    pos = np.searchsorted(uniq, c)
                    if pos < len(uniq) and uniq[pos] == c and later[pos, 0] > 0:
                        for e in range(n_types):
                            out[r, e] = np.log1p(np.float32(counts[c, e] - later[pos, e]))
            for q in range(k, j + 1):
                f = order[q]
                for h in range(hist_off[f], hist_off[f] + n_hist[f]):
                    pos = np.searchsorted(uniq, hist_item[h])
                    later[pos, 0] += 1
                    t = hist_type[h]
                    for e in range(1, n_types):
                        if t == e:
                            later[pos, e] += 1
            j = k - 1


def _offsets(lengths: np.ndarray) -> np.ndarray:
    out = np.zeros(len(lengths), np.int64)
    np.cumsum(lengths[:-1], out=out[1:])
    return out


def hist_count_features(user_id, timestamp, n_cand, n_hist, cand_item, hist_item, hist_type, subtract: bool = True):
    """Ленты всех сплитов подряд (любой порядок). Возвращает (сумма n_cand, len(TYPES)) float32, строки — кандидаты
    в порядке cand_item. subtract=False — без вычитания поздних снапшотов (только для проверки утечки)."""
    n_items = int(max(cand_item.max(initial=0), hist_item.max(initial=0))) + 1
    counts = global_counts(hist_item, hist_type, n_items)
    out = np.empty((len(cand_item), len(TYPES)), np.float32)
    for s in range(0, len(cand_item), CHUNK):  # кусками: counts[cand_item] целиком на train — 5 ГБ
        out[s : s + CHUNK] = np.log1p(counts[cand_item[s : s + CHUNK]].astype(np.float32))
    if not subtract:
        return out
    user_id = np.asarray(user_id, np.int64)
    known = np.flatnonzero(user_id != 0)
    order = known[np.lexsort((np.asarray(timestamp)[known], user_id[known]))]
    u = user_id[order]
    starts = np.flatnonzero(np.r_[True, u[1:] != u[:-1]]) if len(u) else np.zeros(0, np.int64)
    ends = np.r_[starts[1:], len(u)]
    multi = ends - starts > 1  # одна лента — позже ничего нет
    _subtract_later(
        order.astype(np.int64),
        starts[multi].astype(np.int64),
        ends[multi].astype(np.int64),
        np.asarray(timestamp, np.int64),
        _offsets(n_cand),
        np.asarray(n_cand, np.int64),
        _offsets(n_hist),
        np.asarray(n_hist, np.int64),
        np.asarray(cand_item, np.int32),
        np.asarray(hist_item, np.int32),
        np.asarray(hist_type, np.int8),
        counts,
        out,
    )
    return out
