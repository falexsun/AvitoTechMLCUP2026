"""Контекст ленты: почти-дубликаты среди кандидатов и конкуренция кандидатов за события истории
(семейства 3 и 4 ТЗ reports/spec_hivaze_features.md; по мотивам `feed_context.py` hivaze).

Функция одной ленты (кандидаты, история, эмбеддинг пользователя, f1) — утечки по построению нет, один код для
train / val / test. Эмбеддинги приводятся к единичной норме.

Обозначения: S = V Vᵀ — косинусы кандидатов (диагональ исключена), u_j — cos кандидата к пользователю,
h_j — max cos к 32 свежим событиям истории с эмбеддингом, ω_jk = exp(20 (S_jk − 1)).

Семейство 3 (nd_*): nd_max = max_k S_jk; nd_knn_u / _h / _f1 — средние u, h, f1 соседей с весами ω;
nd_knn_u_dev = u_j − nd_knn_u, nd_knn_h_dev = h_j − nd_knn_h; nd_top5u / nd_top5h — среднее S_jk по 5 кандидатам
с наибольшим u (h); nd_ucent = u_j − cos(c_j, центр ленты), nd_hcent = cos(c_j, среднее 10 свежих событий) − то же.

Семейство 4 (hn_* / hs_*): для свежих событий t (с весом decay^t по порядку среди учтённых) A_tj = cos(t, j).
hn_top1w — доля (с весом) событий, где j ближайший; hn_rrw — средний 1 / (1 + ранг); hn_bestrk — ранг j / (M − 1)
для его лучшего события; hn_margin — отрыв от лучшего другого кандидата на этом событии; hn_soft05 — M · softmax-доля
(T = 0.05); hn_e1_rrw — hn_rrw по событиям типа 1. hs_t10 / hs_k128 / hs_e1 — softmax-доли с настройками SOFT;
hs_mutual — доля событий, у которых j ближайший кандидат и событие — ближайшее к j (проход hs_t10).
Плюс max cos к истории по типу события 1..10 (ht_max<t>) и log1p числа событий этого типа с эмбеддингом (ht_n<t>,
0 — флаг «типа нет»). Пропуски (нет эмбеддинга у кандидата, пустая история) -> 0, флаг fc_noemb.
"""

import numba as nb
import numpy as np

N_TYPES = 10
ND_NAMES = [
    "nd_max", "nd_knn_u", "nd_knn_h", "nd_knn_f1", "nd_knn_u_dev", "nd_knn_h_dev",
    "nd_top5u", "nd_top5h", "nd_ucent", "nd_hcent",
]  # fmt: skip
HN_NAMES = ["hn_top1w", "hn_rrw", "hn_bestrk", "hn_margin", "hn_soft05", "hn_e1_rrw"]
HS_NAMES = ["hs_t10", "hs_k128", "hs_e1", "hs_mutual"]
HT_NAMES = [f"ht_max{t}" for t in range(1, N_TYPES + 1)] + [f"ht_n{t}" for t in range(1, N_TYPES + 1)]
NAMES = [*ND_NAMES, *HN_NAMES, *HS_NAMES, *HT_NAMES, "fc_noemb"]
NEWEST = 32  # событий для h_j
HARD_ITEMS, HARD_DECAY = 32, 0.85
# hs_*: (событий, затухание, температура, тип или 0 — все)
SOFT = ((32, 0.85, 0.10, 0), (128, 0.95, 0.05, 0), (32, 0.85, 0.05, 1))
N_COLS = len(NAMES)
HN0 = len(ND_NAMES)
HS0 = HN0 + len(HN_NAMES)
HT0 = HS0 + len(HS_NAMES)


@nb.njit(cache=True, fastmath=True)
def _hard(A, ok, decay):
    """A (m, k) — cos кандидатов к k событиям (свежие первыми). -> top1w, rrw, bestrk, margin, soft05."""
    m, k = A.shape
    top1w = np.zeros(m)
    rrw = np.zeros(m)
    s05 = np.zeros(m)
    R = np.zeros((m, k), np.int64)
    best_other = np.zeros((m, k))
    wsum = 0.0
    for j in range(k):
        w = decay**j
        wsum += w
        col = A[:, j].copy()
        o = np.argsort(-col)
        for r in range(m):
            R[o[r], j] = r
        b1 = col[o[0]]
        b2 = col[o[1]] if m > 1 else -9.0
        for i in range(m):
            best_other[i, j] = b2 if i == o[0] else b1
        top1w[o[0]] += w
        z = 0.0
        for i in range(m):
            rrw[i] += w / (1.0 + R[i, j])
            if ok[i]:
                z += np.exp((col[i] - b1) / 0.05)
        for i in range(m):
            if ok[i]:
                s05[i] += w * np.exp((col[i] - b1) / 0.05) / z
    out = np.full((m, 5), np.nan)
    for i in range(m):
        if not ok[i]:
            continue
        jb = 0
        for j in range(1, k):
            if A[i, j] > A[i, jb]:
                jb = j
        out[i, 0] = top1w[i] / wsum
        out[i, 1] = rrw[i] / wsum
        out[i, 2] = R[i, jb] / (m - 1) if m > 1 else 0.0
        out[i, 3] = A[i, jb] - best_other[i, jb]
        out[i, 4] = s05[i] / wsum * m
    return out


@nb.njit(cache=True, fastmath=True)
def _soft(A, ok, decay, tau):
    """-> (mass · m, mutual) по кандидатам."""
    m, k = A.shape
    mass = np.zeros(m)
    mut = np.zeros(m)
    nearest = np.zeros(m, np.int64)
    for i in range(m):
        b = 0
        for j in range(1, k):
            if A[i, j] > A[i, b]:
                b = j
        nearest[i] = b
    wsum = 0.0
    for j in range(k):
        w = decay**j
        wsum += w
        b1 = -9.0
        ib = -1
        for i in range(m):
            if ok[i] and A[i, j] > b1:
                b1 = A[i, j]
                ib = i
        if ib < 0:
            continue
        z = 0.0
        for i in range(m):
            if ok[i]:
                z += np.exp((A[i, j] - b1) / tau)
        for i in range(m):
            if ok[i]:
                mass[i] += w * np.exp((A[i, j] - b1) / tau) / z
        if nearest[ib] == j:
            mut[ib] += w
    out = np.full((m, 2), np.nan)
    for i in range(m):
        if ok[i]:
            out[i, 0] = mass[i] / wsum * m
            out[i, 1] = mut[i] / wsum
    return out


@nb.njit(cache=True)
def _cols(types, want, limit):
    """Номера событий (среди событий с эмбеддингом) нужного типа (0 — любого), не больше limit."""
    idx = np.empty(min(len(types), limit), np.int64)
    n = 0
    for j in range(len(types)):
        if n >= limit:
            break
        if want == 0 or types[j] == want:
            idx[n] = j
            n += 1
    return idx[:n]


@nb.njit(parallel=True, cache=True)  # без fastmath: он ломает np.isnan
def _feed_context(cand_off, n_cand, hist_off, n_hist, cand_emb, hist_emb, hist_type, table, user, f1, out):
    """table — единичные строки (float32), *_emb — номера строк table (-1 — нет), user — (ленты, 128) единичные
    или нулевые. out — (кандидаты, N_COLS) float32, NaN где значение не определено."""
    dim = table.shape[1]
    nd0, hn0, hs0, ht0 = 0, HN0, HS0, HT0
    for f in nb.prange(len(n_cand)):
        co = cand_off[f]
        m = n_cand[f]
        V = np.zeros((m, dim), np.float32)
        ok = np.zeros(m, np.bool_)
        for i in range(m):
            e = cand_emb[co + i]
            if e >= 0:
                V[i] = table[e]
                ok[i] = True
        ho = hist_off[f]
        nh = 0
        for j in range(n_hist[f]):
            if hist_emb[ho + j] >= 0:
                nh += 1
        Hm = np.zeros((nh, dim), np.float32)
        ht = np.zeros(nh, np.int64)
        p = 0
        for j in range(n_hist[f]):
            e = hist_emb[ho + j]
            if e >= 0:
                Hm[p] = table[e]
                ht[p] = hist_type[ho + j]
                p += 1
        u = user[f]
        uok = (u * u).sum() > 0
        fm = np.zeros(dim, np.float32)
        for i in range(m):
            fm += V[i]
        fmn = np.sqrt((fm * fm).sum())
        if fmn > 0:
            fm = fm / fmn
        h10 = np.zeros(dim, np.float32)
        for j in range(min(nh, 10)):
            h10 += Hm[j]
        h10n = np.sqrt((h10 * h10).sum())
        hok = h10n > 0
        if hok:
            h10 = h10 / h10n
        A = V @ Hm.T if nh > 0 else np.zeros((m, 0), np.float32)
        S = V @ V.T
        cu = np.full(m, np.nan)
        ch = np.full(m, np.nan)
        for i in range(m):
            if not ok[i]:
                continue
            if uok:
                cu[i] = (V[i] * u).sum()
            if nh > 0:
                mx = -2.0
                for j in range(min(nh, NEWEST)):
                    if A[i, j] > mx:
                        mx = A[i, j]
                ch[i] = mx
        for i in range(m):  # кандидаты без эмбеддинга — в самый низ рангов по событиям
            if not ok[i]:
                for j in range(nh):
                    A[i, j] = -9.0
        # --- семейство 3
        key_u = np.where(np.isnan(cu), -9.0, cu)
        key_h = np.where(np.isnan(ch), -9.0, ch)
        by_u = np.argsort(-key_u)
        by_h = np.argsort(-key_h)
        for i in range(m):
            r = co + i
            for c in range(N_COLS):
                out[r, c] = np.nan
            if not ok[i]:
                continue
            mx = -2.0
            no = 0
            wsu = wu = wsh = wh = wsf = wf = 0.0
            for j in range(m):
                if j == i or not ok[j]:
                    continue
                s = S[i, j]
                no += 1
                if s > mx:
                    mx = s
                w = np.exp(20.0 * (s - 1.0))
                if not np.isnan(cu[j]):
                    wsu += w * cu[j]
                    wu += w
                if not np.isnan(ch[j]):
                    wsh += w * ch[j]
                    wh += w
                if not np.isnan(f1[co + j]):
                    wsf += w * f1[co + j]
                    wf += w
            if no > 0:
                out[r, nd0 + 0] = mx
            if wu > 0:
                out[r, nd0 + 1] = wsu / wu
                out[r, nd0 + 4] = cu[i] - wsu / wu
            if wh > 0:
                out[r, nd0 + 2] = wsh / wh
                out[r, nd0 + 5] = ch[i] - wsh / wh
            if wf > 0:
                out[r, nd0 + 3] = wsf / wf
            for col, order, key in ((6, by_u, key_u), (7, by_h, key_h)):
                t = 0
                st = 0.0
                for q in range(m):
                    j = order[q]
                    if j == i or key[j] < -5:
                        continue
                    st += S[i, j]
                    t += 1
                    if t >= 5:
                        break
                if t > 0:
                    out[r, nd0 + col] = st / t
            cfm = (V[i] * fm).sum()
            if uok:
                out[r, nd0 + 8] = cu[i] - cfm
            if hok:
                out[r, nd0 + 9] = (V[i] * h10).sum() - cfm
            out[r, N_COLS - 1] = 0.0
        # --- семейство 4
        if nh > 0:
            hard = _hard(np.ascontiguousarray(A[:, _cols(ht, 0, HARD_ITEMS)]), ok, HARD_DECAY)
            c1 = _cols(ht, 1, HARD_ITEMS)
            hard1 = _hard(np.ascontiguousarray(A[:, c1]), ok, HARD_DECAY) if len(c1) > 0 else np.full((m, 5), np.nan)
            for i in range(m):
                for c in range(5):
                    out[co + i, hn0 + c] = hard[i, c]
                out[co + i, hn0 + 5] = hard1[i, 1]
            for s in range(len(SOFT)):
                n_items, decay, tau, want = SOFT[s]
                cs = _cols(ht, want, n_items)
                if len(cs) == 0:
                    continue
                res = _soft(np.ascontiguousarray(A[:, cs]), ok, decay, tau)
                for i in range(m):
                    out[co + i, hs0 + s] = res[i, 0]
                    if s == 0:
                        out[co + i, hs0 + 3] = res[i, 1]
        cnt = np.zeros(N_TYPES + 1)
        for j in range(nh):
            if 1 <= ht[j] <= N_TYPES:
                cnt[ht[j]] += 1
        for i in range(m):
            r = co + i
            for t in range(1, N_TYPES + 1):
                out[r, ht0 + N_TYPES + t - 1] = np.log1p(cnt[t])
            if not ok[i]:
                out[r, N_COLS - 1] = 1.0
                continue
            for j in range(nh):
                t = ht[j]
                if 1 <= t <= N_TYPES:
                    c = ht0 + t - 1
                    if np.isnan(out[r, c]) or A[i, j] > out[r, c]:
                        out[r, c] = A[i, j]


def unit_rows(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float32)
    n = np.sqrt((x * x).sum(1, keepdims=True))
    return np.where(n > 0, x / np.maximum(n, 1e-12), 0.0).astype(np.float32)


def feed_context(cand_off, n_cand, hist_off, n_hist, cand_emb, hist_emb, hist_type, table, user, f1) -> np.ndarray:
    """Все колонки NAMES для кандидатов (порядок как cand_emb); NaN -> 0. table и user — сырые (нормируются здесь)."""
    out = np.empty((len(cand_emb), N_COLS), np.float32)
    _feed_context(
        np.asarray(cand_off, np.int64), np.asarray(n_cand, np.int64), np.asarray(hist_off, np.int64),
        np.asarray(n_hist, np.int64), np.asarray(cand_emb, np.int64), np.asarray(hist_emb, np.int64),
        np.asarray(hist_type, np.int64), unit_rows(table), unit_rows(user), np.asarray(f1, np.float32), out,
    )  # fmt: skip
    return np.nan_to_num(out, nan=0.0)
