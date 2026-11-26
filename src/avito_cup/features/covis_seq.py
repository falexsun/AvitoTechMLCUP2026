"""Co-visitation окном 20 с весом 1/расстояние, каузально по дням (семейство 2 ТЗ reports/spec_hivaze_features.md).

По мотивам hivaze (`seq_cv_invd20`, `seq_cv_pop`, `seq_cv_norm`). Не путать с covis.py (граф пар, окно 5, OOF по
фолдам) — тот используется текущими моделями и здесь не трогается.

Источники — снапшоты историй как упорядоченные списки объявлений (как у hivaze, без дедупликации повторов).
Для кандидата c ленты с историей H:

    по каждому из MAX_OCC самых свежих вхождений c в снапшот-источник s:
        по каждому соседу x в s на расстоянии d = 1..WINDOW по обе стороны, x != c:
            если x в H:  invd += 0.95 ** hpos(x) / d     (hpos — позиция самого свежего x в H, 0 — свежее)
    cs_pop  = log1p(число просмотренных вхождений c)
    cs_invd = invd,  cs_norm = invd / sqrt(pop + 1)

Какие снапшоты — источники (защита от утечки):
- val / test: последний train-снапшот каждого пользователя (у user_id = 0 — все) плюс снапшоты val и test строго
  раньше ленты;
- train дня d: то же, но только train-ленты дней до d (ленты первого дня получают 0);
- снапшоты своего пользователя (u != 0) пропускаются всегда. Метки не читаются.
"""

import numba as nb
import numpy as np

NAMES = ["cs_invd", "cs_pop", "cs_norm"]
MAX_OCC = 3000
WINDOW = 20
DECAY = 0.95
MOSCOW = 3 * 3600
MIN_FEEDS_PER_DAY = 1000


def moscow_day(ts: np.ndarray) -> np.ndarray:
    return (np.asarray(ts, np.int64) + MOSCOW) // 86400


def offsets(lengths: np.ndarray) -> np.ndarray:
    out = np.zeros(len(lengths), np.int64)
    np.cumsum(np.asarray(lengths, np.int64)[:-1], out=out[1:])
    return out


@nb.njit(parallel=True, cache=True)
def _gather(sel, hist_off, n_hist, hist_item, out_off, out):
    for q in nb.prange(len(sel)):
        f = sel[q]
        for j in range(n_hist[f]):
            out[out_off[q] + j] = hist_item[hist_off[f] + j]


class SeqIndex:
    """Снапшоты-источники (ленты sel, по возрастанию времени) и обратный индекс «объявление -> вхождения».

    only_before[s] — источник годится только лентам строго позже него."""

    def __init__(self, sel, only_before, user, ts, hist_off, n_hist, hist_item):
        sel = np.asarray(sel, np.int64)
        order = np.argsort(np.asarray(ts)[sel], kind="stable")  # свежие вхождения — в конце списка
        sel, only_before = sel[order], np.asarray(only_before, np.bool_)[order]
        self.lengths = np.asarray(n_hist, np.int64)[sel]
        self.starts = offsets(self.lengths)
        self.items = np.empty(int(self.lengths.sum()), np.int32)
        _gather(sel, np.asarray(hist_off, np.int64), np.asarray(n_hist, np.int64), hist_item, self.starts, self.items)
        self.users = np.asarray(user, np.int64)[sel]
        self.times = np.asarray(ts, np.int64)[sel]
        self.only_before = only_before
        seq = np.repeat(np.arange(len(sel), dtype=np.int32), self.lengths)
        pos = (np.arange(len(self.items), dtype=np.int64) - np.repeat(self.starts, self.lengths)).astype(np.int16)
        occ = np.argsort(self.items, kind="stable")
        self.item_ids, first, count = np.unique(self.items[occ], return_index=True, return_counts=True)
        self.first, self.count = first.astype(np.int64), count.astype(np.int64)
        self.occ_seq, self.occ_pos = seq[occ], pos[occ]
        del seq, pos, occ

    def query(self, qsel, user, ts, cand_off, n_cand, hist_off, n_hist, cand_item, hist_item, out, skip_own=True):
        _covis(
            np.asarray(qsel, np.int64), np.asarray(user, np.int64), np.asarray(ts, np.int64),
            np.asarray(cand_off, np.int64), np.asarray(n_cand, np.int64), np.asarray(hist_off, np.int64),
            np.asarray(n_hist, np.int64), cand_item, hist_item,
            self.items, self.starts, self.lengths, self.users, self.times, self.only_before,
            self.item_ids, self.first, self.count, self.occ_seq, self.occ_pos, skip_own, out,
        )  # fmt: skip


@nb.njit(parallel=True, cache=True)
def _covis(qsel, user, ts, cand_off, n_cand, hist_off, n_hist, cand_item, hist_item,
           items, starts, lengths, seq_user, seq_time, seq_only_before,
           item_ids, first, count, occ_seq, occ_pos, skip_own, out):  # fmt: skip
    for q in nb.prange(len(qsel)):
        f = qsel[q]
        h = n_hist[f]
        ho = hist_off[f]
        u = user[f]
        t = ts[f]
        own = hist_item[ho : ho + h].copy()
        order = np.argsort(own, kind="mergesort")
        own_item = np.empty(h, np.int32)
        own_w = np.empty(h, np.float64)
        n_own = 0
        for jj in range(h):
            j = order[jj]
            w = DECAY**j
            if n_own > 0 and own_item[n_own - 1] == own[j]:
                if w > own_w[n_own - 1]:
                    own_w[n_own - 1] = w
            else:
                own_item[n_own] = own[j]
                own_w[n_own] = w
                n_own += 1
        oi = own_item[:n_own]
        for r in range(cand_off[f], cand_off[f] + n_cand[f]):
            out[r, 0] = 0.0
            out[r, 1] = 0.0
            out[r, 2] = 0.0
            c = cand_item[r]
            k = np.searchsorted(item_ids, c)
            if k >= len(item_ids) or item_ids[k] != c:
                continue
            lo_e = first[k] + max(0, count[k] - MAX_OCC)
            hi_e = first[k] + count[k]
            invd = 0.0
            scanned = 0.0
            for e in range(lo_e, hi_e):
                s = occ_seq[e]
                if skip_own and u != 0 and seq_user[s] == u:
                    continue
                if seq_only_before[s] and seq_time[s] >= t:
                    continue
                scanned += 1.0
                if n_own == 0:
                    continue
                p = occ_pos[e]
                st = starts[s]
                lo = max(0, p - WINDOW)
                hi = min(lengths[s], p + WINDOW + 1)
                for qq in range(lo, hi):
                    if qq == p:
                        continue
                    x = items[st + qq]
                    if x == c:
                        continue
                    kk = np.searchsorted(oi, x)
                    if kk < n_own and oi[kk] == x:
                        invd += own_w[kk] / abs(qq - p)
            out[r, 0] = invd
            out[r, 1] = np.log1p(scanned)
            out[r, 2] = invd / np.sqrt(scanned + 1.0)


def latest_per_user(sel: np.ndarray, user: np.ndarray, ts: np.ndarray) -> np.ndarray:
    """Из лент sel: последняя по времени лента каждого пользователя u != 0 и все ленты u = 0."""
    sel = np.asarray(sel, np.int64)
    u = np.asarray(user)[sel]
    anon = sel[u == 0]
    k = sel[u != 0]
    o = np.lexsort((np.asarray(ts)[k], np.asarray(user)[k]))
    k = k[o]
    uk = np.asarray(user)[k]
    last = k[np.r_[uk[1:] != uk[:-1], True]] if len(k) else k
    return np.sort(np.concatenate([last, anon]))


def train_days(day: np.ndarray, min_feeds: int = MIN_FEEDS_PER_DAY) -> tuple[np.ndarray, np.ndarray]:
    """(полные дни, слот каждой ленты): ленты редких граничных дней присоединяются к предыдущему полному дню."""
    days, cnt = np.unique(day, return_counts=True)
    full = days[cnt > min_feeds]
    slot = np.searchsorted(full, day, side="right") - 1
    return full, slot


def covis_eval(train_sel, eval_sel, user, ts, hist_off, n_hist, hist_item, cand_off, n_cand, cand_item, out,
               skip_own=True, ignore_time=False, query_sel=None):  # fmt: skip
    """Ленты val / test (eval_sel, глобальные номера): источники — последние train-снапшоты + val / test раньше ленты.
    ignore_time=True и skip_own=False — нарочно утекающий вариант для проверки. query_sel — считать только эти ленты."""
    src = latest_per_user(train_sel, user, ts)
    sel = np.concatenate([src, eval_sel])
    only_before = np.r_[np.zeros(len(src), np.bool_), np.full(len(eval_sel), not ignore_time)]
    idx = SeqIndex(sel, only_before, user, ts, hist_off, n_hist, hist_item)
    q = eval_sel if query_sel is None else query_sel
    idx.query(q, user, ts, cand_off, n_cand, hist_off, n_hist, cand_item, hist_item, out, skip_own)


def covis_train(
    train_sel,
    user,
    ts,
    hist_off,
    n_hist,
    hist_item,
    cand_off,
    n_cand,
    cand_item,
    out,
    log=None,
    min_feeds=MIN_FEEDS_PER_DAY,
):
    """Ленты train дня d — по последним снапшотам лент дней до d. Первый день — нули."""
    train_sel = np.asarray(train_sel, np.int64)
    day = moscow_day(np.asarray(ts)[train_sel])
    full, slot = train_days(day, min_feeds)
    for i, d in enumerate(full):
        q = train_sel[slot == i]
        src = latest_per_user(train_sel[day < d], user, ts)
        if len(src) == 0 or len(q) == 0:
            continue
        assert np.asarray(ts)[src].max() < np.asarray(ts)[q].min()  # только прошлые дни
        idx = SeqIndex(src, np.zeros(len(src), np.bool_), user, ts, hist_off, n_hist, hist_item)
        idx.query(q, user, ts, cand_off, n_cand, hist_off, n_hist, cand_item, hist_item, out)
        if log:
            log(f"train день {d}: {len(q):,} лент по {len(src):,} снапшотам-источникам")
        del idx
