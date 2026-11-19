"""Предобучение ранкера на историях без меток: «предсказать следующий контакт пользователя».

Пример = пользователь (его самая свежая лента в сплите). В истории (позиция 0 — самое свежее событие) берём
действие (не просмотр) на позиции k < TARGET_WINDOW; контекст — события старше k (позиции k+1, k+2, ... -> 0, 1, ...),
как будто лента показывается сразу после них. Кандидаты: это объявление + негативы из событий того же сплита
(события-действия других пользователей, часть — той же категории: со случайными событиями задача слишком лёгкая). Формат батча — как у Collate ранкера, поэтому учится
та же HistoryRanker, а train_nn.py --init переносит веса в ранкер (кроме входа признаков ленты: covis/tab нет).

Эмбеддинги объявлений адресуются внутри своего сплита, поэтому батч собирается из одного сплита.
События с тем же объявлением, что и цель, из контекста убираются: иначе модель учится находить копию цели
в истории (просмотр перед контактом), а не предпочтения. Вектор пользователя (user_embedding) зануляется: он посчитан на момент ленты и может «знать» про само действие.
"""

import numpy as np
import polars as pl
import torch
from loguru import logger

from avito_cup.data import EMB_DIM, impression_files, load_item_embeddings
from avito_cup.models.nn_ranker import F_COLS, N_CATS, VIEW_TYPE, _gather

TARGET_WINDOW = 32  # целевое действие — среди 32 самых свежих событий
HARD_MAX_SIM = 0.97  # косинус выше — почти копия объявления (переразмещение), не берём в негативы
CAT_POOL = 20_000_000  # событий сплита в пуле негативов «той же категории» (подвыборка)


class PretrainData:
    """Истории последней ленты каждого пользователя сплита — плоскими массивами со смещениями."""

    def __init__(self, split: str, hist_len: int, max_users: int | None = None, seed: int = 0, earliest: bool = False):
        """earliest — история САМОЙ РАННЕЙ ленты пользователя: в ней нет событий после лент train, т.е. нет их
        позитивов (иначе скор предобученной модели на лентах train «знает» будущее и как признак ранкера переобучит)."""
        self.split, self.hist_len = split, hist_len
        files = impression_files(split)
        g = pl.scan_parquet(files).select("feed_id", "user_id", "timestamp").sort("timestamp").group_by("user_id")
        last = (g.first() if earliest else g.last()).collect()["feed_id"]
        if max_users:
            last = last.sample(min(max_users, len(last)), seed=seed)
        cols = [
            "history__item_id__embedding_idx",
            "history__category_id",
            "history__event_type",
            "history__event_source",
            "history__item_id",
        ]
        max_len = hist_len + TARGET_WINDOW
        df = (
            pl.scan_parquet(files)
            .select("feed_id", *cols)
            .filter(pl.col("feed_id").is_in(last))
            .with_columns(pl.col(c).list.head(max_len) for c in cols)
            .filter(
                pl.col("history__event_type").list.head(TARGET_WINDOW).list.eval(pl.element() != VIEW_TYPE).list.any()
            )
            .collect()
        )
        n = df["history__event_type"].list.len().to_numpy()
        self.off = np.r_[0, np.cumsum(n)].astype(np.int64)

        def flat(c, dtype, frame=df):
            return frame[c].explode().fill_null(0).to_numpy().astype(dtype)

        self.idx = flat("history__item_id__embedding_idx", np.int32)
        self.cat = np.clip(flat("history__category_id", np.int16), 0, N_CATS - 1)
        self.typ = flat("history__event_type", np.int8)
        self.src = flat("history__event_source", np.int8)
        self.item = flat("history__item_id", np.int32)
        del df
        # пул негативов той же категории: подвыборка событий, отсортированная по категории
        rng = np.random.default_rng(seed)
        pool = rng.choice(len(self.idx), size=min(CAT_POOL, len(self.idx)), replace=False)
        pool = pool[(self.idx[pool] >= 0) & (self.typ[pool] != VIEW_TYPE)]  # объявления, с которыми было действие
        self.pool = pool[np.argsort(self.cat[pool], kind="stable")].astype(np.int64)
        self.pool_off = np.searchsorted(self.cat[self.pool], np.arange(N_CATS + 1))
        logger.info(f"предобучение, {split}: {len(self):,} пользователей, {len(self.idx):,} событий")

    def __len__(self):
        return len(self.off) - 1


class PretrainCollate:
    """Батч в формате Collate ранкера. fixed=True (проверка): k — самое свежее действие, негативы детерминированы."""

    def __init__(
        self, data: PretrainData, negatives: int, same_cat: float, fixed: bool = False, hard: float = 0.0,
        hard_pool: int = 512,
    ):  # fmt: skip
        """hard — доля «трудных» негативов: из hard_pool случайных действий той же категории берём самые похожие на
        цель по эмбеддингу (кроме почти копий, косинус > HARD_MAX_SIM)."""
        self.d, self.neg, self.same_cat, self.fixed = data, negatives, same_cat, fixed
        self.hard, self.hard_pool = hard, hard_pool
        self.emb, self.rng = None, None

    def __call__(self, ids):
        d, hl = self.d, self.d.hist_len
        if self.emb is None:
            self.emb = load_item_embeddings(d.split)
        if self.rng is None or self.fixed:
            seed = int(ids[0]) if self.fixed else torch.initial_seed() % 2**32  # у каждого воркера свой поток
            self.rng = np.random.default_rng(seed)
        rng = self.rng
        b, mm = len(ids), 1 + self.neg
        c_ev = np.zeros((b, mm), np.int64)  # индексы событий-кандидатов (0 — цель)
        c_ok = np.ones((b, mm), bool)
        h_rows, h_b, h_p, cand = [], [], [], []
        n_hard = int(round(self.neg * self.hard))
        n_same = int(round((self.neg - n_hard) * self.same_cat))
        tgts = np.zeros(b, np.int64)
        for j, i in enumerate(ids):
            s, e = d.off[i], d.off[i + 1]
            w = slice(s, min(e, s + TARGET_WINDOW))
            acts = np.flatnonzero(d.typ[w] != VIEW_TYPE)
            with_emb = acts[d.idx[s + acts] >= 0]  # у негативов эмбеддинг есть всегда — иначе «нет вектора» выдаёт цель
            acts = with_emb if len(with_emb) else acts
            k = int(acts[0] if self.fixed else rng.choice(acts))
            tgt = s + k
            ctx = np.arange(tgt + 1, min(e, tgt + 1 + hl))
            if (
                d.item[tgt] != 0
            ):  # перед контактом почти всегда просмотр того же объявления — иначе задача «найди копию»
                ctx = ctx[d.item[ctx] != d.item[tgt]]
            h_rows.append(ctx)
            h_b.append(np.full(len(ctx), j))
            h_p.append(np.arange(len(ctx)))
            tgts[j] = tgt
            c = d.cat[tgt]
            lo, hi = d.pool_off[c], d.pool_off[c + 1]
            if hi <= lo:  # категории нет в пуле — весь пул
                lo, hi = 0, len(d.pool)
            same = d.pool[rng.integers(lo, hi, n_same)]
            rand = d.pool[rng.integers(0, len(d.pool), self.neg - n_hard - n_same)]
            c_ev[j, 1 + n_hard :] = np.r_[same, rand]
            if n_hard:
                cand.append(d.pool[rng.integers(lo, hi, self.hard_pool)])
        c_ev[:, 0] = tgts
        if n_hard:  # трудные негативы: ближайшие к цели по косинусу среди hard_pool действий той же категории
            cand = np.stack(cand)  # (b, P)
            ce = _gather(self.emb, d.idx[cand.ravel()]).reshape(b, self.hard_pool, EMB_DIM)
            te = _gather(self.emb, d.idx[tgts])
            sim = np.einsum("bpd,bd->bp", ce, te)
            sim[(sim > HARD_MAX_SIM) | (d.item[cand] == d.item[tgts][:, None])] = -2.0
            top = np.argpartition(-sim, n_hard - 1, axis=1)[:, :n_hard]
            c_ev[:, 1 : 1 + n_hard] = np.take_along_axis(cand, top, 1)
        c_ok[:, 1:] = d.item[c_ev[:, 1:]] != d.item[tgts][:, None]  # тот же item среди негативов — не негатив
        h_rows = np.concatenate(h_rows)
        h_b, h_p = np.concatenate(h_b), np.concatenate(h_p)
        hm = max(int(h_p.max()) + 1 if len(h_p) else 1, 1)

        def hpad(values, dtype, fill=0, tail=()):
            out = np.full((b, hm, *tail), fill, dtype=dtype)
            out[h_b, h_p] = values
            return torch.from_numpy(out)

        flat_ev = c_ev.ravel()
        target = np.zeros((b, mm), np.float32)
        target[:, 0] = 1.0
        return {
            "c_emb": torch.from_numpy(_gather(self.emb, d.idx[flat_ev]).reshape(b, mm, EMB_DIM)),
            "c_miss": torch.from_numpy((d.idx[flat_ev] < 0).reshape(b, mm).astype(np.float32)),
            "c_cat": torch.from_numpy(d.cat[flat_ev].reshape(b, mm).astype(np.int64)),
            "c_f": torch.zeros((b, mm, len(F_COLS))),
            "c_mask": torch.from_numpy(c_ok),
            "h_emb": hpad(_gather(self.emb, d.idx[h_rows]), np.float32, tail=(EMB_DIM,)),
            "h_cat": hpad(d.cat[h_rows], np.int64),
            "h_type": hpad(d.typ[h_rows], np.int64),
            "h_src": hpad(d.src[h_rows], np.int64),
            "h_mask": hpad(True, bool, False),
            "user": torch.zeros((b, EMB_DIM)),
            "target": torch.from_numpy(target),
        }


class SplitBatches(torch.utils.data.Sampler):
    """Батчи из одного сплита (у сплитов свои таблицы эмбеддингов); сплиты перемешаны между батчами.

    repeat — сколько раз за эпоху пройти по пользователям сплита (val/test — пользователи test-периода)."""

    def __init__(self, sizes: list[int], batch: int, repeat: list[int], seed: int = 0):
        self.sizes, self.batch, self.repeat, self.epoch, self.seed = sizes, batch, repeat, 0, seed

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        batches = []
        for s, (n, r) in enumerate(zip(self.sizes, self.repeat, strict=True)):
            idx = np.concatenate([rng.permutation(n) for _ in range(r)])
            batches += [(s, idx[i : i + self.batch]) for i in range(0, len(idx), self.batch)]
        for k in rng.permutation(len(batches)):
            yield batches[k]

    def __len__(self):
        return sum(-(-n * r // self.batch) for n, r in zip(self.sizes, self.repeat, strict=True))


class MultiSplit(torch.utils.data.Dataset):
    """Элемент = (сплит, индексы батча); collate своего сплита собирает батч целиком."""

    def __init__(self, collates: list[PretrainCollate]):
        self.collates = collates

    def __len__(self):
        return sum(len(c.d) for c in self.collates)

    def __getitem__(self, key):
        s, idx = key
        return self.collates[s](idx)
