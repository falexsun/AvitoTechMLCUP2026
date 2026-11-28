"""Нейросетевой ранкер: кандидаты смотрят на историю пользователя через cross-attention.

Одна лента = один элемент датасета. Лоссы: listwise softmax (по умолчанию), softmax + BCE, LambdaRank (ΔNDCG).
Эмбеддинги объявлений читаются из memmap своего сплита в collate (int8 -> float, нормировка).
История обрезается до hist_len самых свежих событий (позиция 0 — самое свежее; по умолчанию HIST_LEN).
С item_ids у кандидатов и событий истории есть обучаемые ID-эмбеддинги объявлений: два хеша item_id
в общую таблицу ID_BUCKETS × ID_DIM (объявлений ~100 млн, своя строка на каждое не помещается в GPU).
hist_views — дополнительные «взгляды» кандидата на историю в каждом блоке (своё cross-attention по подмножеству
событий): "act" — только действия (не просмотры), "recentN" — только N самых свежих событий.
"""

import os
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from torch import nn

from avito_cup.data import EMB_DIM, load_item_embeddings
from avito_cup.features.history import FEATURES as HIST_FEATURES
from avito_cup.features.history import RELATIVE_BASE, SAMECAT_FEATURES
from avito_cup.features.item_stats import ITEM_FEATURES
from avito_cup.paths import CACHE_DIR

HIST_LEN = 128
COVIS_NN = ["cv_wsum", "cv_norm", "cv_max", "cv_n", "cv_pop_log"]  # признаки co-visitation на вход
# табличные признаки v1 для гибридной модели (f1..f5 уже идут отдельно, category_id — через эмбеддинг)
TAB_FEATURES = [
    "emb_dot",
    "emb_cosine",
    "emb_missing",
    *HIST_FEATURES,
    *[f"{c}_{s}" for c in RELATIVE_BASE for s in ("rank", "dmean")],
]
# v2: + сходства с историей своей категории, статистики объявления по train (out-of-fold) и частота в своём сплите
_REL_V2_EXTRA = ["f2", "f3", "f4", "f5", "hc_cos_max", "it_ctr", "it_posn", "it_split_freq"]
TAB_FEATURES_V2 = [
    *TAB_FEATURES,
    *SAMECAT_FEATURES,
    *ITEM_FEATURES,
    *[f"{c}_{s}" for c in _REL_V2_EXTRA for s in ("rank", "dmean")],
]


def tab_features(version: str | None) -> list[str]:
    return TAB_FEATURES_V2 if version == "v2" else TAB_FEATURES


CAT_TOKENS = 16  # сколько категорий истории (самых частых) превращаем в токены-агрегаты
N_CATS = 64  # category_id < 64 во всех сплитах
N_TYPES = 16
N_SOURCES = 32
F_COLS = ["f1", "f2", "f3", "f4", "f5"]
VIEW_TYPE = 1  # event_type просмотра; остальные — действия
# next-event лосс (arch hv, --next-event): цель — действие среди NE_WINDOW свежих событий, до NE_TARGETS целей на ленту,
# негативы — до NE_POOL событий других лент батча; косинус ≥ NE_COPY — копия объявления (не ключ и не негатив)
NE_WINDOW, NE_TARGETS, NE_POOL, NE_TEMP, NE_COPY = 32, 8, 8192, 0.05, 0.97
ID_BUCKETS = 1 << 23  # строк в таблице ID-эмбеддингов
ID_DIM = 32
_HASH_A = np.array([0x9E3779B1, 0x85EBCA77], dtype=np.uint64)  # два мультипликативных хеша
_HASH_B = np.array([0x165667B1, 0x27D4EB2F], dtype=np.uint64)
# Предобработка (prep), всё выключено по умолчанию:
#   dedup        — свёртка истории по item_id: один токен на объявление (типы событий битовой маской, число событий,
#                  позиции самого свежего и самого старого); 25% объявлений истории повторяются, 80% повторов — разные типы
#   stream_pos   — позиция события внутри своего потока (просмотры / действия) вместо общего индекса: история —
#                  склейка ~100 последних просмотров и действий, общий индекс у разных пользователей значит разное
#   clean_codes  — коды, которые есть только в train (категории истории 1, источники 28 и 30) -> 0 («неизвестно»)
#   tab_transform — "std" (mean/std) или "rankgauss" (квантили train -> нормальное распределение)
#   nan_flags    — флаги пропусков табличных признаков (по одному на группу признаков с одинаковым шаблоном NaN)
#   f4_dropout   — доля лент train, у которых f4 обнуляется (связь f4 с таргетом в train и val разная)
#   cv_dropout   — доля кандидатов train с обнулёнными признаками co-visitation: имитация «холодных» объявлений
#                  (без связей и популярности в графе — 19% кандидатов train, 45% val, 52% test)
#   pt_scores    — скор предобученной модели «следующий контакт» как вход кандидата (CACHE_DIR/<имя>/<сплит>.parquet,
#                  считает scripts/pretrain_scores.py); на вход — z-оценка внутри ленты и отставание от лучшего
#   extra        — таблицы признаков кандидата CACHE_DIR/<имя>/<сплит>.parquet через запятую (все колонки, кроме
#                  feed_id / item_id): стандартизация по train (буферы модели), клип ±6, + относительно ленты,
#                  своя ветка MLP с нулевым последним слоем — старт ровно с модели без них
PREP_DEFAULTS = dict(
    dedup=False, stream_pos=False, clean_codes=False, tab_transform="std", nan_flags=False, f4_dropout=0.0, pop=None,
    pt_scores=None, cv_dropout=0.0, extra=None,
)  # fmt: skip
TRAIN_ONLY_SOURCES = (28, 30)
TRAIN_ONLY_HIST_CATS = (1,)
RG_LEVELS = 1001  # квантилей для rank-gauss


def get_prep(prep: dict | None) -> dict:
    return {**PREP_DEFAULTS, **(prep or {})}


def hash_ids(item_id: np.ndarray) -> np.ndarray:
    """item_id -> (n, 2) индексы строк таблицы ID-эмбеддингов."""
    x = item_id.astype(np.uint64)[:, None]
    return (((x * _HASH_A + _HASH_B) & np.uint64(0xFFFFFFFF)) >> np.uint64(32 - 23)).astype(np.int64)


def dedup_history(h_off: np.ndarray, item: np.ndarray, typ: np.ndarray, chunk: int = 1 << 16, workers: int = 1):
    """Свёртка событий истории по (лента, item_id). item_id = 0 (неизвестен) не сворачивается.

    Возвращает: rows — индексы представителей (самое свежее событие объявления) в исходных плоских массивах,
    упорядоченные по ленте и позиции; new_off; bits — маска типов событий (uint16); cnt — число событий;
    first/last — позиции самого свежего и самого старого события в исходной истории.
    """
    h_off = np.asarray(h_off, dtype=np.int64)
    n = len(h_off) - 1
    counts = np.zeros(n, dtype=np.int64)

    def one(s):  # куски лент независимы; сортировки numpy отпускают GIL — куски идут в потоках
        e = min(s + chunk, n)
        lo, hi = int(h_off[s]), int(h_off[e])
        if hi == lo:
            return None
        lens = np.diff(h_off[s : e + 1])
        f = np.repeat(np.arange(e - s), lens)
        p = np.arange(hi - lo) - np.repeat(h_off[s:e] - lo, lens)
        it = item[lo:hi].astype(np.int64)
        it = np.where(it > 0, it, -(np.arange(hi - lo, dtype=np.int64) + 1))
        order = np.lexsort((p, it, f))
        fo, io = f[order], it[order]
        st = np.flatnonzero(np.r_[True, (fo[1:] != fo[:-1]) | (io[1:] != io[:-1])])
        rep = order[st]
        b = np.bitwise_or.reduceat(np.left_shift(1, typ[lo:hi][order].astype(np.int32)), st)
        c = np.diff(np.r_[st, len(order)])
        la = np.maximum.reduceat(p[order], st)
        o2 = np.lexsort((p[rep], f[rep]))
        rep, b, c, la = rep[o2], b[o2], c[o2], la[o2]
        counts[s:e] = np.bincount(f[rep], minlength=e - s)
        return (
            rep + lo,
            b.astype(np.uint16),
            np.minimum(c, 255).astype(np.uint8),
            p[rep].astype(np.uint8),
            la.astype(np.uint8),
        )

    starts = range(0, n, chunk)
    if workers > 1:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(workers) as ex:
            res = [r for r in ex.map(one, starts) if r is not None]
    else:
        res = [r for r in map(one, starts) if r is not None]
    rows, bits, cnt, first, last = (list(x) for x in zip(*res, strict=True)) if res else ([], [], [], [], [])
    cat = lambda xs, dt: np.concatenate(xs) if xs else np.zeros(0, dt)  # noqa: E731
    new_off = np.r_[0, np.cumsum(counts)].astype(np.int64)
    return (
        cat(rows, np.int64),
        new_off,
        cat(bits, np.uint16),
        cat(cnt, np.uint8),
        cat(first, np.uint8),
        cat(last, np.uint8),
    )


def stream_positions(h_off: np.ndarray, is_act: np.ndarray) -> np.ndarray:
    """Номер события внутри своего потока (просмотры / действия) в ленте, от свежих к старым."""
    lens = np.diff(h_off)
    a = is_act.astype(np.int64)
    excl = np.cumsum(a) - a  # действий до события (по всем лентам)
    base = np.repeat(excl[h_off[:-1][lens > 0]], lens[lens > 0])
    act_rank = excl - base
    p = np.arange(len(a)) - np.repeat(h_off[:-1], lens)
    return np.where(is_act, act_rank, p - act_rank).astype(np.uint8)  # позиции < 256


def _rankgauss_tables(q: np.ndarray):
    """Квантили (RG_LEVELS, F) -> для каждого признака (уникальные значения, средний уровень)."""
    from scipy.special import ndtri

    levels = np.linspace(0, 1, q.shape[0])
    out = []
    for j in range(q.shape[1]):
        col = q[:, j]
        if np.isnan(col).all():
            out.append((np.zeros(1), np.zeros(1)))
            continue
        xp, inv = np.unique(col, return_inverse=True)
        fp = np.bincount(inv, levels) / np.bincount(inv)
        out.append((xp, ndtri(np.clip(fp, 1e-3, 1 - 1e-3))))
    return out


HIST_ARRAYS = [
    "h_off", "h_idx", "h_cat", "h_type", "h_src", "h_item", "h_len_raw",
    "h_bits", "h_cnt", "h_first", "h_last", "h_spos", "h_stream",
]  # fmt: skip
HIST_CACHE_VERSION = 1


def process_history(h_off: np.ndarray, raw: dict, prep: dict, item_ids: bool, workers: int = 16) -> dict:
    """Плоские сырые массивы истории (уже обрезанные до hist_len) -> массивы модели с учётом prep."""
    out = {
        "h_off": h_off,
        "h_idx": raw["h_idx"],
        "h_cat": np.clip(raw["h_cat"], 0, N_CATS - 1).astype(np.int16),
        "h_type": np.clip(raw["h_type"], 0, N_TYPES - 1).astype(np.int8),
        "h_src": np.clip(raw["h_src"], 0, N_SOURCES - 1).astype(np.int8),
        "h_item": raw["h_item"],
        "h_len_raw": np.diff(h_off).astype(np.int16),  # длина истории до свёртки (для весов лент)
    }
    if prep["clean_codes"]:
        out["h_cat"][np.isin(out["h_cat"], TRAIN_ONLY_HIST_CATS)] = 0
        out["h_src"][np.isin(out["h_src"], TRAIN_ONLY_SOURCES)] = 0
    if prep["dedup"]:
        rows, out["h_off"], out["h_bits"], out["h_cnt"], out["h_first"], out["h_last"] = dedup_history(
            h_off, out["h_item"], out["h_type"], workers=workers
        )
        for k in ("h_idx", "h_cat", "h_type", "h_src"):
            out[k] = out[k][rows]
        out["h_item"] = out["h_item"][rows] if item_ids else None
    elif not item_ids:
        out["h_item"] = None
    if prep["stream_pos"]:
        if "h_bits" in out:  # объявление с любым действием — в потоке действий
            is_act = (out["h_bits"] & np.uint16(0xFFFF ^ (1 << VIEW_TYPE))) != 0
        else:
            is_act = out["h_type"] != VIEW_TYPE
        out["h_stream"] = is_act.astype(np.int8)
        out["h_spos"] = stream_positions(out["h_off"], is_act)
    return out


def _history_cache_dir(files, split: str, hist_len: int, prep: dict, item_ids: bool) -> Path:
    import hashlib
    import json

    key = {
        "v": HIST_CACHE_VERSION,
        "split": split,
        "files": [Path(f).name for f in files],
        "hist_len": hist_len,
        "item_ids": item_ids,
        **{k: prep[k] for k in ("dedup", "stream_pos", "clean_codes")},
    }
    digest = hashlib.md5(json.dumps(key, sort_keys=True).encode()).hexdigest()[:12]
    return CACHE_DIR / "hist_cache" / f"{split}_{len(files)}f_{digest}"


def build_history_caches(files, split: str, hist_len: int, preps: list, item_ids: bool, group: int = 32) -> None:
    """Построить кэши истории для нескольких вариантов prep за одно чтение файлов (разбор parquet — самое дорогое).

    Строим по группам файлов (меньше пик памяти), свёртка — в потоках. Уже готовые варианты пропускаем.
    """
    import shutil
    import time

    from loguru import logger

    todo = []
    for prep in preps:
        path = _history_cache_dir(files, split, hist_len, prep, item_ids)
        if not (path / "_SUCCESS").exists() and all(path != p for _, p in todo):
            todo.append((prep, path))
    if not todo:
        return
    t = time.time()
    need_hitem = item_ids or any(prep["dedup"] for prep, _ in todo)
    cols = {
        "h_idx": ("history__item_id__embedding_idx", np.int32),
        "h_cat": ("history__category_id", np.int16),
        "h_type": ("history__event_type", np.int8),
        "h_src": ("history__event_source", np.int8),
        **({"h_item": ("history__item_id", np.int32)} if need_hitem else {}),
    }
    parts, fids = [[] for _ in todo], []
    for g in range(0, len(files), group):
        df = pl.read_parquet(files[g : g + group], columns=["feed_id", *(c for c, _ in cols.values())])
        df = df.with_columns(pl.col(c).list.head(hist_len) for c, _ in cols.values())
        fids.append(df["feed_id"].to_numpy())
        lens = df["history__item_id__embedding_idx"].list.len().to_numpy()
        off = np.r_[0, np.cumsum(lens)].astype(np.int64)
        raw = {k: df[c].explode().drop_nulls().to_numpy().astype(dt) for k, (c, dt) in cols.items()}
        raw.setdefault("h_item", None)
        del df
        for pr, (prep, _) in zip(parts, todo, strict=True):  # process_history не меняет raw на месте
            pr.append(process_history(off, raw, prep, item_ids))
        logger.info(f"кэш истории {split}: {min(g + group, len(files))}/{len(files)} файлов, {time.time() - t:.0f} с")
    feed_id = np.concatenate(fids)
    for pr, (_, path) in zip(parts, todo, strict=True):
        out = {"feed_id": feed_id}
        for k in HIST_ARRAYS:
            if pr[0].get(k) is None:
                continue
            if k == "h_off":
                shift = np.cumsum([0] + [p["h_off"][-1] for p in pr[:-1]])
                out[k] = np.concatenate(
                    [pr[0]["h_off"][:1]] + [p["h_off"][1:] + s for p, s in zip(pr, shift, strict=True)]
                )
            else:
                out[k] = np.concatenate([p[k] for p in pr])
        pr.clear()
        tmp = path.with_name(path.name + f".tmp{os.getpid()}")
        tmp.mkdir(parents=True, exist_ok=True)
        for k, v in out.items():
            np.save(tmp / f"{k}.npy", v)
        (tmp / "_SUCCESS").touch()
        if path.exists():
            shutil.rmtree(path)
        tmp.rename(path)
        del out
        logger.info(f"кэш истории {split} записан в {path} за {time.time() - t:.0f} с")


def load_history_cache(files, split: str, hist_len: int, prep: dict, item_ids: bool) -> dict:
    """Кэш предобработанной истории (при промахе строится): feed_id и h_off — в память, остальное — memmap."""
    path = _history_cache_dir(files, split, hist_len, prep, item_ids)
    if not (path / "_SUCCESS").exists():
        build_history_caches(files, split, hist_len, [prep], item_ids)
    res = {}
    for k in ["feed_id", *HIST_ARRAYS]:
        f = path / f"{k}.npy"
        if f.exists():
            res[k] = np.load(f) if k in ("feed_id", "h_off") else np.load(f, mmap_mode="r")
    if not item_ids:
        res.pop("h_item", None)
    return res


class FeedData:
    """Плоские numpy-массивы лент одного сплита + смещения; компактно в памяти и быстро режется на ленты."""

    def __init__(
        self,
        files,
        split: str,
        hist_len: int = HIST_LEN,
        cat_tokens: bool = False,
        covis: str | None = None,
        tab: str | None = None,
        tab_stats: dict | None = None,
        item_ids: bool = False,
        prep: dict | None = None,
    ):
        self.prep = prep = get_prep(prep)
        # Предобработанная история (свёртка, позиции по потокам, чистка кодов) кэшируется на диске: считается один
        # раз на набор файлов и параметры, дальше читается через memmap (страницы общие у воркеров и у прогонов).
        hist_cached = (prep["dedup"] or prep["stream_pos"] or prep["clean_codes"]) and not cat_tokens
        need_hitem = item_ids or prep["dedup"]
        hist_cols = [
            "history__category_id",
            "history__event_type",
            "history__event_source",
            "history__item_id__embedding_idx",
            *(["history__item_id"] if need_hitem else []),
        ]
        cols = [
            "feed_id",
            "user_embedding",
            "item_id",
            "category_id",
            *F_COLS,
            "item_id__embedding_idx",
            *([] if hist_cached else hist_cols),
        ]
        df = pl.read_parquet(files, columns=cols + (["target"] if split != "test" else []))
        self.cat_tokens = cat_tokens
        if cat_tokens:  # агрегаты по ВСЕЙ истории (до обрезки до hist_len)
            self._build_cat_tokens(df)
        if not hist_cached:
            df = df.with_columns(pl.col(c).list.head(hist_len) for c in hist_cols)
        self.split = split  # компактные типы: на весь train (247 млн кандидатов) это ~10 ГБ вместо ~25
        self.feed_id = df["feed_id"].to_numpy()
        self.user = df["user_embedding"].list.to_array(EMB_DIM).to_numpy().astype(np.int8)
        m = df["item_id"].list.len().to_numpy()
        self.m_off = np.r_[0, np.cumsum(m)].astype(np.int64)
        if not hist_cached:
            h = df["history__item_id__embedding_idx"].list.len().to_numpy()
            self.h_off = np.r_[0, np.cumsum(h)].astype(np.int64)

        def flat(col, dtype, fill=0):
            s = df[col].explode()
            if len(s) != (self.h_off[-1] if col.startswith("history") else self.m_off[-1]):
                s = s.drop_nulls()  # пустые списки истории дают null-строку при explode
            return s.fill_null(fill).to_numpy().astype(dtype)

        self.item_id = flat("item_id", np.int32)
        self.c_idx = flat("item_id__embedding_idx", np.int32, -1)
        self.c_cat = np.clip(flat("category_id", np.int16), 0, N_CATS - 1)
        self.c_f = np.stack([flat(c, np.float32) for c in F_COLS], 1)
        self.c_cv = self._load_covis(covis, split) if covis else None
        self.tab_stats = tab_stats
        self.c_nan, self.n_tab, self.rg = None, len(tab_features(tab)), None
        self.c_tab = self._load_tab(tab, split, files) if tab else None
        self.soft = None  # мягкие цели учителя (дистилляция), см. set_soft_targets
        self.target = flat("target", np.int8) if split != "test" else None
        if hist_cached:
            del df
            h = load_history_cache(files, split, hist_len, prep, item_ids)
            if not np.array_equal(h.pop("feed_id"), self.feed_id):
                raise ValueError("порядок лент в кэше истории не совпадает с сырыми данными")
        else:
            raw = {
                "h_idx": flat("history__item_id__embedding_idx", np.int32, -1),
                "h_cat": flat("history__category_id", np.int16),
                "h_type": flat("history__event_type", np.int8),
                "h_src": flat("history__event_source", np.int8),
                "h_item": flat("history__item_id", np.int32) if need_hitem else None,
            }
            del df
            h = process_history(self.h_off, raw, prep, item_ids)
        for k in HIST_ARRAYS:
            setattr(self, k, h.get(k))
        self.w = None  # веса лент для лосса (train_nn --feed-weights)
        self.p_rand = None  # вероятность, что лента train показана в случайном порядке (scripts/exploration_p.py)
        self.c_ps = self._load_pt_scores(prep["pt_scores"], split) if prep["pt_scores"] else None
        self.c_pop = self._load_pop(prep["pop"], split) if prep["pop"] else None
        self.c_ext = load_extra(prep.get("extra"), split, self.feed_id, self.m_off, self.item_id)
        self.c_pos = self.c_rpos = None  # позиция в продовой выдаче (только train), см. load_positions

    def load_positions(self, files) -> None:
        """Позиция кандидата в продовой выдаче (колонка pos, есть только в train; порядок списка перемешан) и
        расстояние до конца ленты (max pos ленты − pos): лента в логе обрывается на клике, последние ряды
        кликаются в ~20% случаев. Для башни позиции в train_nn --pos-tower."""
        pos = pl.read_parquet(files, columns=["pos"])["pos"]
        last = pos.list.max().to_numpy().astype(np.int64)
        p = pos.explode().to_numpy().astype(np.int64)
        if len(p) != self.m_off[-1]:
            raise ValueError("длина pos не совпадает с числом кандидатов")
        self.c_pos = np.clip(p, 0, POS_MAX - 1).astype(np.int16)
        self.c_rpos = np.clip(np.repeat(last, np.diff(self.m_off)) - p, 0, RPOS_MAX - 1).astype(np.int16)

    def _load_tab(self, version: str, split: str, files) -> np.ndarray:
        """Табличные признаки кандидатов из кэша CatBoost (тот же порядок строк), стандартизованные, float16.

        Пишем сразу в заранее выделенный float16-массив по файлу: весь train во float32 занял бы ~52 ГБ, плюс копии.
        Статистики стандартизации считаются на train (по первым файлам) и передаются в val/test через tab_stats.
        """

        feats = tab_features(version)

        def read(f):
            t = pl.read_parquet(CACHE_DIR / version / split / Path(f).name, columns=["item_id", *feats])
            return t["item_id"].to_numpy(), t.drop("item_id").fill_nan(None).to_numpy().astype(np.float32)

        prep = self.prep
        if self.tab_stats is None:
            sample = np.concatenate([read(f)[1] for f in files[:8]])
            self.tab_stats = {"mean": np.nanmean(sample, 0).tolist(), "std": (np.nanstd(sample, 0) + 1e-6).tolist()}
            if prep["tab_transform"] == "rankgauss":
                q = np.nanquantile(sample, np.linspace(0, 1, RG_LEVELS), axis=0)
                self.tab_stats["quantiles"] = np.nan_to_num(q, nan=0.0).T.tolist()  # (F, RG_LEVELS)
            if prep["nan_flags"]:  # один флаг на группу признаков с одинаковым шаблоном пропусков
                miss = np.isnan(sample)
                groups = {}
                for j in np.flatnonzero(miss.mean(0) > 1e-3):
                    groups.setdefault(np.packbits(miss[:, j]).tobytes(), int(j))
                self.tab_stats["nan_cols"] = sorted(groups.values())
            del sample
        mean = np.array(self.tab_stats["mean"], np.float32)
        std = np.array(self.tab_stats["std"], np.float32)
        # rank-gauss считается в collate (параллельно в воркерах DataLoader): здесь храним стандартизованные
        # значения без обрезки и с NaN, а таблицы квантилей переводим в ту же шкалу. На загрузке весь train
        # поштучный np.interp занимал ~35 минут в один поток.
        self.rg = None
        if prep["tab_transform"] == "rankgauss":
            self.rg = [
                ((xp - mean[j]) / std[j], fp)
                for j, (xp, fp) in enumerate(_rankgauss_tables(np.array(self.tab_stats["quantiles"], np.float64).T))
            ]
        nan_cols = self.tab_stats.get("nan_cols", []) if prep["nan_flags"] else []
        if len(nan_cols) > 16:
            raise ValueError(f"{len(nan_cols)} групп пропусков — не помещаются в uint16")
        # флаги пропусков — битовой маской (2 байта на кандидата вместо 2 байт на флаг)
        self.c_nan = np.zeros(self.m_off[-1], dtype=np.uint16) if nan_cols else None
        self.n_tab = len(feats) + len(nan_cols)
        bit = (np.uint16(1) << np.arange(len(nan_cols), dtype=np.uint16)) if nan_cols else None
        out = np.empty((self.m_off[-1], len(feats)), dtype=np.float16)
        off = 0
        for f in files:
            ids, x = read(f)
            n = len(ids)
            if not np.array_equal(ids, self.item_id[off : off + n]):
                raise ValueError(f"{f}: порядок кандидатов в кэше {version} не совпадает с сырыми данными")
            if nan_cols:
                self.c_nan[off : off + n] = (np.isnan(x[:, nan_cols]) * bit).sum(1, dtype=np.uint16)
            x -= mean
            x /= std
            if self.rg is not None:
                np.clip(x, -1000, 1000, out=x)  # NaN остаются NaN — заменим на 0 после rank-gauss
                out[off : off + n] = x
            else:
                np.clip(x, -5, 5, out=x)
                out[off : off + n] = np.nan_to_num(x, nan=0.0)
            off += n
        if off != len(out):
            raise ValueError(f"кэш {version}/{split}: {off:,} строк вместо {len(out):,}")
        return out

    def load_exploration(self, path) -> None:
        """p_random по лентам (feed_id, p_random). Как у hivaze: лентам короче 50 кандидатов p = 0 (детектор там
        ненадёжен); лентам без оценки (прокси видел их позиции) — средняя p лент того же размера (M ≥ 50)."""
        e = pl.read_parquet(path, columns=["feed_id", "p_random"]).with_columns(pl.col("feed_id").cast(pl.Int64))
        keys = pl.DataFrame({"feed_id": self.feed_id.astype(np.int64)})
        p = keys.join(e, on="feed_id", how="left")["p_random"].fill_nan(None).to_numpy().astype(np.float64)
        long = np.diff(self.m_off) >= 50
        p[long & np.isnan(p)] = np.nanmean(p[long])
        p[~long] = 0.0
        self.p_rand = p.astype(np.float32)

    def set_soft_targets(self, path) -> None:
        """Скоры учителя (feed_id, item_id, score) -> мягкие цели для кандидатов этого сплита."""
        keys = pl.DataFrame({"feed_id": np.repeat(self.feed_id, np.diff(self.m_off)), "item_id": self.item_id})
        t = pl.read_parquet(path).select(
            pl.col("feed_id").cast(keys["feed_id"].dtype), pl.col("item_id").cast(keys["item_id"].dtype), "score"
        )
        soft = keys.join(t.unique(["feed_id", "item_id"]), on=["feed_id", "item_id"], how="left")["score"]
        if soft.null_count():
            raise ValueError(f"нет скоров учителя для {soft.null_count():,} кандидатов")
        self.soft = soft.to_numpy().astype(np.float32)

    def _load_pop(self, name: str, split: str) -> np.ndarray:
        """Популярность у других пользователей периода (scripts/build_pop.py): (кандидаты, len(POP_FEATS))."""
        keys = pl.DataFrame({"feed_id": np.repeat(self.feed_id, np.diff(self.m_off)), "item_id": self.item_id})
        sc = pl.read_parquet(CACHE_DIR / name / f"{split}.parquet").with_columns(
            pl.col("feed_id").cast(keys["feed_id"].dtype), pl.col("item_id").cast(keys["item_id"].dtype)
        )
        out = keys.join(sc, on=["feed_id", "item_id"], how="left")
        if out["pop_any"].null_count():
            raise ValueError(f"{name}/{split}: нет популярности для {out['pop_any'].null_count():,} кандидатов")
        return out.select(POP_FEATS).to_numpy().astype(np.float32)

    def _load_pt_scores(self, name: str, split: str) -> np.ndarray:
        """Скор предобученной модели в порядке кандидатов лент (нет скора — ошибка: считается по всем лентам)."""
        keys = pl.DataFrame({"feed_id": np.repeat(self.feed_id, np.diff(self.m_off)), "item_id": self.item_id})
        sc = (
            pl.read_parquet(CACHE_DIR / name / f"{split}.parquet")
            .with_columns(pl.col("feed_id").cast(keys["feed_id"].dtype), pl.col("item_id").cast(keys["item_id"].dtype))
            .unique(["feed_id", "item_id"])
        )
        out = keys.join(sc, on=["feed_id", "item_id"], how="left")["score"]
        if out.null_count():
            raise ValueError(f"{name}/{split}: нет скора для {out.null_count():,} кандидатов")
        return out.cast(pl.Float32).to_numpy()

    def _load_covis(self, name: str, split: str) -> np.ndarray:
        """Признаки co-visitation кандидатов (log1p), в порядке кандидатов лент; нет связи — 0."""
        files = sorted((CACHE_DIR / name / split).glob("*.parquet"))
        keys = pl.DataFrame({"feed_id": np.repeat(self.feed_id, np.diff(self.m_off)), "item_id": self.item_id})
        tab = (
            pl.read_parquet(files, columns=["feed_id", "item_id", *COVIS_NN])
            .with_columns(pl.col("feed_id").cast(keys["feed_id"].dtype), pl.col("item_id").cast(keys["item_id"].dtype))
            .join(keys.select("feed_id").unique(), on="feed_id", how="semi")
            .unique(["feed_id", "item_id"])
        )
        out = keys.join(tab, on=["feed_id", "item_id"], how="left").select(
            pl.col(c).fill_null(0).clip(lower_bound=0).log1p().cast(pl.Float32) for c in COVIS_NN
        )
        return out.to_numpy()

    def _build_cat_tokens(self, df: pl.DataFrame) -> None:
        """Токен на категорию истории: число событий, число действий, позиция самого свежего (до CAT_TOKENS штук)."""
        ex = (
            df.select(
                pl.int_range(pl.len()).alias("r"),
                pl.col("history__category_id").alias("cat"),
                pl.col("history__event_type").alias("typ"),
            )
            .with_columns(pl.int_ranges(0, pl.col("cat").list.len()).alias("pos"))
            .explode("cat", "typ", "pos")
            .drop_nulls("cat")
            .group_by("r", "cat")
            .agg(n=pl.len(), n_act=(pl.col("typ") != 1).sum(), first=pl.col("pos").min())
            .sort(["r", "n"], descending=[False, True])
            .group_by("r", maintain_order=True)
            .head(CAT_TOKENS)
        )
        counts = np.zeros(len(df), dtype=np.int64)
        r = ex["r"].to_numpy()
        np.add.at(counts, r, 1)
        self.t_off = np.r_[0, np.cumsum(counts)].astype(np.int64)
        self.t_cat = np.clip(ex["cat"].to_numpy(), 0, N_CATS - 1).astype(np.int16)
        self.t_feat = np.stack(
            [np.log1p(ex["n"].to_numpy()), np.log1p(ex["n_act"].to_numpy()), ex["first"].to_numpy() / 256.0], 1
        ).astype(np.float32)

    def __len__(self):
        return len(self.feed_id)


class FeedDataset(torch.utils.data.Dataset):
    def __init__(self, data: FeedData):
        self.d = data

    def __len__(self):
        return len(self.d)

    def __getitem__(self, i):
        return i


def _gather(emb, idx: np.ndarray) -> np.ndarray:
    """Нормированные float32 векторы; -1 -> нулевой вектор. Уникальные индексы, отсортированные — быстрее для memmap."""
    out = np.zeros((len(idx), EMB_DIM), dtype=np.float32)
    idx = idx.astype(np.int64)
    ok = idx >= 0
    if ok.any():
        uniq, inv = np.unique(idx[ok], return_inverse=True)
        v = np.asarray(emb[uniq], dtype=np.float32)
        v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)
        out[ok] = v[inv]
    return out


def _tab_rows(d, rows: np.ndarray) -> np.ndarray:
    x = d.c_tab[rows].astype(np.float32)
    if d.rg is not None:
        for j, (xp, fp) in enumerate(d.rg):
            x[:, j] = np.interp(x[:, j], xp, fp)  # NaN -> NaN
        x = np.nan_to_num(x, nan=0.0)
    if d.c_nan is None:
        return x
    k = d.n_tab - x.shape[1]
    flags = ((d.c_nan[rows].astype(np.int32)[:, None] >> np.arange(k)) & 1).astype(np.float32)
    return np.concatenate([x, flags], 1)


H_EXTRA = N_TYPES + 3  # маска типов, log1p(число событий), позиции самого свежего и самого старого
HIST_POS_MAX = 256  # позиции событий истории < 256
POP_FEATS = ["pop_act", "pop_view", "pop_any"]  # scripts/build_pop.py
EXTRA_CLIP = 6.0


def extra_names(extra: str | None) -> list[tuple[str, tuple[str, ...]]]:
    """'a/v1,b/v1:nd_|hn_' -> [(a/v1, ()), (b/v1, (nd_, hn_))]: после двоеточия — префиксы нужных колонок."""
    out = []
    for item in (extra or "").split(","):
        if item:
            name, _, pref = item.partition(":")
            out.append((name, tuple(p for p in pref.split("|") if p)))
    return out


def _extra_cols(name: str, prefixes: tuple[str, ...], schema) -> list[str]:
    cols = [c for c in schema if c not in ("feed_id", "item_id")]
    return [c for c in cols if not prefixes or c.startswith(prefixes)]


def extra_columns(extra: str | None) -> list[str]:
    """Колонки таблиц --extra (по схеме val.parquet) в порядке входа сети."""
    cols = []
    for name, pref in extra_names(extra):
        cols += _extra_cols(name, pref, pl.read_parquet_schema(CACHE_DIR / name / "val.parquet"))
    return cols


def load_extra(extra: str | None, split: str, feed_id, m_off, item_id) -> np.ndarray | None:
    """(кандидаты, len(extra_columns)) float16 (память: на train это сотни млн строк) в порядке кандидатов лент;
    нет строки — ошибка, NaN -> 0."""
    names = extra_names(extra)
    if not names:
        return None

    def key(f, i):  # (feed_id, item_id) -> int64; оба неотрицательные и < 2^31
        return (np.asarray(f, np.int64) << 32) | np.asarray(i, np.int64)

    q = key(np.repeat(feed_id, np.diff(m_off)), item_id)
    tabs = []
    for name, pref in names:
        path = CACHE_DIR / name / f"{split}.parquet"
        tabs.append((path, _extra_cols(name, pref, pl.read_parquet_schema(path))))
    out = np.empty((len(q), sum(len(c) for _, c in tabs)), np.float16)
    k = 0
    # память: на всём train таблица — сотни млн строк; номер строки таблицы для каждого кандидата — сортировкой
    # int64-ключей (хеш-джойн polars брал ~40 ГБ), затем колонки по одной
    for path, cols in tabs:
        t = pl.read_parquet(path, columns=["feed_id", "item_id"])
        tk = key(t["feed_id"].to_numpy(), t["item_id"].to_numpy())
        del t
        order = np.argsort(tk, kind="stable")  # при повторах ключа — первая строка
        tk = tk[order]
        pos = np.minimum(np.searchsorted(tk, q), len(tk) - 1)
        miss = int((tk[pos] != q).sum())
        if miss:
            raise ValueError(f"{path}: нет значений для {miss:,} кандидатов")
        idx = order[pos]
        del tk, order, pos
        for c in cols:
            v = pl.read_parquet(path, columns=[c])[c].cast(pl.Float32).to_numpy()
            out[:, k] = np.clip(np.nan_to_num(v[idx]), -6e4, 6e4)
            k += 1
            del v
    return out


POS_MAX = 300  # позиции в продовой выдаче train: 0..299
RPOS_MAX = 64  # расстояние до конца ленты: дальше 63 — одна корзина


class PosTower(nn.Module):
    """«Мелкая башня» позиции (YouTube 2019, PAL): логит смещения прода b(pos) + b(до конца ленты).

    Только на обучении складывается со скором модели: смещение выдачи уходит сюда, основной скор учит предпочтения.
    На val/test (случайный порядок) башни нет. drop — доля лент без башни (чтобы модель не переложила на неё всё).
    """

    def __init__(self, drop: float = 0.1, use_pos: bool = True):
        """use_pos=False — только «до конца ленты»: обрыв лога на клике — чистый артефакт, а позиция прода несёт
        и знание прода о релевантности (полная башня его отнимает у модели)."""
        super().__init__()
        self.use_pos = use_pos
        self.pos = nn.Embedding(POS_MAX, 1)
        self.rpos = nn.Embedding(RPOS_MAX, 1)
        nn.init.zeros_(self.pos.weight)
        nn.init.zeros_(self.rpos.weight)
        self.drop = drop

    def forward(self, b) -> torch.Tensor:
        out = self.rpos(b["c_rpos"]).squeeze(-1)
        if self.use_pos:
            out = out + self.pos(b["c_pos"]).squeeze(-1)
        if self.drop > 0:
            keep = torch.rand(out.shape[0], 1, device=out.device) >= self.drop
            out = out * keep
        return out


def _hist_extra(d, rows: np.ndarray) -> np.ndarray:
    bits = d.h_bits[rows].astype(np.int32)
    onehot = ((bits[:, None] >> np.arange(N_TYPES)) & 1).astype(np.float32)
    rest = np.stack(
        [np.log1p(d.h_cnt[rows].astype(np.float32)), d.h_first[rows] / 256.0, d.h_last[rows] / 256.0], 1
    ).astype(np.float32)
    return np.concatenate([onehot, rest], 1)


class Collate:
    """Собирает батч лент с паддингом. Работает в воркерах DataLoader (memmap открывается лениво)."""

    def __init__(self, data: FeedData):
        self.d = data
        self.emb = None

    def __call__(self, ids):
        d = self.d
        if self.emb is None:
            self.emb = load_item_embeddings(d.split)
        ids = np.asarray(ids)
        m = d.m_off[ids + 1] - d.m_off[ids]
        h = d.h_off[ids + 1] - d.h_off[ids]
        b, mm, hm = len(ids), int(m.max()), max(int(h.max()), 1)

        c_rows = np.concatenate([np.arange(d.m_off[i], d.m_off[i + 1]) for i in ids])
        h_rows = np.concatenate([np.arange(d.h_off[i], d.h_off[i + 1]) for i in ids]) if h.sum() else np.zeros(0, int)
        c_b = np.repeat(np.arange(b), m)
        c_p = np.concatenate([np.arange(k) for k in m])
        h_b = np.repeat(np.arange(b), h)
        h_p = np.concatenate([np.arange(k) for k in h]) if h.sum() else np.zeros(0, int)

        def pad(shape, values, bi, pi, dtype, fill=0):
            out = np.full(shape, fill, dtype=dtype)
            out[bi, pi] = values
            return torch.from_numpy(out)

        batch = {
            "c_emb": pad((b, mm, EMB_DIM), _gather(self.emb, d.c_idx[c_rows]), c_b, c_p, np.float32),
            "c_miss": pad((b, mm), d.c_idx[c_rows] < 0, c_b, c_p, np.float32),
            "c_cat": pad((b, mm), d.c_cat[c_rows], c_b, c_p, np.int64),
            "c_f": pad((b, mm, len(F_COLS)), d.c_f[c_rows], c_b, c_p, np.float32),
            **(
                {"c_cv": pad((b, mm, len(COVIS_NN)), d.c_cv[c_rows], c_b, c_p, np.float32)}
                if d.c_cv is not None
                else {}
            ),
            **(
                {"c_tab": pad((b, mm, d.n_tab), _tab_rows(d, c_rows), c_b, c_p, np.float32)}
                if d.c_tab is not None
                else {}
            ),
            "c_mask": pad((b, mm), True, c_b, c_p, bool, False),
            "h_emb": pad((b, hm, EMB_DIM), _gather(self.emb, d.h_idx[h_rows]), h_b, h_p, np.float32),
            "h_cat": pad((b, hm), d.h_cat[h_rows], h_b, h_p, np.int64),
            "h_type": pad((b, hm), d.h_type[h_rows], h_b, h_p, np.int64),
            "h_src": pad((b, hm), d.h_src[h_rows], h_b, h_p, np.int64),
            "h_mask": pad((b, hm), True, h_b, h_p, bool, False),
            **(
                {"h_extra": pad((b, hm, H_EXTRA), _hist_extra(d, h_rows), h_b, h_p, np.float32)}
                if d.h_bits is not None
                else {}
            ),
            **(
                {
                    "h_spos": pad(
                        (b, hm),
                        d.h_spos[h_rows].astype(np.int64) + d.h_stream[h_rows].astype(np.int64) * HIST_POS_MAX,
                        h_b,
                        h_p,
                        np.int64,
                    )
                }
                if d.h_spos is not None
                else {}
            ),
            **({"w": torch.from_numpy(d.w[ids])} if d.w is not None else {}),
            **({"c_ps": pad((b, mm), d.c_ps[c_rows], c_b, c_p, np.float32)} if d.c_ps is not None else {}),
            **(
                {"c_pop": pad((b, mm, len(POP_FEATS)), d.c_pop[c_rows], c_b, c_p, np.float32)}
                if d.c_pop is not None
                else {}
            ),
            **(
                {"c_ext": pad((b, mm, d.c_ext.shape[1]), d.c_ext[c_rows], c_b, c_p, np.float32)}
                if getattr(d, "c_ext", None) is not None
                else {}
            ),
            # ветка дообучения на val (finetune_val.py --extra-ft): признаки только val / test
            **(
                {"c_ftx": pad((b, mm, d.c_ftx.shape[1]), d.c_ftx[c_rows], c_b, c_p, np.float32)}
                if getattr(d, "c_ftx", None) is not None
                else {}
            ),
            **(
                {
                    "c_pos": pad((b, mm), d.c_pos[c_rows], c_b, c_p, np.int64),
                    "c_rpos": pad((b, mm), d.c_rpos[c_rows], c_b, c_p, np.int64),
                }
                if d.c_pos is not None
                else {}
            ),
            **(
                {
                    "c_hid": pad((b, mm, 2), hash_ids(d.item_id[c_rows]), c_b, c_p, np.int64),
                    "h_hid": pad((b, hm, 2), hash_ids(d.h_item[h_rows]), h_b, h_p, np.int64),
                }
                if d.h_item is not None
                else {}
            ),
            "user": torch.from_numpy(d.user[ids].astype(np.float32)),
            "rows": torch.from_numpy(c_rows),
        }
        u = batch["user"]
        batch["user"] = u / u.norm(dim=1, keepdim=True).clamp_min(1e-6)
        if d.p_rand is not None:
            batch["p_rand"] = torch.from_numpy(d.p_rand[ids])
        if d.soft is not None:
            batch["soft"] = pad((b, mm), d.soft[c_rows], c_b, c_p, np.float32)
        if d.target is not None:
            batch["target"] = pad((b, mm), d.target[c_rows], c_b, c_p, np.float32)
        if d.cat_tokens:
            k = d.t_off[ids + 1] - d.t_off[ids]
            km = max(int(k.max()), 1)
            t_rows = (
                np.concatenate([np.arange(d.t_off[i], d.t_off[i + 1]) for i in ids]) if k.sum() else np.zeros(0, int)
            )
            t_b = np.repeat(np.arange(b), k)
            t_p = np.concatenate([np.arange(j) for j in k]) if k.sum() else np.zeros(0, int)
            batch["t_cat"] = pad((b, km), d.t_cat[t_rows], t_b, t_p, np.int64)
            batch["t_feat"] = pad((b, km, 3), d.t_feat[t_rows], t_b, t_p, np.float32)
            batch["t_mask"] = pad((b, km), True, t_b, t_p, bool, False)
        return batch


class Block(nn.Module):
    """Pre-norm: self-attention кандидатов, cross-attention на историю, FFN."""

    def __init__(self, dim: int, heads: int, dropout: float, n_views: int = 0):
        super().__init__()
        self.n1, self.n2, self.n3 = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim * 2, dim))
        if n_views:  # отдельное cross-attention на каждое подмножество истории
            self.v_norm = nn.ModuleList(nn.LayerNorm(dim) for _ in range(n_views))
            self.v_attn = nn.ModuleList(
                nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True) for _ in range(n_views)
            )

    def forward(self, x, c_pad, hist, h_pad, view_pads=()):
        y = self.n1(x)
        x = x + self.self_attn(y, y, y, key_padding_mask=c_pad, need_weights=False)[0]
        y = self.n2(x)
        x = x + self.cross_attn(y, hist, hist, key_padding_mask=h_pad, need_weights=False)[0]
        for norm, attn, vp in zip(getattr(self, "v_norm", ()), getattr(self, "v_attn", ()), view_pads, strict=True):
            y = norm(x)
            x = x + attn(y, hist, hist, key_padding_mask=vp, need_weights=False)[0]
        return x + self.ffn(self.n3(x))


class GatedAttention(nn.Module):
    """Многоголовое внимание с гейтом на выходе (как у hivaze, MIT): выход головы × sigmoid(W · query).

    sim_bias — к логитам каждой головы добавляется s_h · bias (косинус кандидата с ключом), s_h обучаемые и стартуют
    linspace(0, 8): первая голова — обычное внимание, последняя — почти поиск ближайшего по эмбеддингу.
    """

    def __init__(self, dim: int, heads: int, dropout: float, sim_bias: bool = False):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.q, self.k, self.v, self.o = (nn.Linear(dim, dim) for _ in range(4))
        self.gate = nn.Linear(dim, dim)
        if sim_bias:
            self.sim_scale = nn.Parameter(torch.linspace(0.0, 8.0, heads))

    def forward(self, x, ctx, ctx_pad, bias=None):
        b, n, d = x.shape
        k_len, h = ctx.shape[1], self.heads
        q = self.q(x).view(b, n, h, d // h).transpose(1, 2)
        k = self.k(ctx).view(b, k_len, h, d // h).transpose(1, 2)
        v = self.v(ctx).view(b, k_len, h, d // h).transpose(1, 2)
        if bias is not None and hasattr(self, "sim_scale"):
            mask = bias[:, None].float() * self.sim_scale[None, :, None, None]
            mask = mask.masked_fill(ctx_pad[:, None, None, :], float("-inf")).to(q.dtype)
        elif ctx_pad.dim() == 3:  # своя маска ключей у каждого запроса: (B, N, K)
            mask = ~ctx_pad[:, None]
        else:
            mask = ~ctx_pad[:, None, None, :]
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=self.dropout if self.training else 0.0)
        out = out * torch.sigmoid(self.gate(x)).view(b, n, h, d // h).transpose(1, 2)
        return self.o(out.transpose(1, 2).reshape(b, n, d))


class HVBlock(nn.Module):
    """Pre-norm блок: внимание (self, если ctx не дан, иначе cross) + FFN, оба с residual."""

    def __init__(self, dim: int, heads: int, dropout: float, sim_bias: bool = False):
        super().__init__()
        self.nq, self.nc, self.nf = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = GatedAttention(dim, heads, dropout, sim_bias)
        self.ffn = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim * 2, dim))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, pad, ctx=None, bias=None):
        q = self.nq(x)
        kv = q if ctx is None else self.nc(ctx)
        x = x + self.drop(self.attn(q, kv, pad, bias))
        return x + self.drop(self.ffn(self.nf(x)))


class HistoryRetrieval(nn.Module):
    """16 ближайших по косинусу событий истории для каждого кандидата (как у hivaze, в стиле TabR; MIT).

    Ключи — общая проекция 128 → 64; вес соседа — softmax(−‖k_c − k_h‖² + a · cos + bias[тип]) с «пустым» слотом
    без значения (кандидат без похожих событий ничего не берёт); значение — LN(E_тип + E_источник + E_давность
    + MLP(k_c − k_h)), давность — floor(log2(1 + позиция)), 0 — самое свежее. Выходной слой нулевой: на старте блок
    ничего не меняет.
    """

    KEY = 64
    N_REC = 9

    def __init__(self, dim: int, slots: int, dropout: float):
        super().__init__()
        self.slots = slots
        self.key = nn.Linear(EMB_DIM, self.KEY, bias=False)
        self.sim_scale = nn.Parameter(torch.tensor(4.0))
        self.type_bias = nn.Embedding(N_TYPES, 1)
        nn.init.zeros_(self.type_bias.weight)
        self.sink = nn.Parameter(torch.zeros(1))
        self.e_type, self.e_src, self.e_rec = (
            nn.Embedding(N_TYPES, dim),
            nn.Embedding(N_SOURCES, dim),
            nn.Embedding(self.N_REC, dim),
        )
        self.diff_in, self.diff_out = nn.Linear(self.KEY, 128), nn.Linear(128, dim, bias=False)
        self.drop = nn.Dropout(dropout)
        self.v_norm = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, c_emb, h_emb, h_has, h_type, h_src, cos, c_none):
        b, m, _ = c_emb.shape
        k_len = h_emb.shape[1]
        n = min(self.slots, k_len)
        top, slot = cos.float().masked_fill(~h_has[:, None, :], -2.0).topk(n, -1)
        valid = (top > -1.5) & ~c_none[..., None]
        ck, hk = self.key(c_emb), self.key(h_emb)
        flat = (slot + (torch.arange(b, device=c_emb.device) * k_len)[:, None, None]).reshape(-1)
        diff = ck[:, :, None, :] - hk.reshape(b * k_len, -1)[flat].view(b, m, n, -1)
        n_type = h_type.reshape(-1)[flat].view(b, m, n)
        n_src = h_src.reshape(-1)[flat].view(b, m, n)
        rec = torch.floor(torch.log2(1.0 + slot.float())).long().clamp_max(self.N_REC - 1)
        with torch.autocast(device_type=c_emb.device.type, enabled=False):
            logit = -(diff.float() ** 2).sum(-1) + self.sim_scale * top + self.type_bias(n_type).squeeze(-1)
            logit = torch.cat([self.sink.expand(b, m, 1), logit.masked_fill(~valid, float("-inf"))], -1)
            w = torch.softmax(logit, -1)[..., 1:]
        val = self.e_type(n_type) + self.e_src(n_src) + self.e_rec(rec)
        val = self.v_norm(val + self.diff_out(self.drop(F.relu(self.diff_in(diff)))))
        return self.out((w[..., None].to(val.dtype) * val).sum(2))


def next_event_targets(h_emb, h_mask, h_has, h_type, window: int = NE_WINDOW, n_targets: int = NE_TARGETS):
    """Цели next-event лосса: до n_targets случайных действий (не просмотров) с эмбеддингом среди window свежих событий
    (позиция 0 — самое свежее). Ключи цели на позиции k — события старше неё (j > k), кроме копий объявления-цели
    (косинус ≥ NE_COPY: просмотр перед контактом, переразмещение) — иначе задача сводится к поиску копии.
    Возвращает позиции целей (B, T), годность (B, T), маску ключей pad (B, T, K; True — нельзя), нормированные
    эмбеддинги событий (B, K, D) и целей (B, T, D)."""
    bsz, k_len, _ = h_emb.shape
    dev = h_emb.device
    w = min(window, k_len)
    cand = h_has[:, :w] & (h_type[:, :w] != VIEW_TYPE)
    r = torch.rand(bsz, w, device=dev).masked_fill(~cand, -1.0)
    rv, tpos = r.topk(min(n_targets, w), -1)
    with torch.autocast(device_type=dev.type, enabled=False):
        e = F.normalize(h_emb.float(), dim=-1)
        tgt = e.gather(1, tpos[..., None].expand(-1, -1, e.shape[-1]))
        copy = torch.einsum("btd,bkd->btk", tgt, e) >= NE_COPY
    older = torch.arange(k_len, device=dev)[None, None, :] > tpos[..., None]
    allowed = h_mask[:, None, :] & older & ~copy
    valid = (rv >= 0) & allowed.any(-1)
    pad = ~allowed & valid[..., None]  # у негодных строк ключи открыты (без NaN в softmax); в лосс они не идут
    return tpos, valid, pad, e, tgt


class HistoryRanker(nn.Module):
    def __init__(
        self,
        dim: int = 128,
        heads: int = 4,
        layers: int = 2,
        dropout: float = 0.1,
        hist_len: int = HIST_LEN,
        cat_tokens: bool = False,
        covis: bool = False,
        tab: bool = False,
        item_ids: bool = False,
        id_dropout: float = 0.2,
        hist_views: tuple[str, ...] = (),
        prep: dict | None = None,
        n_tab: int = len(TAB_FEATURES),
        tab_ple: int = 0,
        feed_rel: bool = False,
        prod_head: bool = False,
        sid: str | None = None,
        arch: str = "base",
        retr_slots: int = 16,
        domain: bool = False,
        next_event: bool = False,
    ):
        super().__init__()
        if arch not in ("base", "hv"):
            raise ValueError(f"неизвестная архитектура: {arch}")
        if arch == "hv" and (cat_tokens or hist_views):
            raise ValueError("arch hv не поддерживает cat_tokens и hist_views")
        if domain and arch != "hv":
            raise ValueError("домен-эмбеддинг — только для arch hv")
        if next_event and arch != "hv":
            raise ValueError("next-event лосс — только для arch hv (нужен энкодер истории)")
        self.arch = arch
        if (
            sid
        ):  # семантические ID: коды (c1, c2) по эмбеддингу объявления, обучаемые строки — общие у похожих объявлений
            cb = torch.load(CACHE_DIR / f"{sid}.pt", weights_only=True)
            self.register_buffer("sid_c1", cb["c1"].float())
            self.register_buffer("sid_c2", cb["c2"].float())
            k1, k2 = len(cb["c1"]), len(cb["c2"])
            self.sid_e1 = nn.Embedding(k1, dim)
            self.sid_e2 = nn.Embedding(k1 * k2, dim)
            for e in (self.sid_e1, self.sid_e2):
                nn.init.normal_(e.weight, std=0.01)
        self.prep = get_prep(prep)
        self.hist_len = hist_len
        for v in hist_views:
            if v != "act" and not (v.startswith("recent") and v[6:].isdigit()):
                raise ValueError(f"неизвестный взгляд на историю: {v}")
        self.hist_views = tuple(hist_views)
        self.id_dropout = id_dropout
        if item_ids:  # обучаемые ID объявлений; маленькая инициализация — для новых объявлений вклад ~0
            self.id_emb = nn.Embedding(ID_BUCKETS, ID_DIM)
            nn.init.normal_(self.id_emb.weight, std=0.01)
            self.id_proj = nn.Linear(ID_DIM, dim)
        if cat_tokens:  # токены-агрегаты по категориям — дополнительные ключи cross-attention
            self.t_proj = nn.Linear(3, dim)
            self.t_type = nn.Parameter(torch.zeros(dim))
        self.item_proj = nn.Linear(EMB_DIM, dim)
        self.cat = nn.Embedding(N_CATS, dim)
        # f1..f5, missing, 4 «ручных» сходства (+ признаки co-visitation)
        self.c_extra = nn.Linear(len(F_COLS) + 1 + 4 + (len(COVIS_NN) if covis else 0), dim)
        self.tab_ple = tab_ple if tab else 0
        if tab:  # гибрид: все табличные признаки CatBoost через небольшой MLP
            # tab_ple > 0 — кусочно-линейное кодирование по квантильным корзинам (Gorishniy 2022): признак -> K значений
            # «насколько заполнена корзина k»; границы — квантили train (буфер, ставит train_nn, хранится в чекпоинте)
            if self.tab_ple:
                self.register_buffer("ple_edges", torch.zeros(n_tab, tab_ple + 1))
            self.tab = nn.Sequential(nn.Linear(n_tab * max(tab_ple, 1), dim), nn.GELU(), nn.Linear(dim, dim))
        self.feed_rel = feed_rel
        if self.prep["pt_scores"]:  # скор предобученной модели: z-оценка внутри ленты и отставание от лучшего
            self.ps = nn.Sequential(nn.Linear(2, dim), nn.GELU(), nn.Linear(dim, dim))
        if self.prep["pop"]:  # популярность: сами значения (плотность выборки как в test) + относительно ленты
            k = len(POP_FEATS)
            self.pop = nn.Sequential(nn.Linear(3 * k, dim), nn.GELU(), nn.Linear(dim, dim))
        n_ext = len(extra_columns(self.prep.get("extra")))
        if n_ext:  # --extra: z по train (буферы ставит train_nn) + относительно ленты; последний слой — нули
            self.register_buffer("ext_mu", torch.zeros(n_ext))
            self.register_buffer("ext_sd", torch.ones(n_ext))
            self.ext = nn.Sequential(nn.Linear(3 * n_ext, dim), nn.GELU(), nn.Linear(dim, dim))
            nn.init.zeros_(self.ext[-1].weight)
            nn.init.zeros_(self.ext[-1].bias)
        if feed_rel:  # «кандидат относительно соседей по ленте»: z-оценка и отставание от лучшего, по каждому признаку
            n_base = len(F_COLS) + 4 + (len(COVIS_NN) if covis else 0) + (n_tab if tab else 0)
            self.rel = nn.Sequential(nn.Linear(2 * n_base, dim), nn.GELU(), nn.Linear(dim, dim))
        self.h_type = nn.Embedding(N_TYPES, dim)
        self.h_src = nn.Embedding(N_SOURCES, dim)
        if self.prep["stream_pos"]:  # позиция внутри потока: [просмотры | действия]
            self.h_spos = nn.Embedding(2 * HIST_POS_MAX, dim)
        else:
            self.h_pos = nn.Embedding(hist_len, dim)
        if self.prep["dedup"]:
            self.h_extra = nn.Linear(H_EXTRA, dim)
        self.user_proj = nn.Linear(EMB_DIM, dim)
        self.h_norm = nn.LayerNorm(dim)
        if arch == "hv":  # сеть hivaze: энкодер истории, извлечение 16 событий, layers × (cross с косинусом → set)
            self.eu = nn.Linear(EMB_DIM, dim)  # e ⊙ e_user
            if domain:  # строки: 0 — порядок прода, 1 — случайный порядок (val / test); лента train — смесь (1 − p, p)
                self.domain = nn.Embedding(2, dim)
                nn.init.normal_(self.domain.weight, std=0.02)
            self.c_norm = nn.LayerNorm(dim)
            self.retr = HistoryRetrieval(dim, retr_slots, dropout)
            self.h_enc = HVBlock(dim, heads, dropout)
            if next_event:  # запрос «что дальше» к энкодеру истории и голова в пространство эмбеддингов объявлений
                self.ne_query = nn.Parameter(torch.randn(dim) * 0.02)
                self.ne_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, EMB_DIM))
            self.cross = nn.ModuleList(HVBlock(dim, heads, dropout, sim_bias=True) for _ in range(layers))
            self.sets = nn.ModuleList(HVBlock(dim, heads, dropout) for _ in range(layers))
            # линейный «скип» из числовых входов прямо в скор; нулевой на старте
            n_wide = (
                len(F_COLS) + 1 + 4 + (len(COVIS_NN) if covis else 0) + (n_tab * max(self.tab_ple, 1) if tab else 0)
            )
            n_wide += n_ext
            self.wide = nn.Linear(n_wide, 1)
            nn.init.zeros_(self.wide.weight)
            nn.init.zeros_(self.wide.bias)
        else:
            self.blocks = nn.ModuleList(Block(dim, heads, dropout, len(self.hist_views)) for _ in range(layers))
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1))
        if prod_head:  # «мнение прода»: та же лента, цель — ранжирование продовой выдачи (pos в train)
            self.prod_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1))
        self.last_prod = None  # скор головы прода последнего forward (если она есть)
        self.last_ne = None  # next-event лосс последнего forward на обучении (если он включён)

    def add_ft_branch(self, mu: torch.Tensor, sd: torch.Tensor) -> None:
        """Стадия дообучения на val по-hivaze: ветка признаков, которые есть только у val / test (батч «c_ftx»,
        z по val + относительно ленты -> MLP 3n -> 2d -> d, последний слой нулевой: старт ровно с исходной модели), и
        третья строка домен-эмбеддинга «дообучение на val» (копия строки случайного порядка), если домен есть."""
        dim = self.head[1].in_features
        dev = self.head[1].weight.device
        self.register_buffer("ftx_mu", mu.float().to(dev))
        self.register_buffer("ftx_sd", sd.float().to(dev))
        n = len(mu)
        self.ftx = nn.Sequential(nn.Linear(3 * n, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim)).to(dev)
        nn.init.zeros_(self.ftx[-1].weight)
        nn.init.zeros_(self.ftx[-1].bias)
        if hasattr(self, "domain") and self.domain.num_embeddings == 2:
            w = self.domain.weight.data
            self.domain = nn.Embedding(3, w.shape[1]).to(dev)
            self.domain.weight.data.copy_(torch.cat([w, w[1:2]], 0))
            self.dom_row = 2

    def forward(self, b):
        c_emb, h_emb, h_mask = b["c_emb"], b["h_emb"], b["h_mask"]
        # «ручные» сходства: с пользователем, max/mean по истории, max по свежим 20 — сильные сигналы из EDA
        sim = torch.einsum("bmd,bhd->bmh", c_emb, h_emb).masked_fill(~h_mask[:, None, :], -2.0)
        has_h = h_mask.any(1)[:, None]
        s_max = torch.where(has_h, sim.max(-1).values, torch.zeros_like(sim[..., 0]))
        cnt = h_mask.sum(1).clamp_min(1)[:, None]
        s_mean = (sim.clamp_min(-1.0) * h_mask[:, None, :]).sum(-1) / cnt
        recent = h_mask & (torch.arange(h_mask.shape[1], device=h_mask.device) < 20)
        s_r20 = sim.masked_fill(~recent[:, None, :], -2.0).max(-1).values.clamp_min(-1.0)
        s_user = torch.einsum("bmd,bd->bm", c_emb, b["user"])
        c_f = b["c_f"]
        if self.training and self.prep["f4_dropout"] > 0:
            drop = torch.rand(c_f.shape[0], 1, device=c_f.device) < self.prep["f4_dropout"]
            c_f = torch.cat([c_f[..., :3], c_f[..., 3:4].masked_fill(drop[..., None], 0.0), c_f[..., 4:]], -1)
        c_cv = b.get("c_cv")
        if c_cv is not None and self.training and self.prep["cv_dropout"] > 0:
            drop = torch.rand(c_cv.shape[:2], device=c_cv.device) < self.prep["cv_dropout"]
            c_cv = c_cv.masked_fill(drop[..., None], 0.0)
        parts = [c_f, b["c_miss"][..., None], torch.stack([s_user, s_max, s_mean, s_r20], -1)]
        if c_cv is not None:
            parts.append(c_cv)
        extra = torch.cat(parts, -1)

        x = self.item_proj(c_emb) + self.cat(b["c_cat"]) + self.c_extra(extra)
        wide_parts = [extra]
        if "c_tab" in b:
            t = b["c_tab"]
            if self.tab_ple:
                lo, hi = self.ple_edges[:, :-1], self.ple_edges[:, 1:]
                t = ((t[..., None] - lo) / (hi - lo).clamp_min(1e-6)).clamp(0.0, 1.0).flatten(-2)
            x = x + self.tab(t)
            wide_parts.append(t)
        if "c_ps" in b:
            x = x + self.ps(feed_relative(b["c_ps"][..., None], b["c_mask"]))
        if "c_pop" in b:
            p = b["c_pop"]
            x = x + self.pop(torch.cat([p, feed_relative(p, b["c_mask"])], -1))
        if "c_ext" in b:
            z = ((b["c_ext"] - self.ext_mu) / self.ext_sd).clamp(-EXTRA_CLIP, EXTRA_CLIP)
            x = x + self.ext(torch.cat([z, feed_relative(z, b["c_mask"])], -1))
            wide_parts.append(z)
        if "c_ftx" in b and hasattr(self, "ftx"):
            z = ((b["c_ftx"] - self.ftx_mu) / self.ftx_sd).clamp(-EXTRA_CLIP, EXTRA_CLIP)
            x = x + self.ftx(torch.cat([z, feed_relative(z, b["c_mask"])], -1))
        if self.feed_rel:
            base = [c_f, torch.stack([s_user, s_max, s_mean, s_r20], -1)]
            base += ([c_cv] if c_cv is not None else []) + ([b["c_tab"]] if "c_tab" in b else [])
            x = x + self.rel(feed_relative(torch.cat(base, -1), b["c_mask"]))
        pos = torch.arange(h_emb.shape[1], device=h_emb.device).clamp_max(self.hist_len - 1)
        hist = self.item_proj(h_emb) + self.cat(b["h_cat"]) + self.h_type(b["h_type"]) + self.h_src(b["h_src"])
        hist = hist + (self.h_spos(b["h_spos"]) if "h_spos" in b else self.h_pos(pos)[None])
        if "h_extra" in b:
            hist = hist + self.h_extra(b["h_extra"])
        if hasattr(self, "sid_e1"):
            x = x + self.sid(c_emb)
            hist = hist + self.sid(h_emb)
        if "c_hid" in b:
            x = x + self.ids(b["c_hid"])
            hist = hist + self.ids(b["h_hid"])
        user = self.user_proj(b["user"])[:, None, :]
        if self.arch == "hv":
            return self._forward_hv(b, x, hist, user, extra, wide_parts, s_user)
        keys, pads = [user, hist], [torch.zeros_like(h_mask[:, :1]), ~h_mask]  # токен пользователя всегда доступен
        if "t_cat" in b:
            keys.append(self.cat(b["t_cat"]) + self.t_proj(b["t_feat"]) + self.t_type)
            pads.append(~b["t_mask"])
        hist = self.h_norm(torch.cat(keys, 1))
        h_pad = torch.cat(pads, 1)
        view_pads = [self._view_pad(v, b, h_pad) for v in self.hist_views]
        c_pad = ~b["c_mask"]
        for blk in self.blocks:
            x = blk(x, c_pad, hist, h_pad, view_pads)
        # голова — в float32: в bf16 у скоров ~3 значащих цифры, и четверть кандидатов ленты получала ничьи
        with torch.autocast(device_type=x.device.type, enabled=False):
            out = self.head(x.float()).squeeze(-1)
            if hasattr(self, "prod_head"):
                self.last_prod = self.prod_head(x.float()).squeeze(-1).masked_fill(c_pad, -1e4)
        return out.masked_fill(c_pad, -1e4)

    def _forward_hv(self, b, x, hist, user, extra, wide_parts, s_user):
        """Сеть hivaze поверх наших входов: токены кандидатов x и событий hist уже собраны в forward."""
        c_emb, h_emb, h_mask, c_pad = b["c_emb"], b["h_emb"], b["h_mask"], ~b["c_mask"]
        x = self.c_norm(x + self.eu(c_emb * b["user"][:, None, :]))
        dom = 0.0
        if hasattr(self, "domain"):
            if "p_rand" in b:
                p = b["p_rand"].float()[:, None]
                dom = (torch.cat([1 - p, p], 1) @ self.domain.weight)[:, None, :]
            else:  # val / test: строка случайного порядка; после add_ft_branch — строка «дообучение на val»
                dom = self.domain.weight[getattr(self, "dom_row", 1)][None, None, :]
            x = x + dom
        ctx_in = self.h_norm(torch.cat([user, hist], 1))
        h_pad = torch.cat([torch.zeros_like(h_mask[:, :1]), ~h_mask], 1)  # токен пользователя всегда доступен
        ctx = self.h_enc(ctx_in, h_pad)
        h_has = h_mask & (h_emb.abs().sum(-1) > 0)
        self.last_ne = None
        if self.training and hasattr(self, "ne_head"):
            self.last_ne = self._next_event(b, ctx_in[:, 1:], h_has)
        with torch.autocast(device_type=x.device.type, enabled=False):
            cos = torch.einsum("bmd,bhd->bmh", c_emb.float(), h_emb.float()) * h_has[:, None, :]
        x = x + self.retr(c_emb, h_emb, h_has, b["h_type"], b["h_src"], cos, b["c_miss"] > 0)
        bias = torch.cat([s_user[..., None].float(), cos], -1)
        for cross, among in zip(self.cross, self.sets, strict=True):
            x = cross(x, h_pad, ctx, bias)
            x = among(x, c_pad)
        x = x + dom
        with torch.autocast(device_type=x.device.type, enabled=False):
            w = torch.cat(wide_parts, -1).float()
            out = self.head(x.float()).squeeze(-1) + self.wide(torch.sign(w) * torch.log1p(w.abs())).squeeze(-1)
            if hasattr(self, "prod_head"):
                self.last_prod = self.prod_head(x.float()).squeeze(-1).masked_fill(c_pad, -1e4)
        return out.masked_fill(c_pad, -1e4)

    def _ne_encode(self, b, keys: torch.Tensor, tpos: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
        """Запрос «что дальше» на позиции цели через блок энкодера истории — те же веса и нормировки, что у
        self-attention основного прохода, но только по разрешённым ключам и без токена пользователя (вектор
        пользователя посчитан на момент ленты и может «знать» про само действие)."""
        if "h_spos" in b:
            pe = self.h_spos(b["h_spos"].gather(1, tpos))
        else:
            pe = self.h_pos(tpos.clamp_max(self.hist_len - 1))
        q = self.h_norm(self.ne_query + pe)
        enc = self.h_enc
        out = q + enc.drop(enc.attn(enc.nq(q), enc.nq(keys), pad))
        return out + enc.drop(enc.ffn(enc.nf(out)))

    def _next_event(self, b, keys: torch.Tensor, h_has: torch.Tensor) -> torch.Tensor:
        """next-event лосс (непроверенная идея hivaze): по событиям старше цели предсказать действие пользователя среди
        свежих событий истории. InfoNCE по косинусу с эмбеддингом объявления-цели; негативы — события других лент
        батча (кроме копий цели). Учит энкодер истории и общие проекции событий на 460 млн событий, а не 5.5 млн
        кликов."""
        tpos, valid, pad, e, tgt = next_event_targets(b["h_emb"], b["h_mask"], h_has, b["h_type"])
        out = self._ne_encode(b, keys, tpos, pad)
        if not valid.any():
            return out.sum() * 0.0
        dev = e.device
        bsz, k_len = h_has.shape
        with torch.autocast(device_type=dev.type, enabled=False):
            p = F.normalize(self.ne_head(out.float()), dim=-1)[valid]
            t = tgt[valid]
            q_feed = torch.arange(bsz, device=dev)[:, None].expand_as(valid)[valid]
            pool_i = h_has.reshape(-1).nonzero().squeeze(1)
            if len(pool_i) > NE_POOL:
                pool_i = pool_i[torch.randperm(len(pool_i), device=dev)[:NE_POOL]]
            pool = e.reshape(-1, e.shape[-1])[pool_i]
            bad = (q_feed[:, None] == (pool_i // k_len)[None, :]) | (t @ pool.T >= NE_COPY)
            neg = (p @ pool.T / NE_TEMP).masked_fill(bad, float("-inf"))
            logits = torch.cat([(p * t).sum(-1, keepdim=True) / NE_TEMP, neg], 1)
            return (torch.logsumexp(logits, 1) - logits[:, 0]).mean()

    @staticmethod
    def _view_pad(view: str, b, h_pad: torch.Tensor) -> torch.Tensor:
        """Маска ключей для взгляда: токен пользователя доступен всегда (нет пустых строк внимания), токены
        категорий исключены, из событий истории — только нужное подмножество."""
        h_mask = b["h_mask"]
        if view == "act":
            keep = h_mask & (b["h_type"] != VIEW_TYPE)
        else:
            keep = h_mask & (torch.arange(h_mask.shape[1], device=h_mask.device) < int(view[6:]))
        pad = torch.ones_like(h_pad)
        pad[:, 0] = False
        pad[:, 1 : 1 + h_mask.shape[1]] = ~keep
        return pad

    def sid(self, e: torch.Tensor) -> torch.Tensor:
        """Эмбеддинги семантических кодов для (B, N, 128) нормированных векторов; нулевой вектор (нет эмбеддинга) -> 0."""
        with torch.no_grad(), torch.autocast(device_type=e.device.type, enabled=False):
            e = e.float()
            a1 = (e @ self.sid_c1.T).argmax(-1)
            r = e - self.sid_c1[a1]
            a2 = (r @ self.sid_c2.T - 0.5 * (self.sid_c2 * self.sid_c2).sum(1)).argmax(-1)
            ok = (e.abs().sum(-1) > 0)[..., None]
        v = self.sid_e1(a1) + self.sid_e2(a1 * len(self.sid_c2) + a2)
        return v * ok

    def ids(self, hid: torch.Tensor) -> torch.Tensor:
        """Сумма двух хеш-строк -> dim. На обучении часть объявлений теряет ID (как новые объявления в test)."""
        v = self.id_emb(hid).sum(-2)
        if self.training and self.id_dropout > 0:
            keep = torch.rand(v.shape[:-1], device=v.device) >= self.id_dropout
            v = v * keep[..., None]
        return self.id_proj(v)


def distill_loss(scores: torch.Tensor, soft: torch.Tensor, mask: torch.Tensor, temp: float = 1.0) -> torch.Tensor:
    """KL между распределениями порядка учителя и студента внутри ленты (listwise-дистилляция)."""
    t = F.softmax((soft / temp).masked_fill(~mask, -1e4), dim=1)
    logp = F.log_softmax((scores.float() / temp).masked_fill(~mask, -1e4), dim=1)
    return -(t * logp * mask).sum(1).mean()


def prod_loss(
    scores: torch.Tensor,
    pos: torch.Tensor,
    mask: torch.Tensor,
    temp: float = 10.0,
    tail: bool = False,
    clicks: torch.Tensor | None = None,
) -> torch.Tensor:
    """ListNet к ранжированию прода: цель ∝ exp(−(pos − min pos ленты) / temp) — верх выдачи прода.

    tail=True — конец выдачи: цель ∝ exp(−(max pos ленты − pos) / temp). Показы в train обрываются около клика,
    поэтому «что прод поставил бы последним» указывает на позитив и в перемешанных val/test. clicks — позитивы
    исключаются из цели (голова учит порядок прода, а не клики)."""
    if tail:
        p = pos.float().masked_fill(~mask, -1e4)
        rel = (p.max(1, keepdim=True).values - p) / temp
        m = mask if clicks is None else mask & (clicks <= 0)
        target = torch.softmax((-rel).masked_fill(~m, -1e4), 1)
        logp = torch.log_softmax(scores.float().masked_fill(~mask, -1e4), 1)
        return -(target * logp).sum(1)[m.any(1)].mean()
    p = pos.float().masked_fill(~mask, 1e4)
    rel = (p - p.min(1, keepdim=True).values) / temp
    target = torch.softmax((-rel).masked_fill(~mask, -1e4), 1)
    logp = torch.log_softmax(scores.float().masked_fill(~mask, -1e4), 1)
    return -(target * logp).sum(1).mean()


def aux_pos_loss(
    scores: torch.Tensor, pos: torch.Tensor, mask: torch.Tensor, w: torch.Tensor, temp: float = 10.0
) -> torch.Tensor:
    """Вспомогательный лосс к порядку показа (hivaze): CE к softmax(−pos / temp) по ленте, вес ленты w = 1 − p.

    Перемешанные ленты (p ≈ 1) выпадают — их позиции ничего не значат. Голова после обучения не нужна."""
    p = pos.float().masked_fill(~mask, 1e4)
    target = torch.softmax((-(p - p.min(1, keepdim=True).values) / temp).masked_fill(~mask, -1e4), 1)
    logp = torch.log_softmax(scores.float().masked_fill(~mask, -1e4), 1)
    ce = -(target * logp).sum(1)
    return (w * ce).sum() / w.sum().clamp_min(1e-6)


def listwise_loss(
    scores: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, w=None, temp: float = 1.0, bsl: float | None = None
) -> torch.Tensor:
    """Softmax CE по ленте: среднее -log p(позитив) по позитивам, затем среднее по лентам с позитивами.

    w — веса лент (None — все равны); взвешенное среднее по лентам с позитивами.
    temp — температура softmax (скоры делятся на temp).
    bsl — температура τ1 двустороннего softmax (BSL, arXiv 2312.12882): вместо среднего log p по позитивам —
    τ1 · log mean exp(log p / τ1); при τ1 → ∞ это обычное среднее, при малом τ1 вес смещается к «лёгким» позитивам
    (устойчивость к шумным позитивам). Влияет только на ленты с несколькими позитивами."""
    logp = F.log_softmax((scores.float() / temp).masked_fill(~mask, -1e4), dim=1)
    pos = target * mask
    n_pos = pos.sum(1)
    if bsl is None:
        per_feed = -(logp * pos).sum(1) / n_pos.clamp_min(1)
    else:
        lp = (logp / bsl).masked_fill(pos <= 0, -1e4)
        per_feed = -bsl * (torch.logsumexp(lp, 1) - torch.log(n_pos.clamp_min(1)))
    has = n_pos > 0
    if not has.any():
        return scores.sum() * 0
    if w is None:
        return per_feed[has].mean()
    w = w.float()[has]
    return (per_feed[has] * w).sum() / w.sum().clamp_min(1e-6)


def same_cat_mask(target: torch.Tensor, mask: torch.Tensor, c_cat: torch.Tensor) -> torch.Tensor:
    """Маска кандидатов, у которых категория совпадает с категорией хотя бы одного позитива ленты."""
    cat = c_cat.clamp(0, N_CATS - 1)
    pc = torch.zeros(cat.shape[0], N_CATS, device=cat.device)
    pc.scatter_add_(1, cat, (target * mask).float())
    return mask & (pc.gather(1, cat) > 0)


def softmax_bce_loss(scores, target, mask, bce_weight: float = 0.3):
    """Listwise softmax + поточечный BCE (калибровка «насколько вообще кликабельно» поверх порядка)."""
    bce = F.binary_cross_entropy_with_logits(scores.float()[mask], target[mask])
    return listwise_loss(scores, target, mask) + bce_weight * bce


def lambda_loss(scores: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """LambdaRank (Burges 2010; LambdaLoss, Wang et al. 2018): логистический парный лосс с весом |ΔNDCG| пары.

    NDCG — по всему списку, как на лидерборде. Пары: позитив × негатив одной ленты.
    """
    s = scores.float().masked_fill(~mask, -1e4)
    t = target * mask
    ranks = torch.empty_like(s)
    order = s.detach().argsort(dim=1, descending=True)
    ranks.scatter_(1, order, torch.arange(s.shape[1], device=s.device, dtype=s.dtype).expand_as(s))
    disc = 1.0 / torch.log2(ranks + 2.0)
    ideal = torch.sort(t, dim=1, descending=True).values
    idcg = (ideal / torch.log2(torch.arange(s.shape[1], device=s.device, dtype=s.dtype) + 2.0)).sum(1)
    has = idcg > 0
    s, t, disc, mask, idcg = s[has], t[has], disc[has], mask[has], idcg[has]
    pair = (t[:, :, None] > t[:, None, :]) & mask[:, :, None] & mask[:, None, :]
    delta = (disc[:, :, None] - disc[:, None, :]).abs() / idcg[:, None, None]
    diff = s[:, :, None] - s[:, None, :]
    loss = (F.softplus(-diff) * delta * pair).sum((1, 2))
    return loss.mean() if len(loss) else scores.sum() * 0


def feed_relative(v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """(b, m, k) -> (b, m, 2k): (v - среднее по ленте) / std и (v - максимум по ленте) / std; паддинг -> 0."""
    v = v.float()
    m = mask[..., None].float()
    cnt = m.sum(1, keepdim=True).clamp_min(1.0)
    mu = (v * m).sum(1, keepdim=True) / cnt
    sd = ((((v - mu) ** 2) * m).sum(1, keepdim=True) / cnt + 1e-6).sqrt()
    mx = v.masked_fill(~mask[..., None], -1e9).max(1, keepdim=True).values
    out = torch.cat([(v - mu) / sd, (v - mx) / sd], -1).clamp(-10.0, 10.0)
    return out * m


LOSSES = {"softmax": listwise_loss, "softmax_bce": softmax_bce_loss, "lambda": lambda_loss}


def build_model(cfg: dict) -> HistoryRanker:
    """Модель по конфигу прогона (cfg из чекпоинта или train_nn)."""
    nan_cols = (cfg.get("tab_stats") or {}).get("nan_cols", []) if get_prep(cfg.get("prep"))["nan_flags"] else []
    return HistoryRanker(
        dim=cfg["dim"],
        layers=cfg["layers"],
        dropout=cfg["dropout"],
        hist_len=cfg.get("hist_len", HIST_LEN),
        cat_tokens=cfg.get("cat_tokens", False),
        covis=bool(cfg.get("covis")),
        tab=bool(cfg.get("tab")),
        item_ids=cfg.get("item_ids", False),
        id_dropout=cfg.get("id_dropout", 0.2),
        hist_views=tuple(cfg.get("hist_views", ())),
        prep=cfg.get("prep"),
        n_tab=len(tab_features(cfg.get("tab"))) + len(nan_cols),
        tab_ple=cfg.get("tab_ple", 0),
        feed_rel=cfg.get("feed_rel", False),
        prod_head=cfg.get("prod_weight", 0) > 0 or cfg.get("aux_pos", 0) > 0,
        sid=cfg.get("sid"),
        arch=cfg.get("arch", "base"),
        retr_slots=cfg.get("retr_slots", 16),
        domain=cfg.get("domain", False),
        next_event=cfg.get("next_event", 0) > 0,
    )
