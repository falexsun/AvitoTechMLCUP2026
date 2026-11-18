"""Нейросетевой ранкер: кандидаты смотрят на историю пользователя через cross-attention.

Одна лента = один элемент датасета. Лоссы: listwise softmax (по умолчанию), softmax + BCE, LambdaRank (ΔNDCG).
Эмбеддинги объявлений читаются из memmap своего сплита в collate (int8 -> float, нормировка).
История обрезается до hist_len самых свежих событий (позиция 0 — самое свежее; по умолчанию HIST_LEN).
С item_ids у кандидатов и событий истории есть обучаемые ID-эмбеддинги объявлений: два хеша item_id
в общую таблицу ID_BUCKETS × ID_DIM (объявлений ~100 млн, своя строка на каждое не помещается в GPU).
hist_views — дополнительные «взгляды» кандидата на историю в каждом блоке (своё cross-attention по подмножеству
событий): "act" — только действия (не просмотры), "recentN" — только N самых свежих событий.
"""

from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from torch import nn

from avito_cup.data import EMB_DIM, load_item_embeddings
from avito_cup.features.history import FEATURES as HIST_FEATURES
from avito_cup.features.history import RELATIVE_BASE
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
CAT_TOKENS = 16  # сколько категорий истории (самых частых) превращаем в токены-агрегаты
N_CATS = 64  # category_id < 64 во всех сплитах
N_TYPES = 16
N_SOURCES = 32
F_COLS = ["f1", "f2", "f3", "f4", "f5"]
VIEW_TYPE = 1  # event_type просмотра; остальные — действия
ID_BUCKETS = 1 << 23  # строк в таблице ID-эмбеддингов
ID_DIM = 32
_HASH_A = np.array([0x9E3779B1, 0x85EBCA77], dtype=np.uint64)  # два мультипликативных хеша
_HASH_B = np.array([0x165667B1, 0x27D4EB2F], dtype=np.uint64)


def hash_ids(item_id: np.ndarray) -> np.ndarray:
    """item_id -> (n, 2) индексы строк таблицы ID-эмбеддингов."""
    x = item_id.astype(np.uint64)[:, None]
    return (((x * _HASH_A + _HASH_B) & np.uint64(0xFFFFFFFF)) >> np.uint64(32 - 23)).astype(np.int64)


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
    ):
        cols = [
            "feed_id",
            "user_embedding",
            "item_id",
            "category_id",
            *F_COLS,
            "item_id__embedding_idx",
            "history__category_id",
            "history__event_type",
            "history__event_source",
            "history__item_id__embedding_idx",
            *(["history__item_id"] if item_ids else []),
        ]
        df = pl.read_parquet(files, columns=cols + (["target"] if split != "test" else []))
        self.cat_tokens = cat_tokens
        if cat_tokens:  # агрегаты по ВСЕЙ истории (до обрезки до hist_len)
            self._build_cat_tokens(df)
        df = df.with_columns(
            pl.col(c).list.head(hist_len)
            for c in [
                "history__category_id",
                "history__event_type",
                "history__event_source",
                "history__item_id__embedding_idx",
                *(["history__item_id"] if item_ids else []),
            ]
        )
        self.split = split  # компактные типы: на весь train (247 млн кандидатов) это ~10 ГБ вместо ~25
        self.feed_id = df["feed_id"].to_numpy()
        self.user = df["user_embedding"].list.to_array(EMB_DIM).to_numpy().astype(np.int8)
        m = df["item_id"].list.len().to_numpy()
        h = df["history__item_id__embedding_idx"].list.len().to_numpy()
        self.m_off = np.r_[0, np.cumsum(m)].astype(np.int64)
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
        self.c_tab = self._load_tab(tab, split, files) if tab else None
        self.soft = None  # мягкие цели учителя (дистилляция), см. set_soft_targets
        self.target = flat("target", np.int8) if split != "test" else None
        self.h_idx = flat("history__item_id__embedding_idx", np.int32, -1)
        self.h_cat = np.clip(flat("history__category_id", np.int16), 0, N_CATS - 1)
        self.h_type = np.clip(flat("history__event_type", np.int8), 0, N_TYPES - 1)
        self.h_src = np.clip(flat("history__event_source", np.int8), 0, N_SOURCES - 1)
        self.h_item = flat("history__item_id", np.int32) if item_ids else None

    def _load_tab(self, version: str, split: str, files) -> np.ndarray:
        """Табличные признаки кандидатов из кэша CatBoost (тот же порядок строк), стандартизованные, float16.

        Пишем сразу в заранее выделенный float16-массив по файлу: весь train во float32 занял бы ~52 ГБ, плюс копии.
        Статистики стандартизации считаются на train (по первым файлам) и передаются в val/test через tab_stats.
        """

        def read(f):
            t = pl.read_parquet(CACHE_DIR / version / split / Path(f).name, columns=["item_id", *TAB_FEATURES])
            return t["item_id"].to_numpy(), t.drop("item_id").fill_nan(None).to_numpy().astype(np.float32)

        if self.tab_stats is None:
            sample = np.concatenate([read(f)[1] for f in files[:8]])
            self.tab_stats = {"mean": np.nanmean(sample, 0).tolist(), "std": (np.nanstd(sample, 0) + 1e-6).tolist()}
            del sample
        mean = np.array(self.tab_stats["mean"], np.float32)
        std = np.array(self.tab_stats["std"], np.float32)
        out = np.empty((self.m_off[-1], len(TAB_FEATURES)), dtype=np.float16)
        off = 0
        for f in files:
            ids, x = read(f)
            n = len(ids)
            if not np.array_equal(ids, self.item_id[off : off + n]):
                raise ValueError(f"{f}: порядок кандидатов в кэше {version} не совпадает с сырыми данными")
            x -= mean
            x /= std
            np.clip(x, -5, 5, out=x)
            out[off : off + n] = np.nan_to_num(x, nan=0.0)
            off += n
        if off != len(out):
            raise ValueError(f"кэш {version}/{split}: {off:,} строк вместо {len(out):,}")
        return out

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
                {"c_tab": pad((b, mm, len(TAB_FEATURES)), d.c_tab[c_rows], c_b, c_p, np.float32)}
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
    ):
        super().__init__()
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
        if tab:  # гибрид: все табличные признаки CatBoost через небольшой MLP
            self.tab = nn.Sequential(nn.Linear(len(TAB_FEATURES), dim), nn.GELU(), nn.Linear(dim, dim))
        self.h_type = nn.Embedding(N_TYPES, dim)
        self.h_src = nn.Embedding(N_SOURCES, dim)
        self.h_pos = nn.Embedding(hist_len, dim)
        self.user_proj = nn.Linear(EMB_DIM, dim)
        self.h_norm = nn.LayerNorm(dim)
        self.blocks = nn.ModuleList(Block(dim, heads, dropout, len(self.hist_views)) for _ in range(layers))
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1))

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
        parts = [b["c_f"], b["c_miss"][..., None], torch.stack([s_user, s_max, s_mean, s_r20], -1)]
        if "c_cv" in b:
            parts.append(b["c_cv"])
        extra = torch.cat(parts, -1)

        x = self.item_proj(c_emb) + self.cat(b["c_cat"]) + self.c_extra(extra)
        if "c_tab" in b:
            x = x + self.tab(b["c_tab"])
        pos = torch.arange(h_emb.shape[1], device=h_emb.device).clamp_max(self.hist_len - 1)
        hist = self.item_proj(h_emb) + self.cat(b["h_cat"]) + self.h_type(b["h_type"]) + self.h_src(b["h_src"])
        hist = hist + self.h_pos(pos)[None]
        if "c_hid" in b:
            x = x + self.ids(b["c_hid"])
            hist = hist + self.ids(b["h_hid"])
        user = self.user_proj(b["user"])[:, None, :]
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
        return out.masked_fill(c_pad, -1e4)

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


def listwise_loss(scores: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Softmax CE по ленте: среднее -log p(позитив) по позитивам, затем среднее по лентам с позитивами."""
    logp = F.log_softmax(scores.float().masked_fill(~mask, -1e4), dim=1)
    pos = target * mask
    n_pos = pos.sum(1)
    per_feed = -(logp * pos).sum(1) / n_pos.clamp_min(1)
    has = n_pos > 0
    return per_feed[has].mean() if has.any() else scores.sum() * 0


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


LOSSES = {"softmax": listwise_loss, "softmax_bce": softmax_bce_loss, "lambda": lambda_loss}
