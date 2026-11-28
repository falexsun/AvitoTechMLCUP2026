"""Обучить нейросетевой ранкер (cross-attention на историю, listwise softmax) и оценить на val.

uv run python scripts/train_nn.py --train-files 128 --epochs 3
uv run python scripts/train_nn.py --train-files 512 --epochs 2 --predict

Лучший по val NDCG чекпоинт сохраняется в outputs/models/<run>/model.pt; val-скоры — в val_scores.parquet (для ансамбля).
"""

import functools
import time
from pathlib import Path

import click
import numpy as np
import polars as pl
import torch
from loguru import logger
from torch import nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from avito_cup.data import impression_files
from avito_cup.metrics import evaluate, ndcg
from avito_cup.models.nn_ranker import (
    HIST_LEN,
    LOSSES,
    Collate,
    FeedData,
    FeedDataset,
    PosTower,
    _tab_rows,
    aux_pos_loss,
    build_model,
    distill_loss,
    get_prep,
    listwise_loss,
    prod_loss,
    same_cat_mask,
)
from avito_cup.paths import CACHE_DIR, MODELS_DIR, SUBMISSIONS_DIR
from avito_cup.submission import save_submission
from avito_cup.utils import log_experiment, run_name, seed_everything


def pick(files, n):
    if not n or n >= len(files):
        return files
    return [files[i] for i in np.linspace(0, len(files) - 1, n).round().astype(int)]


M_BINS = [0, 10, 20, 30, 50, 75, 100, 150, 200, 10**6]
H_BINS = [0, 1, 16, 64, 128, 256, 257]


def shape_weights(train: FeedData, val: FeedData, clip: float = 10.0) -> np.ndarray:
    """Веса лент train p_val / p_train по корзинам (длина ленты, длина истории до свёртки); среднее = 1."""

    def hist2(d):
        m = np.digitize(np.diff(d.m_off), M_BINS) - 1
        h = np.digitize(d.h_len_raw, H_BINS) - 1
        k = m * (len(H_BINS) - 1) + h
        return k, np.bincount(k, minlength=(len(M_BINS) - 1) * (len(H_BINS) - 1)) / len(k)

    k, p_tr = hist2(train)
    _, p_va = hist2(val)
    ratio = np.where(p_tr > 0, (p_va + 1e-4) / np.maximum(p_tr, 1e-12), 1.0)
    w = np.clip(ratio[k], 1 / clip, clip)
    w = (w / w.mean()).astype(np.float32)
    ess = w.sum() ** 2 / (w**2).sum() / len(w)
    logger.info(f"веса лент: min {w.min():.2f}, max {w.max():.2f}, эффективная доля выборки {ess:.2f}")
    return w


def recency_weights(train: FeedData, files, tau_days: float, floor: float) -> np.ndarray:
    """Веса лент train по давности: floor + (1 - floor) * exp(-(t_max - t) / tau); среднее = 1.

    Train — 14 дней, val начинается через 2 дня после него, test — ещё через день: свежие ленты ближе к test.
    """
    ts = pl.read_parquet(files, columns=["timestamp"])["timestamp"].to_numpy().astype(np.float64)
    if len(ts) != len(train.feed_id):
        raise ValueError("число лент timestamp не совпадает с train")
    age = (ts.max() - ts) / 86400
    w = floor + (1 - floor) * np.exp(-age / tau_days)
    w = (w / w.mean()).astype(np.float32)
    ess = w.sum() ** 2 / (w**2).sum() / len(w)
    logger.info(
        f"веса по давности (tau {tau_days} дн., floor {floor}): min {w.min():.2f}, max {w.max():.2f}, эффективная доля {ess:.2f}"
    )
    return w


def zone_feeds(data: FeedData, zone: str, hist_len: int) -> np.ndarray | None:
    """Индексы лент зоны: long — 100+ кандидатов; active — короче 100, история обрезана до hist_len (т.е. длиннее)."""
    if zone == "all":
        return None
    m, h = np.diff(data.m_off), np.diff(data.h_off)
    keep = m >= 100 if zone == "long" else (m < 100) & (h >= hist_len)
    return np.flatnonzero(keep)


def loader(data: FeedData, batch: int, workers: int, shuffle: bool, idx: np.ndarray | None = None):
    ds = FeedDataset(data)
    return torch.utils.data.DataLoader(
        ds if idx is None else torch.utils.data.Subset(ds, idx.tolist()),
        batch_size=batch,
        shuffle=shuffle,
        collate_fn=Collate(data),
        num_workers=workers,
        persistent_workers=workers > 0,
        pin_memory=True,
        prefetch_factor=4 if workers else None,
    )


def to_device(b, device):
    return {k: v.to(device, non_blocking=True) for k, v in b.items()}


@torch.no_grad()
def predict(model, data: FeedData, batch: int, workers: int, device, prod: bool = False) -> np.ndarray:
    """prod=True — скор головы прода («мнение прода») вместо основного."""
    model.eval()
    scores = np.zeros(data.m_off[-1], dtype=np.float32)
    for b in loader(data, batch, workers, shuffle=False):
        rows = b.pop("rows").numpy()
        b.pop("target", None)
        b = to_device(b, device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            s = model(b)
        if prod:
            s = model.last_prod
        scores[rows] = s.float()[b["c_mask"]].cpu().numpy()
    model.train()
    return scores


def val_metrics(model, val: FeedData, batch, workers, device):
    s = predict(model, val, batch, workers, device)
    frame = pl.DataFrame({"feed_id": np.repeat(val.feed_id, np.diff(val.m_off)), "target": val.target, "score": s})
    return evaluate(frame), s


def rescore_model(model_dir: str, workers: int) -> None:
    """Пересчитать val_scores/test_scores сохранённой модели текущим кодом (например, после фикса точности)."""
    out_dir = Path(model_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(out_dir / "model.pt", weights_only=True)
    c = ckpt["cfg"]
    hl, ct, cv = c.get("hist_len", HIST_LEN), c.get("cat_tokens", False), c.get("covis")
    tb, ts, ii = c.get("tab"), c.get("tab_stats"), c.get("item_ids", False)
    pp = c.get("prep")
    model = build_model(c).to(device)
    model.load_state_dict(ckpt["model"])
    val = FeedData(impression_files("val"), "val", hl, ct, cv, tb, ts, item_ids=ii, prep=pp)
    m, s = val_metrics(model, val, 256, workers, device)
    logger.info(f"{out_dir.name}: val ndcg {m['ndcg']:.4f}")
    rows = {"feed_id": np.repeat(val.feed_id, np.diff(val.m_off)), "item_id": val.item_id, "score": s}
    pl.DataFrame(rows).write_parquet(out_dir / "val_scores.parquet")
    test = FeedData(impression_files("test"), "test", hl, ct, cv, tb, ts, item_ids=ii, prep=pp)
    s = predict(model, test, 256, workers, device)
    rows = {"feed_id": np.repeat(test.feed_id, np.diff(test.m_off)), "item_id": test.item_id, "score": s}
    pl.DataFrame(rows).write_parquet(out_dir / "test_scores.parquet")
    log_experiment(
        f"{out_dir.name}_rescore", {"model_dir": str(out_dir), **c}, m, "пересчёт скоров с головой в float32"
    )


@click.command()
@click.option("--name", default="nn_history")
@click.option("--train-files", type=int, default=128)
@click.option("--epochs", type=int, default=3)
@click.option("--batch", type=int, default=128)
@click.option("--lr", type=float, default=1e-3)
@click.option("--dim", type=int, default=128)
@click.option("--layers", type=int, default=2)
@click.option("--dropout", type=float, default=0.1)
@click.option("--workers", type=int, default=8)
@click.option("--evals-per-epoch", type=int, default=4)
@click.option("--seed", type=int, default=42)
@click.option("--predict", "do_predict", is_flag=True)
@click.option("--notes", default="")
@click.option(
    "--rescore", type=click.Path(exists=True), default=None, help="Папка модели: только пересчитать скоры val/test."
)
@click.option("--hist-len", type=int, default=HIST_LEN)
@click.option("--loss", "loss_name", type=click.Choice(list(LOSSES)), default="softmax")
@click.option("--cat-tokens", is_flag=True, help="Добавить токены-агрегаты по категориям всей истории.")
@click.option("--covis", default=None, help="Таблица co-visitation на вход кандидатам, например covis/w5_q64.")
@click.option(
    "--ema", type=float, default=0.0, help="Затухание EMA весов (0 — выкл.); оценка и чекпоинт — по EMA-модели."
)
@click.option("--tab", default=None, help="Гибрид: табличные признаки кандидатов из кэша CatBoost, например v1.")
@click.option(
    "--distill", default=None, help="Скоры учителя (parquet): transductive-дистилляция на лентах --distill-split."
)
@click.option(
    "--distill-split",
    type=click.Choice(["test", "val"]),
    default="test",
    help="Чьи ленты (без меток) дистиллировать. val — проверка эффекта: учимся на половине val, мерим на обеих.",
)
@click.option(
    "--distill-half",
    type=click.Choice(["all", "a", "b"]),
    default="all",
    help="Только ленты с чётным (a) или нечётным (b) feed_id — для проверки на val по половинам.",
)
@click.option("--kd-weight", type=float, default=0.5)
@click.option(
    "--kd-train",
    default=None,
    help="Средние логиты учителей на лентах train (score_teachers.py, .npy): лосс (1 − a) · клики + a · KL к учителю.",
)
@click.option("--kd-train-weight", type=float, default=0.5, help="a для --kd-train (у hivaze 0.5).")
@click.option("--kd-train-temp", type=float, default=1.0, help="Температура softmax учителя и ученика для --kd-train.")
@click.option("--kd-every", type=int, default=4, help="Шаг дистилляции раз в N шагов обучения.")
@click.option(
    "--half",
    type=click.Choice(["none", "complement"]),
    default="none",
    help="complement — учиться на 256 файлах train, НЕ входящих в кэш признаков (для stacking в CatBoost).",
)
@click.option(
    "--init",
    "init_from",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Продолжить обучение с весов model.pt другого прогона (архитектура должна совпадать).",
)
@click.option("--item-ids", is_flag=True, help="Обучаемые ID-эмбеддинги объявлений (хеширование item_id).")
@click.option("--id-dropout", type=float, default=0.2, help="Доля объявлений без ID на обучении.")
@click.option("--hist-views", default="", help="Доп. взгляды на историю через запятую: act, recent32, ...")
@click.option("--hist-dedup", is_flag=True, help="Свёртка истории по item_id (маска типов, число событий).")
@click.option("--stream-pos", is_flag=True, help="Позиция события внутри потока просмотров / действий.")
@click.option("--clean-codes", is_flag=True, help="Коды, которые есть только в train, -> 0.")
@click.option("--tab-transform", type=click.Choice(["std", "rankgauss"]), default="std")
@click.option("--nan-flags", is_flag=True, help="Флаги пропусков табличных признаков.")
@click.option("--f4-dropout", type=float, default=0.0, help="Доля лент train с обнулённым f4.")
@click.option(
    "--feed-weights",
    type=click.Choice(["none", "val_mh", "recency"]),
    default="none",
    help="val_mh — веса лент train p_val/p_train по корзинам (длина ленты, длина истории); recency — по давности.",
)
@click.option(
    "--cat-loss", type=float, default=0.0, help="Вес второго softmax только по кандидатам категории позитива."
)
@click.option("--recency-tau", type=float, default=5.0, help="Масштаб затухания весов по давности, дней.")
@click.option("--recency-floor", type=float, default=0.1, help="Минимальная доля веса самых старых лент.")
@click.option("--pt-scores", default=None, help="Скор предобученной модели на вход кандидатам, например pt/<run>.")
@click.option("--pop", default=None, help="Популярность у других пользователей периода на вход, например pop/v1.")
@click.option(
    "--extra", default=None, help="Таблицы признаков кандидата CACHE_DIR/<имя>/<сплит>.parquet через запятую."
)
@click.option(
    "--optim",
    type=click.Choice(["adamw", "muon"]),
    default="adamw",
    help="muon — Muon на скрытых матрицах (Linear / attention, кроме эмбеддингов и выхода), AdamW на остальном.",
)
@click.option(
    "--sched",
    "sched_name",
    type=click.Choice(["onecycle", "wsd"]),
    default="onecycle",
    help="wsd — разогрев 500 шагов, постоянный lr, на последних 20% спад до 0.03 · lr (форма sqrt).",
)
@click.option("--save-epochs", default="", help="Сохранить чекпоинт в конце этих эпох, через запятую (model_e<N>.pt).")
@click.option(
    "--arch",
    type=click.Choice(["base", "hv"]),
    default="base",
    help="hv — сеть hivaze: энкодер истории, gated attention с косинусом в логитах, извлечение 16 событий, cross → set.",
)
@click.option("--retr-slots", type=int, default=16, help="arch hv: сколько ближайших событий истории извлекать.")
@click.option("--domain", is_flag=True, help="arch hv: домен-эмбеддинг (прод / случайный порядок) по p ленты.")
@click.option(
    "--aux-pos",
    type=float,
    default=0.0,
    help="Вес вспомогательного лосса к порядку показа (hivaze: 0.5), вес ленты 1 − p; в спаде lr падает до 0.2 ×.",
)
@click.option("--aux-temp", type=float, default=10.0)
@click.option(
    "--shuf-pool", type=float, default=0.0, help="Доля шагов на последних 20% из пула перемешанных лент (hivaze: 0.02)."
)
@click.option(
    "--next-event",
    type=float,
    default=0.0,
    help="arch hv: вес next-event лосса на энкодер истории — действие среди 32 свежих событий по более старым "
    "(InfoNCE, негативы — события других лент батча).",
)
@click.option("--explore", default=None, help="p лент train; по умолчанию CACHE_DIR/exploration/train.parquet.")
@click.option("--tab-ple", type=int, default=0, help="Кусочно-линейное кодирование табличных признаков: число корзин.")
@click.option("--feed-rel", is_flag=True, help="Признаки кандидата относительно соседей по ленте (z и отставание).")
@click.option(
    "--zone",
    type=click.Choice(["all", "long", "active"]),
    default="all",
    help="Эксперт зоны: учиться только на лентах зоны, лучший шаг — по val этой зоны (обычно вместе с --init).",
)
@click.option(
    "--pos-tower",
    type=float,
    default=None,
    help="Башня позиции прода на обучении (логит pos + до конца ленты); значение — доля лент без башни.",
)
@click.option(
    "--pos-tower-mode",
    type=click.Choice(["both", "end"]),
    default="both",
    help="end — только расстояние до конца ленты (без позиции прода).",
)
@click.option("--prod-weight", type=float, default=0.0, help="Вес второй головы: ранжирование прода (pos в train).")
@click.option("--prod-temp", type=float, default=10.0, help="Температура цели головы прода (в позициях).")
@click.option(
    "--prod-tail", is_flag=True, help="Голова прода учит конец выдачи (что прод поставил бы последним), без позитивов."
)
@click.option(
    "--prod-decay",
    type=float,
    default=None,
    help="Вес головы прода линейно убывает до 0 к этой доле обучения (0.5 — к середине); по умолчанию постоянный.",
)
@click.option(
    "--sid", default=None, help="Семантические ID объявлений: кодбуки CACHE_DIR/<имя>.pt (scripts/build_sid.py)."
)
@click.option("--loss-temp", type=float, default=1.0, help="Температура listwise softmax (только --loss softmax).")
@click.option("--bsl", type=float, default=None, help="τ1 двустороннего softmax (BSL) по позитивам ленты.")
@click.option(
    "--cv-dropout", type=float, default=0.0, help="Доля кандидатов train с обнулённой co-visitation («холодные»)."
)
@click.option(
    "--mix-val",
    type=float,
    default=0.0,
    help="Подмешать ленты val с метками в обучение: столько проходов по ним за эпоху (0 — выкл.).",
)
@click.option(
    "--mix-val-half",
    type=click.Choice(["all", "a"]),
    default="all",
    help="a — только чётные feed_id, лучший шаг и NDCG — по половине B; all — весь val (финал), сохраняется последний шаг.",
)
@click.option("--score-train", is_flag=True, help="Посчитать скоры на 256 файлах кэша train (train_scores.parquet).")
def main(
    name,
    train_files,
    epochs,
    batch,
    lr,
    dim,
    layers,
    dropout,
    workers,
    evals_per_epoch,
    seed,
    do_predict,
    notes,
    rescore,
    hist_len,
    loss_name,
    cat_tokens,
    half,
    score_train,
    zone,
    feed_rel,
    covis,
    ema,
    tab,
    distill,
    kd_weight,
    kd_every,
    distill_split,
    distill_half,
    kd_train,
    kd_train_weight,
    kd_train_temp,
    arch,
    retr_slots,
    domain,
    aux_pos,
    aux_temp,
    shuf_pool,
    next_event,
    explore,
    init_from,
    item_ids,
    id_dropout,
    hist_views,
    hist_dedup,
    stream_pos,
    clean_codes,
    tab_transform,
    nan_flags,
    f4_dropout,
    feed_weights,
    recency_tau,
    recency_floor,
    cat_loss,
    pt_scores,
    pos_tower,
    pop,
    extra,
    pos_tower_mode,
    prod_weight,
    prod_temp,
    prod_tail,
    optim,
    sched_name,
    save_epochs,
    tab_ple,
    prod_decay,
    sid,
    loss_temp,
    bsl,
    cv_dropout,
    mix_val,
    mix_val_half,
):
    prep = get_prep(
        dict(
            dedup=hist_dedup,
            stream_pos=stream_pos,
            clean_codes=clean_codes,
            tab_transform=tab_transform,
            nan_flags=nan_flags,
            f4_dropout=f4_dropout,
            pt_scores=pt_scores,
            pop=pop,
            cv_dropout=cv_dropout,
            extra=extra,
        )
    )
    hist_views = tuple(v for v in hist_views.split(",") if v)
    if rescore:
        return rescore_model(rescore, workers)
    seed_everything(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run = run_name(name)
    out_dir = MODELS_DIR / run
    out_dir.mkdir(parents=True)
    cfg = dict(
        train_files=train_files,
        epochs=epochs,
        batch=batch,
        lr=lr,
        dim=dim,
        layers=layers,
        dropout=dropout,
        hist_len=hist_len,
        loss=loss_name,
        seed=seed,
        cat_tokens=cat_tokens,
        covis=covis,
        ema=ema,
        tab=tab,
        half=half,
        distill=distill,
        kd_weight=kd_weight,
        kd_every=kd_every,
        distill_split=distill_split,
        distill_half=distill_half,
        kd_train=kd_train,
        kd_train_weight=kd_train_weight,
        kd_train_temp=kd_train_temp,
        init=str(init_from) if init_from else None,
        zone=zone,
        feed_rel=feed_rel,
        item_ids=item_ids,
        id_dropout=id_dropout,
        hist_views=list(hist_views),
        prep=prep,
        feed_weights=feed_weights,
        recency_tau=recency_tau,
        recency_floor=recency_floor,
        cat_loss=cat_loss,
        pos_tower=pos_tower,
        pos_tower_mode=pos_tower_mode,
        prod_weight=prod_weight,
        prod_temp=prod_temp,
        prod_tail=prod_tail,
        tab_ple=tab_ple,
        arch=arch,
        retr_slots=retr_slots,
        domain=domain,
        aux_pos=aux_pos,
        aux_temp=aux_temp,
        shuf_pool=shuf_pool,
        next_event=next_event,
        optim=optim,
        sched=sched_name,
        prod_decay=prod_decay,
        mix_val=mix_val,
        mix_val_half=mix_val_half,
        loss_temp=loss_temp,
        bsl=bsl,
        sid=sid,
    )

    t = time.time()
    all_train = impression_files("train")
    cache_set = pick(all_train, 256)  # те же файлы, что в кэше признаков v1/v2 для CatBoost
    if half == "complement":
        names = {f.name for f in cache_set}
        train_list = [f for f in all_train if f.name not in names]
    else:
        train_list = pick(all_train, train_files)
    train = FeedData(train_list, "train", hist_len, cat_tokens, covis, tab, item_ids=item_ids, prep=prep)
    cfg["tab_stats"] = train.tab_stats  # стандартизация табличных признаков — по train, для val/test те же
    val = FeedData(
        impression_files("val"), "val", hist_len, cat_tokens, covis, tab, train.tab_stats, item_ids, prep=prep
    )
    logger.info(f"данные: train {len(train):,} лент, val {len(val):,} лент, {time.time() - t:.0f} с")
    if kd_train:  # мягкие цели учителей на тех же лентах train, в том же порядке
        soft = np.load(kd_train)
        feeds = np.load(kd_train.replace(".npy", "_feeds.npy"))
        if len(soft) != train.m_off[-1] or not np.array_equal(feeds, train.feed_id):
            raise ValueError(f"{kd_train}: порядок лент или кандидатов не совпадает с train")
        train.soft = soft.astype(np.float32)
        logger.info(f"дистилляция на train: {kd_train}, вес {kd_train_weight}, температура {kd_train_temp}")
    if feed_weights == "val_mh":
        train.w = shape_weights(train, val)
    elif feed_weights == "recency":
        train.w = recency_weights(train, train_list, recency_tau, recency_floor)
    tower = None
    if pos_tower is not None or prod_weight > 0 or aux_pos > 0:  # только train: у val/test позиций нет
        train.load_positions(train_list)
    if domain or aux_pos > 0 or shuf_pool > 0:
        train.load_exploration(explore or CACHE_DIR / "exploration" / "train.parquet")
        logger.info(f"p лент train: средняя {train.p_rand.mean():.3f}, p > 0.5 у {(train.p_rand > 0.5).mean():.1%}")
    if pos_tower is not None:
        tower = PosTower(pos_tower, use_pos=pos_tower_mode == "both").to(device)

    model = build_model(cfg).to(device)
    if tab_ple and train.c_tab is not None:  # границы корзин — квантили train (по 300 тыс. кандидатов)
        rows = np.sort(np.random.default_rng(0).choice(len(train.c_tab), min(300_000, len(train.c_tab)), replace=False))
        q = np.quantile(_tab_rows(train, rows), np.linspace(0, 1, tab_ple + 1), axis=0).T
        model.ple_edges.copy_(torch.as_tensor(q, dtype=torch.float32))
        logger.info(f"PLE: {q.shape[0]} признаков × {tab_ple} корзин")
    if getattr(train, "c_ext", None) is not None:  # --extra: стандартизация по train
        x = train.c_ext[
            np.random.default_rng(0).choice(len(train.c_ext), min(2_000_000, len(train.c_ext)), replace=False)
        ]
        x = x.astype(np.float32)
        model.ext_mu.copy_(torch.as_tensor(x.mean(0)))
        model.ext_sd.copy_(torch.as_tensor(x.std(0) + 1e-6))
        logger.info(f"extra: {x.shape[1]} признаков из {extra}")
    if init_from:  # продолжение: стартуем с сохранённых (EMA-)весов, расписание lr — заново
        # Совпадающие по имени и форме веса; остальные (например, вход признаков после предобучения без covis/tab)
        # остаются случайными. Для продолжения того же прогона совпадает всё.
        src, own = torch.load(init_from, weights_only=True)["model"], model.state_dict()
        same = {k: v for k, v in src.items() if k in own and own[k].shape == v.shape}
        model.load_state_dict(same, strict=False)
        skipped = sorted(k for k in own if k not in same)
        logger.info(f"веса загружены из {init_from}: {len(same)}/{len(own)} тензоров; заново: {skipped or 'нет'}")
    ema_model = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(ema)) if ema else None
    eval_model = ema_model.module if ema_model is not None else model
    loss_fn = LOSSES[loss_name]
    if loss_name == "softmax" and (loss_temp != 1.0 or bsl is not None):
        loss_fn = functools.partial(loss_fn, temp=loss_temp, bsl=bsl)
    n_params = sum(p.numel() for p in model.parameters())
    # таблица ID-эмбеддингов — без weight decay: иначе AdamW каждый шаг сжимал бы все 8 млн строк, даже не из батча
    groups = [
        {"params": [p for n, p in model.named_parameters() if not n.startswith("id_emb")], "weight_decay": 0.01},
        {"params": [p for n, p in model.named_parameters() if n.startswith("id_emb")], "weight_decay": 0.0},
    ]
    if tower is not None:
        groups.append({"params": list(tower.parameters()), "weight_decay": 0.0})
    if optim == "muon":  # Muon (Jordan 2024; как у hivaze: импульс 0.95, wd 0.02, шаг по RMS как у AdamW)
        muon_ids = set()
        for mod in model.modules():
            if isinstance(mod, nn.Linear | nn.MultiheadAttention) and mod is not model.head[-1]:
                for prm in mod.parameters(recurse=False):
                    if prm.ndim == 2 and min(prm.shape) > 1:
                        muon_ids.add(id(prm))
        for g in groups:
            g["params"] = [prm for prm in g["params"] if id(prm) not in muon_ids]
        muon_params = [prm for prm in model.parameters() if id(prm) in muon_ids]
        logger.info(f"Muon: {len(muon_params)} матриц, {sum(prm.numel() for prm in muon_params):,} параметров")
        opts = [
            torch.optim.AdamW([g for g in groups if g["params"]], lr=lr, betas=(0.9, 0.98)),
            torch.optim.Muon(muon_params, lr=lr, weight_decay=0.02, momentum=0.95, adjust_lr_fn="match_rms_adamw"),
        ]
    else:
        opts = [torch.optim.AdamW([g for g in groups if g["params"]], lr=lr)]
    train_idx = zone_feeds(train, zone, hist_len)
    val_zone = zone_feeds(val, zone, hist_len)
    if train_idx is not None:
        logger.info(f"зона {zone}: {len(train_idx):,} лент train, {len(val_zone):,} лент val")
    dl = loader(train, batch, workers, shuffle=True, idx=train_idx)
    kd_iter = None
    if distill:  # ленты test (или val) с мягкими целями учителя; их меток не используем
        kd_data = FeedData(
            impression_files(distill_split), distill_split, hist_len, cat_tokens, covis, tab, train.tab_stats, item_ids,
            prep=prep,
        )  # fmt: skip
        kd_data.target = None
        kd_data.set_soft_targets(distill)
        kd_idx = None
        if distill_half != "all":
            kd_idx = np.nonzero(kd_data.feed_id % 2 == (0 if distill_half == "a" else 1))[0]
        logger.info(f"дистилляция: {distill_split}, лент {len(kd_data) if kd_idx is None else len(kd_idx):,}")
        kd_loader = loader(kd_data, batch, 2, shuffle=True, idx=kd_idx)

        def cycle():
            while True:
                yield from kd_loader

        kd_iter = cycle()
    mix_iter, mix_every = None, 0
    if mix_val > 0:  # ленты val с метками как дополнительные данные обучения
        mix_idx = None if mix_val_half == "all" else np.nonzero(val.feed_id % 2 == 0)[0]
        mix_loader = loader(val, batch, 2, shuffle=True, idx=mix_idx)
        mix_every = max(1, round(len(dl) / (mix_val * len(mix_loader))))
        if mix_val_half == "a" and val_zone is None:
            val_zone = np.nonzero(val.feed_id % 2 == 1)[0]  # оценка — по половине B, которую модель не видит
        logger.info(f"val в обучении: {len(mix_loader)} батчей, батч val каждые {mix_every} шагов")

        def cycle_mix():
            while True:
                yield from mix_loader

        mix_iter = cycle_mix()
    total = epochs * len(dl)
    cool = int(0.8 * total)  # последние 20% шагов: спад веса aux-лосса и батчи из пула перемешанных лент
    pool_iter, pool_rng = None, np.random.default_rng(seed + 1)
    if shuf_pool > 0:
        pool_idx = np.flatnonzero((train.p_rand > 0.5) & (np.diff(train.m_off) >= 50))
        pool_loader = loader(train, batch, 2, shuffle=True, idx=pool_idx)
        logger.info(f"пул перемешанных лент: {len(pool_idx):,} лент, доля шагов {shuf_pool} после шага {cool:,}")

        def cycle_pool():
            while True:
                yield from pool_loader

        pool_iter = cycle_pool()
    if sched_name == "wsd":
        cool = int(0.8 * total)

        def wsd(i):
            if i < 500:
                return (i + 1) / 500
            if i < cool:
                return 1.0
            u = (i - cool) / max(1, total - cool)
            return 1.0 - (1.0 - 0.03) * u**0.5

        scheds = [torch.optim.lr_scheduler.LambdaLR(o, wsd) for o in opts]
    else:
        scheds = [torch.optim.lr_scheduler.OneCycleLR(o, max_lr=lr, total_steps=total, pct_start=0.05) for o in opts]
    eval_every = max(1, len(dl) // evals_per_epoch)
    logger.info(f"модель {n_params:,} параметров; {len(dl):,} шагов на эпоху, оценка каждые {eval_every}")

    best, best_scores, history, step = -1.0, None, [], 0
    for epoch in range(epochs):
        t, run_loss, run_ne = time.time(), 0.0, 0.0
        for i, b in enumerate(dl, 1):
            if pool_iter is not None and step >= cool and pool_rng.random() < shuf_pool:
                b = next(pool_iter)
            b.pop("rows")
            b = to_device(b, device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                scores = model(b)
            if tower is not None:
                scores = scores + tower(b)
            loss = loss_fn(scores, b["target"], b["c_mask"], **({"w": b["w"]} if "w" in b else {}))
            if kd_train:
                kd = distill_loss(scores, b["soft"], b["c_mask"], kd_train_temp) * kd_train_temp**2
                loss = (1 - kd_train_weight) * loss + kd_train_weight * kd
            if cat_loss > 0:
                cm = same_cat_mask(b["target"], b["c_mask"], b["c_cat"])
                loss = loss + cat_loss * listwise_loss(scores, b["target"], cm, **({"w": b["w"]} if "w" in b else {}))
            prod_w = prod_weight * (max(0.0, 1 - step / (prod_decay * total)) if prod_decay else 1.0)
            if prod_w > 0:
                loss = loss + prod_w * prod_loss(
                    model.last_prod, b["c_pos"], b["c_mask"], prod_temp, prod_tail, b["target"]
                )
            if aux_pos > 0:  # hivaze: 0.5 до спада lr, затем линейно до 0.1 к концу
                aw = aux_pos * (1.0 if step < cool else 1.0 - 0.8 * (step - cool) / max(1, total - cool))
                loss = loss + aw * aux_pos_loss(model.last_prod, b["c_pos"], b["c_mask"], 1 - b["p_rand"], aux_temp)
            if next_event > 0:
                loss = loss + next_event * model.last_ne
                run_ne += model.last_ne.item()
            if kd_iter is not None and i % kd_every == 0:
                kb = next(kd_iter)
                kb.pop("rows")
                kb = to_device(kb, device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    ks = model(kb)
                loss = loss + kd_weight * distill_loss(ks, kb["soft"], kb["c_mask"])
            if mix_iter is not None and i % mix_every == 0:
                vb = next(mix_iter)
                vb.pop("rows")
                vb = to_device(vb, device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    vs = model(vb)
                loss = loss + loss_fn(vs, vb["target"], vb["c_mask"])
            for o in opts:
                o.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            for o, sc in zip(opts, scheds, strict=True):
                o.step()
                sc.step()
            if ema_model is not None:
                ema_model.update_parameters(model)
            step += 1
            run_loss += loss.item()
            if i % 200 == 0:
                ne = f", next-event {run_ne / 200:.3f}" if next_event > 0 else ""
                logger.info(
                    f"эпоха {epoch + 1} шаг {i}/{len(dl)} loss {run_loss / 200:.4f}{ne} ({time.time() - t:.0f} с)"
                )
                run_loss, run_ne = 0.0, 0.0
            if i % eval_every == 0 or i == len(dl):
                m, s = val_metrics(eval_model, val, 256, workers, device)
                if val_zone is not None:  # выбор шага — по своей зоне; общий NDCG пишем отдельно
                    zm = np.isin(np.repeat(np.arange(len(val)), np.diff(val.m_off)), val_zone)
                    fid = np.repeat(val.feed_id, np.diff(val.m_off))
                    m = {**m, "ndcg_all": m["ndcg"], "ndcg": ndcg(fid[zm], val.target[zm], s[zm])}
                history.append({"epoch": epoch + 1, "step": step, **m})
                logger.info(f"val: эпоха {epoch + 1} шаг {i}: ndcg {m['ndcg']:.4f} (лучший {max(best, m['ndcg']):.4f})")
                if m["ndcg"] > best or (mix_val > 0 and mix_val_half == "all"):  # val в обучении — берём последний шаг
                    best, best_scores = m["ndcg"], s
                    torch.save({"model": eval_model.state_dict(), "cfg": cfg}, out_dir / "model.pt")
                if i == len(dl) and str(epoch + 1) in save_epochs.split(","):
                    # веса для оценки (EMA, если есть) + сырые веса и состояния оптимизаторов — для отдельного спада lr
                    torch.save(
                        {
                            "model": eval_model.state_dict(),
                            "raw": model.state_dict(),
                            "opts": [o.state_dict() for o in opts],
                            "cfg": cfg,
                            "epoch": epoch + 1,
                            "ndcg": m["ndcg"],
                        },
                        out_dir / f"model_e{epoch + 1}.pt",
                    )
                    logger.info(f"чекпоинт эпохи {epoch + 1}: val {m['ndcg']:.4f} -> model_e{epoch + 1}.pt")

    pl.DataFrame(
        {"feed_id": np.repeat(val.feed_id, np.diff(val.m_off)), "item_id": val.item_id, "score": best_scores}
    ).write_parquet(out_dir / "val_scores.parquet")
    metrics = {"ndcg": best, "params": n_params, "history": history}
    if prod_weight > 0:  # «мнение прода» на val — отдельный участник ансамбля
        model.load_state_dict(torch.load(out_dir / "model.pt", weights_only=True)["model"])
        sp = predict(model, val, 256, workers, device, prod=True)
        fid = np.repeat(val.feed_id, np.diff(val.m_off))
        pl.DataFrame({"feed_id": fid, "item_id": val.item_id, "score": sp}).write_parquet(
            out_dir / "val_prod_scores.parquet"
        )
        metrics["ndcg_prod"] = float(ndcg(fid, val.target, sp))
        logger.info(f"голова прода: val NDCG {metrics['ndcg_prod']:.4f}")
    if tower is not None:  # выученное смещение прода — для отчёта
        torch.save(tower.state_dict(), out_dir / "pos_tower.pt")
        pw, rw = tower.pos.weight.detach().cpu().squeeze(1), tower.rpos.weight.detach().cpu().squeeze(1)
        logger.info(f"башня: pos 0/10/100/299 {pw[[0, 10, 100, 299]].tolist()}, до конца 0..4 {rw[:5].tolist()}")
    log_experiment(run, cfg, metrics, notes)
    logger.info(f"лучший val NDCG {best:.4f}")

    if do_predict:
        model.load_state_dict(torch.load(out_dir / "model.pt", weights_only=True)["model"])
        del train
        test = FeedData(
            impression_files("test"), "test", hist_len, cat_tokens, covis, tab, cfg["tab_stats"], item_ids, prep=prep
        )
        s = predict(model, test, 256, workers, device)
        sub = pl.DataFrame(
            {"feed_id": np.repeat(test.feed_id, np.diff(test.m_off)), "item_id": test.item_id, "score": s}
        )
        sub.write_parquet(out_dir / "test_scores.parquet")
        if prod_weight > 0:
            sp = predict(model, test, 256, workers, device, prod=True)
            sub.with_columns(score=pl.Series(sp)).write_parquet(out_dir / "test_prod_scores.parquet")
        path = save_submission(sub, SUBMISSIONS_DIR / f"{run}.parquet")
        logger.info(f"submission -> {path}")

    if score_train:
        model.load_state_dict(torch.load(out_dir / "model.pt", weights_only=True)["model"])
        parts = []
        for i in range(0, len(cache_set), 64):
            part = FeedData(
                cache_set[i : i + 64], "train", hist_len, cat_tokens, covis, tab, cfg["tab_stats"], item_ids, prep=prep
            )
            s = predict(model, part, 256, workers, device)
            rows = {"feed_id": np.repeat(part.feed_id, np.diff(part.m_off)), "item_id": part.item_id, "score": s}
            parts.append(pl.DataFrame(rows))
            logger.info(f"скоры train: {min(i + 64, len(cache_set))}/{len(cache_set)} файлов")
        pl.concat(parts).write_parquet(out_dir / "train_scores.parquet")


if __name__ == "__main__":
    main()
