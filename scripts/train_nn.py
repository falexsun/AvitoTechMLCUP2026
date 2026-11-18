"""Обучить нейросетевой ранкер (cross-attention на историю, listwise softmax) и оценить на val.

uv run python scripts/train_nn.py --train-files 128 --epochs 3
uv run python scripts/train_nn.py --train-files 512 --epochs 2 --predict

Лучший по val NDCG чекпоинт сохраняется в outputs/models/<run>/model.pt; val-скоры — в val_scores.parquet (для ансамбля).
"""

import time
from pathlib import Path

import click
import numpy as np
import polars as pl
import torch
from loguru import logger
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from avito_cup.data import impression_files
from avito_cup.metrics import evaluate
from avito_cup.models.nn_ranker import HIST_LEN, LOSSES, Collate, FeedData, FeedDataset, HistoryRanker, distill_loss
from avito_cup.paths import MODELS_DIR, SUBMISSIONS_DIR
from avito_cup.submission import save_submission
from avito_cup.utils import log_experiment, run_name, seed_everything


def pick(files, n):
    if not n or n >= len(files):
        return files
    return [files[i] for i in np.linspace(0, len(files) - 1, n).round().astype(int)]


def loader(data: FeedData, batch: int, workers: int, shuffle: bool):
    return torch.utils.data.DataLoader(
        FeedDataset(data),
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
def predict(model, data: FeedData, batch: int, workers: int, device) -> np.ndarray:
    model.eval()
    scores = np.zeros(data.m_off[-1], dtype=np.float32)
    for b in loader(data, batch, workers, shuffle=False):
        rows = b.pop("rows").numpy()
        b.pop("target", None)
        b = to_device(b, device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            s = model(b)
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
    hv = tuple(c.get("hist_views", ()))
    model = HistoryRanker(
        dim=c["dim"],
        layers=c["layers"],
        dropout=c["dropout"],
        hist_len=hl,
        cat_tokens=ct,
        covis=bool(cv),
        tab=bool(tb),
        item_ids=ii,
        hist_views=hv,
    ).to(device)
    model.load_state_dict(ckpt["model"])
    val = FeedData(impression_files("val"), "val", hl, ct, cv, tb, ts, item_ids=ii)
    m, s = val_metrics(model, val, 256, workers, device)
    logger.info(f"{out_dir.name}: val ndcg {m['ndcg']:.4f}")
    rows = {"feed_id": np.repeat(val.feed_id, np.diff(val.m_off)), "item_id": val.item_id, "score": s}
    pl.DataFrame(rows).write_parquet(out_dir / "val_scores.parquet")
    test = FeedData(impression_files("test"), "test", hl, ct, cv, tb, ts, item_ids=ii)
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
    "--distill", default=None, help="Скоры учителя на test (parquet): transductive-дистилляция на лентах test."
)
@click.option("--kd-weight", type=float, default=0.5)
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
    covis,
    ema,
    tab,
    distill,
    kd_weight,
    kd_every,
    init_from,
    item_ids,
    id_dropout,
    hist_views,
):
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
        init=str(init_from) if init_from else None,
        item_ids=item_ids,
        id_dropout=id_dropout,
        hist_views=list(hist_views),
    )

    t = time.time()
    all_train = impression_files("train")
    cache_set = pick(all_train, 256)  # те же файлы, что в кэше признаков v1/v2 для CatBoost
    if half == "complement":
        names = {f.name for f in cache_set}
        train_list = [f for f in all_train if f.name not in names]
    else:
        train_list = pick(all_train, train_files)
    train = FeedData(train_list, "train", hist_len, cat_tokens, covis, tab, item_ids=item_ids)
    cfg["tab_stats"] = train.tab_stats  # стандартизация табличных признаков — по train, для val/test те же
    val = FeedData(impression_files("val"), "val", hist_len, cat_tokens, covis, tab, train.tab_stats, item_ids)
    logger.info(f"данные: train {len(train):,} лент, val {len(val):,} лент, {time.time() - t:.0f} с")

    model = HistoryRanker(
        dim=dim,
        layers=layers,
        dropout=dropout,
        hist_len=hist_len,
        cat_tokens=cat_tokens,
        covis=bool(covis),
        tab=bool(tab),
        item_ids=item_ids,
        id_dropout=id_dropout,
        hist_views=hist_views,
    ).to(device)
    if init_from:  # продолжение: стартуем с сохранённых (EMA-)весов, расписание lr — заново
        model.load_state_dict(torch.load(init_from, weights_only=True)["model"])
        logger.info(f"веса загружены из {init_from}")
    ema_model = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(ema)) if ema else None
    eval_model = ema_model.module if ema_model is not None else model
    loss_fn = LOSSES[loss_name]
    n_params = sum(p.numel() for p in model.parameters())
    # таблица ID-эмбеддингов — без weight decay: иначе AdamW каждый шаг сжимал бы все 8 млн строк, даже не из батча
    groups = [
        {"params": [p for n, p in model.named_parameters() if not n.startswith("id_emb")], "weight_decay": 0.01},
        {"params": [p for n, p in model.named_parameters() if n.startswith("id_emb")], "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW([g for g in groups if g["params"]], lr=lr)
    dl = loader(train, batch, workers, shuffle=True)
    kd_iter = None
    if distill:  # ленты test с мягкими целями учителя; меток test не видим
        kd_data = FeedData(
            impression_files("test"), "test", hist_len, cat_tokens, covis, tab, train.tab_stats, item_ids
        )
        kd_data.set_soft_targets(distill)
        kd_loader = loader(kd_data, batch, 2, shuffle=True)

        def cycle():
            while True:
                yield from kd_loader

        kd_iter = cycle()
    total = epochs * len(dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=total, pct_start=0.05)
    eval_every = max(1, len(dl) // evals_per_epoch)
    logger.info(f"модель {n_params:,} параметров; {len(dl):,} шагов на эпоху, оценка каждые {eval_every}")

    best, best_scores, history, step = -1.0, None, [], 0
    for epoch in range(epochs):
        t, run_loss = time.time(), 0.0
        for i, b in enumerate(dl, 1):
            b.pop("rows")
            b = to_device(b, device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                scores = model(b)
            loss = loss_fn(scores, b["target"], b["c_mask"])
            if kd_iter is not None and i % kd_every == 0:
                kb = next(kd_iter)
                kb.pop("rows")
                kb = to_device(kb, device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    ks = model(kb)
                loss = loss + kd_weight * distill_loss(ks, kb["soft"], kb["c_mask"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if ema_model is not None:
                ema_model.update_parameters(model)
            step += 1
            run_loss += loss.item()
            if i % 200 == 0:
                logger.info(f"эпоха {epoch + 1} шаг {i}/{len(dl)} loss {run_loss / 200:.4f} ({time.time() - t:.0f} с)")
                run_loss = 0.0
            if i % eval_every == 0 or i == len(dl):
                m, s = val_metrics(eval_model, val, 256, workers, device)
                history.append({"epoch": epoch + 1, "step": step, **m})
                logger.info(f"val: эпоха {epoch + 1} шаг {i}: ndcg {m['ndcg']:.4f} (лучший {max(best, m['ndcg']):.4f})")
                if m["ndcg"] > best:
                    best, best_scores = m["ndcg"], s
                    torch.save({"model": eval_model.state_dict(), "cfg": cfg}, out_dir / "model.pt")

    pl.DataFrame(
        {"feed_id": np.repeat(val.feed_id, np.diff(val.m_off)), "item_id": val.item_id, "score": best_scores}
    ).write_parquet(out_dir / "val_scores.parquet")
    metrics = {"ndcg": best, "params": n_params, "history": history}
    log_experiment(run, cfg, metrics, notes)
    logger.info(f"лучший val NDCG {best:.4f}")

    if do_predict:
        model.load_state_dict(torch.load(out_dir / "model.pt", weights_only=True)["model"])
        del train
        test = FeedData(impression_files("test"), "test", hist_len, cat_tokens, covis, tab, cfg["tab_stats"], item_ids)
        s = predict(model, test, 256, workers, device)
        sub = pl.DataFrame(
            {"feed_id": np.repeat(test.feed_id, np.diff(test.m_off)), "item_id": test.item_id, "score": s}
        )
        sub.write_parquet(out_dir / "test_scores.parquet")
        path = save_submission(sub, SUBMISSIONS_DIR / f"{run}.parquet")
        logger.info(f"submission -> {path}")

    if score_train:
        model.load_state_dict(torch.load(out_dir / "model.pt", weights_only=True)["model"])
        parts = []
        for i in range(0, len(cache_set), 64):
            part = FeedData(
                cache_set[i : i + 64], "train", hist_len, cat_tokens, covis, tab, cfg["tab_stats"], item_ids
            )
            s = predict(model, part, 256, workers, device)
            rows = {"feed_id": np.repeat(part.feed_id, np.diff(part.m_off)), "item_id": part.item_id, "score": s}
            parts.append(pl.DataFrame(rows))
            logger.info(f"скоры train: {min(i + 64, len(cache_set))}/{len(cache_set)} файлов")
        pl.concat(parts).write_parquet(out_dir / "train_scores.parquet")


if __name__ == "__main__":
    main()
