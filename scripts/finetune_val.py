"""Дообучение готовой нейросети на val (val ближе к test по времени) с маленьким learning rate.

Честная проверка — 2 фолда по лентам val: дообучаем на одной половине, оцениваем на другой
и сравниваем с исходной моделью на той же половине. С --final дообучаем на всём val и пишем test_scores_ft.parquet.

uv run python scripts/finetune_val.py --model-dir outputs/models/<nn> --epochs 2 --lr 1e-4
uv run python scripts/finetune_val.py --model-dir outputs/models/<nn> --epochs 2 --lr 1e-4 --final

--folds K — по-hivaze: K фолдов по пользователям val × --seeds S, EMA весов (--ema); каждая модель учится на K − 1
фолдах, скорит свой фолд (OOF) и весь test. Пишет val_scores_<suffix>.parquet (OOF: честная оценка дообучения на val,
ветка ft для ансамбля) и test_scores_<suffix>.parquet — среднее логитов K · S моделей.
uv run python scripts/finetune_val.py --model-dir outputs/models/<nn> --folds 5 --seeds 3 --epochs 4 --lr 5e-5 --ema 0.99 --suffix ftk
"""

import copy
from pathlib import Path

import click
import numpy as np
import polars as pl
import torch
from loguru import logger

from avito_cup.data import impression_files
from avito_cup.metrics import ndcg_per_feed
from avito_cup.models.nn_ranker import HIST_LEN, LOSSES, Collate, FeedData, FeedDataset, build_model
from avito_cup.utils import log_experiment


def build(cfg, device):
    return build_model(cfg).to(device)


def data(split, cfg):
    return FeedData(
        impression_files(split),
        split,
        cfg.get("hist_len", HIST_LEN),
        cfg.get("cat_tokens", False),
        cfg.get("covis"),
        cfg.get("tab"),
        cfg.get("tab_stats"),
        item_ids=cfg.get("item_ids", False),
        prep=cfg.get("prep"),
    )


def loader(d, ids, batch, shuffle):
    return torch.utils.data.DataLoader(
        torch.utils.data.Subset(FeedDataset(d), ids),
        batch_size=batch,
        shuffle=shuffle,
        collate_fn=Collate(d),
        num_workers=4,
    )


@torch.no_grad()
def scores(model, d, ids, device):
    model.eval()
    out = np.zeros(d.m_off[-1], dtype=np.float32)
    for b in loader(d, ids, 256, False):
        rows = b.pop("rows").numpy()
        b.pop("target", None)
        b.pop("soft", None)
        b = {k: v.to(device) for k, v in b.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            s = model(b)
        out[rows] = s.float()[b["c_mask"]].cpu().numpy()
    return out


def finetune(model, d, ids, epochs, lr, loss_fn, device, ema: float = 0.0):
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    avg = copy.deepcopy(model).eval() if ema > 0 else None
    for _ in range(epochs):
        for b in loader(d, ids, 64, True):
            b.pop("rows")
            b = {k: v.to(device) for k, v in b.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                s = model(b)
            loss = loss_fn(s, b["target"], b["c_mask"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if avg is not None:
                with torch.no_grad():
                    for pa, pm in zip(avg.parameters(), model.parameters(), strict=True):
                        pa.lerp_(pm, 1 - ema)
    if avg is not None:  # буферы (нормировки признаков) не учатся — берём как есть
        with torch.no_grad():
            for ba, bm in zip(avg.buffers(), model.buffers(), strict=True):
                ba.copy_(bm)
        return avg
    return model


def feed_ndcg(d, s, ids):
    rows = np.concatenate([np.arange(d.m_off[i], d.m_off[i + 1]) for i in ids])
    fid = np.repeat(np.arange(len(d)), np.diff(d.m_off))[rows]
    return ndcg_per_feed(fid, d.target[rows], s[rows])


def fold_ensemble(model_dir, cfg, base, val, folds, seeds, epochs, lr, ema, loss_fn, device, suffix):
    users = pl.read_parquet(impression_files("val"), columns=["feed_id", "user_id"])
    if not np.array_equal(users["feed_id"].to_numpy(), val.feed_id):
        raise ValueError("порядок лент val в parquet и в FeedData не совпадает")
    uniq, uid = np.unique(users["user_id"].to_numpy(), return_inverse=True)
    test = data("test", cfg)
    base_s = scores(base, val, np.arange(len(val)), device)
    oof = np.zeros(val.m_off[-1], dtype=np.float64)
    test_s = np.zeros(test.m_off[-1], dtype=np.float64)
    for seed in range(seeds):
        torch.manual_seed(seed)
        fold = np.random.default_rng(seed).permutation(len(uniq))[uid] % folds  # фолд пользователя
        for k in range(folds):
            tr, te = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
            m = finetune(copy.deepcopy(base), val, tr, epochs, lr, loss_fn, device, ema)
            oof += scores(m, val, te, device)
            test_s += scores(m, test, np.arange(len(test)), device)
            logger.info(f"сид {seed}, фолд {k}: {len(tr):,} лент учёбы, {len(te):,} OOF")
            del m
    oof /= seeds
    test_s /= seeds * folds
    ids = np.arange(len(val))
    before, after = feed_ndcg(val, base_s, ids), feed_ndcg(val, oof.astype(np.float32), ids)
    d = after - before
    logger.info(
        f"OOF дообучения ({folds} фолдов по пользователям × {seeds} сидов, epochs={epochs}, lr={lr}, ema={ema}): "
        f"до {before.mean():.5f}, после {after.mean():.5f}, Δ {d.mean():+.5f} ± {d.std(ddof=1) / np.sqrt(len(d)):.5f}"
    )
    fid = np.repeat(val.feed_id, np.diff(val.m_off))
    pl.DataFrame({"feed_id": fid, "item_id": val.item_id, "score": oof.astype(np.float32)}).write_parquet(
        model_dir / f"val_scores_{suffix}.parquet"
    )
    rows = {"feed_id": np.repeat(test.feed_id, np.diff(test.m_off)), "item_id": test.item_id, "score": test_s}
    pl.DataFrame(rows).with_columns(pl.col("score").cast(pl.Float32)).write_parquet(
        model_dir / f"test_scores_{suffix}.parquet"
    )
    log_experiment(
        f"{model_dir.name}_ftk{folds}x{seeds}_e{epochs}_lr{lr}",
        {"model_dir": str(model_dir), "folds": folds, "seeds": seeds, "epochs": epochs, "lr": lr, "ema": ema},
        {"oof_before": float(before.mean()), "oof_after": float(after.mean()), "delta": float(d.mean())},
        "дообучение на val по-hivaze: фолды по пользователям × сиды, test — среднее моделей",
    )
    logger.info(f"-> {model_dir / f'val_scores_{suffix}.parquet'}, {model_dir / f'test_scores_{suffix}.parquet'}")


@click.command()
@click.option("--model-dir", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--epochs", type=int, default=2)
@click.option("--lr", type=float, default=1e-4)
@click.option("--final", is_flag=True, help="Дообучить на всём val и посчитать скоры test.")
@click.option("--suffix", default="ft", help="Имена файлов --final: test_scores_<suffix>.parquet, model_<suffix>.pt.")
@click.option("--folds", type=int, default=0, help="K фолдов по пользователям × --seeds (по-hivaze); 0 — старый режим.")
@click.option("--seeds", type=int, default=3)
@click.option("--ema", type=float, default=0.0, help="EMA весов при дообучении (hivaze: 0.99); 0 — без EMA.")
def main(model_dir: Path, epochs: int, lr: float, final: bool, suffix: str, folds: int, seeds: int, ema: float):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(model_dir / "model.pt", weights_only=True)
    cfg = ckpt["cfg"]
    loss_fn = LOSSES[cfg.get("loss", "softmax")]
    base = build(cfg, device)
    base.load_state_dict(ckpt["model"])
    val = data("val", cfg)
    if folds:
        return fold_ensemble(model_dir, cfg, base, val, folds, seeds, epochs, lr, ema, loss_fn, device, suffix)
    rng = np.random.default_rng(0)
    fold = rng.permutation(len(val)) % 2
    base_s = scores(base, val, np.arange(len(val)), device)

    deltas = []
    for k in range(2):
        tr, te = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        m = finetune(copy.deepcopy(base), val, tr, epochs, lr, loss_fn, device)
        before = feed_ndcg(val, base_s, te).mean()
        after = feed_ndcg(val, scores(m, val, te, device), te).mean()
        deltas.append(after - before)
        logger.info(f"фолд {k}: до {before:.4f}, после дообучения {after:.4f} (Δ {after - before:+.4f})")
    logger.info(f"среднее Δ по фолдам val: {np.mean(deltas):+.4f} (epochs={epochs}, lr={lr})")
    log_experiment(
        f"{model_dir.name}_ftval_e{epochs}_lr{lr}",
        {"model_dir": str(model_dir), "epochs": epochs, "lr": lr},
        {"delta_cv": float(np.mean(deltas)), "deltas": [float(x) for x in deltas]},
        "дообучение на val, проверка на 2 фолдах val",
    )

    if final:
        m = finetune(copy.deepcopy(base), val, np.arange(len(val)), epochs, lr, loss_fn, device)
        test = data("test", cfg)
        s = scores(m, test, np.arange(len(test)), device)
        rows = {"feed_id": np.repeat(test.feed_id, np.diff(test.m_off)), "item_id": test.item_id, "score": s}
        pl.DataFrame(rows).write_parquet(model_dir / f"test_scores_{suffix}.parquet")
        torch.save({"model": m.state_dict(), "cfg": cfg}, model_dir / f"model_{suffix}.pt")
        logger.info(f"дообученная на всём val модель -> {model_dir / f'test_scores_{suffix}.parquet'}")


if __name__ == "__main__":
    main()
