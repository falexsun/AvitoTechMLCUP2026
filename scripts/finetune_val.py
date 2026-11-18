"""Дообучение готовой нейросети на val (val ближе к test по времени) с маленьким learning rate.

Честная проверка — 2 фолда по лентам val: дообучаем на одной половине, оцениваем на другой
и сравниваем с исходной моделью на той же половине. С --final дообучаем на всём val и пишем test_scores_ft.parquet.

uv run python scripts/finetune_val.py --model-dir outputs/models/<nn> --epochs 2 --lr 1e-4
uv run python scripts/finetune_val.py --model-dir outputs/models/<nn> --epochs 2 --lr 1e-4 --final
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
from avito_cup.models.nn_ranker import HIST_LEN, LOSSES, Collate, FeedData, FeedDataset, HistoryRanker
from avito_cup.utils import log_experiment


def build(cfg, device):
    model = HistoryRanker(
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
    )
    return model.to(device)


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


def finetune(model, d, ids, epochs, lr, loss_fn, device):
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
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
    return model


def feed_ndcg(d, s, ids):
    rows = np.concatenate([np.arange(d.m_off[i], d.m_off[i + 1]) for i in ids])
    fid = np.repeat(np.arange(len(d)), np.diff(d.m_off))[rows]
    return ndcg_per_feed(fid, d.target[rows], s[rows])


@click.command()
@click.option("--model-dir", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--epochs", type=int, default=2)
@click.option("--lr", type=float, default=1e-4)
@click.option("--final", is_flag=True, help="Дообучить на всём val и посчитать скоры test.")
def main(model_dir: Path, epochs: int, lr: float, final: bool):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(model_dir / "model.pt", weights_only=True)
    cfg = ckpt["cfg"]
    loss_fn = LOSSES[cfg.get("loss", "softmax")]
    base = build(cfg, device)
    base.load_state_dict(ckpt["model"])
    val = data("val", cfg)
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
        pl.DataFrame(rows).write_parquet(model_dir / "test_scores_ft.parquet")
        torch.save({"model": m.state_dict(), "cfg": cfg}, model_dir / "model_ft.pt")
        logger.info(f"дообученная на всём val модель -> {model_dir / 'test_scores_ft.parquet'}")


if __name__ == "__main__":
    main()
