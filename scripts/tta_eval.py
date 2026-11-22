"""Усреднение предсказаний с возмущением истории (test-time augmentation, TMask / TNoise из SIGIR 2025).

Модель не переобучается: K проходов предсказания, в каждом часть событий истории закрыта маской (--mask p) и/или
к эмбеддингам истории добавлен равномерный шум (--noise a); скоры прохода — z-оценки внутри ленты, затем среднее.
Первый проход всегда без возмущения (обычный скор), его NDCG печатается для сравнения.

uv run python scripts/tta_eval.py --model-dir outputs/models/<run> --mask 0.1,0.2 --k 16
uv run python scripts/tta_eval.py --model-dir outputs/models/<run> --mask 0.2 --k 16 --save   # val и test -> tta_*.parquet
"""

import click
import numpy as np
import polars as pl
import torch
from loguru import logger

from avito_cup.data import impression_files
from avito_cup.metrics import ndcg
from avito_cup.models.nn_ranker import HIST_LEN, Collate, FeedData, FeedDataset, build_model


def zscore(s: np.ndarray, m_off: np.ndarray) -> np.ndarray:
    n = np.diff(m_off)
    seg = np.repeat(np.arange(len(n)), n)
    mean = np.add.reduceat(s, m_off[:-1]) / n
    d = s - mean[seg]
    std = np.sqrt(np.add.reduceat(d * d, m_off[:-1]) / n) + 1e-6
    return (d / std[seg]).astype(np.float32)


@torch.no_grad()
def predict(model, data: FeedData, device, mask: float, noise: float, seed: int, workers: int) -> np.ndarray:
    dl = torch.utils.data.DataLoader(
        FeedDataset(data), batch_size=256, shuffle=False, collate_fn=Collate(data), num_workers=workers,
        pin_memory=True, prefetch_factor=4 if workers else None,
    )  # fmt: skip
    g = torch.Generator(device=device).manual_seed(seed)
    out = np.zeros(data.m_off[-1], dtype=np.float32)
    for b in dl:
        rows = b.pop("rows").numpy()
        b.pop("target", None)
        b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
        if mask > 0:
            keep = torch.rand(b["h_mask"].shape, device=device, generator=g) >= mask
            b["h_mask"] = b["h_mask"] & keep
        if noise > 0:
            b["h_emb"] = b["h_emb"] + (torch.rand(b["h_emb"].shape, device=device, generator=g) * 2 - 1) * noise
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            s = model(b)
        out[rows] = s.float()[b["c_mask"]].cpu().numpy()
    return out


@click.command()
@click.option("--model-dir", required=True, type=click.Path(exists=True))
@click.option("--mask", default="0.1,0.2", help="Доли закрытых событий истории через запятую (0 — без маски).")
@click.option("--noise", type=float, default=0.0, help="Амплитуда равномерного шума к эмбеддингам истории.")
@click.option("--k", type=int, default=16, help="Проходов на настройку (первый — без возмущения).")
@click.option("--mc-dropout", is_flag=True, help="Включить dropout на возмущённых проходах (MC dropout).")
@click.option("--save", is_flag=True, help="Записать усреднённые скоры val и test (одна настройка --mask).")
@click.option("--workers", type=int, default=8)
def main(model_dir, mask, noise, k, mc_dropout, save, workers):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(f"{model_dir}/model.pt", weights_only=True)
    c = ckpt["cfg"]
    model = build_model(c).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    args = (c.get("hist_len", HIST_LEN), c.get("cat_tokens", False), c.get("covis"), c.get("tab"), c.get("tab_stats"))
    kw = dict(item_ids=c.get("item_ids", False), prep=c.get("prep"))
    masks = [float(x) for x in mask.split(",")]
    for split in ("val", "test") if save else ("val",):
        data = FeedData(impression_files(split), split, *args, **kw)
        fid = np.repeat(data.feed_id, np.diff(data.m_off))
        base = zscore(predict(model, data, device, 0.0, 0.0, 0, workers), data.m_off)
        if split == "val":
            logger.info(f"без возмущения: NDCG {ndcg(fid, data.target, base):.4f}")
        for p in masks:
            acc, done = base.copy(), 1
            for i in range(1, k):
                if mc_dropout:
                    torch.manual_seed(i)
                    model.train()
                acc += zscore(predict(model, data, device, p, noise, i, workers), data.m_off)
                model.eval()
                done += 1
                if split == "val" and done in (2, 4, 8, 16, 32):
                    logger.info(
                        f"mask {p}, noise {noise}, mc {mc_dropout}: K={done} NDCG {ndcg(fid, data.target, acc / done):.4f}"
                    )
            if save:
                path = f"{model_dir}/tta_m{p}_n{noise}_k{k}_{split}.parquet"
                pl.DataFrame({"feed_id": fid, "item_id": data.item_id, "score": acc / done}).write_parquet(path)
                logger.info(f"{split} -> {path}")


if __name__ == "__main__":
    main()
