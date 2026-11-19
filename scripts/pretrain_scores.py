"""Скор предобученной модели («следующий контакт») для всех кандидатов лент train / val / test.

uv run python scripts/pretrain_scores.py --model-dir outputs/models/<run> --out pt/<имя>
-> CACHE_DIR/pt/<имя>/{train,val,test}.parquet (feed_id, item_id, score); дальше train_nn.py --pt-scores pt/<имя>.
Заодно val.parquet годится как участник ансамбля (scripts/blend.py) и печатается его NDCG на val.

Модель видела в предобучении нулевой вектор пользователя и нулевые f1–f5 — так же подаём и здесь.
"""

import click
import numpy as np
import polars as pl
import torch
from loguru import logger

from avito_cup.data import impression_files
from avito_cup.metrics import ndcg
from avito_cup.models.nn_ranker import Collate, FeedData, FeedDataset, build_model
from avito_cup.paths import CACHE_DIR


def score(model, data: FeedData, batch: int, workers: int, device) -> np.ndarray:
    dl = torch.utils.data.DataLoader(
        FeedDataset(data), batch_size=batch, shuffle=False, collate_fn=Collate(data), num_workers=workers,
        pin_memory=True, prefetch_factor=4 if workers else None,
    )  # fmt: skip
    out = np.zeros(data.m_off[-1], dtype=np.float32)
    with torch.no_grad():
        for b in dl:
            rows = b.pop("rows").numpy()
            b.pop("target", None)
            b["user"] = torch.zeros_like(b["user"])
            b["c_f"] = torch.zeros_like(b["c_f"])
            b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                s = model(b)
            out[rows] = s.float()[b["c_mask"]].cpu().numpy()
    return out


@click.command()
@click.option("--model-dir", required=True, type=click.Path(exists=True))
@click.option("--out", required=True, help="Папка внутри CACHE_DIR, например pt/v2.")
@click.option("--chunk", type=int, default=64, help="Файлов train за раз (память).")
@click.option("--batch", type=int, default=256)
@click.option("--workers", type=int, default=8)
@click.option("--splits", default="val,test,train")
def main(model_dir, out, chunk, batch, workers, splits):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(f"{model_dir}/model.pt", weights_only=True)
    cfg = ckpt["cfg"]
    model = build_model(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    hl = cfg["hist_len"]
    out_dir = CACHE_DIR / out
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in splits.split(","):
        files = impression_files(split)
        parts = []
        for i in range(0, len(files), chunk):
            d = FeedData(files[i : i + chunk], split, hl)
            s = score(model, d, batch, workers, device)
            frame = {"feed_id": np.repeat(d.feed_id, np.diff(d.m_off)), "item_id": d.item_id, "score": s}
            if split == "val":
                logger.info(f"val: NDCG скора предобучения {ndcg(frame['feed_id'], d.target, s):.4f} (случайный ~0.29)")
            parts.append(pl.DataFrame(frame))
            logger.info(f"{split}: {min(i + chunk, len(files))}/{len(files)} файлов")
        pl.concat(parts).write_parquet(out_dir / f"{split}.parquet")
        logger.info(f"{split} -> {out_dir / f'{split}.parquet'}")


if __name__ == "__main__":
    main()
