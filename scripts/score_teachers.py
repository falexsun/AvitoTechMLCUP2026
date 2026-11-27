"""Скоры учителей на train для дистилляции ансамбля (как у hivaze: softmax среднего логитов учителей).

Каждая модель-учитель (папка с model.pt, обучена только на train) считает логиты кандидатов всех лент train
(те же 512 файлов и тот же порядок, что у ученика). Среднее логитов пишется в outputs/teachers/<name>_train.npy
рядом с порядком лент (<name>_train_feeds.npy) — train_nn.py --kd-train проверяет совпадение порядка.
Логиты отдельных учителей — в outputs/teachers/<name>/<папка>.npy (float16).

--val-only — только NDCG среднего учителей на val по их val_scores.parquet (без GPU).
uv run python scripts/score_teachers.py --name nn10 --teachers dir1,dir2,...
"""

import json
from pathlib import Path

import click
import numpy as np
import polars as pl
import torch
from loguru import logger
from train_nn import pick, predict  # noqa: E402

from avito_cup.data import impression_files
from avito_cup.metrics import ndcg
from avito_cup.models.nn_ranker import HIST_LEN, FeedData, build_model
from avito_cup.paths import MODELS_DIR


def train_ndcg(data: FeedData, s: np.ndarray, n: int = 200_000) -> float:
    """NDCG на первых n лентах train (вся выборка — сотни миллионов строк)."""
    e = data.m_off[min(n, len(data))]
    return ndcg(np.repeat(data.feed_id[:n], np.diff(data.m_off[: n + 1])), data.target[:e], s[:e])


def val_ensemble(dirs: list[Path], w: np.ndarray) -> None:
    keys = None
    acc, z_acc = None, None
    for d, wi in zip(dirs, w, strict=True):
        v = pl.read_parquet(d / "val_scores.parquet").sort("feed_id", "item_id")
        if keys is None:
            keys = v.select("feed_id", "item_id")
            acc, z_acc = np.zeros(len(v)), np.zeros(len(v))
        elif not keys.equals(v.select("feed_id", "item_id")):
            raise ValueError(f"{d.name}: другой набор кандидатов val")
        s = v["score"].to_numpy().astype(np.float64)
        acc += wi * s
        z = v.select(((pl.col("score") - pl.col("score").mean().over("feed_id"))
                      / (pl.col("score").std().over("feed_id") + 1e-6)).fill_nan(0))["score"].to_numpy()  # fmt: skip
        z_acc += wi * z
    tgt = (
        pl.read_parquet(impression_files("val"), columns=["feed_id", "item_id", "target"])
        .explode(["item_id", "target"])
        .select(pl.col("feed_id").cast(keys["feed_id"].dtype), pl.col("item_id").cast(keys["item_id"].dtype), "target")
    )
    t = keys.join(tgt.unique(["feed_id", "item_id"]), on=["feed_id", "item_id"], how="left")["target"].to_numpy()
    fid = keys["feed_id"].to_numpy()
    for d in dirs:
        v = pl.read_parquet(d / "val_scores.parquet").sort("feed_id", "item_id")
        logger.info(f"  {d.name}: {ndcg(fid, t, v['score'].to_numpy()):.4f}")
    logger.info(
        f"учителей {len(dirs)}: взвешенное среднее логитов {ndcg(fid, t, acc):.4f}, среднее z {ndcg(fid, t, z_acc):.4f}"
    )


@click.command()
@click.option("--name", default="nn")
@click.option("--teachers", required=True, help="Папки моделей через запятую (имена в outputs/models или пути).")
@click.option(
    "--weights", default=None, help="Веса учителей через запятую (нормируются к сумме 1); по умолчанию равные."
)
@click.option("--train-files", type=int, default=512)
@click.option("--workers", type=int, default=8)
@click.option("--val-only", is_flag=True)
@click.option(
    "--combine",
    is_flag=True,
    help="Не считать: собрать среднее из уже посчитанных outputs/teachers/<name>/<папка>.npy (порядок лент — из parquet).",
)
def main(name: str, teachers: str, weights: str | None, train_files: int, workers: int, val_only: bool, combine: bool):
    dirs = [Path(t) if Path(t).exists() else MODELS_DIR / t for t in teachers.split(",")]
    w = np.array([float(x) for x in weights.split(",")]) if weights else np.ones(len(dirs))
    w = w / w.sum()
    val_ensemble(dirs, w)
    if val_only:
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = MODELS_DIR.parent / "teachers"
    (out / name).mkdir(parents=True, exist_ok=True)
    files = pick(impression_files("train"), train_files)
    if combine:  # порядок лент и кандидатов FeedData = порядок строк parquet (без сортировки)
        df = pl.read_parquet(files, columns=["feed_id", "item_id"])
        feeds, n = df["feed_id"].to_numpy(), int(df["item_id"].list.len().sum())
        acc = np.zeros(n, dtype=np.float64)
        for d, wi in zip(dirs, w, strict=True):
            s = np.load(out / name / f"{d.name}.npy")
            if len(s) != n:
                raise ValueError(f"{d.name}: {len(s):,} скоров, а кандидатов {n:,}")
            acc += wi * s.astype(np.float64)
        np.save(out / f"{name}_train.npy", acc.astype(np.float32))
        np.save(out / f"{name}_train_feeds.npy", feeds)
        logger.info(
            f"собрано {len(dirs)} учителей: {n:,} кандидатов, {len(feeds):,} лент -> {out / f'{name}_train.npy'}"
        )
        return
    data, data_key, acc = None, None, None
    for d, wi in zip(dirs, w, strict=True):
        ckpt = torch.load(d / "model.pt", weights_only=True, map_location=device)
        c = ckpt["cfg"]
        args = (c.get("hist_len", HIST_LEN), c.get("cat_tokens", False), c.get("covis"), c.get("tab"),
                c.get("tab_stats"), c.get("item_ids", False), c.get("prep"))  # fmt: skip
        key = json.dumps(args, sort_keys=True, default=str)
        if key != data_key:  # данные train строятся заново, только если у учителя другие входы
            data = None
            data = FeedData(files, "train", *args[:6], prep=args[6])
            data_key = key
            if acc is None:
                acc, feeds = np.zeros(data.m_off[-1], dtype=np.float64), data.feed_id.copy()
            elif not np.array_equal(feeds, data.feed_id) or len(acc) != data.m_off[-1]:
                raise ValueError(f"{d.name}: другой порядок лент train")
        model = build_model(c).to(device)
        model.load_state_dict(ckpt["model"])
        s = predict(model, data, 256, workers, device)
        np.save(out / name / f"{d.name}.npy", s.astype(np.float16))
        acc += wi * s
        tr = train_ndcg(data, s)
        logger.info(f"{d.name}: train NDCG {tr:.4f}, логиты: std {s.std():.2f}, вес {wi:.3f}")
        del model
        torch.cuda.empty_cache()
    mean = acc.astype(np.float32)
    np.save(out / f"{name}_train.npy", mean)
    np.save(out / f"{name}_train_feeds.npy", feeds)
    tr = train_ndcg(data, mean)
    logger.info(f"среднее {len(dirs)} учителей: train NDCG {tr:.4f} -> {out / f'{name}_train.npy'}")


if __name__ == "__main__":
    main()
