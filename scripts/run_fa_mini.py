"""Local proxy for full-training (KD) vs finetuning (FT), using the team's current ranker.
Run from repo root: uv run python scripts/run_fa_mini.py
No full train caches/checkpoints are modified; no test data read.
"""

import argparse
import copy
import csv
import gc
import json
from pathlib import Path

import build_fa_features as fa_builder
import build_features as tab_builder
import finetune_val as ft
import numpy as np
import polars as pl
import torch
import train_nn as trainer

from avito_cup.data import impression_files, load_item_embeddings
from avito_cup.metrics import ndcg_per_feed
from avito_cup.models.nn_ranker import LOSSES, Collate, FeedData, FeedDataset, build_model, load_extra
from avito_cup.paths import CACHE_DIR

CORE = "fa_cat_recent|fa_cat_old|fa_cat_trend|fa_missing_share"


def sample(split, count, seed):
    paths = impression_files(split)
    if not paths:
        raise FileNotFoundError(f"No {split} files")
    n = min(len(paths), 4, count)
    paths = [paths[i] for i in np.linspace(0, len(paths) - 1, n).round().astype(int)]
    parts = []
    for i, p in enumerate(paths):
        d = pl.read_parquet(p)
        k = count // n + (i < count % n)
        parts.append(d.sample(n=min(k, len(d)), seed=seed + i))
    out = pl.concat(parts).sort("feed_id")
    if out["feed_id"].n_unique() != len(out):
        raise ValueError(f"Duplicate feed_id in {split}")
    return out


def groups(df):
    u = df["user_id"].fill_null(0).to_numpy().astype(np.int64)
    f = df["feed_id"].to_numpy().astype(np.int64)
    return np.where(u == 0, -f - 1, u)


def prepare(a, run, cache):
    tr = sample("train", a.train_feeds, a.seed)
    va = sample("val", a.val_feeds, a.seed + 100)
    g = groups(va)
    ug = np.unique(g)
    if len(ug) < 2:
        raise ValueError("Need at least two validation user groups")
    ug = np.random.default_rng(a.seed).permutation(ug)
    mask = np.isin(g, ug[: len(ug) // 2])
    tune, hold = va.filter(pl.Series(mask)), va.filter(pl.Series(~mask))
    raw = run / "raw"
    raw.mkdir()
    paths = {k: raw / f"{k}.parquet" for k in ("train", "tune", "holdout")}
    for k, d in [("train", tr), ("tune", tune), ("holdout", hold)]:
        d.write_parquet(paths[k])
        print(k, len(d), "feeds", flush=True)
    del tr, va, tune, hold
    for split, keys in [("train", ["train"]), ("val", ["tune", "holdout"])]:
        out = CACHE_DIR / cache / "tab" / split
        out.mkdir(parents=True)
        extra = CACHE_DIR / cache / "extra"
        extra.mkdir(parents=True, exist_ok=True)
        tables = []
        for k in keys:
            print("Build v1 + FA:", k, flush=True)
            tab_builder.build_one(split, paths[k], out / paths[k].name, "v1")
            tables.append(fa_builder.one_file(paths[k], load_item_embeddings(split)))
        d = pl.concat(tables)
        if d.select("feed_id", "item_id").n_unique() != len(d):
            raise ValueError("Duplicate (feed_id,item_id); inspect raw data")
        d.write_parquet(extra / f"{split}.parquet")
    return paths


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag", default="v1")
    p.add_argument("--train-feeds", type=int, default=2000)
    p.add_argument("--val-feeds", type=int, default=2000, help="Total, about half tune and half holdout")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--ft-epochs", type=int, default=1)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--hist-len", type=int, default=64)
    p.add_argument("--seed", type=int, default=666)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--skip-ft", action="store_true")
    a = p.parse_args()
    if not a.tag.replace("_", "").replace("-", "").isalnum():
        p.error("Use a simple --tag")
    if (
        min(a.epochs, a.ft_epochs, a.batch, a.dim, a.hist_len, a.threads) < 1
        or a.train_feeds < 100
        or a.val_feeds < 100
        or a.dim % 4
    ):
        p.error("Positive sizes, at least 100 feeds per split, dim divisible by 4")
    root = Path("outputs/fa_mini") / a.tag
    cache = f"fa/mini_{a.tag}"
    if root.exists() or (CACHE_DIR / cache).exists():
        p.error("Tag already exists; choose a fresh --tag")
    if not hasattr(trainer, "build_model") or not hasattr(ft, "finetune"):
        p.error("Need the current train_nn.py and finetune_val.py from colleague")
    root.mkdir(parents=True)
    torch.set_num_threads(a.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("DEVICE:", device, "(CPU fallback may be slow)" if device.type == "cpu" else "", flush=True)
    paths = prepare(a, root, cache)
    tab = cache + "/tab"
    extra = cache + "/extra:" + CORE

    # Only replace paths in this process, never change the real dataset/configs.
    def mini_files(split):
        return {"train": [paths["train"]], "val": [paths["tune"]]}[split]

    trainer.impression_files = mini_files
    trainer.MODELS_DIR = root / "models"
    trainer.run_name = lambda name: name

    def log(name, cfg, metrics, notes):
        (trainer.MODELS_DIR / name / "mini_metrics.json").write_text(
            json.dumps({"config": cfg, "metrics": metrics, "notes": notes}, default=str, indent=2)
        )

    trainer.log_experiment = log
    original_predict = trainer.predict

    def predict(model, data, batch, workers, device, prod=False):
        return original_predict(model, data, min(batch, a.batch), 0, device, prod=prod)

    trainer.predict = predict
    # Both student variants have identical hyperparameters; only --extra changes.
    common = [
        "--train-files",
        "0",
        "--epochs",
        str(a.epochs),
        "--batch",
        str(a.batch),
        "--workers",
        "0",
        "--evals-per-epoch",
        "1",
        "--seed",
        str(a.seed),
        "--hist-len",
        str(a.hist_len),
        "--dim",
        str(a.dim),
        "--layers",
        "2",
        "--tab",
        tab,
        "--ema",
        "0.99",
        "--lr",
        "0.001",
    ]

    def fit(name, arch, additional):
        print("\n====", name, "====", flush=True)
        trainer.main.main(args=["--name", name, "--arch", arch, *common, *additional], standalone_mode=False)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    def load(name):
        ck = torch.load(trainer.MODELS_DIR / name / "model.pt", map_location="cpu", weights_only=True)
        cfg = ck["cfg"]
        m = build_model(cfg).to(device)
        m.load_state_dict(ck["model"])
        return m, cfg

    def data(cfg, key):
        split = "train" if key == "train" else "val"
        return FeedData(
            [paths[key]],
            split,
            cfg["hist_len"],
            cfg.get("cat_tokens", False),
            cfg.get("covis"),
            cfg.get("tab"),
            cfg.get("tab_stats"),
            item_ids=cfg.get("item_ids", False),
            prep=cfg.get("prep"),
        )

    def score(m, d):
        return predict(m, d, a.batch, 0, device)

    # A small local teacher trained on clicks; NOT the colleague's ensemble teacher.
    fit("teacher", "base", [])
    m, cfg = load("teacher")
    d = data(cfg, "train")
    teacher = score(m, d)
    tp = root / "teacher_train.npy"
    np.save(tp, teacher)
    np.save(root / "teacher_train_feeds.npy", d.feed_id)
    h = data(cfg, "holdout")
    teacher_h = score(m, h)
    del m, d, h, teacher
    gc.collect()
    kd = ["--kd-train", str(tp), "--kd-train-weight", "0.5", "--kd-train-temp", "1.0"]
    fit("KD0", "hv", kd)
    fit("KD1", "hv", [*kd, "--extra", extra])
    m0, cfg0 = load("KD0")
    dh = data(cfg0, "holdout")
    s0 = score(m0, dh)
    m1, cfg1 = load("KD1")
    dh1 = data(cfg1, "holdout")
    s1 = score(m1, dh1)
    if not np.array_equal(dh.feed_id, dh1.feed_id) or not np.array_equal(dh.item_id, dh1.item_id):
        raise ValueError("Holdout mismatch")
    del m1, dh1
    gc.collect()
    fid = np.repeat(dh.feed_id, np.diff(dh.m_off))
    target = dh.target
    # All prediction arrays are in the same candidate order; NDCG returns sorted feed IDs.
    fids = np.unique(fid)
    assert np.array_equal(fids, dh.feed_id)
    hold_raw = pl.read_parquet(paths["holdout"], columns=["feed_id", "user_id"]).sort("feed_id")
    assert np.array_equal(hold_raw["feed_id"].to_numpy(), fids)
    g = groups(hold_raw)

    def per(s):
        if not np.isfinite(s).all():
            raise ValueError("Non-finite score")
        return ndcg_per_feed(fid, target, s)

    def z(s):
        x = pl.DataFrame({"f": fid, "s": s})
        return x.select(
            ((pl.col("s") - pl.col("s").mean().over("f")) / (pl.col("s").std().over("f") + 1e-6))
            .fill_nan(0)
            .fill_null(0)
        )[:, 0].to_numpy()

    results = []

    def record(name, s, reference, refname):
        n = per(s)
        delta = n - per(reference)
        _, ix = np.unique(g, return_inverse=True)
        G = len(np.unique(ix))
        sums = np.bincount(ix, weights=delta - delta.mean())
        se = float(np.sqrt(G / (G - 1) * np.sum(sums * sums)) / len(delta)) if G > 1 else float("nan")
        row = dict(
            experiment=name, reference=refname, holdout_ndcg=float(n.mean()), delta=float(delta.mean()), cluster_se=se
        )
        results.append(row)
        print(row, flush=True)
        pl.DataFrame({"feed_id": fid, "item_id": dh.item_id, "score": s.astype(np.float32)}).write_parquet(
            root / f"{name}_holdout.parquet"
        )

    record("teacher", teacher_h, teacher_h, "teacher")
    record("KD0", s0, s0, "KD0")
    record("KD1", s1, s0, "KD0")
    # Local surrogate ensemble: same fixed blend weights for all candidates, no holdout tuning.
    base = z(0.5 * z(teacher_h) + 0.5 * z(s0))
    record("ENS0", base, base, "ENS0")
    record("ENS_KD1", 0.9 * base + 0.1 * z(s1), base, "ENS0")
    if not a.skip_ft:
        print("\n==== FT0 / FT1 ====", flush=True)
        dt = data(cfg0, "tune")
        ids = np.arange(len(dt))
        loss = LOSSES[cfg0.get("loss", "softmax")]
        # Reuse actual finetune() with capped batches; hv_sched=False because its
        # schedule assumes batch=64. Both proxy FT variants use identical settings.
        ft.loader = lambda d, ids, batch, shuffle: torch.utils.data.DataLoader(
            torch.utils.data.Subset(FeedDataset(d), ids.tolist()),
            batch_size=min(batch, a.batch),
            shuffle=shuffle,
            collate_fn=Collate(d),
            num_workers=0,
        )
        torch.manual_seed(a.seed)
        m = ft.finetune(copy.deepcopy(m0), dt, ids, a.ft_epochs, 5e-5, loss, device, ema=0.99, hv_sched=False)
        ft0 = score(m, dh)
        del m
        dt.c_ftx = load_extra(extra, "val", dt.feed_id, dt.m_off, dt.item_id)
        dh.c_ftx = load_extra(extra, "val", dh.feed_id, dh.m_off, dh.item_id)
        x = dt.c_ftx.astype(np.float32)
        mu = x.mean(0)
        sd = x.std(0)
        sd = np.where(sd > 1e-6, sd, 1.0).astype(np.float32)
        torch.manual_seed(a.seed)
        start = copy.deepcopy(m0)
        start.add_ft_branch(torch.from_numpy(mu), torch.from_numpy(sd))
        # Reset seed after initializing the new branch for comparable batch order.
        torch.manual_seed(a.seed)
        m = ft.finetune(start, dt, ids, a.ft_epochs, 5e-5, loss, device, ema=0.99, hv_sched=False)
        ft1 = score(m, dh)
        record("FT0", ft0, s0, "KD0")
        record("FT1", ft1, ft0, "FT0")
        record("ENS_FT0", 0.9 * base + 0.1 * z(ft0), base, "ENS0")
        record("ENS_FT1", 0.9 * base + 0.1 * z(ft1), base, "ENS0")
        record("ENS_BOTH", 0.8 * base + 0.1 * z(s1) + 0.1 * z(ft1), base, "ENS0")
    with (root / "results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    print("\nRESULT:", root / "results.csv", flush=True)
    print(
        "Proxy only: local teacher, no real ens19, smaller model/data. Select promising ideas, not a final leaderboard score.",
        flush=True,
    )


if __name__ == "__main__":
    main()
