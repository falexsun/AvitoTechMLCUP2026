"""Воспроизводит рецепт СОБСТВЕННОГО train_nn.py из model.pt, но не загружает веса в новую модель."""

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

import torch

from avito_cup.data import impression_files
from avito_cup.models.nn_ranker import get_prep

FA = "fa/v1:fa_cat_recent|fa_cat_old|fa_cat_trend|fa_missing_share"
# Имена параметров, сохранённых в cfg актуального train_nn.py.
VALUES = [
    "train_files",
    "epochs",
    "batch",
    "lr",
    "dim",
    "layers",
    "dropout",
    "hist_len",
    "loss",
    "seed",
    "covis",
    "ema",
    "tab",
    "half",
    "kd_train",
    "kd_train_weight",
    "kd_train_temp",
    "id_dropout",
    "feed_weights",
    "recency_tau",
    "recency_floor",
    "cat_loss",
    "pos_tower",
    "pos_tower_mode",
    "prod_weight",
    "prod_temp",
    "tab_ple",
    "arch",
    "retr_slots",
    "aux_pos",
    "aux_temp",
    "shuf_pool",
    "next_event",
    "optim",
    "sched",
    "prod_decay",
    "loss_temp",
    "bsl",
    "sid",
]
FLAGS = ["cat_tokens", "feed_rel", "item_ids", "prod_tail", "domain"]
PREP_VALUES = ["tab_transform", "f4_dropout", "pt_scores", "pop", "cv_dropout"]
PREP_FLAGS = ["clean_codes", "stream_pos", "nan_flags"]


def option(name):
    return "--" + name.replace("_", "-")


def make_args(cfg, features, name, workers=8, evals=4, explore=None):
    p = get_prep(cfg.get("prep"))
    args = [
        sys.executable,
        "scripts/train_nn.py",
        "--name",
        name,
        "--predict",
        "--workers",
        str(workers),
        "--evals-per-epoch",
        str(evals),
    ]
    for key in VALUES:
        value = cfg.get(key)
        if key == "train_files":
            value = 0  # весь train
        if value is not None:
            args.extend([option(key), str(value)])
    for key in FLAGS:
        if cfg.get(key):
            args.append(option(key))
    for key in PREP_VALUES:
        if p.get(key) is not None:
            args.extend([option(key), str(p[key])])
    for key in PREP_FLAGS:
        if p.get(key):
            args.append(option(key))
    if p.get("dedup"):
        args.append("--hist-dedup")
    if cfg.get("hist_views"):
        args.extend(["--hist-views", ",".join(cfg["hist_views"])])
    extra = ",".join(x for x in (p.get("extra"), features) if x)
    if extra:
        args.extend(["--extra", extra])
    if explore:
        args.extend(["--explore", explore])
    return args


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", required=True, type=Path)
    ap.add_argument("--mode", choices=["new", "control", "pair"], default="new")
    ap.add_argument("--features", default=FA)
    ap.add_argument("--name", default="fa_kd")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--evals-per-epoch", type=int, default=4)
    ap.add_argument("--explore", help="Путь из исходного рецепта, если не штатный.")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    ckpt = torch.load(a.model_dir / "model.pt", map_location="cpu", weights_only=True)
    cfg = ckpt["cfg"]
    del ckpt
    if not cfg.get("kd_train") or not cfg.get("arch"):
        ap.error("Нужен современный checkpoint собственного ранкера с --kd-train, не импорт Hivaze.")
    if (
        cfg.get("init")
        or cfg.get("mix_val", 0)
        or cfg.get("distill")
        or cfg.get("half", "none") != "none"
        or cfg.get("zone", "all") != "all"
    ):
        ap.error("Выберите исходную модель: train-only, без init, distill на val/test, mix-val, half, zone.")
    nfiles = len(impression_files("train"))
    if not nfiles:
        ap.error("Нет train данных")
    if cfg.get("train_files") and cfg["train_files"] < nfiles:
        ap.error(
            "Исходная модель училась не на всех train-файлах. Для парного сравнения выберите full-train checkpoint."
        )
    p = get_prep(cfg.get("prep"))
    if "fa/v1" in (p.get("extra") or ""):
        ap.error("FA уже есть в контрольной модели")
    teacher = Path(cfg["kd_train"])
    if not teacher.is_file() or not Path(str(teacher).replace(".npy", "_feeds.npy")).is_file():
        ap.error(f"Не найден совместимый train-учитель или его список лент: {teacher}")
    print("Рецепт взят из:", a.model_dir, "\nУчитель:", teacher, "\nИсходный seed:", cfg["seed"], flush=True)
    print("ВНИМАНИЕ: workers, evals-per-epoch, explore не сохранены в cfg: сверьте с исходной командой.", flush=True)
    variants = (
        [("control", ""), ("new", a.features)]
        if a.mode == "pair"
        else [(a.mode, a.features if a.mode == "new" else "")]
    )
    for label, feats in variants:
        cmd = make_args(cfg, feats, f"{a.name}_{label}", a.workers, a.evals_per_epoch, a.explore)
        print(shlex.join(cmd), flush=True)
        if not a.dry_run:
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA недоступна: остановка вместо обучения на CPU")
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
