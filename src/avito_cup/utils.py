"""Мелочи: сиды, конфиги, имена и журнал экспериментов."""

import json
import random
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from avito_cup.paths import AUTHOR, REPORTS_DIR


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 — фиксируем и легаси-генератор
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def run_name(model: str) -> str:
    """Например: 20261115-1530_fa_catboost."""
    return f"{datetime.now():%Y%m%d-%H%M}_{AUTHOR}_{model}"


def log_experiment(name: str, config: dict, metrics: dict, notes: str = "") -> Path:
    """Дописать строку в reports/experiments.jsonl (коммитится в git — общий журнал команды)."""
    REPORTS_DIR.mkdir(exist_ok=True)
    path = REPORTS_DIR / "experiments.jsonl"
    record = {
        "name": name,
        "author": AUTHOR,
        "commit": git_commit(),
        "time": datetime.now().isoformat(timespec="seconds"),
        "metrics": metrics,
        "config": config,
        "notes": notes,
    }
    with path.open("a") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return path
