"""Пути проекта. Всё машинно-зависимое читается из .env, чтобы у каждого были свои пути."""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")


def _path(env: str, default: str) -> Path:
    value = Path(os.getenv(env, default)).expanduser()
    return value if value.is_absolute() else ROOT / value


DATA_DIR = _path("AVITO_DATA_DIR", "data/raw/competition")
CACHE_DIR = _path("AVITO_CACHE_DIR", "data/processed")
MODELS_DIR = _path("AVITO_MODELS_DIR", "outputs/models")
SUBMISSIONS_DIR = _path("AVITO_SUBMISSIONS_DIR", "outputs/submissions")
CONFIGS_DIR = ROOT / "configs"
REPORTS_DIR = ROOT / "reports"

DEVICE = os.getenv("DEVICE", "cpu")
AUTHOR = os.getenv("AUTHOR", "xx")

SPLITS = ("train", "val", "test")


def split_dir(split: str) -> Path:
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}, expected one of {SPLITS}")
    return DATA_DIR / split


def sample_submission_path() -> Path:
    return DATA_DIR / "sample_submission.parquet"
