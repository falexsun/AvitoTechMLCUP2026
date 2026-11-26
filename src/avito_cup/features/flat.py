"""Плоский кэш лент: массивы numpy по всем лентам сплита, без списков polars.

Нужен признакам, которые смотрят на ленты целиком через все сплиты (счётчики по историям, co-visitation): так их
считают ядра numba за один проход. Порядок лент — как в `impression_files(split)` и внутри файлов.

На ленту: feed_id, user_id, timestamp, file (номер parquet-файла), n_cand, n_hist.
Плоские: cand_item (кандидаты подряд), hist_item, hist_type (история подряд, от новых событий к старым).

CACHE_DIR/flat/<split>/*.npy; собирается один раз, дальше читается через memmap.
"""

from pathlib import Path

import numpy as np
import polars as pl
from loguru import logger

from avito_cup.data import impression_files
from avito_cup.paths import CACHE_DIR

FEED_ARRAYS = ("feed_id", "user_id", "timestamp", "file", "n_cand", "n_hist")
FLAT_ARRAYS = ("cand_item", "hist_item", "hist_type")
FLAT_DIR = CACHE_DIR / "flat"


def offsets(lengths: np.ndarray) -> np.ndarray:
    """Начала отрезков по длинам: [0, l0, l0 + l1, ...] без последнего."""
    out = np.zeros(len(lengths), np.int64)
    np.cumsum(lengths[:-1], out=out[1:])
    return out


def _read_file(path: Path, i: int) -> dict[str, np.ndarray]:
    d = pl.read_parquet(
        path, columns=["feed_id", "user_id", "timestamp", "item_id", "history__item_id", "history__event_type"]
    )
    return {
        "feed_id": d["feed_id"].to_numpy().astype(np.int32),
        "user_id": d["user_id"].to_numpy().astype(np.int32),
        "timestamp": d["timestamp"].to_numpy().astype(np.int32),
        "file": np.full(len(d), i, np.int16),
        "n_cand": d["item_id"].list.len().to_numpy().astype(np.int32),
        "n_hist": d["history__item_id"].list.len().fill_null(0).to_numpy().astype(np.int32),
        "cand_item": d["item_id"].explode().drop_nulls().to_numpy().astype(np.int32),
        "hist_item": d["history__item_id"].explode().drop_nulls().to_numpy().astype(np.int32),
        "hist_type": d["history__event_type"].explode().drop_nulls().to_numpy().astype(np.int8),
    }


def build_flat(split: str, out_dir: Path | None = None) -> Path:
    out_dir = out_dir or FLAT_DIR / split
    if (out_dir / "_SUCCESS").exists():
        return out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    files = impression_files(split)
    parts = {k: [] for k in (*FEED_ARRAYS, *FLAT_ARRAYS)}
    for i, path in enumerate(files):
        for k, v in _read_file(path, i).items():
            parts[k].append(v)
        if (i + 1) % 64 == 0:
            logger.info(f"flat {split}: {i + 1}/{len(files)} файлов")
    for k, v in parts.items():
        arr = np.concatenate(v)
        np.save(out_dir / f"{k}.npy", arr)
        parts[k] = None
    n_cand = np.load(out_dir / "n_cand.npy")
    n_hist = np.load(out_dir / "n_hist.npy")
    assert n_cand.sum() == len(np.load(out_dir / "cand_item.npy", mmap_mode="r"))
    assert n_hist.sum() == len(np.load(out_dir / "hist_item.npy", mmap_mode="r"))
    (out_dir / "_SUCCESS").touch()
    logger.info(f"flat {split}: {len(n_cand):,} лент, {n_cand.sum():,} кандидатов, {n_hist.sum():,} событий")
    return out_dir


def load_flat(split: str, mmap: bool = True) -> dict[str, np.ndarray]:
    d = build_flat(split)
    mode = "r" if mmap else None
    return {k: np.load(d / f"{k}.npy", mmap_mode=mode) for k in (*FEED_ARRAYS, *FLAT_ARRAYS)}


def write_candidate_table(path: Path, flat: dict, values: np.ndarray, names: list[str], file_ids=None) -> dict:
    """Записать признаки кандидатов сплита (values — строки в порядке flat['cand_item']) в один parquet кусками
    по 32 файла (память — на кусок). file_ids — только эти файлы сплита. Повторы (feed_id, item_id) в ленте
    схлопываются (значения у повторов одинаковые). Возвращает доли ненулевых по колонкам."""
    import pyarrow.parquet as pq

    n_cand = np.asarray(flat["n_cand"])
    files = np.asarray(flat["file"])
    cand_off = np.r_[0, np.cumsum(n_cand)]
    wanted = np.unique(files) if file_ids is None else np.asarray(file_ids)
    writer, nz, total = None, np.zeros(len(names)), 0
    tmp = path.with_suffix(".tmp")
    for i in range(0, len(wanted), 32):
        chunk = wanted[i : i + 32]
        feeds = np.flatnonzero(np.isin(files, chunk))
        if not len(feeds):
            continue
        lens = n_cand[feeds]
        rows = np.repeat(cand_off[feeds] - np.r_[0, np.cumsum(lens)[:-1]], lens) + np.arange(lens.sum())
        df = pl.DataFrame(
            {
                "feed_id": np.repeat(np.asarray(flat["feed_id"])[feeds], n_cand[feeds]),
                "item_id": flat["cand_item"][rows],
            }
            | {n: values[rows, k] for k, n in enumerate(names)}
        ).unique(["feed_id", "item_id"], maintain_order=True)
        nz += np.array([(df[n] > 0).sum() for n in names])
        total += len(df)
        t = df.to_arrow()
        writer = writer or pq.ParquetWriter(tmp, t.schema, compression="zstd")
        writer.write_table(t)
        del df, t, rows
    writer.close()
    tmp.rename(path)
    return {n: round(float(nz[k] / total), 4) for k, n in enumerate(names)} | {"rows": total}
