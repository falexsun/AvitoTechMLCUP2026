"""Шаг 4 (T4) против ансамблей на val по группам длины ленты M (< 50 / ≥ 50); вес шага 4 в ансамбле.
uv run python scripts/ens_msplit.py
"""

import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from branch_mix import zcol  # noqa: E402
from ensemble import zf  # noqa: E402

from avito_cup.data import impression_files
from avito_cup.metrics import ndcg_per_feed
from avito_cup.paths import MODELS_DIR

M = MODELS_DIR
D = {
    "S": "20261127-0924_fa_nn_hybrid_e12_kd05_cf",
    "H": "20261127-1246_fa_nn_hybrid_e12_hv",
    "T3": "20261127-1839_fa_nn_hybrid_e12_hv_kd05_cf",
    "T4": "20261128-0036_fa_nn_hybrid_e12_hv_kd05_cf_aux",
}
val = pl.read_parquet(impression_files("val"), columns=["feed_id", "item_id", "target"]).explode(["item_id", "target"])
fid, tgt = val["feed_id"].to_numpy(), val["target"].to_numpy()
base = val.select(pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32))
z = {
    k: base.join(zcol(M / d / "val_scores.parquet", "x"), on=["feed_id", "item_id"], how="left")["x"].to_numpy()
    for k, d in D.items()
}
_, cnt = np.unique(fid, return_counts=True)  # порядок лент как у ndcg_per_feed — по возрастанию feed_id
long = cnt >= 50
ref = ndcg_per_feed(fid, tgt, z["T4"])


def rep(name, x):
    n = ndcg_per_feed(fid, tgt, x)
    d = n - ref
    se = lambda m: d[m].std(ddof=1) / np.sqrt(m.sum())  # noqa: E731
    print(
        f"{name:24s} val {n.mean():.5f}  к T4 {d.mean():+.5f} ± {se(np.ones_like(long)):.5f}; "
        f"M<50 {d[~long].mean():+.5f} ± {se(~long):.5f}; M≥50 {d[long].mean():+.5f} ± {se(long):.5f}"
    )


print(f"лент {len(long):,}, M ≥ 50: {long.sum():,}")
rep("T4", z["T4"])
rep("S+H+T4", zf(fid, z["S"] + z["H"] + z["T4"]))
rep("S+H+T3+T4", zf(fid, z["S"] + z["H"] + z["T3"] + z["T4"]))
rep("S+H+T3", zf(fid, z["S"] + z["H"] + z["T3"]))
rep("T3+T4", zf(fid, z["T3"] + z["T4"]))
rep("T3", z["T3"])
rep("S+T4", zf(fid, z["S"] + z["T4"]))
rep("H+6·T4", zf(fid, z["H"] + 6 * z["T4"]))
for w in (2, 3):
    rep(f"S+H+{w}·T4", zf(fid, z["S"] + z["H"] + w * z["T4"]))
    rep(f"S+H+T3+{w}·T4", zf(fid, z["S"] + z["H"] + z["T3"] + w * z["T4"]))
