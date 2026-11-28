"""Веса ансамбля отдельно для лент M < 50 и M ≥ 50 на val: сетка весов, честная оценка — 2-кратная CV по лентам
(веса выбираются на одной половине, оцениваются на другой), 20 случайных разбиений.
uv run python scripts/ens_mweights.py
"""

import itertools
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

D = {
    "S": "20261127-0924_fa_nn_hybrid_e12_kd05_cf",
    "H": "20261127-1246_fa_nn_hybrid_e12_hv",
    "T3": "20261127-1839_fa_nn_hybrid_e12_hv_kd05_cf",
    "T4": "20261128-0036_fa_nn_hybrid_e12_hv_kd05_cf_aux",
}
val = pl.read_parquet(impression_files("val"), columns=["feed_id", "item_id", "target"]).explode(["item_id", "target"])
fid, tgt = val["feed_id"].to_numpy(), val["target"].to_numpy()
base = val.select(pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32))
names = list(D)
Z = np.stack(
    [
        base.join(zcol(MODELS_DIR / D[k] / "val_scores.parquet", "x"), on=["feed_id", "item_id"], how="left")[
            "x"
        ].to_numpy()
        for k in names
    ]
)
_, cnt = np.unique(fid, return_counts=True)  # порядок лент как у ndcg_per_feed — по возрастанию feed_id
long = cnt >= 50
print(f"val отсортирован по ленте: {bool(np.all(np.diff(fid) >= 0))}")

grid = [w for w in itertools.product((0, 1), (0, 1), (0, 1), (0, 1, 2, 3, 4, 6)) if sum(w) > 0]
per = {w: ndcg_per_feed(fid, tgt, zf(fid, np.array(w, float) @ Z)) for w in grid}
T4 = per[(0, 0, 0, 1)]
fmt = lambda w: "+".join(f"{c}·{n}" if c > 1 else n for c, n in zip(w, names, strict=True) if c)  # noqa: E731

for g, m in (("M < 50", ~long), ("M ≥ 50", long)):
    top = sorted(grid, key=lambda w: -per[w][m].mean())[:5]
    print(
        f"{g} ({m.sum():,} лент): "
        + "; ".join(f"{fmt(w)} {per[w][m].mean():.5f}" for w in top)
        + f"; T4 {T4[m].mean():.5f}"
    )

eq3 = per[(1, 1, 0, 3)]
best_s = max(grid, key=lambda w: per[w][~long].mean())
best_l = max(grid, key=lambda w: per[w][long].mean())
split = np.where(long, per[best_l], per[best_s])
print(
    f"\nв выборке: T4 {T4.mean():.5f}; S+H+3·T4 {eq3.mean():.5f}; по группам ({fmt(best_s)} | {fmt(best_l)}) "
    f"{split.mean():.5f}"
)

rng = np.random.default_rng(0)
res = {"S+H+3·T4 (общий, CV)": [], "по группам (CV)": [], "T4": []}
for _ in range(20):
    half = rng.random(len(long)) < 0.5
    for a, b in ((half, ~half), (~half, half)):
        wg = max(grid, key=lambda w: per[w][a].mean())
        ws = max(grid, key=lambda w: per[w][a & ~long].mean())
        wl = max(grid, key=lambda w: per[w][a & long].mean())
        res["S+H+3·T4 (общий, CV)"].append(per[wg][b].mean() - T4[b].mean())
        res["по группам (CV)"].append(np.where(long, per[wl], per[ws])[b].mean() - T4[b].mean())
        res["T4"].append(0.0)
print("честно (2-кратная CV × 20, Δ к T4 на отложенной половине):")
for k, v in res.items():
    if k != "T4":
        print(f"  {k.replace('S+H+3·T4 ', 'единые веса ')}: {np.mean(v):+.5f} (разброс разбиений {np.std(v):.5f})")
