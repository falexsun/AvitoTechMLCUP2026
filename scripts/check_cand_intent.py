"""«Намерение, которое знает прод»: состав кандидатов ленты против ожидаемого по истории.

Кандидаты val / test — топ-300 прода, перемешанный. Если в ленте категории c сильно больше, чем прод обычно даёт
пользователю с такой историей, прод знает о текущем интересе то, чего нет в истории (поиск, сессия). Это целит
в самую слабую группу — клики в категориях, которых мало в истории (треть лент, 36% потери).

Ожидание доли категории среди кандидатов по истории — линейная модель по train: E[cand_share | hist] = hist_share @ W,
W[h, c] = Σ hist_h · cand_c / Σ hist_h (по лентам train). Признаки кандидата:
  share  — доля его категории среди кандидатов ленты;
  resid  — log((share + ε) / (ожидаемая + ε)).
uv run python scripts/check_cand_intent.py --train-files 64
"""

import json
import sys
from pathlib import Path

import click
import numpy as np
import polars as pl
from loguru import logger

from avito_cup.data import impression_files
from avito_cup.metrics import ndcg_per_feed

sys.path.insert(0, str(Path(__file__).parent))
from val_testlike import blend_scores  # noqa: E402

BASE = "blend_r20_full_ft"
NC = 256


def shares(feeds: pl.DataFrame, col: str) -> np.ndarray:
    h = feeds.select(pl.int_range(pl.len()).alias("r"), col).explode(col).drop_nulls()
    m = np.zeros((len(feeds), NC), dtype=np.float32)
    np.add.at(m, (h["r"].to_numpy(), h[col].to_numpy().astype(np.int64) + 128), 1.0)
    return m / np.maximum(m.sum(1, keepdims=True), 1.0)


@click.command()
@click.option("--train-files", type=int, default=64)
def main(train_files: int):
    cols = ["feed_id", "category_id", "history__category_id"]
    tr = pl.read_parquet(impression_files("train")[:train_files], columns=cols)
    hs, cs = shares(tr, "history__category_id"), shares(tr, "category_id")
    has = hs.sum(1) > 0
    w = (hs[has].T @ cs[has]) / np.maximum(hs[has].sum(0)[:, None], 1e-6)  # [h, c]
    prior = cs[~has].mean(0) if (~has).any() else cs.mean(0)
    logger.info(f"train {len(tr):,} лент")

    va = pl.read_parquet(impression_files("val"), columns=[*cols, "item_id", "target"]).sort("feed_id")
    hv, cv = shares(va, "history__category_id"), shares(va, "category_id")
    exp = np.where((hv.sum(1) > 0)[:, None], hv @ w, prior[None])
    rows = va.select("feed_id", pl.int_range(pl.len()).alias("r"), "item_id", "category_id", "target").explode(
        ["item_id", "category_id", "target"]
    )
    r, c = rows["r"].to_numpy(), rows["category_id"].to_numpy().astype(np.int64) + 128
    fid, tgt = rows["feed_id"].to_numpy(), rows["target"].to_numpy()
    eps = 0.01
    resid = np.log((cv[r, c] + eps) / (exp[r, c] + eps))
    own_h = hv[r, c]
    feats = {
        "остаток log(доля / ожидаемая)": resid,
        "остаток × (1 − доля истории)": resid * (1 - own_h),
        "остаток⁺ при доле истории ≤ 10%": np.where(own_h <= 0.1, np.maximum(resid, 0), 0.0),
        "остаток при доле истории ≤ 10%": np.where(own_h <= 0.1, resid, 0.0),
        "остаток⁺ × (1 − доля истории)²": np.maximum(resid, 0) * (1 - own_h) ** 2,
    }
    cfg = next(
        json.loads(s)["config"]
        for s in Path("reports/experiments.jsonl").read_text().splitlines()
        if json.loads(s)["name"] == BASE
    )
    s = blend_scores(
        rows.select(pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32)), cfg["members"], cfg["weights"]
    )

    def z(x):
        return (
            pl.DataFrame({"f": fid, "x": x})
            .select(((pl.col("x") - pl.col("x").mean().over("f")) / (pl.col("x").std().over("f") + 1e-6)).fill_nan(0))[
                "x"
            ]
            .to_numpy()
        )

    own = hv[r, c]
    pos_own = pl.DataFrame({"f": fid, "o": own, "t": tgt}).filter(pl.col("t") > 0).group_by("f").agg(pl.col("o").max())
    rare = set(pos_own.filter(pl.col("o") <= 0.1)["f"].to_list())
    g = np.isin(np.unique(fid), list(rare))
    zs = z(s)
    n = ndcg_per_feed(fid, tgt, zs)
    logger.info(
        f"r20: все {n.mean():.5f}, редкая категория {n[g].mean():.5f} ({g.mean():.1%} лент), остальные {n[~g].mean():.5f}"
    )
    # Признак ленты: насколько прод «толкает» категории, редкие в истории (макс. положительный остаток среди них).
    from sklearn.metrics import roc_auc_score

    fr = pl.DataFrame(
        {"f": fid, "a": np.where(own_h <= 0.1, np.maximum(resid, 0), 0.0), "b": np.where(own_h <= 0.1, cv[r, c], 0.0)}
    )
    fa = fr.group_by("f", maintain_order=True).agg(pl.col("a").max(), pl.col("b").sum())
    fu = fa["f"].to_numpy()
    gl = np.isin(fu, list(rare)).astype(int)
    for col in ["a", "b"]:
        logger.info(
            f"признак ленты {col}: AUC для «клик в редкой категории» {roc_auc_score(gl, fa[col].to_numpy()):.3f}"
        )
    # гейт: остаток⁺ редких категорий × (доля кандидатов в редких категориях по ленте)
    gate = dict(zip(fu, fa["b"].to_numpy(), strict=False))
    gv = np.vectorize(gate.get)(fid)
    base_x = np.where(own_h <= 0.1, np.maximum(resid, 0), 0.0)
    gn = gv / gv.mean()  # гейт после z-оценки: нормировка внутри ленты съела бы множитель ленты
    gates = {"гейт ленты": gn, "гейт²": gn**2 / (gn**2).mean(), "без гейта": np.ones_like(gn)}
    feats["остаток⁺ редких"] = base_x
    for k in list(feats)[:5]:
        feats.pop(k)
    jit = 1e-7 * np.random.default_rng(0).random(len(fid))
    for name, x in feats.items():
        one = ndcg_per_feed(fid, tgt, x + jit)
        res = []
        for gname, gg in gates.items() if name == "остаток⁺ редких" else [("", 1.0)]:
            zx = z(x) * gg
            res.append(f"[{gname}]")
            for wgt in [0.05, 0.1, 0.2, 0.3]:
                m = ndcg_per_feed(fid, tgt, zs + wgt * zx)
                res.append(f"{wgt}: {m.mean():.5f} (редк. {m[g].mean():.4f})")
        logger.info(f"{name}: " + ", ".join(res))
        continue
        zx = z(x)
        res = []
        for wgt in [0.02, 0.05, 0.1, 0.2, 0.3]:
            m = ndcg_per_feed(fid, tgt, zs + wgt * zx)
            res.append(f"{wgt}: {m.mean():.5f} (редк. {m[g].mean():.4f})")
        logger.info(f"{name}: один {one.mean():.4f} (редк. {one[g].mean():.4f}); r20 + " + ", ".join(res))


if __name__ == "__main__":
    main()
