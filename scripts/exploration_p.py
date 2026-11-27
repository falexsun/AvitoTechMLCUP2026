"""p — вероятность, что лента train показана в случайном порядке (как val / test), по способу hivaze (MIT).

1. Прокси позиции: CatBoost (CPU) предсказывает нормированный ранг позиции кандидата в ленте по его признакам из кэша
   v1 (f1–f5, категория, сходства с пользователем и историей, их ранги в ленте, M, H) и по кодировке объявления —
   средний ранг позиции объявления и число показов на отдельных «кодирующих» файлах.
2. Для каждой ленты z = ρ_Spearman(позиция, прокси) · √(M − 1): при случайном порядке z ~ N(0, 1), у ленты прода сдвинут
   вправо. Доля пропусков позиций gap = пропуски / (пропуски + M): у лент прода дыр больше.
3. В каждой корзине размера ленты — EM смеси двух компонент по (z, log(gap + 0.01)), у «случайной» z ~ N(0, 1) жёстко;
   p — апостериорная вероятность «случайной» компоненты.

Ленты кодирующих и обучающих прокси файлов (по 32 файла) получают p = NaN: прокси видел их позиции.
Клики не используются. Пишет data/processed/exploration/train.parquet: feed_id, M, z, gap_share, p_random.
uv run python scripts/exploration_p.py --threads 12
"""

from itertools import pairwise

import click
import numpy as np
import polars as pl
from catboost import CatBoostRegressor
from loguru import logger
from scipy.stats import norm

from avito_cup.paths import CACHE_DIR

FEATS = ["f1", "f2", "f3", "f4", "f5", "category_id", "emb_dot", "emb_cosine", "h_cos_max", "h_cos_mean",
         "h_cat_cnt", "h_cat_share", "h_cat_cnt_r20", "h_cat_cnt_act", "M", "H", "f1_rank", "emb_cosine_rank",
         "h_cos_max_rank", "h_cat_share_rank", "item_prank", "item_n"]  # fmt: skip
READ = ["feed_id", "item_id", "pos", *[f for f in FEATS if not f.startswith("item_")]]
SIZE_BINS = (5, 10, 20, 35, 50, 75, 100, 150, 200, 250, 301)
EM_ITERS, STD_FLOOR = 500, 0.05


def prank(df: pl.DataFrame) -> pl.DataFrame:
    """Ранг позиции в ленте, нормированный в [0, 1]."""
    return df.with_columns(
        ((pl.col("pos").rank("ordinal").over("feed_id") - 1) / (pl.col("M") - 1).clip(1)).alias("prank")
    )


def random_posterior(z: np.ndarray, g: np.ndarray) -> np.ndarray:
    """EM для π N(z; 0, 1) N(g; ar, br) + (1 − π) N(z; μ, s) N(g; ap, bp); возвращает P(случайная | z, g)."""
    pi = 0.15
    mu, s = np.median(z) + 0.5, np.std(z)
    ar, br = np.quantile(g, 0.2), np.std(g)
    ap, bp = np.median(g), np.std(g)
    for _ in range(EM_ITERS):
        a = pi * norm.pdf(z) * norm.pdf(g, ar, br)
        b = (1 - pi) * norm.pdf(z, mu, s) * norm.pdf(g, ap, bp)
        r = a / (a + b + 1e-300)
        w = 1 - r
        pi = r.mean()
        mu = (w * z).sum() / w.sum()
        s = max(np.sqrt((w * (z - mu) ** 2).sum() / w.sum()), STD_FLOOR)
        ar = (r * g).sum() / r.sum()
        br = max(np.sqrt((r * (g - ar) ** 2).sum() / r.sum()), STD_FLOOR)
        ap = (w * g).sum() / w.sum()
        bp = max(np.sqrt((w * (g - ap) ** 2).sum() / w.sum()), STD_FLOOR)
    return r


@click.command()
@click.option("--threads", type=int, default=12)
@click.option("--tree-rows", type=int, default=8_000_000, help="Строк кандидатов для обучения прокси.")
def main(threads: int, tree_rows: int):
    files = sorted((CACHE_DIR / "v1" / "train").glob("*.parquet"))
    enc_files, tree_files = files[0::16], files[8::16]  # по 32 файла, разнесены по всему train
    held = {f.name for f in enc_files + tree_files}
    enc = prank(pl.read_parquet(enc_files, columns=["feed_id", "item_id", "pos", "M"]))
    enc = enc.group_by("item_id").agg(pl.col("prank").mean().alias("item_prank"), pl.len().alias("item_n"))
    logger.info(f"кодировка объявлений: {len(enc):,} объявлений по {len(enc_files)} файлам")

    def load(fs):
        return prank(pl.read_parquet(fs, columns=READ)).join(enc, on="item_id", how="left")

    tr = load(tree_files)
    tr = tr.sample(min(tree_rows, len(tr)), seed=0)
    model = CatBoostRegressor(iterations=400, learning_rate=0.1, depth=8, loss_function="RMSE", thread_count=threads,
                              verbose=100, cat_features=["category_id"])  # fmt: skip
    model.fit(tr.select(FEATS).to_pandas(), tr["prank"].to_numpy())
    imp = sorted(zip(model.get_feature_importance(), FEATS, strict=True), reverse=True)[:8]
    logger.info("важность: " + ", ".join(f"{n} {v:.1f}" for v, n in imp))
    del tr

    parts = []
    for i, f in enumerate(files):
        df = load([f])
        if f.name in held:
            parts.append(df.group_by("feed_id").agg(pl.col("M").first(), pl.lit(None, pl.Float64).alias("z")))
        else:
            df = df.with_columns(pl.Series("pred", model.predict(df.select(FEATS).to_pandas(), thread_count=threads)))
            rho = df.group_by("feed_id").agg(
                pl.col("M").first(), pl.corr("pos", "pred", method="spearman").alias("rho")
            )
            parts.append(rho.select("feed_id", "M", (pl.col("rho") * (pl.col("M") - 1).sqrt()).alias("z")))
        gaps = df.group_by("feed_id").agg(((pl.col("pos").max() + 1) - pl.col("pos").n_unique()).alias("gaps"))
        parts[-1] = parts[-1].join(gaps, on="feed_id")
        if (i + 1) % 64 == 0:
            logger.info(f"файлов {i + 1}/{len(files)}")
    out = pl.concat(parts).with_columns(
        (pl.col("gaps") / (pl.col("gaps") + pl.col("M"))).alias("gap_share"), pl.col("z").fill_nan(None)
    )
    z, share, m = out["z"].to_numpy(), out["gap_share"].to_numpy(), out["M"].to_numpy()
    p = np.full(len(out), np.nan)
    g = np.log(share + 0.01)
    for lo, hi in pairwise(SIZE_BINS):
        sel = (m >= lo) & (m < hi) & ~np.isnan(z)
        if sel.sum() > 100:
            p[sel] = random_posterior(z[sel], g[sel])
            logger.info(
                f"M {lo}–{hi - 1}: {sel.sum():,} лент, средняя p {p[sel].mean():.3f}, p > 0.5 у {(p[sel] > 0.5).mean():.1%}"
            )
    out = out.with_columns(pl.Series("p_random", p.astype(np.float32))).select(
        "feed_id", "M", "z", "gap_share", "p_random"
    )
    dst = CACHE_DIR / "exploration"
    dst.mkdir(exist_ok=True)
    out.write_parquet(dst / "train.parquet")
    ok = ~np.isnan(p)
    logger.info(
        f"{len(out):,} лент, p посчитана у {ok.mean():.1%}; средняя p {p[ok].mean():.3f}; пул p > 0.5 и M ≥ 50: "
        f"{((p > 0.5) & (m >= 50)).sum():,} лент -> {dst / 'train.parquet'}"
    )


if __name__ == "__main__":
    main()
