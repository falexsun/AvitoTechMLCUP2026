"""Ансамбль N моделей: z-среднее с равными весами (как у hivaze: подобранные веса проигрывали на Public), затем доля a
против r20mix (смесь веток r20, `branch_mix.py`).

val — по val_scores.parquet (ветки только train, val не видели): NDCG каждой модели, z-среднего всех, вклад каждой
(Δ «все» − «все без неё» ± SE по лентам) и смесь с r20 при нескольких долях (справочно: веса r20 подобраны на val).
test — у каждой модели x_i = z(0.5 · z(test_scores_ft) + 0.5 · z(test_scores)) (нет ft — только train), X = z(Σ w_i x_i),
итог = (1 − a) · z(r20mix) + a · X; --a 1 — без r20. Вес модели — суффикс «:w» (по умолчанию 1, нормируются); «:w:s» — своя доля ветки ft у этой модели
(вместо --model-ft-share; так сети hivaze берут свою смесь 0.5 / 0.5).
--ft-branch ftk — на test вместо test_scores_ft брать test_scores_ftk (дообучение по фолдам, `finetune_val.py --folds`;
у модели без него — ft). --val-ft — на val смешать ветку train с OOF-скорами ветки ftk (val_scores_ftk) в той же доле
--model-ft-share, что и на test: честная оценка ансамбля с дообученными ветками (у модели без OOF — только train).
uv run python scripts/ensemble.py --a 0.6 --name ens_hv2 outputs/models/<папка1> outputs/models/<папка2>:0.5
"""

import sys
from pathlib import Path

import click
import numpy as np
import polars as pl
from loguru import logger

from avito_cup.data import impression_files
from avito_cup.metrics import ndcg_per_feed
from avito_cup.paths import MODELS_DIR

sys.path.insert(0, str(Path(__file__).parent))
from branch_mix import BASE, r20_cfg, r20mix, zcol  # noqa: E402
from val_testlike import blend_scores  # noqa: E402


def zf(fid: np.ndarray, x: np.ndarray) -> np.ndarray:
    """z-оценка внутри ленты; fid сгруппирован по лентам."""
    return (
        pl.DataFrame({"f": fid, "x": x})
        .select(((pl.col("x") - pl.col("x").mean().over("f")) / (pl.col("x").std().over("f") + 1e-6)).fill_nan(0))["x"]
        .to_numpy()
    )


def parse(spec: str) -> tuple[Path, float, float | None]:
    path, _, rest = spec.partition(":")
    w, _, share = rest.partition(":")
    p = Path(path)
    return (p if p.exists() else MODELS_DIR / path), float(w or 1), (float(share) if share else None)


@click.command()
@click.option("--a", type=float, default=0.6, help="Доля ансамбля против r20mix; 1 — без r20.")
@click.option("--ft-share", type=float, default=0.5, help="Доля дообученной на val ветки у r20.")
@click.option("--model-ft-share", type=float, default=0.5, help="Доля дообученной на val ветки у моделей ансамбля.")
@click.option("--ft-branch", type=click.Choice(["ft", "ftk"]), default="ft", help="Дообученная ветка моделей на test.")
@click.option("--val-ft", is_flag=True, help="На val смешать ветку train с OOF ветки ftk (val_scores_ftk).")
@click.option("--name", default=None, help="Имя сабмита; без него — только val.")
@click.argument("models", nargs=-1, required=True)
def main(
    a: float,
    ft_share: float,
    model_ft_share: float,
    ft_branch: str,
    val_ft: bool,
    name: str | None,
    models: tuple[str, ...],
):
    specs = [parse(m) for m in models]
    dirs, w = [d for d, _, _ in specs], np.array([wi for _, wi, _ in specs])
    shares = [model_ft_share if s is None else s for _, _, s in specs]
    w = w / w.sum()
    val = pl.read_parquet(impression_files("val"), columns=["feed_id", "item_id", "target"]).explode(
        ["item_id", "target"]
    )
    fid, tgt = val["feed_id"].to_numpy(), val["target"].to_numpy()
    base = val.select(pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32))

    def val_z(path: Path) -> np.ndarray:
        col = base.join(zcol(path, "x"), on=["feed_id", "item_id"], how="left")["x"]
        if col.null_count():
            raise ValueError(f"{path}: нет скоров val для {col.null_count():,} кандидатов")
        return col.to_numpy()

    zs = []
    for d, share in zip(dirs, shares, strict=True):
        x = val_z(d / "val_scores.parquet")
        if val_ft:
            if (d / "val_scores_ftk.parquet").exists():
                x = zf(fid, share * val_z(d / "val_scores_ftk.parquet") + (1 - share) * x)
            else:
                logger.info(f"{d.name}: нет val_scores_ftk — на val только ветка train")
        zs.append(x)
    zs = np.stack(zs)
    full = zf(fid, w @ zs)
    n_full = ndcg_per_feed(fid, tgt, full)
    long = np.unique(fid, return_counts=True)[1] >= 50  # порядок лент как у ndcg_per_feed — по возрастанию feed_id
    for i, d in enumerate(dirs):
        line = f"{d.name} (вес {w[i]:.3f}): val {ndcg_per_feed(fid, tgt, zs[i]).mean():.5f}"
        if len(dirs) > 2:
            rest = np.delete(np.arange(len(dirs)), i)
            n_wo = ndcg_per_feed(fid, tgt, zf(fid, w[rest] @ zs[rest]))
            dd = n_full - n_wo
            line += f"; вклад {dd.mean():+.5f} ± {dd.std(ddof=1) / np.sqrt(len(dd)):.5f}"
        logger.info(line)
    cfg = r20_cfg()
    r20v = zf(fid, blend_scores(base, cfg["members"], cfg["weights"]))
    mixes = ", ".join(
        f"{s:.1f} — {ndcg_per_feed(fid, tgt, (1 - s) * r20v + s * full).mean():.5f}" for s in (0.4, 0.5, 0.6, 0.7, 0.8)
    )
    logger.info(
        f"ансамбль {len(dirs)}: val {n_full.mean():.5f} (M < 50: {n_full[~long].mean():.5f}, M ≥ 50: "
        f"{n_full[long].mean():.5f}); {BASE} {ndcg_per_feed(fid, tgt, r20v).mean():.5f}; "
        f"смесь с r20 по долям ансамбля: {mixes}"
    )
    if not name:
        return
    t = r20mix(ft_share).select("feed_id", "item_id", "r20mix")
    n0 = len(t)
    cols = []
    for i, d in enumerate(dirs):
        tr = zcol(d / "test_scores.parquet", "tr")
        ft_path = d / f"test_scores_{ft_branch}.parquet"
        if not ft_path.exists():
            ft_path = d / "test_scores_ft.parquet"
        x = tr.join(zcol(ft_path, "ft"), on=["feed_id", "item_id"], how="left") if ft_path.exists() else tr
        sh = shares[i]
        expr = sh * pl.col("ft") + (1 - sh) * pl.col("tr") if ft_path.exists() else pl.col("tr")
        x = x.select("feed_id", "item_id", expr.alias("v")).with_columns(
            ((pl.col("v") - pl.col("v").mean().over("feed_id")) / (pl.col("v").std().over("feed_id") + 1e-6))
            .fill_nan(0)
            .alias(f"x{i}")
        )
        t = t.join(x.select("feed_id", "item_id", f"x{i}"), on=["feed_id", "item_id"], how="left")
        if len(t) != n0 or t[f"x{i}"].null_count():
            raise ValueError(f"{d.name}: не совпали строки test")
        cols.append(pl.col(f"x{i}") * float(w[i]))
        kind = f"{ft_path.stem.removeprefix('test_scores_')} {sh:g} + train" if ft_path.exists() else "train"
        logger.info(f"{d.name}: test — {kind}")
    x = pl.sum_horizontal(cols)
    t = t.with_columns(((x - x.mean().over("feed_id")) / (x.std().over("feed_id") + 1e-6)).fill_nan(0).alias("x"))
    out = Path(f"outputs/submissions/{name}.parquet")
    t.select(
        "feed_id", "item_id", ((1 - a) * pl.col("r20mix") + a * pl.col("x")).cast(pl.Float32).alias("score")
    ).write_parquet(out)
    c = np.corrcoef(t["r20mix"].to_numpy(), t["x"].to_numpy())[0, 1]
    logger.info(f"корр. r20mix с ансамблем на test {c:.4f}; {len(t):,} строк, доля ансамбля {a} -> {out}")


if __name__ == "__main__":
    main()
