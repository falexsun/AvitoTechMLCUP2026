"""Эксперимент: кэш признаков -> CatBoostRanker -> NDCG на val -> журнал -> (опц.) сабмит.

Сначала соберите кэш признаков (scripts/build_features.py) для нужных сплитов.

uv run python scripts/train_catboost.py --config configs/catboost_history_v1.yaml
uv run python scripts/train_catboost.py --config configs/catboost_history_v1.yaml --predict
"""

from pathlib import Path

import click
import numpy as np
import polars as pl
from catboost import CatBoostRanker, Pool
from loguru import logger

from avito_cup.metrics import evaluate
from avito_cup.paths import CACHE_DIR, MODELS_DIR, SUBMISSIONS_DIR
from avito_cup.submission import save_submission
from avito_cup.utils import load_config, log_experiment, run_name, seed_everything

CAT_FEATURES = ["category_id"]


def cached_files(version: str, split: str, n_files: int | None) -> list[Path]:
    files = sorted((CACHE_DIR / version / split).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"Нет кэша {CACHE_DIR / version / split}: запустите scripts/build_features.py")
    if n_files and n_files < len(files):
        files = [files[i] for i in np.linspace(0, len(files) - 1, n_files).round().astype(int)]
    return files


def load_frame(version: str, split: str, features: list[str], n_files: int | None, data_cfg: dict | None = None):
    """data_cfg (только для train): max_pos_share — убрать ленты с долей позитивов выше порога;
    last_days — оставить ленты за последние N дней train (каждый файл train покрывает весь период)."""
    data_cfg = data_cfg or {}
    cols = ["feed_id", "item_id", *features] + (["target"] if split != "test" else [])
    if data_cfg.get("last_days"):
        cols.append("timestamp")
    df = pl.read_parquet(cached_files(version, split, n_files), columns=list(dict.fromkeys(cols)))
    if data_cfg.get("last_days"):
        cutoff = df["timestamp"].max() - int(data_cfg["last_days"] * 86400)
        before = df["feed_id"].n_unique()
        df = df.filter(pl.col("timestamp") >= cutoff)
        if "timestamp" not in features:
            df = df.drop("timestamp")
        logger.info(f"train: последние {data_cfg['last_days']} дн. — убрано {before - df['feed_id'].n_unique():,} лент")
    if data_cfg.get("max_pos_share") is not None:
        thr = data_cfg["max_pos_share"]
        before = df["feed_id"].n_unique()
        df = df.filter(pl.col("target").mean().over("feed_id") <= thr)
        logger.info(f"train: убрано {before - df['feed_id'].n_unique():,} лент с долей позитивов > {thr}")
    # CatBoost требует, чтобы строки одной группы шли подряд — в кэше это так, проверяем.
    fid = df["feed_id"].to_numpy()
    if (np.diff(fid) != 0).sum() + 1 != df["feed_id"].n_unique():
        raise ValueError(f"{split}: строки лент идут не подряд")
    return df


def to_pool(df: pl.DataFrame, features: list[str], cat_features: list[str] = CAT_FEATURES) -> Pool:
    """cat_features=[] — все признаки числовые: идём через numpy float32 без pandas (вдвое меньше памяти)."""
    label = df["target"].to_numpy() if "target" in df.columns else None
    cats = [c for c in cat_features if c in features]
    if cats:
        data = df.select(features).with_columns(pl.col(cats).cast(pl.Int32)).to_pandas()
    else:
        data = np.ascontiguousarray(df.select(pl.col(features).cast(pl.Float32)).to_numpy())
    return Pool(data, label=label, group_id=df["feed_id"].to_numpy(), cat_features=cats or None, feature_names=features)


@click.command()
@click.option("--config", "config_path", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--predict", is_flag=True, help="Сразу сделать сабмит на test.")
@click.option("--notes", default="", help="Короткое описание гипотезы для журнала.")
def main(config_path: Path, predict: bool, notes: str):
    cfg = load_config(config_path)
    seed_everything(cfg["seed"])
    name = run_name(cfg["name"])
    features = cfg["features"]
    version = cfg["data"]["version"]

    cats = cfg.get("cat_features", CAT_FEATURES)
    train = load_frame(version, "train", features, cfg["data"]["train_files"], cfg["data"])
    val = load_frame(version, "val", features, None)
    train_feeds = train["feed_id"].n_unique()
    logger.info(f"train rows={len(train):,} feeds={train_feeds:,}; val rows={len(val):,}")

    model = CatBoostRanker(random_seed=cfg["seed"], **cfg["model"])
    val_pool = to_pool(val, features, cats)
    train_pool = to_pool(train, features, cats)
    del train  # исходный кадр больше не нужен — освобождаем память до обучения
    model.fit(train_pool, eval_set=val_pool, use_best_model=True)
    del train_pool

    metrics = evaluate(val.with_columns(pl.Series("score", model.predict(val_pool))))
    metrics["trees"] = model.tree_count_
    metrics["train_feeds"] = train_feeds
    logger.info(f"val: {metrics}")

    out_dir = MODELS_DIR / name
    out_dir.mkdir(parents=True)
    model.save_model(str(out_dir / "model.cbm"))
    importance = model.get_feature_importance(val_pool, type="LossFunctionChange", prettified=True)
    importance.to_csv(out_dir / "importance.csv", index=False)
    logger.info(f"importance (top 15):\n{importance.head(15).to_string(index=False)}")
    log_experiment(name, cfg, metrics, notes)

    if predict:
        test = load_frame(version, "test", features, None)
        sub = test.select("feed_id", "item_id").with_columns(
            pl.Series("score", model.predict(to_pool(test, features, cats)))
        )
        path = save_submission(sub, SUBMISSIONS_DIR / f"{name}.parquet")
        logger.info(f"submission -> {path}")


if __name__ == "__main__":
    main()
