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
    """data_cfg:
    - extra — список таблиц признаков data/processed/<extra>/<split>/*.parquet (ключ feed_id, item_id), для всех сплитов;
    - только train: max_pos_share — убрать ленты с долей позитивов выше порога;
      last_days — оставить ленты за последние N дней train (каждый файл train покрывает весь период)."""
    data_cfg = data_cfg or {}
    extra = {}
    for name in data_cfg.get("extra", []):
        single = CACHE_DIR / name / f"{split}.parquet"  # таблица одним файлом (build_pop.py, build_hist_counts.py)
        files = [single] if single.exists() else sorted((CACHE_DIR / name / split).glob("*.parquet"))
        if not files:
            raise FileNotFoundError(f"Нет таблицы признаков {CACHE_DIR / name / split}")
        names = [c for c in pl.read_parquet_schema(files[0]) if c in features]
        extra[name] = (files, names)
    from_extra = {c for _, names in extra.values() for c in names}
    pal = data_cfg.get("pal")  # PAL: позиция в продовой ленте — признак только при обучении
    base = [c for c in features if c not in from_extra and c not in PAL_FEATURES]
    cols = ["feed_id", "item_id", *base] + (["target"] if split != "test" else [])
    train_filters = split == "train"
    if train_filters and data_cfg.get("last_days"):
        cols.append("timestamp")
    if pal and train_filters:
        cols.append("pos")
    df = pl.read_parquet(cached_files(version, split, n_files), columns=list(dict.fromkeys(cols)))
    for files, names in extra.values():
        # ленивое чтение с фильтром по лентам выборки: таблица одним файлом на весь train не влезает в RAM целиком
        feeds = df.select(pl.col("feed_id").unique()).lazy()
        tab = (
            pl.scan_parquet(files)
            .select("feed_id", "item_id", *names)
            .with_columns(pl.col("feed_id").cast(df["feed_id"].dtype), pl.col("item_id").cast(df["item_id"].dtype))
            .join(feeds, on="feed_id", how="semi")
            .unique(["feed_id", "item_id"])
            .collect()
        )
        df = df.join(tab, on=["feed_id", "item_id"], how="left")
        missing = df[names[0]].null_count()
        if missing:
            raise ValueError(f"{split}: нет значений {names[0]} для {missing:,} кандидатов")
    if pal:
        if train_filters:
            rank = (pl.col("pos").rank("ordinal").over("feed_id") - 1) / (pl.len().over("feed_id") - 1).clip(1)
            df = df.with_columns(pos_rank=rank.cast(pl.Float32), pos_end_rank=(1 - rank).cast(pl.Float32)).drop("pos")
        else:  # на val/test порядок случайный — «как будто все кандидаты показаны в одной точке ленты»
            df = df.with_columns(pos_rank=pl.lit(pal[0], pl.Float32), pos_end_rank=pl.lit(pal[1], pl.Float32))
    if train_filters and data_cfg.get("last_days"):
        cutoff = df["timestamp"].max() - int(data_cfg["last_days"] * 86400)
        before = df["feed_id"].n_unique()
        df = df.filter(pl.col("timestamp") >= cutoff)
        if "timestamp" not in features:
            df = df.drop("timestamp")
        logger.info(f"train: последние {data_cfg['last_days']} дн. — убрано {before - df['feed_id'].n_unique():,} лент")
    if train_filters and data_cfg.get("max_pos_share") is not None:
        thr = data_cfg["max_pos_share"]
        before = df["feed_id"].n_unique()
        df = df.filter(pl.col("target").mean().over("feed_id") <= thr)
        logger.info(f"train: убрано {before - df['feed_id'].n_unique():,} лент с долей позитивов > {thr}")
    # CatBoost требует, чтобы строки одной группы шли подряд — в кэше это так, проверяем.
    fid = df["feed_id"].to_numpy()
    if (np.diff(fid) != 0).sum() + 1 != df["feed_id"].n_unique():
        raise ValueError(f"{split}: строки лент идут не подряд")
    return df


ADV_FEATURES = ["M", "H", "H_emb", "h_act_share", "h_n_cats", "ue_zero"]
PAL_FEATURES = ["pos_rank", "pos_end_rank"]


def adversarial_weights(version: str, train: pl.DataFrame, clip: float = 10.0) -> np.ndarray:
    """Вес ленты train = p(test | признаки ленты) / p(train | ...) — подгоняем train под распределение test.

    Классификатор train-vs-test на признаках уровня ленты (длины, доля действий, разнообразие категорий).
    Возвращает вес для каждой строки train (одинаковый внутри ленты), среднее по лентам = 1.
    """
    from catboost import CatBoostClassifier

    def feed_level(df):
        return df.group_by("feed_id", maintain_order=True).agg(pl.col(ADV_FEATURES).first())

    tr = feed_level(train.select("feed_id", *ADV_FEATURES))
    te = feed_level(pl.read_parquet(cached_files(version, "test", None), columns=["feed_id", *ADV_FEATURES]))
    x = pl.concat([tr.drop("feed_id"), te.drop("feed_id")]).to_numpy()
    y = np.r_[np.zeros(len(tr)), np.ones(len(te))]
    clf = CatBoostClassifier(
        iterations=300, depth=6, learning_rate=0.1, verbose=0, thread_count=12, auto_class_weights="Balanced"
    )
    clf.fit(x, y)
    p = clf.predict_proba(tr.drop("feed_id").to_numpy())[:, 1]
    w = np.clip(p / np.clip(1 - p, 1e-3, None), 1 / clip, clip)
    w = w / w.mean()
    logger.info(f"adversarial-веса: квантили 5/50/95% = {np.percentile(w, [5, 50, 95]).round(2)}")
    feed_w = pl.DataFrame({"feed_id": tr["feed_id"], "w": w.astype(np.float32)})
    return train.select("feed_id").join(feed_w, on="feed_id", how="left")["w"].to_numpy()


def to_pool(df: pl.DataFrame, features: list[str], cat_features: list[str] = CAT_FEATURES, group_weight=None) -> Pool:
    """cat_features=[] — все признаки числовые: идём через numpy float32 без pandas (вдвое меньше памяти)."""
    label = df["target"].to_numpy() if "target" in df.columns else None
    cats = [c for c in cat_features if c in features]
    if cats:
        data = df.select(features).with_columns(pl.col(cats).cast(pl.Int32)).to_pandas()
    else:
        data = np.ascontiguousarray(df.select(pl.col(features).cast(pl.Float32)).to_numpy())
    return Pool(
        data,
        label=label,
        group_id=df["feed_id"].to_numpy(),
        cat_features=cats or None,
        feature_names=features,
        group_weight=group_weight,
    )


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
    val = load_frame(version, "val", features, None, cfg["data"])
    train_feeds = train["feed_id"].n_unique()
    logger.info(f"train rows={len(train):,} feeds={train_feeds:,}; val rows={len(val):,}")

    model = CatBoostRanker(random_seed=cfg["seed"], **cfg["model"])
    val_pool = to_pool(val, features, cats)
    weights = adversarial_weights(version, train) if cfg["data"].get("adversarial_weights") else None
    train_pool = to_pool(train, features, cats, weights)
    del train  # исходный кадр больше не нужен — освобождаем память до обучения
    model.fit(train_pool, eval_set=val_pool, use_best_model=True)
    del train_pool

    val_scores = val.select("feed_id", "item_id").with_columns(pl.Series("score", model.predict(val_pool)))
    metrics = evaluate(val.with_columns(val_scores["score"]))
    metrics["trees"] = model.tree_count_
    metrics["train_feeds"] = train_feeds
    logger.info(f"val: {metrics}")

    out_dir = MODELS_DIR / name
    out_dir.mkdir(parents=True)
    model.save_model(str(out_dir / "model.cbm"))
    val_scores.write_parquet(out_dir / "val_scores.parquet")  # для ансамбля (scripts/blend.py)
    importance = model.get_feature_importance(val_pool, type="LossFunctionChange", prettified=True)
    importance.to_csv(out_dir / "importance.csv", index=False)
    logger.info(f"importance (top 15):\n{importance.head(15).to_string(index=False)}")
    log_experiment(name, cfg, metrics, notes)

    if predict:
        test = load_frame(version, "test", features, None, cfg["data"])
        sub = test.select("feed_id", "item_id").with_columns(
            pl.Series("score", model.predict(to_pool(test, features, cats)))
        )
        path = save_submission(sub, SUBMISSIONS_DIR / f"{name}.parquet")
        logger.info(f"submission -> {path}")


if __name__ == "__main__":
    main()
