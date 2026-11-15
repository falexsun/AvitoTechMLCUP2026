"""Шаблон эксперимента: конфиг -> признаки -> CatBoostRanker -> NDCG на val -> журнал -> (опц.) сабмит.

uv run python scripts/train_catboost.py --config configs/catboost_baseline.yaml
uv run python scripts/train_catboost.py --config configs/catboost_baseline.yaml --predict
"""

from pathlib import Path

import click
import polars as pl
from catboost import CatBoostRanker, Pool
from loguru import logger

from avito_cup.data import CANDIDATE_COLUMNS, explode_candidates, load_item_embeddings, scan_impressions
from avito_cup.features.embeddings import user_item_similarity
from avito_cup.metrics import evaluate
from avito_cup.paths import MODELS_DIR, SUBMISSIONS_DIR
from avito_cup.submission import save_submission
from avito_cup.utils import load_config, log_experiment, run_name, seed_everything

CAT_FEATURES = ["category_id"]


def build_frame(split: str, n_files: int | None) -> pl.DataFrame:
    lf = scan_impressions(split, n_files)
    cols = ["feed_id", "user_id", "timestamp", "user_embedding", *CANDIDATE_COLUMNS]
    if "target" in lf.collect_schema():
        cols.append("target")
    feeds = lf.select(cols).collect()
    sims = user_item_similarity(feeds, load_item_embeddings(split))
    rows = explode_candidates(feeds.drop("user_embedding")).collect()
    return pl.concat([rows, sims], how="horizontal")  # explode сохраняет ленты непрерывными — нужно для group_id


def to_pool(df: pl.DataFrame, features: list[str]) -> Pool:
    label = df["target"].to_numpy() if "target" in df.columns else None
    cats = [c for c in CAT_FEATURES if c in features]
    return Pool(df.select(features).to_pandas(), label=label, group_id=df["feed_id"].to_numpy(), cat_features=cats)


@click.command()
@click.option("--config", "config_path", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--predict", is_flag=True, help="Сразу сделать сабмит на test.")
@click.option("--notes", default="", help="Короткое описание гипотезы для журнала.")
def main(config_path: Path, predict: bool, notes: str):
    cfg = load_config(config_path)
    seed_everything(cfg["seed"])
    name = run_name(cfg["name"])
    features = cfg["features"]

    train = build_frame("train", cfg["data"]["train_files"])
    val = build_frame("val", cfg["data"]["val_files"])
    logger.info(f"train rows={len(train):,} feeds={train['feed_id'].n_unique():,}; val rows={len(val):,}")

    model = CatBoostRanker(random_seed=cfg["seed"], **cfg["model"])
    model.fit(to_pool(train, features), eval_set=to_pool(val, features), use_best_model=True)

    val_scores = model.predict(to_pool(val, features))
    metrics = evaluate(val.with_columns(pl.Series("score", val_scores)))
    logger.info(f"val: {metrics}")

    out_dir = MODELS_DIR / name
    out_dir.mkdir(parents=True)
    model.save_model(str(out_dir / "model.cbm"))
    log_experiment(name, cfg, metrics, notes)

    if predict:
        test = build_frame("test", None)
        sub = test.select("feed_id", "item_id").with_columns(pl.Series("score", model.predict(to_pool(test, features))))
        path = save_submission(sub, SUBMISSIONS_DIR / f"{name}.parquet")
        logger.info(f"submission -> {path}")


if __name__ == "__main__":
    main()
