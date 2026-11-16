"""Статистики объявлений (набор v2).

1. По train с таргетом — out-of-fold, чтобы не было утечки: лента train из фолда f получает статистики
   по остальным фолдам (фолд = feed_id % FOLDS); val и test — по всему train.
   - it_ctr — сглаженный CTR объявления;
   - it_posn — средняя нормированная позиция в продовом ранкере (0 — верх ленты, 1 — низ): мнение прода;
   - it_shows_log — log(1 + число показов), приведённое к объёму всего train.
2. Популярность внутри своего сплита, без таргета: it_split_freq — доля лент сплита, где есть объявление.

Объявления, которых нет в train, получают NaN (it_shows_log = 0).
"""

from pathlib import Path

import polars as pl

FOLDS = 4
CTR_PRIOR_WEIGHT = 20.0  # сколько «виртуальных показов» с глобальным CTR добавляем при сглаживании
POS_PRIOR_WEIGHT = 5.0
TARGET_STATS = ["it_ctr", "it_posn", "it_shows_log"]
SPLIT_STATS = ["it_split_freq"]
ITEM_FEATURES = [*TARGET_STATS, *SPLIT_STATS]


def _fold() -> pl.Expr:
    return (pl.col("feed_id") % FOLDS).cast(pl.Int8).alias("fold")


BATCH_FILES = 32  # агрегируем пачками файлов: explode всего train (247 млн строк) сразу не влезает в память


def _batches(files: list[Path]) -> list[list[Path]]:
    return [files[i : i + BATCH_FILES] for i in range(0, len(files), BATCH_FILES)]


def build_train_fold_stats(train_files: list[Path], out: Path) -> dict:
    """Агрегаты по (item_id, fold): shows, clicks, posn_sum. Возвращает глобальные средние (для сглаживания)."""
    parts = []
    for batch in _batches(train_files):
        part = (
            pl.read_parquet(batch, columns=["feed_id", "item_id", "target", "pos"])
            .with_columns(
                n=pl.col("item_id").list.len(),
                rank=pl.col("pos").list.eval(pl.element().rank("ordinal")),
            )
            .drop("pos")
            .explode("item_id", "target", "rank")
            .with_columns(_fold(), posn=((pl.col("rank") - 1) / (pl.col("n") - 1).clip(1)).cast(pl.Float32))
            .group_by("item_id", "fold")
            .agg(
                shows=pl.len().cast(pl.Int32),
                clicks=pl.col("target").sum().cast(pl.Int32),
                posn_sum=pl.col("posn").sum(),
            )
        )
        parts.append(part)
    stats = pl.concat(parts).group_by("item_id", "fold").agg(pl.col("shows", "clicks", "posn_sum").sum())
    out.parent.mkdir(parents=True, exist_ok=True)
    stats.write_parquet(out)
    tot = stats.select(pl.col("shows").sum(), pl.col("clicks").sum(), pl.col("posn_sum").sum()).row(0, named=True)
    return {"ctr": tot["clicks"] / tot["shows"], "posn": tot["posn_sum"] / tot["shows"]}


def build_split_freq(files: list[Path], out: Path) -> None:
    """Доля лент сплита, в которых встречается объявление (повторы объявления внутри ленты — единичные)."""
    parts, n_feeds = [], 0
    for batch in _batches(files):
        df = pl.read_parquet(batch, columns=["item_id"])
        n_feeds += len(df)
        parts.append(df.explode("item_id").group_by("item_id").len())
    freq = (
        pl.concat(parts)
        .group_by("item_id")
        .agg(pl.col("len").sum())
        .select("item_id", (pl.col("len") / n_feeds).cast(pl.Float32).alias("it_split_freq"))
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    freq.write_parquet(out)


def _finalize(df: pl.DataFrame, prior: dict, scale: float) -> pl.DataFrame:
    shows = pl.col("shows").fill_null(0)
    return df.with_columns(
        it_ctr=pl.when(shows > 0)
        .then((pl.col("clicks") + CTR_PRIOR_WEIGHT * prior["ctr"]) / (shows + CTR_PRIOR_WEIGHT))
        .cast(pl.Float32),
        it_posn=pl.when(shows > 0)
        .then((pl.col("posn_sum") + POS_PRIOR_WEIGHT * prior["posn"]) / (shows + POS_PRIOR_WEIGHT))
        .cast(pl.Float32),
        it_shows_log=(shows * scale).log1p().cast(pl.Float32),
    ).drop("shows", "clicks", "posn_sum")


def attach_item_stats(rows: pl.DataFrame, split: str, fold_stats: Path, split_freq: Path, prior: dict) -> pl.DataFrame:
    """rows — кандидаты одного файла (feed_id, item_id, ...). Добавляет ITEM_FEATURES, порядок строк не меняется."""
    items = rows.select("item_id").unique()
    stats = pl.scan_parquet(fold_stats).join(items.lazy(), on="item_id", how="semi").collect()
    totals = stats.group_by("item_id").agg(pl.col("shows", "clicks", "posn_sum").sum())

    if split == "train":
        keys = rows.select("item_id", _fold())
        own = stats.rename({"shows": "s_own", "clicks": "c_own", "posn_sum": "p_own"})
        agg = (
            keys.join(totals, on="item_id", how="left")
            .join(own, on=["item_id", "fold"], how="left")
            .select(
                shows=pl.col("shows").fill_null(0) - pl.col("s_own").fill_null(0),
                clicks=pl.col("clicks").fill_null(0) - pl.col("c_own").fill_null(0),
                posn_sum=pl.col("posn_sum").fill_null(0) - pl.col("p_own").fill_null(0),
            )
        )
        scale = FOLDS / (FOLDS - 1)  # OOF видит 3/4 train — приводим число показов к полному train
    else:
        agg = rows.select("item_id").join(totals, on="item_id", how="left").drop("item_id")
        scale = 1.0
    feats = _finalize(agg, prior, scale)

    freq = rows.select("item_id").join(pl.read_parquet(split_freq), on="item_id", how="left").drop("item_id")
    return pl.concat([rows, feats, freq.with_columns(pl.col("it_split_freq").fill_null(0))], how="horizontal")
