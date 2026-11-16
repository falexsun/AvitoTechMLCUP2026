"""Co-visitation: поведенческие связи «событие истории → объявление-кандидат» (набор признаков cv_*).

Граф строится по историям пользователей всех сплитов (таргет не нужен): пара (a, b) получает вес,
если a и b стоят в истории одного пользователя на расстоянии ≤ WINDOW. Вес пары = w(a) · w(b),
где w = 1 для действий и VIEW_WEIGHT для просмотров (event_type = 1).

Против утечки — out-of-fold по пользователям (fold = user_id % FOLDS): лента пользователя из фолда f
видит граф без пользователей фолда f. Иначе клик из train, попавший в более позднюю историю того же
пользователя, подсказывал бы таргет. Пользователи с user_id = 0 в граф не входят.

На диске граф разложен по корзинам hash(b) % BUCKETS — чтобы и построение, и поиск помещались в память.
"""

from pathlib import Path

import polars as pl
from loguru import logger

FOLDS = 4
WINDOW = 2
VIEW_WEIGHT = 0.3
SOURCE_LEN = 128  # сколько свежих событий истории пользователя берём в граф
QUERY_LEN = 20  # сколько свежих событий истории ленты сравниваем с кандидатом
DECAY = 0.9  # вес события ленты = DECAY ** позиция
POP_BETA = 0.5  # нормировка на популярность кандидата (как P3alpha/beta)
BUCKETS = 32
USER_CHUNK = 150_000

COVIS_FEATURES = ["cv_sum", "cv_wsum", "cv_max", "cv_n", "cv_norm", "cv_pop_log"]
W_COLS = [f"w{f}" for f in range(FOLDS)]


def _bucket(col: str) -> pl.Expr:
    return (pl.col(col).hash(seed=7) % BUCKETS).cast(pl.Int16).alias("bucket")


def build_sources(files_by_split: dict[str, list[Path]]) -> pl.DataFrame:
    """Одна (самая свежая) история на пользователя: user_id, fold, item, w, pos — в развёрнутом виде."""
    parts = []
    for files in files_by_split.values():
        for i in range(0, len(files), 64):
            parts.append(
                pl.read_parquet(
                    files[i : i + 64], columns=["user_id", "timestamp", "history__item_id", "history__event_type"]
                )
                .filter(pl.col("user_id") > 0)
                .sort("timestamp")
                .unique("user_id", keep="last")
            )
    hist = (
        pl.concat(parts)
        .sort("timestamp")
        .unique("user_id", keep="last")
        .select(
            "user_id",
            pl.col("history__item_id").list.head(SOURCE_LEN).alias("item"),
            pl.col("history__event_type").list.head(SOURCE_LEN).alias("etype"),
        )
    )
    return hist


def build_graph(hist: pl.DataFrame, candidate_items: pl.DataFrame, out_dir: Path, window: int = WINDOW) -> None:
    """Пишет out_dir/bucket=XX.parquet: a, b, w0..w3 (сумма весов пар по фолдам пользователей) и pop.parquet."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / "tmp"
    tmp.mkdir(exist_ok=True)
    cand = candidate_items.select(pl.col("item_id").alias("b")).unique()
    pops = []
    for ci, start in enumerate(range(0, len(hist), USER_CHUNK)):
        ev = (
            hist.slice(start, USER_CHUNK)
            .with_columns(pl.int_ranges(0, pl.col("item").list.len()).alias("pos"))
            .explode("item", "etype", "pos")
            .drop_nulls("item")
            .with_columns(
                fold=(pl.col("user_id") % FOLDS).cast(pl.Int8),
                w=pl.when(pl.col("etype") == 1).then(VIEW_WEIGHT).otherwise(1.0).cast(pl.Float32),
            )
            .select("user_id", "fold", "pos", "item", "w")
        )
        pops.append(ev.group_by("item", "fold").agg(pl.col("w").sum()))
        pairs = []
        for d in range(1, window + 1):
            nxt = ev.select(
                "user_id", (pl.col("pos") - d).alias("pos"), pl.col("item").alias("item2"), pl.col("w").alias("w2")
            )
            p = ev.join(nxt, on=["user_id", "pos"], how="inner").filter(pl.col("item") != pl.col("item2"))
            pw = (pl.col("w") * pl.col("w2")).alias("pw")
            pairs.append(p.select(pl.col("item").alias("a"), pl.col("item2").alias("b"), "fold", pw))
            pairs.append(p.select(pl.col("item2").alias("a"), pl.col("item").alias("b"), "fold", pw))
        pr = pl.concat(pairs).join(cand, on="b", how="semi").with_columns(_bucket("b"))
        for (bk,), part in pr.partition_by("bucket", as_dict=True).items():
            agg = part.group_by("a", "b", "fold").agg(pl.col("pw").sum())
            agg.write_parquet(tmp / f"b{bk:02d}_c{ci:03d}.parquet")
        logger.info(
            f"covis: пачка {ci}, пользователей {min(start + USER_CHUNK, len(hist)):,}/{len(hist):,}, пар {len(pr):,}"
        )

    for bk in range(BUCKETS):
        files = sorted(tmp.glob(f"b{bk:02d}_c*.parquet"))
        if not files:
            continue
        g = (
            pl.read_parquet(files)
            .group_by("a", "b")
            .agg([pl.col("pw").filter(pl.col("fold") == f).sum().cast(pl.Float32).alias(f"w{f}") for f in range(FOLDS)])
        )
        g.write_parquet(out_dir / f"bucket={bk:02d}.parquet")
        for f in files:
            f.unlink()
    tmp.rmdir()
    pop = (
        pl.concat(pops)
        .group_by("item")
        .agg([pl.col("w").filter(pl.col("fold") == f).sum().cast(pl.Float32).alias(f"w{f}") for f in range(FOLDS)])
    )
    pop.rename({"item": "b"}).write_parquet(out_dir / "pop.parquet")


def covis_features(files: list[Path], graph_dir: Path, query_len: int = QUERY_LEN) -> pl.DataFrame:
    """Признаки cv_* для всех кандидатов лент из files: feed_id, item_id, cv_*. Пустые связи — 0."""
    feeds = pl.read_parquet(files, columns=["feed_id", "user_id", "item_id", "history__item_id"])
    feeds = feeds.with_columns(
        fold=pl.when(pl.col("user_id") > 0).then(pl.col("user_id") % FOLDS).otherwise(-1).cast(pl.Int8),
        h=pl.col("history__item_id").list.head(query_len),
    )
    cands = feeds.select("feed_id", "fold", pl.col("item_id").alias("b")).explode("b")
    hist = (
        feeds.select("feed_id", "h")
        .with_columns(pl.int_ranges(0, pl.col("h").list.len()).alias("hpos"))
        .explode("h", "hpos")
        .drop_nulls("h")
        .rename({"h": "a"})
    )

    def oof() -> pl.Expr:  # сумма весов без фолда пользователя ленты
        total = pl.sum_horizontal(W_COLS)
        own = pl.coalesce([pl.when(pl.col("fold") == f).then(pl.col(f"w{f}")) for f in range(FOLDS)] + [pl.lit(0.0)])
        return (total - own).cast(pl.Float32)

    out = []
    cands = cands.with_columns(_bucket("b"))
    for (bk,), cb in cands.partition_by("bucket", as_dict=True).items():
        path = graph_dir / f"bucket={bk:02d}.parquet"
        if not path.exists():
            continue
        g = pl.read_parquet(path).join(cb.select("b").unique(), on="b", how="semi")
        q = cb.join(hist, on="feed_id", how="inner").join(g, on=["a", "b"], how="inner")
        q = q.with_columns(cv=oof()).filter(pl.col("cv") > 0)
        q = q.with_columns(dw=(DECAY ** pl.col("hpos").cast(pl.Float32)))
        out.append(
            q.group_by("feed_id", "b").agg(
                cv_sum=pl.col("cv").sum(),
                cv_wsum=(pl.col("cv") * pl.col("dw")).sum(),
                cv_max=pl.col("cv").max(),
                cv_n=pl.len().cast(pl.Float32),
            )
        )
    agg = pl.concat(out) if out else pl.DataFrame(schema={"feed_id": pl.Int64, "b": pl.Int32})
    pop = pl.read_parquet(graph_dir / "pop.parquet")
    pop_cands = (
        cands.select("feed_id", "fold", "b").join(pop, on="b", how="left").with_columns(pl.col(W_COLS).fill_null(0))
    )
    pop_cands = pop_cands.select("feed_id", "b", cv_pop=oof())
    res = (
        pop_cands.join(agg, on=["feed_id", "b"], how="left")
        .with_columns(pl.col("cv_sum", "cv_wsum", "cv_max", "cv_n").fill_null(0).cast(pl.Float32))
        .with_columns(
            cv_norm=(pl.col("cv_wsum") / (pl.col("cv_pop") + 1.0).pow(POP_BETA)).cast(pl.Float32),
            cv_pop_log=pl.col("cv_pop").log1p().cast(pl.Float32),
        )
        .rename({"b": "item_id"})
        .select("feed_id", "item_id", *COVIS_FEATURES)
        .unique(["feed_id", "item_id"])  # повторы объявления внутри ленты — единичные
    )
    logger.info(f"covis: {len(res):,} кандидатов, с ненулевой связью {(res['cv_n'] > 0).mean():.1%}")
    return res


def relative(df: pl.DataFrame) -> pl.DataFrame:
    """Ранг внутри ленты для основных cv-признаков."""
    return df.with_columns(
        [
            (pl.col(c).rank("average").over("feed_id") / pl.len().over("feed_id")).cast(pl.Float32).alias(f"{c}_rank")
            for c in ("cv_wsum", "cv_norm")
        ]
    )


COVIS_ALL = [*COVIS_FEATURES, "cv_wsum_rank", "cv_norm_rank"]
