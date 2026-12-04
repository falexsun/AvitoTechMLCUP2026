"""R&D смешивания ансамбля на val (только CPU, GPU не нужен).

cache   — честные z-оценки сетей на val, как в `ensemble.py --val-ft`: у модели с OOF дообучения
          x = z(s · z(val_scores_ftk) + (1 − s) · z(val_scores)), без OOF — только ветка train; плюс z(r20mix).
          Сохраняет logs/rnd/val_z.npz.
blend   — на кэше: (1) эталон ens19; (2) веса групп, подобранные на половине лент и проверенные на другой
          (2 фолда × повторы, Δ к эталону на отложенных лентах ± SE); (3) способы смешивания с весами ens19:
          z-среднее, среднее рангов, среднее вероятностей softmax(T · z), z от средних по группам;
          (4) «только наши сети»: пулы без кода hivaze.
stack   — CatBoost YetiRank поверх z-оценок сетей (+ размер ленты, длина истории), 5 фолдов по лентам; OOF NDCG
          против эталона на тех же лентах.

nice -n 19 uv run python scripts/rnd_blend.py cache && nice -n 19 uv run python scripts/rnd_blend.py blend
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
from branch_mix import r20_cfg, zcol  # noqa: E402
from val_testlike import blend_scores  # noqa: E402

OUT = Path("logs/rnd")
CACHE = OUT / "val_z.npz"

OUR6 = [
    "nn_hybrid_e12_kd05_cf",
    "nn_hybrid_e12_hv",
    "nn_hybrid_e12_hv_kd05_cf_aux_t2",
    "hvA_t2_s73",
    "hvA_t2_s74",
    "hvA_t3_d192_s75",
]
# наши сети вне ens19 (учителя r20nn5 / gen2 / gen3 — только наши сети, без кода hivaze)
OUR_EXTRA = [
    "nn_hybrid_e12_hv_kd05_cf_aux",
    "nn_hybrid_e12_hv_kd05_cf_aux_ne",
    "hvA_t2_s72",
    "nn_hybrid_e12_kd05",
    "nn_hybrid_e12_kd05_fc",
    "nn_hybrid_e12_hv_kd05_cf",
    "nn_hybrid_d192_e14_ema",
    "nn_hybrid_d192_e14_s111",
    "nn_hybrid_e12_ema",
    "nn_hybrid_e16_ema",
]
GROUPS = {
    "our6": [(m, 1.0) for m in OUR6],
    "mix23": [(f"hvz_st192_mix23_s{s}", 0.5) for s in range(971, 976)],
    "mix31": [(f"hvz_st192_mix31_s{s}", 0.5) for s in range(991, 995)],
    "pl": [(f"hvz_pl192_mix23_s{s}", 0.5) for s in range(981, 985)],
    "mix23_late": [(f"hvz_st192_mix23_s{s}", 0.5) for s in range(976, 979)],
    "mix15": [(f"hvz_st192_mix15_s{s}", 0.5) for s in range(961, 969)],
    "our_extra": [(m, 1.0) for m in OUR_EXTRA],
}
ENS19 = ("our6", "mix23", "mix31", "pl")


class Feeds:
    """Групповые операции по лентам на numpy (быстрее polars для сотен повторов)."""

    def __init__(self, fid: np.ndarray):
        _, self.inv, self.cnt = np.unique(fid, return_inverse=True, return_counts=True)
        self.n = len(self.cnt)

    def mean(self, x: np.ndarray) -> np.ndarray:
        return np.bincount(self.inv, x, minlength=self.n) / self.cnt

    def z(self, x: np.ndarray) -> np.ndarray:
        d = x - self.mean(x)[self.inv]
        s = np.sqrt(np.bincount(self.inv, d * d, minlength=self.n) / np.maximum(self.cnt - 1, 1))
        return d / (s[self.inv] + 1e-6)

    def pct(self, x: np.ndarray) -> np.ndarray:
        """Ранг внутри ленты в [0, 1]."""
        order = np.lexsort((x, self.inv))
        starts = np.r_[0, np.cumsum(self.cnt)[:-1]]
        r = np.empty(len(x))
        r[order] = np.arange(len(x)) - np.repeat(starts, self.cnt)
        return r / np.maximum(self.cnt - 1, 1)[self.inv]

    def softmax(self, x: np.ndarray) -> np.ndarray:
        mx = np.full(self.n, -np.inf)
        np.maximum.at(mx, self.inv, x)
        e = np.exp(x - mx[self.inv])
        return e / np.bincount(self.inv, e, minlength=self.n)[self.inv]


def model_dir(name: str) -> Path:
    found = sorted(MODELS_DIR.glob(f"*_fa_{name}"))
    if not found:
        raise FileNotFoundError(name)
    return found[-1]


@click.group()
def cli():
    pass


@cli.command()
def cache():
    OUT.mkdir(parents=True, exist_ok=True)
    val = pl.read_parquet(
        impression_files("val"), columns=["feed_id", "user_id", "item_id", "target", "history__item_id"]
    )
    hist_len = val.select("feed_id", pl.col("history__item_id").list.len().alias("h"), "user_id")
    val = val.select("feed_id", "item_id", "target").explode(["item_id", "target"])
    base = val.select(pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32))
    fid, tgt = val["feed_id"].to_numpy(), val["target"].to_numpy().astype(np.int8)
    fd = Feeds(fid)
    h = base.join(hist_len.with_columns(pl.col("feed_id").cast(pl.Int32)), on="feed_id", how="left")

    def vz(path: Path) -> np.ndarray:
        col = base.join(zcol(path, "x"), on=["feed_id", "item_id"], how="left")["x"]
        if col.null_count():
            raise ValueError(f"{path}: нет скоров val для {col.null_count():,} кандидатов")
        return col.to_numpy()

    names, zs, group = [], [], []
    for g, members in GROUPS.items():
        for m, share in members:
            try:
                d = model_dir(m)
            except FileNotFoundError:
                logger.warning(f"{m}: нет папки — пропуск")
                continue
            if not (d / "val_scores.parquet").exists():
                logger.warning(f"{m}: нет val_scores — пропуск")
                continue
            x = vz(d / "val_scores.parquet")
            kind = "train"
            if (d / "val_scores_ftk.parquet").exists():
                x = fd.z(share * vz(d / "val_scores_ftk.parquet") + (1 - share) * x)
                kind = f"ftk {share:g} + train"
            names.append(m)
            group.append(g)
            zs.append(x.astype(np.float32))
            logger.info(f"{g}/{m} ({kind}): val {ndcg_per_feed(fid, tgt, x).mean():.5f}")
    cfg = r20_cfg()
    r20 = fd.z(blend_scores(base, cfg["members"], cfg["weights"]))
    logger.info(f"r20mix: val {ndcg_per_feed(fid, tgt, r20).mean():.5f}")
    np.savez(
        CACHE,
        fid=fid,
        tgt=tgt,
        names=np.array(names),
        group=np.array(group),
        Z=np.stack(zs),
        r20=r20.astype(np.float32),
        hist_len=h["h"].fill_null(0).to_numpy(),
        uid0=(h["user_id"].fill_null(0).to_numpy() == 0),
    )
    logger.info(f"{len(names)} моделей -> {CACHE}")


def load():
    c = np.load(CACHE)
    return {k: c[k] for k in c.files}


def ens19_weights(group: np.ndarray, groups=ENS19, pl_share: float = 0.2) -> np.ndarray:
    """Веса как в ens19: равные у сетей, кроме popularity-light — по A / 16 у каждой (доля пула 0.2)."""
    w = np.zeros(len(group))
    m = np.isin(group, [g for g in groups if g != "pl"])
    w[m] = 1.0
    if "pl" in groups:
        w[group == "pl"] = m.sum() * pl_share / (1 - pl_share) / (group == "pl").sum()
    return w


def se(d: np.ndarray) -> str:
    return f"{d.mean():+.5f} ± {d.std(ddof=1) / np.sqrt(len(d)):.5f}"


@cli.command()
@click.option("--repeats", default=5)
def blend(repeats: int):
    c = load()
    fid, tgt, Z, group, names = c["fid"], c["tgt"], c["Z"].astype(np.float64), c["group"], c["names"]
    fd = Feeds(fid)
    w19 = ens19_weights(group)

    def score(w: np.ndarray) -> np.ndarray:
        return (w / w.sum()) @ Z

    def nd(s: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        if mask is None:
            return ndcg_per_feed(fid, tgt, s)
        return ndcg_per_feed(fid[mask], tgt[mask], s[mask])

    base = nd(score(w19))
    logger.info(f"эталон ens19 ({int((w19 > 0).sum())} сетей): val {base.mean():.5f}")

    # (2) веса групп: подбор координатным спуском на половине лент, проверка на другой
    gnames = list(ENS19) + ["mix23_late", "mix15", "our_extra"]
    gz = {g: fd.z(Z[group == g].mean(0)) for g in gnames if (group == g).any()}
    gnames = list(gz)
    G = np.stack([gz[g] for g in gnames])
    w0 = np.array([{"our6": 6, "mix23": 5, "mix31": 4, "pl": 3.75}.get(g, 0.0) for g in gnames])
    logger.info(f"по группам с весами ens19: val {nd(w0 @ G).mean():.5f} (группы: {', '.join(gnames)})")
    grid = [0.0, 0.5, 1, 2, 3, 4, 5, 6, 8, 10]
    rng = np.random.default_rng(0)
    deltas = np.zeros((repeats, fd.n))
    fits = []
    for r in range(repeats):
        fold = rng.integers(0, 2, fd.n)
        for k in range(2):
            tr, te = (fold != k)[fd.inv], (fold == k)[fd.inv]
            w = w0.copy()
            best = nd(w @ G, tr).mean()
            for _ in range(3):
                for j in range(len(gnames)):
                    for v in grid:
                        w2 = w.copy()
                        w2[j] = v
                        if w2.sum() == 0:
                            continue
                        s = nd(w2 @ G, tr).mean()
                        if s > best + 1e-6:
                            best, w = s, w2
            fits.append(w)
            d = nd(w @ G, te) - nd(w0 @ G, te)
            deltas[r, np.flatnonzero(fold == k)] = d
        logger.info(f"повтор {r}: Δ подобранных весов групп к ens19 на отложенных {se(deltas[r])}")
    logger.info(
        "веса групп по фолдам (среднее): "
        + ", ".join(f"{g} {v:.2f}" for g, v in zip(gnames, np.mean(fits, 0), strict=True))
        + f"; итог Δ {se(deltas.mean(0))}"
    )

    # (3) способы смешивания с весами ens19
    m = w19 > 0
    wn = w19[m] / w19[m].sum()
    Zm = Z[m]
    out = {"z-среднее (эталон)": base}
    out["среднее рангов"] = nd(wn @ np.stack([fd.pct(z) for z in Zm]))
    for t in (0.5, 1.0, 2.0):
        out[f"среднее softmax(T={t:g})"] = nd(wn @ np.stack([fd.softmax(t * z) for z in Zm]))
    out["z-среднее с обрезкой |z| ≤ 3"] = nd(wn @ np.clip(Zm, -3, 3))
    for k, v in out.items():
        logger.info(f"{k}: val {v.mean():.5f}; Δ {se(v - base)}")

    # (4) только наши сети
    r20 = c["r20"].astype(np.float64)
    our = group == "our6"
    ourx = np.isin(group, ["our6", "our_extra"])
    for label, mask in (("наши 6", our), ("наши 6 + ещё наши", ourx)):
        s = fd.z(Z[mask].mean(0))
        line = f"{label} ({int(mask.sum())}): val {nd(s).mean():.5f}; с r20mix по долям сетей: " + ", ".join(
            f"{a:.1f} — {nd(a * s + (1 - a) * r20).mean():.5f}" for a in (0.6, 0.7, 0.8, 0.9)
        )
        logger.info(line)
    for i in np.flatnonzero(group == "our_extra"):
        s = fd.z(Z[our].mean(0) * 6 / 7 + Z[i] / 7)
        logger.info(f"наши 6 + {names[i]}: val {nd(s).mean():.5f} (одна {nd(Z[i]).mean():.5f})")


@cli.command()
@click.option("--folds", default=5)
@click.option("--iterations", default=400)
@click.option("--threads", default=8)
def stack(folds: int, iterations: int, threads: int):
    from catboost import CatBoostRanker, Pool

    c = load()
    fid, tgt, Z, group = c["fid"], c["tgt"], c["Z"], c["group"]
    fd = Feeds(fid)
    m = np.isin(group, ENS19)
    w19 = ens19_weights(group)
    base_s = (w19 / w19.sum()) @ Z.astype(np.float64)
    gm = [fd.z(Z[group == g].astype(np.float64).mean(0)) for g in ENS19]
    X = np.column_stack(
        [Z[m].T, np.stack(gm).T, base_s, np.log1p(fd.cnt[fd.inv]), np.log1p(c["hist_len"]), c["uid0"]]
    ).astype(np.float32)
    order = np.argsort(fd.inv, kind="stable")
    X, y, q, b = X[order], tgt[order], fd.inv[order], base_s[order]
    fq = np.random.default_rng(1).integers(0, folds, fd.n)[q]
    oof = np.zeros(len(y))
    for k in range(folds):
        tr, te = fq != k, fq == k
        mdl = CatBoostRanker(
            loss_function="YetiRank",
            iterations=iterations,
            depth=4,
            learning_rate=0.05,
            thread_count=threads,
            random_seed=k,
            verbose=0,
        )
        mdl.fit(Pool(X[tr], y[tr], group_id=q[tr]))
        oof[te] = mdl.predict(X[te])
        d = ndcg_per_feed(q[te], y[te], oof[te]) - ndcg_per_feed(q[te], y[te], b[te])
        logger.info(f"фолд {k}: Δ стекинга к ens19 {se(d)}")
    d = ndcg_per_feed(q, y, oof) - ndcg_per_feed(q, y, b)
    logger.info(f"стекинг CatBoost YetiRank, OOF: val {ndcg_per_feed(q, y, oof).mean():.5f}; Δ к ens19 {se(d)}")
    for a in (0.3, 0.5):
        mix = a * Feeds(q).z(oof) + (1 - a) * Feeds(q).z(b)
        logger.info(
            f"смесь {a:g} стекинга + {1 - a:g} ens19: Δ {se(ndcg_per_feed(q, y, mix) - ndcg_per_feed(q, y, b))}"
        )


if __name__ == "__main__":
    cli()
