"""Наш учитель на train (outputs/teachers/<name>_train.npy: среднее логитов, ленты в порядке <name>_train_feeds.npy,
кандидаты ленты в порядке parquet) -> «группа» учителя hivaze (artifacts/teachers/<out>.npy + <out>.n): сумма скоров
n членов в порядке их плоских массивов train. Тогда `05_build_teacher.py average` смешает её с их группами как ещё
n членов (центрирует по ленте и делит на общее число членов).

Шкала: наши логиты умножаются на отношение средних по лентам стандартных отклонений их учителя (--ref) и нашего,
чтобы n наших членов весили как n их. Проверка порядка — корреляция с --ref внутри лент на выборке лент.

uv run python scripts/teacher_to_hivaze.py --teacher gen3 --n 7 --out dump_our_gen3
"""

from pathlib import Path

import click
import numpy as np
import polars as pl
from loguru import logger

HVZ = Path.home() / "projects/hivaze-repo/artifacts"
OURS = Path("outputs/teachers")


def feed_stats(x: np.ndarray, off: np.ndarray, m: np.ndarray, feeds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Центрированные скоры и std по выбранным лентам (для сравнения шкал и корреляции)."""
    parts = [x[off[f] : off[f] + m[f]] for f in feeds]
    c = [p - p.mean() for p in parts]
    return np.concatenate(c), np.array([p.std() for p in parts])


@click.command()
@click.option("--teacher", required=True, help="Имя нашего учителя: outputs/teachers/<name>_train.npy.")
@click.option("--n", "n_members", type=int, required=True, help="Сколько членов считать за нашим учителем.")
@click.option("--out", required=True, help="Имя группы в artifacts/teachers hivaze (без .npy).")
@click.option("--ref", default="teacher_hvz4", help="Их учитель для шкалы и проверки порядка.")
@click.option("--sample", type=int, default=20_000, help="Лент для проверки.")
def main(teacher, n_members, out, ref, sample):
    ours = np.load(OURS / f"{teacher}_train.npy", mmap_mode="r")
    our_feeds = np.load(OURS / f"{teacher}_train_feeds.npy")
    hf = pl.read_parquet(HVZ / "data/flat/train/feeds.parquet").select("feed_id", "M", "cand_off")
    o = pl.DataFrame({"feed_id": our_feeds.astype(np.int32)}).with_row_index("k").join(hf, on="feed_id", how="left")
    if o["M"].null_count() or len(o) != len(hf):
        raise ValueError(f"ленты не совпали: у нас {len(o):,}, у них {len(hf):,}, без пары {o['M'].null_count():,}")
    o = o.sort("k")
    m = o["M"].to_numpy().astype(np.int64)
    their_off = o["cand_off"].to_numpy()
    our_off = np.concatenate([[0], np.cumsum(m)[:-1]])
    total = int(m.sum())
    if total != len(ours):
        raise ValueError(f"кандидатов у нас {len(ours):,}, по лентам их M {total:,}")
    idx = np.repeat(their_off - our_off, m) + np.arange(total)  # позиция в их порядке для каждой нашей строки
    mapped = np.empty(total, np.float32)
    mapped[idx] = ours
    logger.info(f"{total:,} кандидатов, {len(m):,} лент переставлены")

    r = np.load(HVZ / f"teachers/{ref}.npy", mmap_mode="r")
    hoff = hf["cand_off"].to_numpy()
    hm = hf["M"].to_numpy().astype(np.int64)
    rng = np.random.default_rng(0)
    pick = rng.choice(np.flatnonzero(hm >= 5), sample, replace=False)
    a, sa = feed_stats(mapped, hoff, hm, pick)
    b, sb = feed_stats(np.asarray(r), hoff, hm, pick)
    corr = float(np.corrcoef(a, b)[0, 1])
    scale = float(sb.mean() / sa.mean())
    logger.info(f"корреляция с {ref} внутри лент {corr:.4f}; std по лентам: наш {sa.mean():.3f}, их {sb.mean():.3f}")
    if corr < 0.5:
        raise ValueError(f"корреляция {corr:.3f} — порядок, похоже, не совпал")
    target = HVZ / f"teachers/{out}.npy"
    if target.exists():
        raise FileExistsError(target)
    np.save(target, (mapped * (scale * n_members)).astype(np.float32))
    target.with_suffix(".n").write_text(str(n_members))
    logger.info(f"шкала ×{scale:.3f}, {n_members} членов -> {target}")


if __name__ == "__main__":
    main()
