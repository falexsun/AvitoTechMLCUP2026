"""Семантические ID объявлений (по мотивам «Better Generalization with Semantic IDs», arXiv 2306.08121).

Два уровня кодов по готовым эмбеддингам (как в данных: int8 -> нормированный float32): сферический k-means на K1
центров, затем k-means остатков на K2 центров. Код объявления — (c1, c2); в модели — обучаемые строки для c1 и для пары
(c1, c2), так похожие объявления (в т. ч. новые, которых нет в train) делят параметры. Коды считаются в самой модели
по эмбеддингу кандидата / события истории, отдельной таблицы item_id -> код не нужно.

Выборка — из всех трёх сплитов (метки не используются): test «холоднее» train, его объявления тоже должны попасть в центры.

uv run python scripts/build_sid.py --out sid/v1 --k1 512 --k2 64
-> CACHE_DIR/sid/v1.pt: {"c1": (K1, 128), "c2": (K2, 128)}; дальше train_nn.py --sid sid/v1
"""

import click
import numpy as np
import torch
from loguru import logger

from avito_cup.data import load_item_embeddings
from avito_cup.paths import CACHE_DIR


def sample(split: str, n: int, rng) -> np.ndarray:
    emb = load_item_embeddings(split)
    idx = np.sort(rng.choice(len(emb), size=min(n, len(emb)), replace=False))
    v = np.asarray(emb[idx], dtype=np.float32)
    v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)
    return v


def kmeans(x: torch.Tensor, k: int, iters: int, spherical: bool, seed: int) -> torch.Tensor:
    g = torch.Generator(device=x.device).manual_seed(seed)
    c = x[torch.randperm(len(x), device=x.device, generator=g)[:k]].clone()
    for it in range(iters):
        a = assign(x, c, spherical)
        s = torch.zeros_like(c).index_add_(0, a, x)
        n = torch.bincount(a, minlength=k).float()
        empty = n == 0
        c = torch.where(
            empty[:, None], x[torch.randint(len(x), (k,), device=x.device, generator=g)], s / n.clamp_min(1)[:, None]
        )
        if spherical:
            c = c / c.norm(dim=1, keepdim=True).clamp_min(1e-6)
        if it % 5 == 0 or it == iters - 1:
            logger.info(f"k={k} итерация {it}: пустых {int(empty.sum())}, макс. размер {int(n.max())}")
    return c


def assign(x: torch.Tensor, c: torch.Tensor, spherical: bool, chunk: int = 1 << 18) -> torch.Tensor:
    out = []
    for i in range(0, len(x), chunk):
        xb = x[i : i + chunk]
        sc = xb @ c.T if spherical else xb @ c.T - 0.5 * (c * c).sum(1)[None]
        out.append(sc.argmax(1))
    return torch.cat(out)


@click.command()
@click.option("--out", default="sid/v1")
@click.option("--k1", type=int, default=512)
@click.option("--k2", type=int, default=64)
@click.option("--n-train", type=int, default=2_000_000)
@click.option("--n-other", type=int, default=1_000_000, help="Из val и из test.")
@click.option("--iters", type=int, default=25)
@click.option("--seed", type=int, default=0)
def main(out, k1, k2, n_train, n_other, iters, seed):
    rng = np.random.default_rng(seed)
    x = np.concatenate([sample("train", n_train, rng), sample("val", n_other, rng), sample("test", n_other, rng)])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.from_numpy(x).to(device)
    logger.info(f"выборка {len(x):,} эмбеддингов")
    c1 = kmeans(x, k1, iters, True, seed)
    a1 = assign(x, c1, True)
    r = x - c1[a1]
    c2 = kmeans(r, k2, iters, False, seed + 1)
    a2 = assign(r, c2, False)
    pair = torch.bincount(a1 * k2 + a2, minlength=k1 * k2)
    q = (r - c2[a2]).norm(dim=1)
    logger.info(
        f"ошибка восстановления: после c1 {r.norm(dim=1).mean():.3f}, после c2 {q.mean():.3f}; "
        f"занято пар {int((pair > 0).sum())} из {k1 * k2}, медиана объявлений в паре {float(pair[pair > 0].median()):.0f}"
    )
    path = CACHE_DIR / f"{out}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"c1": c1.cpu(), "c2": c2.cpu()}, path)
    logger.info(f"-> {path}")


if __name__ == "__main__":
    main()
