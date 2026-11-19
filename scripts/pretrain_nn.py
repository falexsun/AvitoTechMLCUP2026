"""Фаза 3: предобучение HistoryRanker на задаче «следующий контакт пользователя» по историям train + val + test.

uv run python scripts/pretrain_nn.py --name nn_pretrain --epochs 2
затем ранкер с этих весов:
uv run python scripts/train_nn.py ... --init outputs/models/<run>/model.pt

Метки лент не используются: цель — действие из самой истории (см. avito_cup.models.pretrain).
Проверка — на пользователях val (своя подвыборка, фиксированные цели и негативы): NDCG и доля цели на 1-м месте.
"""

import time

import click
import numpy as np
import torch
from loguru import logger
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from avito_cup.metrics import ndcg
from avito_cup.models.nn_ranker import build_model, listwise_loss
from avito_cup.models.pretrain import MultiSplit, PretrainCollate, PretrainData, SplitBatches
from avito_cup.paths import MODELS_DIR
from avito_cup.utils import log_experiment, run_name, seed_everything


def evaluate(model, data: PretrainData, coll: PretrainCollate, batch: int, device) -> dict:
    model.eval()
    f, t, s = [], [], []
    with torch.no_grad():
        for i in range(0, len(data), batch):
            b = coll(np.arange(i, min(i + batch, len(data))))
            target, mask = b.pop("target").numpy(), b["c_mask"].numpy()
            b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                sc = model(b).float().cpu().numpy()
            rows = np.nonzero(mask)
            f.append(rows[0] + i)
            t.append(target[rows])
            s.append(sc[rows])
    model.train()
    f, t, s = np.concatenate(f), np.concatenate(t), np.concatenate(s)
    top1 = np.mean([s[f == j].argmax() == 0 for j in np.unique(f)[:2000]])
    return {"ndcg": ndcg(f, t, s), "top1": float(top1)}


@click.command()
@click.option("--name", default="nn_pretrain")
@click.option("--epochs", type=int, default=2)
@click.option("--batch", type=int, default=128)
@click.option("--lr", type=float, default=1e-3)
@click.option("--dim", type=int, default=128)
@click.option("--layers", type=int, default=2)
@click.option("--dropout", type=float, default=0.1)
@click.option("--hist-len", type=int, default=256)
@click.option("--negatives", type=int, default=99, help="Негативов на пример (лента ранкера — ~96 кандидатов).")
@click.option("--same-cat", type=float, default=0.75, help="Доля той же категории среди нетрудных негативов.")
@click.option("--hard", type=float, default=0.0, help="Доля трудных негативов (ближайшие к цели по эмбеддингу).")
@click.option("--hard-pool", type=int, default=512, help="Из скольких действий той же категории выбирать трудные.")
@click.option(
    "--earliest-train", is_flag=True, help="train — история самой ранней ленты пользователя (без будущих позитивов)."
)
@click.option("--repeat-test", type=int, default=3, help="Сколько раз за эпоху проходить пользователей val/test.")
@click.option("--max-users", type=int, default=None, help="Подвыборка пользователей train (отладка).")
@click.option("--eval-users", type=int, default=5000)
@click.option("--evals-per-epoch", type=int, default=4)
@click.option("--ema", type=float, default=0.999)
@click.option("--workers", type=int, default=8)
@click.option("--seed", type=int, default=42)
@click.option("--notes", default="")
def main(
    name, epochs, batch, lr, dim, layers, dropout, hist_len, negatives, same_cat, hard, hard_pool, earliest_train,
    repeat_test, max_users, eval_users, evals_per_epoch, ema, workers, seed, notes,
):  # fmt: skip
    seed_everything(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run = run_name(name)
    out_dir = MODELS_DIR / run
    out_dir.mkdir(parents=True)
    # cfg в формате train_nn: build_model собирает ту же архитектуру (без covis/tab — их в предобучении нет)
    cfg = dict(
        dim=dim, layers=layers, dropout=dropout, hist_len=hist_len, epochs=epochs, batch=batch, lr=lr,
        negatives=negatives, same_cat=same_cat, hard=hard, hard_pool=hard_pool, earliest_train=earliest_train, repeat_test=repeat_test, max_users=max_users, ema=ema, seed=seed,
        pretrain=True,
    )  # fmt: skip

    t = time.time()
    splits = [
        PretrainData(s, hist_len, max_users if s == "train" else None, seed, earliest=earliest_train and s == "train")
        for s in ("train", "val", "test")
    ]
    ev = PretrainData("val", hist_len, eval_users, seed + 1)  # те же пользователи val, но цель — самое свежее действие
    logger.info(f"данные: {time.time() - t:.0f} с")

    colls = [PretrainCollate(d, negatives, same_cat, hard=hard, hard_pool=hard_pool) for d in splits]
    sampler = SplitBatches([len(d) for d in splits], batch, [1, repeat_test, repeat_test], seed)
    dl = torch.utils.data.DataLoader(
        MultiSplit(colls),
        batch_size=None,
        sampler=sampler,
        num_workers=workers,
        persistent_workers=workers > 0,
        pin_memory=True,
        prefetch_factor=4 if workers else None,
    )
    ev_coll = PretrainCollate(ev, negatives, same_cat, fixed=True, hard=hard, hard_pool=hard_pool)

    model = build_model(cfg).to(device)
    ema_model = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(ema)) if ema else None
    eval_model = ema_model.module if ema_model is not None else model
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total = epochs * len(sampler)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=total, pct_start=0.05)
    eval_every = max(1, len(sampler) // evals_per_epoch)
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"модель {n_params:,} параметров; {len(sampler):,} шагов на эпоху")
    m0 = evaluate(eval_model, ev, ev_coll, 256, device)
    logger.info(f"до обучения: ndcg {m0['ndcg']:.4f}, цель на 1-м месте {m0['top1']:.3f}")

    best, history, step = -1.0, [], 0
    for epoch in range(epochs):
        t, run_loss = time.time(), 0.0
        for i, b in enumerate(dl, 1):
            b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                scores = model(b)
            loss = listwise_loss(scores, b["target"], b["c_mask"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if ema_model is not None:
                ema_model.update_parameters(model)
            step += 1
            run_loss += loss.item()
            if i % 200 == 0:
                logger.info(
                    f"эпоха {epoch + 1} шаг {i}/{len(sampler)} loss {run_loss / 200:.4f} ({time.time() - t:.0f} с)"
                )
                run_loss = 0.0
            if i % eval_every == 0 or i == len(sampler):
                m = evaluate(eval_model, ev, ev_coll, 256, device)
                history.append({"epoch": epoch + 1, "step": step, **m})
                logger.info(
                    f"проверка: эпоха {epoch + 1} шаг {i}: ndcg {m['ndcg']:.4f}, цель на 1-м месте {m['top1']:.3f}"
                )
                if m["ndcg"] > best:
                    best = m["ndcg"]
                    torch.save({"model": eval_model.state_dict(), "cfg": cfg}, out_dir / "model.pt")
    log_experiment(run, cfg, {"ndcg_pretrain": best, "params": n_params, "history": history}, notes)
    logger.info(f"лучший ndcg предобучения {best:.4f} -> {out_dir / 'model.pt'}")


if __name__ == "__main__":
    main()
