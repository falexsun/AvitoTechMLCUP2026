import numpy as np

from avito_cup.features.covis_seq import covis_eval, covis_train, offsets

DAY = 86400


def _arrays(feeds):
    """feeds: список (user, ts, cand, hist) -> глобальные массивы."""
    user = np.array([f[0] for f in feeds])
    ts = np.array([f[1] for f in feeds])
    n_cand = np.array([len(f[2]) for f in feeds])
    n_hist = np.array([len(f[3]) for f in feeds])
    cand = np.concatenate([np.array(f[2], np.int32) for f in feeds])
    hist = np.concatenate([np.array(f[3], np.int32) for f in feeds])
    return dict(user=user, ts=ts, hist_off=offsets(n_hist), n_hist=n_hist, hist_item=hist,
                cand_off=offsets(n_cand), n_cand=n_cand, cand_item=cand)  # fmt: skip


FEEDS = [
    (1, 100, [1], [10, 20, 30]),  # 0 S1: train, user 1
    (2, 50, [1], [10, 20]),  # 1 S2: train, user 2 — свой для Q
    (2, 200, [10, 30, 99], [20]),  # 2 Q: val, user 2
    (3, 300, [20], [10, 20]),  # 3 E: test, user 3 — позже Q
]


def _run(**kw):
    a = _arrays(FEEDS)
    out = np.zeros((len(a["cand_item"]), 3), np.float32)
    covis_eval(np.array([0, 1]), np.array([2, 3]), out=out, **a, **kw)
    return out


def test_eval_hand_computed():
    out = _run()
    q = out[2:5]  # кандидаты Q: 10, 30, 99
    np.testing.assert_allclose(q[:, 0], [1.0, 1.0, 0.0])  # сосед 20 на расстоянии 1, вес 0.95**0
    np.testing.assert_allclose(q[:, 1], np.log1p([1, 1, 0]))  # свой S2 и более поздний E пропущены
    np.testing.assert_allclose(q[0, 2], 1 / np.sqrt(2), rtol=1e-6)
    e = out[5]  # E, кандидат 20: S1 (сосед 10, d=1) + S2 (сосед 10, d=1) + Q (соседей нет)
    np.testing.assert_allclose(e[:2], [2.0, np.log1p(3)], rtol=1e-6)


def test_leaky_variant_sees_own_and_later():
    out = _run(skip_own=False, ignore_time=True)
    np.testing.assert_allclose(out[2, :2], [3.0, np.log1p(3)], rtol=1e-6)


def test_train_only_past_days():
    feeds = [
        (1, 0 * DAY + 100, [5], [5, 6]),
        (2, 1 * DAY + 100, [5], [6]),  # день 1: видит ленту дня 0
        (1, 1 * DAY + 200, [5], [6]),  # свой пользователь: снапшот дня 0 — свой, пропускается
        (3, 0 * DAY + 200, [5], [6]),  # день 0: прошлого нет
    ]
    a = _arrays(feeds)
    out = np.zeros((4, 3), np.float32)
    covis_train(np.arange(4), out=out, min_feeds=0, **a)
    np.testing.assert_allclose(out[:, 0], [0.0, 1.0, 0.0, 0.0])
    np.testing.assert_allclose(out[:, 1], np.log1p([0, 1, 0, 0]))
