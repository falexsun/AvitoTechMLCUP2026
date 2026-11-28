import numpy as np

from avito_cup.features.feed_context import NAMES, feed_context


def _e(*pairs):
    v = np.zeros(128, np.float32)
    for k, x in pairs:
        v[k] = x
    return v


def test_hand_computed():
    # кандидаты: c0 = e0, c1 ≈ e0 (почти-дубликат), c2 = e1, c3 — без эмбеддинга; история: e0 (тип 1), e1 (тип 2)
    table = np.stack([_e((0, 1)), _e((0, 1), (3, 0.1)), _e((1, 1)), _e((0, 1)), _e((1, 1))]) * 50
    got = feed_context(
        cand_off=[0], n_cand=[4], hist_off=[0], n_hist=[2], cand_emb=[0, 1, 2, -1], hist_emb=[3, 4],
        hist_type=[1, 2], table=table, user=_e((1, 3))[None], f1=np.zeros(4, np.float32),
    )  # fmt: skip
    c = {n: got[:, i] for i, n in enumerate(NAMES)}
    d = 1 / np.sqrt(1.01)
    np.testing.assert_allclose(c["nd_max"], [d, d, 0, 0], atol=1e-5)
    np.testing.assert_allclose(c["nd_knn_h"][:2], [d, 1], atol=1e-4)  # сосед-дубликат весит почти всё
    np.testing.assert_allclose(c["nd_top5u"][0], d / 2, atol=1e-5)  # c2 (u=1) и c1 (u=0)
    fm = np.array([1 + d, 1.0, 0.1 * d]) / np.linalg.norm([1 + d, 1.0, 0.1 * d])  # центр ленты: (e0, e1, e3)
    np.testing.assert_allclose(c["nd_ucent"][2], 1 - fm[1], atol=1e-5)
    np.testing.assert_allclose(c["hn_top1w"][:3], [1 / 1.85, 0, 0.85 / 1.85], atol=1e-5)
    np.testing.assert_allclose(c["hn_e1_rrw"][:3], [1, 1 / 2, 1 / 3], atol=1e-5)
    np.testing.assert_allclose(c["ht_max1"][:3], [1, d, 0], atol=1e-5)
    np.testing.assert_allclose(c["ht_max2"][:3], [0, 0, 1], atol=1e-5)
    np.testing.assert_allclose(c["ht_n1"], np.log1p(1), atol=1e-6)
    np.testing.assert_allclose(c["ht_n3"], 0)
    np.testing.assert_array_equal(c["fc_noemb"], [0, 0, 0, 1])
    assert np.all(got[3, : NAMES.index("ht_n1")] == 0)  # без эмбеддинга — нули
    assert np.isfinite(got).all()


def test_empty_history():
    got = feed_context([0], [2], [0], [0], [0, 1], np.zeros(0, int), np.zeros(0, int),
                       np.eye(2, 128, dtype=np.float32), np.zeros((1, 128), np.float32), np.zeros(2, np.float32))  # fmt: skip
    assert np.isfinite(got).all()
    assert got[:, NAMES.index("nd_max")].tolist() == [0, 0]
