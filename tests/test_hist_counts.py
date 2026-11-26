import numpy as np

from avito_cup.features.hist_counts import hist_count_features


def _feeds(feeds):
    """feeds: список (user, ts, cand, hist_items, hist_types)."""
    cols = list(zip(*feeds, strict=True))
    return dict(
        user_id=np.array(cols[0]),
        timestamp=np.array(cols[1]),
        n_cand=np.array([len(c) for c in cols[2]]),
        n_hist=np.array([len(h) for h in cols[3]]),
        cand_item=np.concatenate([np.array(c, np.int32) for c in cols[2]]),
        hist_item=np.concatenate([np.array(h, np.int32) for h in cols[3]]),
        hist_type=np.concatenate([np.array(t, np.int8) for t in cols[4]]),
    )


FEEDS = [
    (1, 10, [5, 7], [5, 6], [1, 2]),  # A: позже у того же пользователя — B
    (1, 20, [5, 6], [7, 5, 6], [2, 1, 1]),  # B
    (2, 15, [5, 6, 7], [5], [3]),  # C: другой пользователь, его поздние снапшоты не вычитаются у u=1
    (0, 5, [7], [7], [1]),  # D: аноним — без вычитания
]


def test_hand_computed():
    got = np.expm1(hist_count_features(**_feeds(FEEDS))).round().astype(int)
    #             all et1 et2 et3 et4
    expected = [
        [2, 1, 0, 1, 0],  # A, 5: N=(3,2,0,1,0) минус B=(1,1,0,0,0)
        [1, 1, 0, 0, 0],  # A, 7: N=(2,1,1,0,0) минус B=(1,0,1,0,0)
        [3, 2, 0, 1, 0],  # B, 5
        [2, 1, 1, 0, 0],  # B, 6
        [3, 2, 0, 1, 0],  # C, 5
        [2, 1, 1, 0, 0],  # C, 6
        [2, 1, 1, 0, 0],  # C, 7
        [2, 1, 1, 0, 0],  # D, 7
    ]
    np.testing.assert_array_equal(got, expected)


def test_no_subtraction_and_equal_timestamps():
    raw = np.expm1(hist_count_features(**_feeds(FEEDS), subtract=False)).round().astype(int)
    assert raw[0].tolist() == [3, 2, 0, 1, 0]
    # две ленты одного пользователя в одну секунду не считаются «позже» друг друга
    same = [(3, 7, [9], [9], [1]), (3, 7, [9], [9], [1]), (3, 8, [9], [9, 9], [1, 2])]
    got = np.expm1(hist_count_features(**_feeds(same))).round().astype(int)
    assert got[:, 0].tolist() == [2, 2, 4]
    assert got[:, 1].tolist() == [2, 2, 3]
