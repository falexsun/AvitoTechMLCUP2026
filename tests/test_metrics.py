import numpy as np
import pytest

from avito_cup.metrics import ndcg, ndcg_per_feed


def reference(feed_ids, targets, scores, k=None):
    """Прямой перенос независимой проверки из scripts/baselines/calculate_metrics.py."""
    out = []
    for f in np.unique(feed_ids):
        m = feed_ids == f
        labels, s = targets[m], scores[m]
        ranked = labels[np.lexsort((labels, -s))]
        ideal = np.sort(labels)[::-1]
        disc = 1 / np.log2(np.arange(len(labels)) + 2)
        den = np.dot(ideal[:k], disc[:k])
        out.append(np.dot(ranked[:k], disc[:k]) / den if den else 1.0)
    return float(np.mean(out))


def test_perfect_and_worst():
    f = np.array([1, 1, 1])
    t = np.array([1, 0, 0])
    assert ndcg(f, t, np.array([3.0, 2.0, 1.0])) == pytest.approx(1.0)
    assert ndcg(f, t, np.array([1.0, 2.0, 3.0])) == pytest.approx(1 / np.log2(4))


def test_ties_are_pessimistic():
    f = np.array([1, 1])
    t = np.array([1, 0])
    assert ndcg(f, t, np.array([0.0, 0.0])) == pytest.approx(1 / np.log2(3))


def test_no_positives_is_one():
    assert ndcg_per_feed(np.array([5, 5]), np.array([0, 0]), np.array([1.0, 2.0]))[0] == 1.0


@pytest.mark.parametrize("k", [None, 10, 30])
def test_matches_reference(k):
    rng = np.random.default_rng(0)
    feed_ids = np.repeat(np.arange(200), rng.integers(5, 60, 200))
    rng.shuffle(feed_ids)
    targets = (rng.random(len(feed_ids)) < 0.1).astype(np.int8)
    scores = rng.integers(0, 5, len(feed_ids)).astype(np.float32)  # много равных score
    assert ndcg(feed_ids, targets, scores, k) == pytest.approx(reference(feed_ids, targets, scores, k), abs=1e-12)
