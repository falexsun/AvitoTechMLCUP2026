import numpy as np
import polars as pl

from avito_cup.models import nn_ranker


def test_load_extra_order_prefix_and_nan(tmp_path, monkeypatch):
    monkeypatch.setattr(nn_ranker, "CACHE_DIR", tmp_path)
    (tmp_path / "t" / "v1").mkdir(parents=True)
    # таблица в другом порядке, с лишней лентой 9 и NaN
    pl.DataFrame(
        {
            "feed_id": [2, 9, 1, 1, 2],
            "item_id": [7, 1, 5, 3, 8],
            "nd_a": [20.0, -1.0, 10.0, float("nan"), 30.0],
            "nd_b": [2.0, -1.0, 1.0, 0.5, 3.0],
            "zz": [0.0, 0.0, 0.0, 0.0, 0.0],
        }
    ).write_parquet(tmp_path / "t" / "v1" / "train.parquet")
    feed_id = np.array([1, 2])
    m_off = np.array([0, 2, 4])
    item_id = np.array([3, 5, 8, 7])
    x = nn_ranker.load_extra("t/v1:nd_", "train", feed_id, m_off, item_id)
    assert x.dtype == np.float16
    np.testing.assert_allclose(x, [[0, 0.5], [10, 1], [30, 3], [20, 2]])


def test_load_extra_missing_key_raises(tmp_path, monkeypatch):
    import pytest

    monkeypatch.setattr(nn_ranker, "CACHE_DIR", tmp_path)
    (tmp_path / "t" / "v1").mkdir(parents=True)
    pl.DataFrame({"feed_id": [1], "item_id": [3], "nd_a": [1.0]}).write_parquet(tmp_path / "t" / "v1" / "val.parquet")
    with pytest.raises(ValueError, match="нет значений для 1"):
        nn_ranker.load_extra("t/v1", "val", np.array([1]), np.array([0, 2]), np.array([3, 4]))
