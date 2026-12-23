import numpy as np
import pandas as pd

from src.data import price_fetcher
from src.data.price_fetcher import merge_price_history


def _frame(start, periods, close=100.0, freq="B"):
    idx = pd.date_range(start, periods=periods, freq=freq)
    c = np.full(periods, close, dtype=float)
    return pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "volume": 1000.0}, index=idx)


def test_short_fetch_keeps_older_history():
    old = _frame("2020-01-01", 500)
    new = _frame(old.index[400], 100)
    merged = merge_price_history(old, new)
    assert merged.index[0] == old.index[0]
    assert merged.index[-1] == new.index[-1]
    assert merged.index.is_unique and merged.index.is_monotonic_increasing
    assert len(merged) == 500


def test_older_prices_rescaled_to_new_adjustment():
    old = _frame("2020-01-01", 300, close=100.0)
    new = _frame(old.index[200], 120, close=98.0)  # 除權息後整段重新還權
    merged = merge_price_history(old, new)
    assert np.allclose(merged.loc[: old.index[199], "close"], 98.0)
    assert np.allclose(merged.loc[: old.index[199], "volume"], 1000.0)
    assert np.allclose(merged.loc[new.index, "close"], 98.0)


def test_large_gap_without_overlap_does_not_merge():
    old = _frame("2020-01-01", 100)
    new = _frame("2021-06-01", 50)
    assert merge_price_history(old, new).index[0] == new.index[0]


def test_small_gap_without_overlap_merges_unscaled():
    old = _frame("2020-01-01", 100)
    new = _frame(old.index[-1] + pd.Timedelta(days=3), 50, close=90.0)
    merged = merge_price_history(old, new)
    assert merged.index[0] == old.index[0]
    assert merged.loc[old.index[0], "close"] == 100.0


def test_nan_price_rows_dropped():
    old = _frame("2020-01-01", 100)
    new = _frame(old.index[90], 20)
    new.iloc[-1, :4] = np.nan
    merged = merge_price_history(old, new)
    assert merged[["open", "high", "low", "close"]].notna().all().all()
    assert len(merged) == 109


def test_save_price_cache_merges_on_disk(tmp_path, monkeypatch):
    monkeypatch.setattr(price_fetcher, "PRICE_CACHE_DIR", tmp_path)
    old = _frame("2020-01-01", 400)
    price_fetcher._save_price_cache("9999", old)
    price_fetcher._save_price_cache("9999", _frame(old.index[350], 80))
    saved = pd.read_parquet(tmp_path / "9999.parquet")
    assert saved.index[0] == old.index[0]
    assert len(saved) == 430
