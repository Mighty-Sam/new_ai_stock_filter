"""量增價平吃貨 篩選與交易模擬。"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.backtest.accumulation_backtest import backtest_frame, baseline_counts
from src.backtest.accumulation_simulator import simulate_accumulation_trade
from src.screener.accumulation import (
    ACC_BASE_DAYS,
    ACC_WINDOW,
    AccFrame,
    evaluate_accumulation,
)

BASE_LEN = 120  # 冷門期
WINDOW_START = BASE_LEN


def make_frame(
    window_volume: float = 400_000,
    window_drift: float = 0.002,
    after: list[float] | None = None,
    quiet_volume: float = 5_000,
) -> pd.DataFrame:
    """冷門 120 根（每日 5 張、價格 47 附近）→ 10 根放量價平 → 之後依 after 指定收盤。"""
    closes = [47.0 + 0.3 * np.sin(i / 5) for i in range(BASE_LEN)]
    vols = [quiet_volume] * BASE_LEN
    for k in range(ACC_WINDOW):
        closes.append(46.5 * (1 + window_drift) ** k)
        vols.append(window_volume)
    for c in after or []:
        closes.append(c)
        vols.append(window_volume)
    closes_arr = np.array(closes)
    opens = np.concatenate(([closes_arr[0]], closes_arr[:-1]))
    highs = np.maximum(opens, closes_arr) * 1.005
    lows = np.minimum(opens, closes_arr) * 0.995
    idx = pd.bdate_range("2025-01-01", periods=len(closes_arr))
    return pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes_arr, "volume": vols}, index=idx
    )


SIGNAL_IDX = BASE_LEN + ACC_WINDOW - 1


def test_triggers_on_sustained_volume_with_flat_price():
    f = AccFrame(make_frame())
    sig = evaluate_accumulation(f, SIGNAL_IDX, "TEST")
    assert sig is not None
    assert sig.active_days == ACC_WINDOW
    assert sig.vol_ratio == pytest.approx(80, rel=0.01)
    assert abs(sig.price_change_pct) <= 8
    assert sig.base_avg_lots == pytest.approx(5)


def test_no_signal_before_window_is_full():
    f = AccFrame(make_frame())
    assert evaluate_accumulation(f, SIGNAL_IDX - 3, "TEST") is None


def test_rejects_when_price_runs_up():
    f = AccFrame(make_frame(window_drift=0.02))  # 10 日漲約 20%
    assert evaluate_accumulation(f, SIGNAL_IDX, "TEST") is None


def test_rejects_illiquid_window():
    f = AccFrame(make_frame(window_volume=100_000, quiet_volume=1_000))  # 窗口均量 100 張 < 200 張
    assert evaluate_accumulation(f, SIGNAL_IDX, "TEST") is None


def test_rejects_single_day_spike():
    df = make_frame()
    spike_window = df.index[WINDOW_START : WINDOW_START + ACC_WINDOW]
    df.loc[spike_window, "volume"] = 5_000
    df.loc[spike_window[-1], "volume"] = 4_000_000  # 均量夠，但只有 1 天放量
    f = AccFrame(df)
    assert f.vol_ratio[SIGNAL_IDX] >= 5
    assert evaluate_accumulation(f, SIGNAL_IDX, "TEST") is None


def test_base_period_excludes_window():
    f = AccFrame(make_frame())
    # 基期只看窗口之前 ACC_BASE_DAYS 根，不能被窗口放量墊高
    assert f.base_avg[SIGNAL_IDX] == pytest.approx(5_000)
    assert ACC_BASE_DAYS + ACC_WINDOW <= SIGNAL_IDX + 1


def test_trade_trails_after_breakout():
    rally = [47 * 1.1 ** k for k in range(1, 7)]  # 連 6 根 +10%
    after = rally + [rally[-1] * 0.7] * 3  # 回檔 30%，跌破 MA10
    f = AccFrame(make_frame(after=after))
    sig = evaluate_accumulation(f, SIGNAL_IDX, "TEST")
    trade, skip, exit_idx = simulate_accumulation_trade(f, sig)
    assert skip is None
    assert trade.exit_reason == "trail_ma10"
    assert trade.return_pct > 15
    assert trade.mfe_pct is None  # 不足 40 根，不計最大漲幅


def test_trade_stops_below_box():
    after = [46.0, 44.0, 43.0]  # 箱型低點約 46.3，停損約 44.9：第 2 根收盤跌破
    f = AccFrame(make_frame(after=after))
    sig = evaluate_accumulation(f, SIGNAL_IDX, "TEST")
    trade, _, exit_idx = simulate_accumulation_trade(f, sig)
    assert trade.exit_reason == "stop"
    assert exit_idx == SIGNAL_IDX + 2
    assert trade.return_pct < 0


def test_trade_open_when_data_ends():
    f = AccFrame(make_frame(after=[47.0, 47.2]))
    sig = evaluate_accumulation(f, SIGNAL_IDX, "TEST")
    trade, _, _ = simulate_accumulation_trade(f, sig)
    assert trade.is_open
    assert trade.fwd_returns[5] is None


def test_skips_locked_limit_up_entry():
    df = make_frame(after=[50.0])
    last = df.index[-1]
    df.loc[last, ["open", "high", "low", "close"]] = 52.1  # 前收約 47.4，一字漲停 +10%
    f = AccFrame(df)
    sig = evaluate_accumulation(f, SIGNAL_IDX, "TEST")
    trade, skip, _ = simulate_accumulation_trade(f, sig)
    assert trade is None
    assert skip == "locked_limit_up"


def test_backtest_frame_does_not_reenter_while_holding():
    after = [47.0] * 50
    df = make_frame(after=after)
    trades, _, base = backtest_frame("TEST", df, None, date(2020, 1, 1), date(2030, 1, 1))
    assert len(trades) >= 1
    for a, b in zip(trades, trades[1:]):
        assert b.signal_date >= a.exit_date
    assert base["n_fwd20"] > 0


def test_baseline_counts_alignment():
    df = make_frame(after=[47.0] * 45)
    f = AccFrame(df)
    out = baseline_counts(f, date(2020, 1, 1), date(2030, 1, 1))
    assert out["n_mfe"] <= out["n_fwd20"]
