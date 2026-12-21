"""高檔收斂洗盤 交易模擬、月營收、處置股/本益比工具單元測試。"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from src.backtest.high_base_backtest import backtest_frame
from src.backtest.high_base_simulator import (
    SKIP_LOCKED_LIMIT_UP,
    SKIP_OPEN_FAR_FROM_MA5,
    SKIP_WEAK_CLOSE,
    simulate_high_base_trade,
)
from src.data.market_flags import disposal_codes_from_rows, industry_pe_medians, parse_disposal_period
from src.data.monthly_revenue import normalize_revenue_rows, revenue_yoy_as_of
from src.data.stock_metadata import StockMetadata
from src.screener import high_base as hb

FIXTURE = Path(__file__).parent / "fixtures" / "high_base_6590.csv"

_BOX = hb.HighBaseBox(
    start_date=pd.Timestamp("2025-01-01"),
    end_date=pd.Timestamp("2025-01-01"),
    length=12,
    peak_high=110.0,
    rally_low=70.0,
    rally_gain_pct=57.0,
    top_close=100.0,
    low=90.0,
    mid=100.0,
    range_first_pct=20.0,
    range_second_pct=8.0,
    ma_spread_min_pct=1.0,
    down_volume_avg=1.0,
    up_volume_avg=2.0,
)


def _frame(bars) -> hb.HBFrame:
    """bars: (open, high, low, close, ma5, ma10)。"""
    rows = [
        {"open": o, "high": h, "low": l, "close": c, "volume": 1e6, "ma5": m5, "ma10": m10, "ma20": m10, "ma60": m10}
        for o, h, l, c, m5, m10 in bars
    ]
    return hb.HBFrame(pd.DataFrame(rows, index=pd.bdate_range("2025-03-03", periods=len(rows))))


def _signal(f: hb.HBFrame, kind: str, stop: float, idx: int = 0) -> hb.HighBaseSignal:
    return hb.HighBaseSignal(
        stock_code="X",
        kind=kind,
        signal_date=f.index[idx],
        open=f.open[idx],
        high=f.high[idx],
        low=f.low[idx],
        close=f.close[idx],
        volume=1e6,
        ma5=f.ma5[idx],
        ma10=f.ma10[idx],
        ma20=f.ma20[idx],
        ma60=f.ma60[idx],
        daily_gain_pct=0.0,
        volume_ratio_5d=1.0,
        box=_BOX,
        stop_loss_price=stop,
        alt_stop_price=None,
        above_box_top=True,
        risk_pct=5.0,
    )


def test_stop_loss_exits_full_position_at_close():
    f = _frame([(99, 101, 98, 100, 97, 94), (100, 101, 95, 96, 95, 90), (96, 97, 93, 94, 95, 90)])
    trade, skip, exit_idx = simulate_high_base_trade(f, _signal(f, hb.KIND_A, stop=95.0))
    assert skip is None
    assert trade.exit_reason == "stop"
    assert trade.entry_price == pytest.approx(100.0)
    assert trade.return_pct == pytest.approx(-6.0)
    assert exit_idx == 2


def test_close_below_ma5_sells_half_then_ma10_clears():
    f = _frame(
        [
            (99, 101, 98, 100, 97, 94),
            (100, 106, 100, 105, 103, 100),
            (105, 105, 101, 102, 104, 100),  # 破 MA5 → 減碼一半 @102
            (102, 102, 98, 99, 103, 100),  # 破 MA10 → 剩餘出清 @99
        ]
    )
    trade, _, _ = simulate_high_base_trade(f, _signal(f, hb.KIND_A, stop=90.0))
    assert trade.exit_reason == "trail_ma10"
    assert trade.half_exit_price == pytest.approx(102.0)
    assert trade.half_exit_date == f.index[2].date()
    assert trade.exit_price == pytest.approx(100.5)
    assert trade.return_pct == pytest.approx(0.5)


def test_entry_b_skips_locked_limit_up_next_day():
    f = _frame([(95, 101, 95, 100, 97, 94), (110, 110, 110, 110, 100, 96), (110, 115, 108, 112, 103, 98)])
    trade, skip, _ = simulate_high_base_trade(f, _signal(f, hb.KIND_B, stop=95.0))
    assert trade is None
    assert skip == SKIP_LOCKED_LIMIT_UP


def test_entry_b_buys_next_open_and_checks_same_day_close():
    f = _frame([(95, 101, 95, 100, 97, 94), (101, 102, 93, 94, 97, 94.5)])
    trade, _, _ = simulate_high_base_trade(f, _signal(f, hb.KIND_B, stop=95.0))
    assert trade.entry_price == pytest.approx(101.0)
    assert trade.entry_date == f.index[1].date()
    assert trade.exit_reason == "stop"


def test_open_far_above_prev_ma5_skips_entry():
    # B：隔日開盤 106，前一日 MA5 100 → 乖離 6%
    f = _frame([(99, 101, 98, 100, 100, 94), (106, 108, 105, 107, 101, 95), (107, 109, 106, 108, 103, 96)])
    sig = _signal(f, hb.KIND_B, stop=98.0)
    trade, skip, _ = simulate_high_base_trade(f, sig, max_open_ma5_gap_pct=5.0)
    assert trade is None and skip == SKIP_OPEN_FAR_FROM_MA5
    trade, skip, _ = simulate_high_base_trade(f, sig, max_open_ma5_gap_pct=8.0)
    assert skip is None and trade is not None


def test_weak_close_b_sells_same_day():
    # B：隔日開盤 101 買進，收 102 低於 (106+99)/2=102.5 → 當天收盤出場
    f = _frame([(99, 101, 98, 100, 99, 94), (101, 106, 99, 102, 100, 95), (102, 110, 101, 109, 102, 96)])
    trade, skip, exit_idx = simulate_high_base_trade(f, _signal(f, hb.KIND_B, stop=98.0), weak_close_exit=True)
    assert skip is None
    assert trade.exit_reason == "weak_close"
    assert exit_idx == 1 and trade.hold_days == 1
    assert trade.return_pct == pytest.approx((102 / 101 - 1) * 100, abs=0.01)


def test_weak_close_a_skips_entry():
    # A：收盤買進，收 100 低於 (106+98)/2=102 → 買之前就知道收弱，不進場
    f = _frame([(99, 106, 98, 100, 99, 94), (100, 103, 99, 102, 100, 95)])
    trade, skip, _ = simulate_high_base_trade(f, _signal(f, hb.KIND_A, stop=97.0), weak_close_exit=True)
    assert trade is None and skip == SKIP_WEAK_CLOSE


def test_timeout_and_open_position():
    bars = [(99, 101, 98, 100, 97, 94)] + [(100 + i, 102 + i, 99 + i, 101 + i, 98, 95) for i in range(5)]
    f = _frame(bars)
    trade, _, exit_idx = simulate_high_base_trade(f, _signal(f, hb.KIND_A, stop=90.0), max_hold_days=3)
    assert trade.exit_reason == "timeout"
    assert exit_idx == 3
    trade, _, _ = simulate_high_base_trade(f, _signal(f, hb.KIND_A, stop=90.0), max_hold_days=60)
    assert trade.exit_reason == "open"
    assert trade.is_open


def test_6590_backtest_holds_from_dec3():
    raw = pd.read_csv(FIXTURE, index_col="date", parse_dates=True)
    trades, _ = backtest_frame("6590", raw, None, date(2026, 11, 1), date(2026, 12, 18))
    assert len(trades) == 1
    trade = trades[0]
    assert trade.entry_type == hb.KIND_AB
    assert trade.entry_date == date(2026, 12, 3)
    assert trade.entry_price == pytest.approx(96.7)
    assert trade.is_open
    assert trade.return_pct == pytest.approx(110.96, abs=0.01)


# ---- 月營收 ----


def _rev(year, month, revenue, created=None):
    return {"revenue_year": year, "revenue_month": month, "revenue": revenue, "create_time": created}


def test_revenue_yoy_uses_only_published_months():
    df = normalize_revenue_rows(
        [
            _rev(2025, 10, 100.0, "2025-11-08"),
            _rev(2025, 11, 100.0, "2025-12-08"),
            _rev(2026, 10, 120.0, "2026-11-06"),
            _rev(2026, 11, 150.0, "2026-12-05"),
        ]
    )
    before = revenue_yoy_as_of(df, date(2026, 12, 3))
    assert (before.year, before.month, before.yoy_pct) == (2026, 10, 20.0)
    after = revenue_yoy_as_of(df, date(2026, 12, 5))
    assert (after.month, after.yoy_pct) == (11, 50.0)


def test_revenue_availability_capped_at_statutory_deadline():
    df = normalize_revenue_rows([_rev(2024, 12, 100.0, "2025-03-01")])
    assert df.iloc[0]["available_date"] == date(2025, 1, 10)


def test_revenue_yoy_none_without_prior_year():
    df = normalize_revenue_rows([_rev(2026, 11, 150.0, "2026-12-05")])
    assert revenue_yoy_as_of(df, date(2026, 12, 20)) is None


# ---- 處置股 / 本益比 ----


def test_parse_disposal_period_both_formats():
    assert parse_disposal_period("1151215~1151221") == (date(2026, 12, 15), date(2026, 12, 21))
    assert parse_disposal_period("115/12/21～115/12/28") == (date(2026, 12, 21), date(2026, 12, 28))
    assert parse_disposal_period("") is None


def test_disposal_codes_only_active_periods():
    rows = [
        {"SecuritiesCompanyCode": "6590", "DispositionPeriod": "1151215~1151221"},
        {"SecuritiesCompanyCode": "3529", "DispositionPeriod": "1151214~1151218"},
        {"Code": "2330", "DispositionPeriod": "115/12/21～115/12/28"},
    ]
    assert disposal_codes_from_rows(rows, date(2026, 12, 21)) == {"6590", "2330"}


def test_industry_pe_median_requires_enough_peers():
    metadata = {str(i): StockMetadata("A", ()) for i in range(5)}
    metadata["9"] = StockMetadata("B", ())
    pe = {str(i): float(10 + i) for i in range(5)}
    pe["9"] = 30.0
    assert industry_pe_medians(pe, metadata) == {"A": 12.0}


def test_trail_exit_ma20_holds_through_ma10_break():
    bars = [
        (99, 101, 98, 100, 97, 94),
        (100, 106, 100, 105, 103, 100),
        (105, 105, 98, 99, 103, 100),  # 破 MA5（減碼）也破 MA10，但 MA20 在 95
        (99, 104, 99, 103, 102, 100),
        (103, 103, 93, 94, 101, 99),  # 破 MA20 → 出清
    ]
    rows = [
        {"open": o, "high": h, "low": l, "close": c, "volume": 1e6, "ma5": m5, "ma10": m10, "ma20": 95.0, "ma60": 90.0}
        for o, h, l, c, m5, m10 in bars
    ]
    f = hb.HBFrame(pd.DataFrame(rows, index=pd.bdate_range("2025-03-03", periods=len(rows))))
    trade, _, exit_idx = simulate_high_base_trade(f, _signal(f, hb.KIND_A, stop=90.0), trail_exit_ma="ma20")
    assert trade.exit_reason == "trail_ma20"
    assert exit_idx == 4
    assert trade.half_exit_price == pytest.approx(99.0)
    assert trade.exit_price == pytest.approx(96.5)
    with pytest.raises(ValueError):
        simulate_high_base_trade(f, _signal(f, hb.KIND_A, stop=90.0), trail_exit_ma="ma60")


def test_backtest_entry_kinds_filter():
    raw = pd.read_csv(FIXTURE, index_col="date", parse_dates=True)
    only_b, _ = backtest_frame("6590", raw, None, date(2026, 11, 1), date(2026, 12, 18), entry_kinds=[hb.KIND_B])
    assert only_b == []
    only_ab, _ = backtest_frame(
        "6590", raw, None, date(2026, 11, 1), date(2026, 12, 18), entry_kinds=[hb.KIND_AB], trail_exit_ma="ma20"
    )
    assert [t.entry_date for t in only_ab] == [date(2026, 12, 3)]


def test_config_tag_only_for_non_default():
    from src.backtest.high_base_backtest import config_tag

    assert config_tag(None, "ma10") is None
    assert config_tag(["A+B"], "ma20") == "ab_ma20"


def test_market_regime_filter_blocks_entries_in_downtrend():
    from src.screener.high_base import market_regime_ok, prepare_market_regime

    raw = pd.read_csv(FIXTURE, index_col="date", parse_dates=True)
    days = pd.bdate_range("2026-06-01", "2026-12-31")
    falling = pd.DataFrame({"close": [200.0 - 0.5 * i for i in range(len(days))]}, index=days)
    rising = pd.DataFrame({"close": [100.0 + 0.5 * i for i in range(len(days))]}, index=days)

    down, up = prepare_market_regime(falling), prepare_market_regime(rising)
    assert market_regime_ok(down, pd.Timestamp("2026-12-03")) is False
    assert market_regime_ok(up, pd.Timestamp("2026-12-03")) is True
    assert market_regime_ok(up, pd.Timestamp("2026-06-02")) is None  # MA60 暖身不足

    blocked, skipped = backtest_frame("6590", raw, None, date(2026, 11, 1), date(2026, 12, 18), market_regime=down)
    assert blocked == [] and skipped["market_filter"] >= 1
    allowed, _ = backtest_frame("6590", raw, None, date(2026, 11, 1), date(2026, 12, 18), market_regime=up)
    assert [t.entry_date for t in allowed] == [date(2026, 12, 3)]


def test_config_tag_market_filter():
    from src.backtest.high_base_backtest import config_tag

    assert config_tag(None, "ma10", market_filter=True) == "mkt"
    assert config_tag(["A+B"], "ma20", market_filter=True) == "ab_ma20_mkt"
    assert config_tag(None, "ma10", min_risk_pct=8.0, half_tp_r=1.5) == "risk8_htp1.5"
    assert config_tag(["A+B"], "ma20", True, 8.0, None) == "ab_ma20_mkt_risk8"
    assert config_tag(None, "ma10", min_risk_pct=8.0, half_tp_r=1.5, early_exit=True) == "risk8_htp1.5_early"


def test_half_tp_sells_half_at_target_then_trails_ma10():
    # A：收盤 100 買進、停損 90 → 1.5R 停利 115；隔日最高 116 賣半，第三天收盤 108 < MA10 110 出清
    f = _frame([
        (99, 101, 98, 100, 97, 94),
        (101, 116, 100, 112, 103, 100),
        (112, 113, 107, 108, 109, 110),
    ])
    trade, skip, exit_idx = simulate_high_base_trade(f, _signal(f, hb.KIND_A, stop=90.0), half_tp_r=1.5)
    assert skip is None and exit_idx == 2
    assert trade.take_profit_price == pytest.approx(115.0)
    assert trade.half_exit_date == f.index[1].date() and trade.half_exit_price == pytest.approx(115.0)
    assert trade.exit_reason == "trail_ma10"
    assert trade.return_pct == pytest.approx(11.5)  # (115 + 108) / 2 / 100 - 1


def test_half_tp_ignores_ma10_before_target_and_stops_intraday():
    # 賣半前跌破 MA10 不出場；之後盤中最低 89 碰停損 90 → 以 90 全出
    f = _frame([
        (99, 101, 98, 100, 97, 94),
        (99, 100, 95, 96, 99, 99),
        (96, 97, 89, 93, 97, 98),
    ])
    trade, _, exit_idx = simulate_high_base_trade(f, _signal(f, hb.KIND_A, stop=90.0), half_tp_r=1.5)
    assert exit_idx == 2 and trade.exit_reason == "stop"
    assert trade.half_exit_date is None
    assert trade.return_pct == pytest.approx(-10.0)


def test_half_tp_gap_down_below_stop_fills_at_open():
    f = _frame([(99, 101, 98, 100, 97, 94), (85, 88, 84, 87, 95, 96)])
    trade, _, _ = simulate_high_base_trade(f, _signal(f, hb.KIND_A, stop=90.0), half_tp_r=1.5)
    assert trade.exit_reason == "stop" and trade.return_pct == pytest.approx(-15.0)


def test_half_tp_same_day_stop_and_target_assumes_stop_first():
    f = _frame([(99, 101, 98, 100, 97, 94), (100, 116, 89, 110, 100, 98)])
    trade, _, _ = simulate_high_base_trade(f, _signal(f, hb.KIND_A, stop=90.0), half_tp_r=1.5)
    assert trade.exit_reason == "stop" and trade.half_exit_date is None


def test_early_exit_gap_down_next_day_sells_at_open():
    # A：收盤 100 買進、停損 90；隔天開 97.5（低於 100×0.98=98）→ 開盤停損
    f = _frame([(99, 101, 98, 100, 97, 94), (97.5, 99, 96, 98, 98, 95), (98, 116, 97, 115, 99, 96)])
    kw = dict(half_tp_r=1.5, early_gap_pct=2.0, early_black_pct=3.0)
    trade, _, exit_idx = simulate_high_base_trade(f, _signal(f, hb.KIND_A, stop=90.0), **kw)
    assert exit_idx == 1 and trade.exit_reason == "early_gap"
    assert trade.return_pct == pytest.approx(-2.5)


def test_early_exit_big_black_candle_next_day_sells_at_close():
    # 隔天開 101、收 97：收黑實體 4% ≥ 3% → 收盤停損
    f = _frame([(99, 101, 98, 100, 97, 94), (101, 102, 96, 97, 98, 95), (97, 116, 96, 115, 99, 96)])
    trade, _, exit_idx = simulate_high_base_trade(
        f, _signal(f, hb.KIND_A, stop=90.0), half_tp_r=1.5, early_gap_pct=2.0, early_black_pct=3.0
    )
    assert exit_idx == 1 and trade.exit_reason == "early_black"
    assert trade.return_pct == pytest.approx(-3.0)


def test_early_exit_only_checks_first_day_after_entry():
    # 隔天小紅 K；第二天才收大黑 K → 不提早出場，之後碰停利
    f = _frame([
        (99, 101, 98, 100, 97, 94),
        (100, 103, 99, 102, 98, 95),
        (102, 103, 96, 97, 99, 96),
        (97, 116, 97, 115, 100, 97),
    ])
    trade, _, _ = simulate_high_base_trade(
        f, _signal(f, hb.KIND_A, stop=90.0), half_tp_r=1.5, early_gap_pct=2.0, early_black_pct=3.0
    )
    assert trade.exit_reason not in ("early_gap", "early_black")
    assert trade.half_exit_date == f.index[3].date()


def test_early_exit_b_entry_checks_day_after_buy_day():
    # B：隔日（index 1）開盤買進當天收大黑不算；index 2 開低 ≥ 2% 才停損
    f = _frame([
        (99, 101, 98, 100, 97, 94),
        (101, 102, 96, 97, 98, 95),
        (94, 96, 93, 95, 98, 95),
    ])
    trade, _, exit_idx = simulate_high_base_trade(
        f, _signal(f, hb.KIND_B, stop=90.0), half_tp_r=1.5, early_gap_pct=2.0, early_black_pct=3.0
    )
    assert exit_idx == 2 and trade.exit_reason == "early_gap"


def test_early_exit_requires_half_tp():
    f = _frame([(99, 101, 98, 100, 97, 94), (100, 101, 99, 100, 98, 95)])
    with pytest.raises(ValueError):
        simulate_high_base_trade(f, _signal(f, hb.KIND_A, stop=90.0), early_gap_pct=2.0)


def test_min_risk_filter_skips_tight_stops():
    raw = pd.read_csv(FIXTURE, index_col="date", parse_dates=True)
    kept, _ = backtest_frame("6590", raw, None, date(2026, 11, 1), date(2026, 12, 18), min_risk_pct=8.0)
    assert [t.entry_date for t in kept] == [date(2026, 12, 3)]  # 12/3 停損距離 10%
    none, skipped = backtest_frame("6590", raw, None, date(2026, 11, 1), date(2026, 12, 18), min_risk_pct=12.0)
    assert none == [] and skipped["risk_below_min"] >= 1
