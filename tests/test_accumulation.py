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


# ---------------------------------------------------------------- 規則變體

from src.backtest import accumulation_backtest as acc_bt  # noqa: E402
from src.backtest.accumulation_backtest import AccConfig  # noqa: E402

WIDE = (date(2020, 1, 1), date(2030, 1, 1))


def test_ma60_filter_skips_falling_trend():
    df = make_frame(after=[47.0] * 45)
    # 冷門期改成一路下跌（60 → 47），MA60 在吃貨窗口仍往下
    base_idx = df.index[:BASE_LEN]
    falling = np.linspace(60, 47.2, BASE_LEN)
    df.loc[base_idx, ["open", "close"]] = np.column_stack([falling, falling])
    df.loc[base_idx, "high"] = falling * 1.005
    df.loc[base_idx, "low"] = falling * 0.995
    plain, _, _ = backtest_frame("TEST", df, None, *WIDE)
    filtered, skipped, _ = backtest_frame("TEST", df, None, *WIDE, config=AccConfig(ma60_filter=True))
    assert plain and plain[0].ma60_slope_pct < 0
    assert not filtered
    assert skipped["ma60_falling"] > 0


def test_breakout_entry_waits_for_close_above_box():
    after = [47.0, 47.1, 49.5, 50.0, 50.5, 51.0]
    df = make_frame(after=after)
    trades, _, _ = backtest_frame("TEST", df, None, *WIDE, config=AccConfig(breakout_entry=True))
    assert len(trades) == 1
    t = trades[0]
    breakout_day = df.index[BASE_LEN + ACC_WINDOW + 2].date()  # 收 49.5 那根
    assert t.signal_date == breakout_day
    assert t.setup_date < t.signal_date
    assert t.entry_date == df.index[BASE_LEN + ACC_WINDOW + 3].date()
    assert t.entry_price == pytest.approx(49.5)  # make_frame 的開盤 = 前一根收盤


def test_breakout_entry_no_trade_without_breakout():
    df = make_frame(after=[47.0] * 30)
    trades, skipped, _ = backtest_frame("TEST", df, None, *WIDE, config=AccConfig(breakout_entry=True))
    assert not trades
    assert skipped["no_breakout"] + skipped["breakout_pending"] >= 1


def test_breakout_requires_volume():
    df = make_frame(after=[47.0, 49.5, 50.0, 50.5])
    df.loc[df.index[BASE_LEN + ACC_WINDOW + 1], "volume"] = 10_000  # 突破日只有 10 張（< 基期 5 張 × 3）
    df.loc[df.index[BASE_LEN + ACC_WINDOW + 2 :], "volume"] = 10_000
    trades, _, _ = backtest_frame("TEST", df, None, *WIDE, config=AccConfig(breakout_entry=True))
    assert not trades


def test_load_history_bypasses_short_cache(monkeypatch):
    short = make_frame().tail(80)
    long = make_frame()
    calls = {}

    def fake_fetch(self, code, **kwargs):
        calls.update(kwargs)
        return long

    saved = {}
    monkeypatch.setattr(acc_bt, "_load_price_cache", lambda code: short)
    monkeypatch.setattr(acc_bt.PriceFetcher, "fetch", fake_fetch)
    monkeypatch.setattr(acc_bt, "_save_price_cache", lambda code, df: saved.setdefault(code, df))
    out = acc_bt.load_history("TEST", date(2025, 3, 1))
    assert calls["use_cache"] is False
    assert len(out) == len(long)
    assert "TEST" in saved


def test_config_tags_and_paths():
    assert AccConfig().tag is None
    assert AccConfig(True, True).tag == "ma60_breakout"
    summary, trades = acc_bt.output_paths(False, "ma60")
    assert summary.name == "accumulation_backtest_summary_ma60_subset.json"
    assert acc_bt.output_paths(True)[0] == acc_bt.SUMMARY_PATH


def test_control_group_trades_box_breakout_without_accumulation():
    # 沒有放量的普通窄幅箱型（窗口量 = 冷門期量），之後放量突破
    df = make_frame(window_volume=300_000, quiet_volume=300_000, after=[47.0, 49.5, 50.0, 50.5])
    df.loc[df.index[BASE_LEN + ACC_WINDOW + 1], "volume"] = 1_000_000  # 突破日 ≥ 3× 基期
    accum, _, _ = backtest_frame("TEST", df, None, *WIDE, config=AccConfig(breakout_entry=True))
    control, _, _ = backtest_frame(
        "TEST", df, None, *WIDE, config=AccConfig(breakout_entry=True, require_accumulation=False)
    )
    assert not accum
    assert len(control) == 1
    assert AccConfig(breakout_entry=True, require_accumulation=False).tag == "control_breakout"


def test_skips_trade_with_missing_exit_price():
    df = make_frame(after=[47.0, 47.2, 47.1])
    df.loc[df.index[-1], "close"] = np.nan  # 資料結束那根收盤缺值
    f = AccFrame(df)
    sig = evaluate_accumulation(f, SIGNAL_IDX, "TEST")
    trade, skip, _ = simulate_accumulation_trade(f, sig)
    assert trade is None
    assert skip == "bad_price"


# ---------------------------------------------------------------- 每日狀態（推播）

from src.screener.accumulation import accumulation_state  # noqa: E402


def test_state_watching_then_breakout_then_consumed():
    after = [47.0, 47.1, 49.5, 50.0]
    df = make_frame(after=after)
    f = AccFrame(df)
    watching = accumulation_state(f, BASE_LEN + ACC_WINDOW + 1, "TEST")
    assert watching is not None and watching.kind == "watching"
    breakout_idx = BASE_LEN + ACC_WINDOW + 2
    alert = accumulation_state(f, breakout_idx, "TEST")
    assert alert is not None and alert.is_breakout
    assert alert.stop_loss_price == pytest.approx(alert.setup.box_low * 0.97)
    assert any("突破箱頂" in n for n in alert.review_notes)
    # 突破後隔天：setup 已用掉，不再出現
    assert accumulation_state(f, breakout_idx + 1, "TEST") is None


def test_state_matches_backtest_breakout_day():
    df = make_frame(after=[47.0, 47.1, 49.5, 50.0, 50.5, 51.0])
    trades, _, _ = backtest_frame("TEST", df, None, *WIDE, config=AccConfig(breakout_entry=True))
    f = AccFrame(df)
    idx = f.index.get_loc(pd.Timestamp(trades[0].signal_date))
    alert = accumulation_state(f, idx, "TEST")
    assert alert.is_breakout
    assert alert.setup.signal_date.date() == trades[0].setup_date


def test_state_none_without_setup():
    df = make_frame(window_volume=5_000)  # 沒放量
    f = AccFrame(df)
    assert accumulation_state(f, len(f) - 1, "TEST") is None


def test_telegram_summary_lists_breakouts_and_watching():
    from src.notify.telegram_client import TelegramClient

    f = AccFrame(make_frame(after=[47.0, 47.1, 49.5]))
    breakout = accumulation_state(f, len(f) - 1, "1111")
    watching = accumulation_state(f, len(f) - 2, "2222")
    text = TelegramClient("t", "c").format_accumulation_summary(
        [breakout], [watching], {"1111": "甲", "2222": "乙"}, "2026/12/21", stale_count=3
    )
    assert "今日突破 1 檔｜吃貨中 1 檔" in text
    assert "1111 甲" in text and "2222 乙" in text
    assert "觀察名單" in text and "參考出場" in text
    assert "3 檔資料未更新" in text
    empty = TelegramClient("t", "c").format_accumulation_summary([], [], {}, "2026/12/21")
    assert "今日無突破個股" in empty and "參考出場" not in empty


# ---------------------------------------------------------------- 不追高 / 不追爆量


def _breakout_frame(next_open: float, breakout_volume: float) -> pd.DataFrame:
    # 窗口均量 400 張；突破日收 49.5，隔日開盤 next_open
    df = make_frame(after=[47.0, 49.5, 50.0, 50.5, 51.0])
    b = df.index[BASE_LEN + ACC_WINDOW + 1]
    df.loc[b, "volume"] = breakout_volume
    nxt = df.index[BASE_LEN + ACC_WINDOW + 2]
    df.loc[nxt, "open"] = next_open
    df.loc[nxt, "high"] = max(df.loc[nxt, "high"], next_open)
    return df


def test_no_chase_skips_gap_above_box():
    df = _breakout_frame(next_open=53.0, breakout_volume=400_000)  # 箱頂約 47.6，開盤高 11%
    cfg = AccConfig(breakout_entry=True, max_entry_gap_pct=8.0)
    trades, skipped, _ = backtest_frame("TEST", df, None, *WIDE, config=cfg)
    assert not trades
    assert skipped["chase_gap"] == 1
    plain, _, _ = backtest_frame("TEST", df, None, *WIDE, config=AccConfig(breakout_entry=True))
    assert len(plain) == 1


def test_no_chase_allows_small_gap():
    df = _breakout_frame(next_open=49.6, breakout_volume=400_000)  # 約 +4%
    cfg = AccConfig(breakout_entry=True, max_entry_gap_pct=8.0)
    trades, _, _ = backtest_frame("TEST", df, None, *WIDE, config=cfg)
    assert len(trades) == 1


def test_no_climax_skips_huge_breakout_volume():
    df = _breakout_frame(next_open=49.6, breakout_volume=2_000_000)  # 5× 窗口均量
    cfg = AccConfig(breakout_entry=True, max_breakout_vol_x=4.0)
    trades, skipped, _ = backtest_frame("TEST", df, None, *WIDE, config=cfg)
    assert not trades
    assert skipped["climax_volume"] == 1
    # 略過的突破同樣用掉 setup，之後不會再用同一個箱型進場
    assert skipped["breakout_pending"] == 0


def test_entry_filter_tags():
    cfg = AccConfig(breakout_entry=True, max_entry_gap_pct=8.0, max_breakout_vol_x=4.0)
    assert cfg.tag == "breakout_gap8_vol4"
    assert "不追高>8%" in cfg.label and "不追爆量>4×" in cfg.label
    ctrl = AccConfig(breakout_entry=True, require_accumulation=False, max_entry_gap_pct=8.0, max_breakout_vol_x=4.0)
    assert ctrl.tag == "control_breakout_gap8_vol4"


def test_every_preset_config_has_label_and_tag():
    from src.backtest.accumulation_backtest import COMPARE_CONFIGS, CONTROL_CONFIGS, ENTRY_FILTER_CONFIGS

    configs = set(COMPARE_CONFIGS + CONTROL_CONFIGS + ENTRY_FILTER_CONFIGS)
    labels = {c.label for c in configs}
    tags = {c.tag for c in configs}
    assert len(labels) == len(configs) and len(tags) == len(configs)
    assert AccConfig(breakout_entry=True, max_breakout_vol_x=4.0).tag == "breakout_vol4"


def test_alert_flags_climax_and_chase_price():
    from src.notify.telegram_client import TelegramClient
    from src.screener.accumulation import ACC_CLIMAX_VOL_X, ACC_MAX_ENTRY_GAP_PCT, breakout_volume_x

    b = BASE_LEN + ACC_WINDOW + 1
    for vol, climax in ((1_000_000, False), (2_000_000, True)):  # 窗口均量 400 張 → 2.5× / 5×
        f = AccFrame(_breakout_frame(next_open=50.0, breakout_volume=vol))
        alert = accumulation_state(f, b, "1111")
        assert alert is not None and alert.is_breakout
        assert alert.breakout_volume_x == pytest.approx(breakout_volume_x(f, b, alert.setup))
        assert alert.is_climax is climax
        assert alert.max_chase_price == pytest.approx(alert.setup.box_high * (1 + ACC_MAX_ENTRY_GAP_PCT / 100))
        text = TelegramClient("t", "c").format_accumulation_summary([alert], [], {}, "2026/12/21")
        assert f"明日開盤 > {alert.max_chase_price:.2f}" in text
        assert ("爆量突破" in text) is climax
        assert (f">{ACC_CLIMAX_VOL_X:g}×" in " ".join(alert.review_notes)) is climax


# ---------------------------------------------------------------- 1.5R 先賣一半出場


def test_half_tp_sells_half_at_target_then_trails_ma10():
    after = [47.5, 49.0, 52.0, 53.0, 54.0, 55.0, 46.0, 46.0]
    f = AccFrame(make_frame(after=after))
    sig = evaluate_accumulation(f, SIGNAL_IDX, "TEST")
    trade, skip, exit_idx = simulate_accumulation_trade(f, sig, half_tp_r=1.5)
    assert skip is None
    entry, stop = trade.entry_price, trade.stop_loss_price
    assert trade.take_profit_price == pytest.approx(entry + 1.5 * (entry - stop), abs=1e-3)
    assert trade.half_exit_date == f.index[SIGNAL_IDX + 3].date()  # 收 52 那天盤中碰到停利
    assert trade.half_exit_price == pytest.approx(trade.take_profit_price)
    assert trade.exit_reason == "trail_ma10"
    assert exit_idx == SIGNAL_IDX + 7  # 收 46 跌破 MA10
    expected = 0.5 * (trade.take_profit_price / entry - 1) + 0.5 * (46.0 / entry - 1)
    assert trade.return_pct == pytest.approx(expected * 100, abs=0.02)


def test_half_tp_stops_intraday_and_ignores_ma10_before_half():
    df = make_frame(after=[46.0, 46.2, 45.5, 46.5])
    touch = df.index[SIGNAL_IDX + 3]
    df.loc[touch, "low"] = 44.0  # 盤中跌破停損（約 44.9），收盤 45.5 仍在停損之上
    f = AccFrame(df)
    sig = evaluate_accumulation(f, SIGNAL_IDX, "TEST")

    plain, _, _ = simulate_accumulation_trade(f, sig)
    assert plain.exit_reason == "open"  # 原本出場看收盤，沒停損

    trade, _, exit_idx = simulate_accumulation_trade(f, sig, half_tp_r=1.5)
    assert trade.exit_reason == "stop"
    assert exit_idx == SIGNAL_IDX + 3  # 前兩天收盤破 MA10 但還沒賣半，不出場
    assert trade.exit_price == pytest.approx(trade.stop_loss_price)
    assert trade.half_exit_price is None


def test_half_tp_gap_below_stop_fills_at_open():
    df = make_frame(after=[46.0, 44.0])
    gap = df.index[SIGNAL_IDX + 2]
    df.loc[gap, ["open", "high", "low", "close"]] = [43.0, 44.5, 42.8, 44.0]
    f = AccFrame(df)
    sig = evaluate_accumulation(f, SIGNAL_IDX, "TEST")
    trade, _, _ = simulate_accumulation_trade(f, sig, half_tp_r=1.5)
    assert trade.exit_reason == "stop"
    assert trade.exit_price == pytest.approx(43.0)


def test_half_tp_config_tag_label_and_hold():
    from src.backtest.accumulation_backtest import HALF_TP_CONFIG, HALF_TP_CONFIGS

    assert HALF_TP_CONFIG.tag == "breakout_htp1.5_hold60"
    assert "1.5R 先賣一半" in HALF_TP_CONFIG.label
    assert HALF_TP_CONFIG.hold_days(40) == 60
    assert AccConfig(breakout_entry=True).hold_days(40) == 40
    assert len({c.tag for c in HALF_TP_CONFIGS}) == 2


def test_backtest_frame_half_tp_uses_config_hold():
    df = make_frame(after=[47.0, 49.5] + [50.0] * 70)
    cfg = AccConfig(breakout_entry=True, half_tp_r=1.5, max_hold_days=60)
    trades, _, _ = backtest_frame("TEST", df, None, *WIDE, config=cfg)
    assert len(trades) == 1
    assert trades[0].exit_reason == "timeout"
    assert trades[0].hold_days == 60


def test_push_shows_intraday_stop_and_half_tp_estimate():
    from src.notify.telegram_client import TelegramClient

    b = BASE_LEN + ACC_WINDOW + 1
    f = AccFrame(_breakout_frame(next_open=50.0, breakout_volume=1_000_000))
    alert = accumulation_state(f, b, "1111")
    stop = alert.stop_loss_price
    assert alert.est_half_tp_price == pytest.approx(round(alert.close + 1.5 * (alert.close - stop), 2))
    text = TelegramClient("t", "c").format_accumulation_summary([alert], [], {}, "2026/12/23")
    assert f"停損：盤中跌破 {stop:.2f} 全出（箱底 −3%）" in text
    assert f"1.5R 停利 ≈ {alert.est_half_tp_price:.2f} 先賣一半" in text
    assert "碰 1.5R 停利先賣一半" in text
    notes = " ".join(alert.review_notes)
    assert "盤中跌破" in notes and "1.5R 停利" in notes
