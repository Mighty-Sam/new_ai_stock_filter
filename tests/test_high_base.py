"""高檔收斂洗盤選股單元測試。"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from src.data.monthly_revenue import RevenueYoY
from src.data.stock_metadata import StockMetadata
from src.notify.telegram_client import TelegramClient
from src.screener import high_base as hb

FIXTURE = Path(__file__).parent / "fixtures" / "high_base_6590.csv"


@pytest.fixture(scope="module")
def frame_6590() -> hb.HBFrame:
    raw = pd.read_csv(FIXTURE, index_col="date", parse_dates=True)
    return hb.HBFrame(hb.prepare_frame(raw))


def _at(f: hb.HBFrame, day: str):
    return hb.evaluate_high_base(f, f.index.get_loc(pd.Timestamp(day)), stock_code="6590")


def _bar(o: float, c: float, v: float = 1e6) -> dict:
    return {"open": o, "high": max(o, c) + 0.5, "low": min(o, c) - 0.5, "close": c, "volume": v}


def _pattern(tail=(), rally_end: float = 80.0, down_vol: float = 6e5, up_vol: float = 1.4e6) -> pd.DataFrame:
    """平盤 100 根 → 20 根急漲 → 12 根收斂整理（跌日量縮）→ tail（open, close, volume, low）。"""
    rows = [_bar(50.0, 50.2 if i % 2 else 49.8) for i in range(100)]
    prev = 50.0
    for i in range(20):
        c = 50.0 + (rally_end - 50.0) * (i + 1) / 20
        rows.append(_bar(prev, c, 1.5e6))
        prev = c
    p = rally_end
    box = [
        (p, p - 1), (p - 1, p - 5), (p - 5, p - 9), (p - 9, p - 7), (p - 7, p - 8), (p - 8, p - 5),
        (p - 5, p - 3.5), (p - 3.5, p - 4.5), (p - 4.5, p - 3), (p - 3, p - 3.8), (p - 3.8, p - 2.8),
        (p - 2.8, p - 3.4),
    ]
    prev_close = prev
    for o, c in box:
        rows.append(_bar(o, c, up_vol if c > prev_close else down_vol))
        prev_close = c
    for o, c, v, low in tail:
        row = _bar(o, c, v)
        if low is not None:
            row["low"] = low
        rows.append(row)
    df = pd.DataFrame(rows, index=pd.bdate_range("2025-01-01", periods=len(rows)))
    return hb.prepare_frame(df)


RETEST = (76.8, 77.0, 1e6, 76.0)  # 低點碰 MA5、收盤守住


# ---- 普鴻 6590 實際資料 ----


def test_prepare_frame_drops_zero_volume_bars():
    raw = pd.read_csv(FIXTURE, index_col="date", parse_dates=True)
    assert (raw["volume"] == 0).any()
    assert (hb.prepare_frame(raw)["volume"] > 0).all()


def test_6590_box_matches_drawn_consolidation(frame_6590):
    box = frame_6590.box(frame_6590.index.get_loc(pd.Timestamp("2026-12-02")))
    assert box is not None
    assert box.start_date == pd.Timestamp("2026-11-16")
    assert box.peak_high == pytest.approx(99.0)
    assert box.low == pytest.approx(69.4)
    assert box.rally_gain_pct >= hb.HB_RALLY_MIN_GAIN_PCT
    assert box.down_volume_avg < box.up_volume_avg


def test_6590_dec2_is_retest_watch_not_entry(frame_6590):
    """12/2 收 93.1 低於 12/1 的 93.2，不算收盤轉強；當天本身是回測 5 日線。"""
    signal = _at(frame_6590, "2026-12-02")
    assert signal is not None
    assert signal.kind == hb.KIND_WATCH
    assert signal.stop_loss_price == pytest.approx(87.0)


def test_6590_dec3_triggers_entry_a_and_b(frame_6590):
    signal = _at(frame_6590, "2026-12-03")
    assert signal is not None
    assert signal.kind == hb.KIND_AB
    assert signal.close == pytest.approx(96.7)
    assert signal.stop_loss_price == pytest.approx(87.0)  # 回測日 12/2 低點
    assert signal.retest_date == pd.Timestamp("2026-12-02")
    assert signal.above_box_top
    assert signal.box.top_close == pytest.approx(93.2)
    assert signal.theme


def test_6590_dec1_breakout_lacks_volume(frame_6590):
    signal = _at(frame_6590, "2026-12-01")
    assert signal is None or signal.kind == hb.KIND_WATCH


def test_6590_consecutive_limit_ups_excluded(frame_6590):
    idx = frame_6590.index.get_loc(pd.Timestamp("2026-12-08"))
    assert hb.consecutive_limit_ups(frame_6590, idx) >= 3
    assert hb.evaluate_high_base(frame_6590, idx, "6590") is None


# ---- 合成型態 ----


def test_entry_a_after_retest_and_confirmation():
    signal = hb.evaluate_high_base(_pattern(tail=(RETEST, (77.2, 78.5, 1e6, None))), stock_code="X")
    assert signal is not None
    assert signal.kind == hb.KIND_A
    assert signal.stop_loss_price == pytest.approx(76.0)
    assert not signal.above_box_top


def test_entry_b_breakout_with_volume():
    tail = ((76.6, 76.0, 6e5, 75.8), (76.2, 81.0, 3e6, None))  # 前一日沒守住 MA5 → 只有 B
    signal = hb.evaluate_high_base(_pattern(tail=tail), stock_code="X")
    assert signal is not None
    assert signal.kind == hb.KIND_B
    assert signal.stop_loss_price == pytest.approx(75.7)  # 突破 K 低點
    assert signal.alt_stop_price == pytest.approx(signal.box.mid)
    assert signal.volume_ratio_5d >= hb.HB_BREAKOUT_VOL_MULT


def test_entry_ab_when_confirmation_is_also_breakout():
    signal = hb.evaluate_high_base(_pattern(tail=(RETEST, (77.2, 81.0, 3e6, None))), stock_code="X")
    assert signal.kind == hb.KIND_AB
    assert signal.above_box_top


def test_no_confirmation_is_not_entry():
    signal = hb.evaluate_high_base(_pattern(tail=(RETEST, (77.0, 76.8, 1e6, None))), stock_code="X")
    assert signal is None or not signal.is_trade


def test_first_leg_below_40pct_rejected():
    df = _pattern(tail=(RETEST, (77.2, 78.5, 1e6, None)), rally_end=65.0)
    assert hb.evaluate_high_base(df, stock_code="X") is None


def test_heavy_volume_on_down_days_rejected():
    df = _pattern(tail=(RETEST, (77.2, 78.5, 1e6, None)), down_vol=2e6, up_vol=6e5)
    assert hb.evaluate_high_base(df, stock_code="X") is None


# ---- 每日排除 / 題材分組 ----


def _signal(code: str, kind: str = hb.KIND_A) -> hb.HighBaseSignal:
    df = _pattern(tail=(RETEST, (77.2, 78.5, 1e6, None)))
    signal = hb.evaluate_high_base(df, stock_code=code)
    signal.kind = kind
    return signal


def test_daily_filters_exclude_disposal_and_expensive_pe():
    signals = [_signal("6590"), _signal("1111"), _signal("2222")]
    metadata = {c: StockMetadata("資訊服務業", ()) for c in ("6590", "1111", "2222", "3", "4", "5")}
    pe = {"6590": 20.0, "1111": 80.0, "2222": 18.0, "3": 15.0, "4": 20.0, "5": 25.0}
    theme, other, excluded, _, skipped = hb.apply_daily_filters(
        signals,
        price_data={},
        scan_date=date(2026, 12, 3),
        metadata=metadata,
        disposal_codes={"2222"},
        pe_ratios=pe,
        revenue_lookup=lambda code, d: None,
    )
    reasons = {e.stock_code: e.reason for e in excluded}
    assert reasons["2222"] == "處置中"
    assert "本益比" in reasons["1111"]
    assert [s.stock_code for s in theme] == ["6590"]
    assert other == []
    assert skipped == []


def test_theme_stock_with_weak_revenue_moves_to_other():
    yoy = RevenueYoY(2026, 11, 100.0, 95.0, 5.3)
    theme, other, _, _, skipped = hb.apply_daily_filters(
        [_signal("6590")],
        price_data={},
        scan_date=date(2026, 12, 3),
        disposal_codes=None,
        pe_ratios=None,
        revenue_lookup=lambda code, d: yoy,
    )
    assert theme == []
    assert [s.stock_code for s in other] == ["6590"]
    assert set(skipped) == {"處置股", "本益比"}


def test_resonance_counts_strengthening_theme_stocks():
    strong = _pattern(tail=(RETEST, (77.2, 80.0, 1e6, None)))
    weak = _pattern(tail=(RETEST, (77.0, 76.9, 1e6, None)))
    theme, _, _, resonance, _ = hb.apply_daily_filters(
        [_signal("6590")],
        price_data={"6590": strong, "7765": strong, "6690": weak},
        scan_date=date(2026, 12, 3),
        disposal_codes=set(),
        pe_ratios={},
        revenue_lookup=lambda code, d: RevenueYoY(2026, 11, 130.0, 100.0, 30.0),
    )
    assert resonance == ["6590", "7765"]
    assert theme[0].resonance_count == 2
    assert theme[0].stars >= 2


def test_telegram_summary_lists_theme_and_exclusions():
    signal = _signal("6590")
    text = TelegramClient(bot_token="", chat_id="").format_high_base_summary(
        [signal],
        [],
        [hb.HighBaseExclusion("2222", "處置中")],
        {"6590": "普鴻", "2222": "測試"},
        "2026/12/03",
    )
    assert "6590 普鴻" in text
    assert "處置中" in text
    assert hb.EXIT_RULE_TEXT in text
    assert hb.HB_NOTE in text
    assert "參考進場" in text


def test_telegram_marks_high_win_setup_with_half_tp_price():
    strong = _signal("6590")
    strong.close, strong.stop_loss_price, strong.risk_pct = 100.0, 90.0, 10.0
    plain = _signal("1111")
    plain.close, plain.stop_loss_price, plain.risk_pct = 100.0, 96.0, 4.0
    assert strong.is_high_win_setup and not plain.is_high_win_setup
    assert strong.half_tp_price == pytest.approx(115.0)
    assert [s.stock_code for s in hb.sort_high_base_signals([plain, strong])] == ["6590", "1111"]

    client = TelegramClient(bot_token="", chat_id="")
    text = client.format_high_base_summary([], [plain, strong], [], {"6590": "普鴻", "1111": "測試"}, "2026/12/03")
    assert "🎯高勝率組合 6590 普鴻" in text
    assert "1.5R 停利 ≈ 115.00" in text
    assert "明日開盤 < 98.00 或收黑 K 實體 ≥ 3% 就停損" in text
    assert "🎯高勝率組合 1111" not in text
    assert hb.HB_HIGH_WIN_EXIT_TEXT in text

    none_text = client.format_high_base_summary([], [plain], [], {"1111": "測試"}, "2026/12/03")
    assert "高勝率組合" not in none_text


def test_watch_signal_is_never_high_win():
    watch = _signal("6590", kind=hb.KIND_WATCH)
    watch.risk_pct = 20.0
    assert not watch.is_high_win_setup


def test_b_signal_has_no_fixed_gap_price():
    b = _signal("6590", kind=hb.KIND_B)
    b.close, b.stop_loss_price, b.risk_pct = 100.0, 90.0, 10.0
    assert b.early_gap_price is None
    text = TelegramClient(bot_token="", chat_id="").format_high_base_summary([], [b], [], {"6590": "普鴻"}, "2026/12/03")
    assert "買進隔天開低 ≥ 2% 或收黑 K 實體 ≥ 3% 就停損" in text


# ---------------------------------------------------------------- 預設推播：只列高勝率組合


def _strong_and_plain():
    strong = _signal("6590")
    strong.close, strong.stop_loss_price, strong.risk_pct = 100.0, 90.0, 10.0
    plain = _signal("1111")
    plain.close, plain.stop_loss_price, plain.risk_pct = 100.0, 96.0, 4.0
    return strong, plain


def test_high_win_only_summary_lists_only_high_win():
    strong, plain = _strong_and_plain()
    client = TelegramClient(bot_token="", chat_id="")
    text = client.format_high_base_summary(
        [plain],
        [strong],
        [hb.HighBaseExclusion("2222", "處置中")],
        {"6590": "普鴻", "1111": "測試", "2222": "排除"},
        "2026/12/24",
        resonance_codes=["1111"],
        high_win_only=True,
    )
    assert "今日 1 檔" in text
    assert "6590 普鴻" in text and "1111" not in text
    assert hb.HB_HIGH_WIN_NOTE in text and hb.HB_NOTE not in text
    assert "處置中" not in text
    assert hb.HB_HIGH_WIN_EXIT_TEXT in text and hb.EXIT_RULE_TEXT not in text

    empty = client.format_high_base_summary([], [plain], [], {"1111": "測試"}, "2026/12/24", high_win_only=True)
    assert "今日 0 檔" in empty and "今日無符合條件個股" in empty
    assert hb.HB_HIGH_WIN_EXIT_TEXT not in empty


def test_main_defaults_to_high_win_only(monkeypatch):
    import main

    called = []
    monkeypatch.setattr(main, "run_high_win_only", lambda args: called.append(args) or 0)
    monkeypatch.setattr(main, "load_dotenv", lambda *a, **k: None)
    monkeypatch.setattr("sys.argv", ["main.py", "--dry-run"])
    assert main.main() == 0
    assert len(called) == 1 and not called[0].all_strategies


def test_run_high_win_only_dry_run_prints_only_high_win(monkeypatch, tmp_path, capsys):
    import main

    strong, plain = _strong_and_plain()
    out = hb.HighBaseScanOutput(
        theme_hits=[],
        other_hits=[strong, plain],
        excluded=[],
        price_data={},
        scan_date=date(2026, 12, 24),
        is_trading_day=True,
    )
    monkeypatch.setattr(main, "get_stock_metadata", lambda: {})
    monkeypatch.setattr(main, "scan_high_base", lambda **kw: out)
    monkeypatch.setattr(main, "get_stock_list", lambda: {"6590": "普鴻", "1111": "測試"})
    flows_for = []
    monkeypatch.setattr(main, "fetch_institutional_flows", lambda codes, end_date: flows_for.append(codes) or {})
    monkeypatch.setattr(main, "scan_base_retest", lambda **kw: _empty_base_retest_run())
    monkeypatch.setattr(main, "scan_cup_handle", lambda **kw: _empty_base_retest_run())
    monkeypatch.setattr("sys.argv", ["main.py", "--dry-run", "--output-dir", str(tmp_path)])
    args = main.parse_args()
    assert main.run_high_win_only(args) == 0
    text = capsys.readouterr().out
    assert "🎯 高檔收斂｜高勝率組合" in text
    assert "6590 普鴻" in text and "1111 測試" not in text
    assert flows_for == [["6590"]]
    assert "📐 三重底回踩｜登記版" in text
    assert "☕ 長期杯柄突破｜前瞻觀察" in text


def _empty_base_retest_run():
    from src.screener.scan_runner import ScanRun

    return ScanRun(results=[], price_data={}, scan_date=date(2026, 12, 24), is_trading_day=True, total_codes=0)


def test_run_high_win_only_can_skip_base_retest(monkeypatch, tmp_path, capsys):
    import main

    out = hb.HighBaseScanOutput([], [], [], {}, date(2026, 12, 24), is_trading_day=True)
    monkeypatch.setattr(main, "get_stock_metadata", lambda: {})
    monkeypatch.setattr(main, "scan_high_base", lambda **kw: out)
    monkeypatch.setattr(main, "get_stock_list", lambda: {})
    monkeypatch.setattr(main, "fetch_institutional_flows", lambda codes, end_date: {})
    monkeypatch.setattr(main, "scan_base_retest", lambda **kw: (_ for _ in ()).throw(AssertionError("不該掃描")))
    monkeypatch.setattr(main, "scan_cup_handle", lambda **kw: (_ for _ in ()).throw(AssertionError("不該掃描")))
    monkeypatch.setattr(
        "sys.argv",
        ["main.py", "--dry-run", "--skip-base-retest", "--skip-cup-handle", "--output-dir", str(tmp_path)],
    )
    assert main.run_high_win_only(main.parse_args()) == 0
    text = capsys.readouterr().out
    assert "三重底回踩" not in text and "長期杯柄" not in text


def test_run_high_win_only_skips_non_trading_day(monkeypatch, tmp_path):
    import main

    out = hb.HighBaseScanOutput([], [], [], {}, date(2026, 12, 26), is_trading_day=False)
    monkeypatch.setattr(main, "get_stock_metadata", lambda: {})
    monkeypatch.setattr(main, "scan_high_base", lambda **kw: out)
    monkeypatch.setattr(main, "get_stock_list", lambda: (_ for _ in ()).throw(AssertionError("不該繼續")))
    monkeypatch.setattr("sys.argv", ["main.py", "--dry-run", "--output-dir", str(tmp_path)])
    assert main.run_high_win_only(main.parse_args()) == 0
