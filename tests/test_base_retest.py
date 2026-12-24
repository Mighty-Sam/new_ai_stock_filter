"""三重底回踩每日掃描單元測試（原型 2327 國巨 2026/4/14 突破、5/4 再突破）。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.screener.base_retest import find_base_retest

FIXTURE = Path(__file__).parent / "fixtures" / "base_retest_2327.csv"


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return pd.read_csv(FIXTURE, index_col="date", parse_dates=True)


def _hits(frame: pd.DataFrame, day: str):
    return find_base_retest(frame.loc[:day], "2327")


def test_signal_on_rebreak_day(frame):
    hits = _hits(frame, "2026-05-04")
    assert [h.kind for h in hits] == ["signal"]
    h = hits[0]
    assert h.x_date == "2026-04-14"
    assert h.k_date == "2026-05-04"
    assert h.pull_low == pytest.approx(287.44, abs=0.01)
    assert h.post_high == pytest.approx(334.1, abs=0.01)
    assert h.pullback_pct >= 8
    assert h.vol_dry is False


def test_setup_before_trigger(frame):
    hits = _hits(frame, "2026-04-30")
    assert [h.kind for h in hits] == ["setup"]
    h = hits[0]
    assert h.close <= h.post_high
    assert h.floor <= h.pull_low <= h.post_high * 0.92
    assert h.days_left == 18


def test_nothing_after_trigger(frame):
    assert _hits(frame, "2026-05-05") == []


def test_invalidated_when_close_below_floor(frame):
    df = frame.loc[:"2026-04-30"].copy()
    floor = _hits(frame, "2026-04-30")[0].floor
    df.iloc[-1, df.columns.get_loc("close")] = floor * 0.99
    df.iloc[-1, df.columns.get_loc("low")] = floor * 0.98
    assert find_base_retest(df, "2327") == []


def test_short_history_returns_empty(frame):
    assert find_base_retest(frame.iloc[:50], "2327") == []


def test_telegram_summary_lists_signal_and_setup(frame):
    from src.notify.telegram_client import TelegramClient

    hits = _hits(frame, "2026-05-04") + _hits(frame, "2026-04-30")
    text = TelegramClient(bot_token="x", chat_id="y").format_base_retest_summary(
        hits, {"2327": "國巨"}, "2026/05/04"
    )
    assert "【今日訊號】1 檔" in text
    assert "2327 國巨｜收盤" in text
    assert "停損 287.44" in text
    assert "【觀察名單】1 檔" in text
    assert "觸發 > 334.10" in text
    assert "量縮：否（1.13）" in text


def test_latest_hits_drops_stale_stocks(frame):
    from src.screener.base_retest import latest_hits
    from src.screener.scan_runner import ScanRun

    fresh = _hits(frame, "2026-05-04")
    stale = _hits(frame, "2026-04-30")
    run = ScanRun(results=[fresh, stale], price_data={}, scan_date=None, is_trading_day=True, total_codes=2)
    assert [h.kind for h in latest_hits(run)] == ["signal"]
