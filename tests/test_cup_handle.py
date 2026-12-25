"""長期杯柄每日掃描單元測試（原型 2467 志聖：右杯緣 2023-06-12、2023-11-06 杯柄突破）。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

import numpy as np

from src.screener.cup_handle import MIN_SIG_VOL, base_quietness, find_cup_handle, signal_events

FIXTURE = Path(__file__).parent / "fixtures" / "cup_handle_2467.csv"


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return pd.read_csv(FIXTURE, index_col="date", parse_dates=True)


def _hits(frame: pd.DataFrame, day: str):
    return find_cup_handle(frame.loc[:day], "2467")


def test_signal_on_handle_breakout(frame):
    hits = _hits(frame, "2023-11-06")
    assert [h.kind for h in hits] == ["signal"]
    h = hits[0]
    assert h.r_date == "2023-06-12"
    assert h.l_date == "2021-07-26"
    assert h.cl_date == "2022-07-12"
    assert h.handle_low == pytest.approx(40.98, abs=0.01)
    assert h.rim_right == pytest.approx(49.75, abs=0.01)
    assert h.trigger < h.close <= h.rim_right
    assert h.cup_bars >= 250
    assert h.base_vol_pct == pytest.approx(1.53, abs=0.01)
    assert h.base_quiet == "安靜"


def test_setup_day_before(frame):
    hits = _hits(frame, "2023-11-03")
    assert [h.kind for h in hits] == ["setup"]
    h = hits[0]
    assert h.trigger == pytest.approx(42.53, abs=0.01)
    assert h.close <= h.trigger < h.rim_right
    assert h.handle_low == pytest.approx(40.98, abs=0.01)


def test_rim_used_only_once(frame):
    # 11/6 已用掉 2023-06-12 這個右杯緣，之後不再列出
    assert _hits(frame, "2023-11-07") == []
    assert [frame.index[t].date().isoformat() for t, _ in signal_events(frame)] == ["2023-11-06"]


def test_low_volume_breakout_is_not_signal(frame):
    df = frame.loc[:"2023-11-06"].copy()
    df.iloc[-1, df.columns.get_loc("volume")] = MIN_SIG_VOL - 1
    assert all(h.kind != "signal" for h in find_cup_handle(df, "2467"))


def test_close_above_right_rim_is_not_signal(frame):
    df = frame.loc[:"2023-11-06"].copy()
    df.iloc[-1, df.columns.get_loc("close")] = 50.0
    df.iloc[-1, df.columns.get_loc("high")] = 50.5
    assert all(h.kind != "signal" for h in find_cup_handle(df, "2467"))


def test_base_quietness_labels():
    flat = np.full(50, 100.0)
    assert base_quietness(flat, 0, 50) == (0.0, "安靜")
    zigzag = 100 * np.cumprod(np.r_[1.0, np.tile([1.03, 1 / 1.03], 30)])
    vol, label = base_quietness(zigzag, 0, len(zigzag))
    assert vol > 2.12 and label == "震盪"


def test_short_history_returns_empty(frame):
    assert find_cup_handle(frame.iloc[:300], "2467") == []


def test_telegram_summary_lists_signal_and_setup(frame):
    from src.notify.telegram_client import TelegramClient

    hits = _hits(frame, "2023-11-06") + _hits(frame, "2023-11-03")
    text = TelegramClient(bot_token="x", chat_id="y").format_cup_handle_summary(hits, {"2467": "志聖"}, "2023/11/06")
    assert "【今日訊號】1 檔" in text
    assert "2467 志聖｜收盤" in text
    assert "停損 40.98" in text
    assert "【觀察名單】1 檔" in text
    assert "觸發 > 42.53" in text
    assert "底部：安靜（日波動 1.53%）" in text
    assert "底部安靜" in text and "只做紀錄" in text


def test_latest_hits_drops_stale_stocks(frame):
    from src.screener.cup_handle import latest_hits
    from src.screener.scan_runner import ScanRun

    fresh = _hits(frame, "2023-11-06")
    stale = _hits(frame, "2023-11-03")
    run = ScanRun(results=[fresh, stale], price_data={}, scan_date=None, is_trading_day=True, total_codes=2)
    assert [h.kind for h in latest_hits(run)] == ["signal"]
