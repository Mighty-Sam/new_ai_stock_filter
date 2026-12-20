"""高檔收斂洗盤 交易模擬。

進場：
- A / A+B：訊號日收盤買進，隔日起檢查出場
- B：隔日開盤買進；隔日一字漲停（開=高=低且開盤漲幅 ≥ 9.5%）買不到 → 放棄
出場（皆以收盤判斷、以收盤價成交）：
1. 收盤 < 停損價 → 剩餘部位全出（stop）
2. 收盤 < MA10（可改 trail_exit_ma="ma20"）→ 剩餘部位全出（trail_ma10 / trail_ma20）
3. 收盤 < MA5 且尚未減碼 → 賣出一半
4. 持有滿 max_hold_days 仍未出場 → 收盤全出（timeout）；資料用完仍持有 → 以最後收盤估值（open）
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from src.backtest.trade_simulator import TradeResult, _to_date
from src.screener.high_base import KIND_AB, KIND_A, KIND_B, HB_LIMIT_UP_PCT, HBFrame, HighBaseSignal

MAX_HOLD_DAYS = 60  # 原策略沒有時間停損；加上 60 個交易日上限，避免單筆無限期持有
DEFAULT_TRAIL_EXIT_MA = "ma10"
TRAIL_EXIT_MAS = ("ma10", "ma20")

SKIP_LOCKED_LIMIT_UP = "locked_limit_up"
SKIP_NO_FORWARD_BARS = "no_forward_bars"


@dataclass
class HighBaseTrade(TradeResult):
    exit_reason: str = "timeout"  # stop | trail_ma10 | trail_ma20 | timeout | open
    entry_type: str = ""
    stop_loss_price: float = 0.0
    half_exit_date: Optional[date] = None
    half_exit_price: Optional[float] = None
    theme: bool = False
    above_box_top: bool = False
    box_days: int = 0
    risk_pct: float = 0.0
    revenue_yoy_pct: Optional[float] = None

    @property
    def is_open(self) -> bool:
        return self.exit_reason == "open"


def is_locked_limit_up(f: HBFrame, idx: int, limit_pct: float = HB_LIMIT_UP_PCT) -> bool:
    prev = f.prev_close[idx]
    if not prev > 0:
        return False
    return bool(f.high[idx] == f.low[idx] and (f.open[idx] / prev - 1) * 100 >= limit_pct)


def _bench_price(benchmark_df: pd.DataFrame, day: pd.Timestamp, column: str) -> Optional[float]:
    if benchmark_df is None or benchmark_df.empty:
        return None
    eligible = benchmark_df.loc[: pd.Timestamp(day)]
    if eligible.empty:
        return None
    value = float(eligible.iloc[-1][column])
    return value if value > 0 else None


def simulate_high_base_trade(
    f: HBFrame,
    signal: HighBaseSignal,
    benchmark_df: Optional[pd.DataFrame] = None,
    max_hold_days: int = MAX_HOLD_DAYS,
    trail_exit_ma: str = DEFAULT_TRAIL_EXIT_MA,
) -> Tuple[Optional[HighBaseTrade], Optional[str], Optional[int]]:
    """回傳 (交易, 略過原因, 出場 index)；交易為 None 時略過原因說明為何沒進場。"""
    if trail_exit_ma not in TRAIL_EXIT_MAS:
        raise ValueError(f"trail_exit_ma 必須是 {TRAIL_EXIT_MAS} 之一：{trail_exit_ma}")
    trail_ma = getattr(f, trail_exit_ma)
    sig_idx = f.index.get_loc(signal.signal_date)
    last_bar = len(f) - 1

    if signal.kind in (KIND_A, KIND_AB):
        entry_idx = sig_idx
        entry_price = float(f.close[sig_idx])
        first_check = sig_idx + 1
        bench_entry_col = "close"
    elif signal.kind == KIND_B:
        entry_idx = sig_idx + 1
        if entry_idx > last_bar:
            return None, SKIP_NO_FORWARD_BARS, None
        if is_locked_limit_up(f, entry_idx):
            return None, SKIP_LOCKED_LIMIT_UP, None
        entry_price = float(f.open[entry_idx])
        first_check = entry_idx
        bench_entry_col = "open"
    else:
        return None, f"not_a_trade:{signal.kind}", None

    if first_check > last_bar or not entry_price > 0:
        return None, SKIP_NO_FORWARD_BARS, None

    stop = signal.stop_loss_price
    deadline = entry_idx + max_hold_days
    end = min(deadline, last_bar)

    half_idx: Optional[int] = None
    exit_idx: Optional[int] = None
    exit_reason = "open"
    for d in range(first_check, end + 1):
        close = f.close[d]
        if close < stop:
            exit_idx, exit_reason = d, "stop"
            break
        if not np.isnan(trail_ma[d]) and close < trail_ma[d]:
            exit_idx, exit_reason = d, f"trail_{trail_exit_ma}"
            break
        if half_idx is None and not np.isnan(f.ma5[d]) and close < f.ma5[d]:
            half_idx = d

    if exit_idx is None:
        exit_idx = end
        exit_reason = "timeout" if end == deadline else "open"

    final_price = float(f.close[exit_idx])
    if half_idx is not None and half_idx < exit_idx:
        half_price = float(f.close[half_idx])
        blended = 0.5 * half_price + 0.5 * final_price
    else:
        half_idx, half_price = None, None
        blended = final_price

    stock_return = blended / entry_price - 1
    entry_date = f.index[entry_idx]
    exit_date = f.index[exit_idx]
    bench_entry = _bench_price(benchmark_df, entry_date, bench_entry_col)
    bench_exit = _bench_price(benchmark_df, exit_date, "close")
    bench_return = bench_exit / bench_entry - 1 if bench_entry and bench_exit else 0.0
    alpha = stock_return - bench_return

    trade = HighBaseTrade(
        stock_code=signal.stock_code,
        signal_date=_to_date(signal.signal_date),
        entry_date=_to_date(entry_date),
        entry_price=round(entry_price, 4),
        exit_date=_to_date(exit_date),
        exit_price=round(blended, 4),
        hold_days=exit_idx - entry_idx + 1,
        return_pct=round(stock_return * 100, 2),
        benchmark_return_pct=round(bench_return * 100, 2),
        alpha_pct=round(alpha * 100, 2),
        is_win=stock_return > 0,
        beat_benchmark=alpha > 0,
        exit_reason=exit_reason,
        valid=True,
        entry_type=signal.kind,
        stop_loss_price=stop,
        half_exit_date=_to_date(f.index[half_idx]) if half_idx is not None else None,
        half_exit_price=round(half_price, 4) if half_price is not None else None,
        theme=signal.theme,
        above_box_top=signal.above_box_top,
        box_days=signal.box.length,
        risk_pct=signal.risk_pct,
    )
    return trade, None, exit_idx
