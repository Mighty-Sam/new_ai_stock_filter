"""高檔收斂洗盤 交易模擬。

進場：
- A / A+B：訊號日收盤買進，隔日起檢查出場
- B：隔日開盤買進；隔日一字漲停（開=高=低且開盤漲幅 ≥ 9.5%）買不到 → 放棄
出場（皆以收盤判斷、以收盤價成交）：
1. 收盤 < 停損價 → 剩餘部位全出（stop）
2. 收盤 < MA10（可改 trail_exit_ma="ma20"）→ 剩餘部位全出（trail_ma10 / trail_ma20）
3. 收盤 < MA5 且尚未減碼 → 賣出一半
4. 持有滿 max_hold_days 仍未出場 → 收盤全出（timeout）；資料用完仍持有 → 以最後收盤估值（open）
選用規則（預設關閉）：
- max_open_ma5_gap_pct：買進日開盤價高於前一日 MA5 超過此百分比 → 不買（open_far_from_ma5）
- weak_close_exit：買進日收盤 < 當日 (最高+最低)/2 → 當日收盤賣出（weak_close）。
  A / A+B 是收盤買進，收盤位置在買進前已知，等同不買（weak_close）；B 是開盤買進，當天收盤出場。
- half_tp_r（高勝率組合的出場）：停利價 = 買價 + half_tp_r ×（買價 − 停損價）
  1. 賣半前只看停損，且以盤中判斷：開盤 ≤ 停損以開盤價出、盤中最低 ≤ 停損以停損價出（stop）
  2. 盤中最高 ≥ 停利價 → 賣一半（開盤就跳過停利價則以開盤價成交）；同日停損與停利都碰到，保守當作先停損
  3. 賣半後剩餘部位：盤中破停損出（stop），或收盤 < MA10（trail_exit_ma）出（trail_ma10）
  不使用 MA5 減碼；持有上限與資料用完的處理同上
- early_gap_pct / early_black_pct（需搭配 half_tp_r）：只看買進隔天、且尚未賣半
  開盤 < 前收 ×（1 − early_gap_pct%）→ 開盤價出（early_gap）；
  收黑且實體 ≥ 前收 × early_black_pct% → 收盤價出（early_black）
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
SKIP_OPEN_FAR_FROM_MA5 = "open_far_from_ma5"
SKIP_WEAK_CLOSE = "weak_close"
SKIP_ENTRY_BELOW_STOP = "entry_below_stop"


@dataclass
class HighBaseTrade(TradeResult):
    exit_reason: str = "timeout"  # stop | trail_ma10 | trail_ma20 | weak_close | early_gap | early_black | timeout | open
    take_profit_price: Optional[float] = None  # 只有 half_tp_r 模式才有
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
    max_open_ma5_gap_pct: Optional[float] = None,
    weak_close_exit: bool = False,
    half_tp_r: Optional[float] = None,
    early_gap_pct: Optional[float] = None,
    early_black_pct: Optional[float] = None,
) -> Tuple[Optional[HighBaseTrade], Optional[str], Optional[int]]:
    """回傳 (交易, 略過原因, 出場 index)；交易為 None 時略過原因說明為何沒進場。"""
    if (early_gap_pct is not None or early_black_pct is not None) and half_tp_r is None:
        raise ValueError("early_gap_pct / early_black_pct 需搭配 half_tp_r 使用")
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

    if max_open_ma5_gap_pct is not None and entry_idx >= 1:
        prev_ma5 = f.ma5[entry_idx - 1]
        if prev_ma5 > 0 and (f.open[entry_idx] / prev_ma5 - 1) * 100 > max_open_ma5_gap_pct:
            return None, SKIP_OPEN_FAR_FROM_MA5, None

    weak_entry_close = weak_close_exit and f.close[entry_idx] < (f.high[entry_idx] + f.low[entry_idx]) / 2
    if weak_entry_close and entry_idx == sig_idx:  # 收盤買進：買之前就看得到收盤位置
        return None, SKIP_WEAK_CLOSE, None

    stop = signal.stop_loss_price
    deadline = entry_idx + max_hold_days
    end = min(deadline, last_bar)

    half_idx: Optional[int] = None
    half_price: Optional[float] = None
    exit_idx: Optional[int] = None
    final_price: Optional[float] = None
    exit_reason = "open"
    take_profit: Optional[float] = None
    if half_tp_r is not None:
        if not entry_price > stop:
            return None, SKIP_ENTRY_BELOW_STOP, None
        take_profit = entry_price + half_tp_r * (entry_price - stop)
        for d in range(first_check, end + 1):
            o, h, l, c = f.open[d], f.high[d], f.low[d], f.close[d]
            next_day = half_idx is None and d == entry_idx + 1
            if o <= stop:
                exit_idx, final_price, exit_reason = d, float(o), "stop"
                break
            if next_day and early_gap_pct is not None and o < f.close[d - 1] * (1 - early_gap_pct / 100):
                exit_idx, final_price, exit_reason = d, float(o), "early_gap"
                break
            if half_idx is None and o >= take_profit:
                half_idx, half_price = d, float(o)
            elif l <= stop:
                exit_idx, final_price, exit_reason = d, float(stop), "stop"
                break
            elif half_idx is None and h >= take_profit:
                half_idx, half_price = d, float(take_profit)
            if (
                next_day
                and half_idx is None
                and early_black_pct is not None
                and c < o
                and (o - c) / f.close[d - 1] * 100 >= early_black_pct
            ):
                exit_idx, exit_reason = d, "early_black"
                break
            if half_idx is not None and not np.isnan(trail_ma[d]) and c < trail_ma[d]:
                exit_idx, exit_reason = d, f"trail_{trail_exit_ma}"
                break
    elif weak_entry_close:  # B：開盤買進、收盤弱 → 當天收盤出場
        exit_idx, exit_reason = entry_idx, "weak_close"
    else:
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

    if final_price is None:
        final_price = float(f.close[exit_idx])
    if half_tp_r is None:  # MA5 減碼要在出場日之前才算數
        if half_idx is not None and half_idx < exit_idx:
            half_price = float(f.close[half_idx])
        else:
            half_idx, half_price = None, None
    blended = final_price if half_price is None else 0.5 * half_price + 0.5 * final_price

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
        take_profit_price=round(take_profit, 2) if take_profit is not None else None,
    )
    return trade, None, exit_idx
