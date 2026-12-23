"""量增價平吃貨 交易模擬。

進場：訊號日 T → T+1 開盤買進；T+1 一字漲停（開=高=低且開盤漲幅 ≥ 9.5%）買不到 → 放棄
      突破進場模式（trigger_idx）：吃貨訊號後等到突破日 B，改為 B+1 開盤買進；停損仍以吃貨箱型低點計算
出場（皆以收盤判斷、以收盤價成交）：
1. 收盤 < 箱型低點 ×（1 − ACC_STOP_BUFFER_PCT%）→ 停損（stop）
2. 收盤曾 ≥ 買價 ×（1 + ACC_TRAIL_ARM_PCT%）後，收盤 < MA10 → 移動停利（trail_ma10）
3. 持有滿 max_hold_days → 收盤出（timeout）；資料用完仍持有 → 以最後收盤估值（open）

half_tp_r（1.5R 先賣一半的出場，取代上面 1、2）：停利價 = 買價 + half_tp_r ×（買價 − 停損價）
- 停損改成盤中觸價：開盤 ≤ 停損價以開盤價全出；盤中最低 ≤ 停損價以停損價全出（同日先算停損）
- 盤中最高 ≥ 停利價先賣一半（開盤就跳過停利價以開盤價成交）；賣半前只看停損
- 賣半後，剩下的一半收盤跌破 MA10 出場；報酬 = 兩半報酬平均

另外記錄與出場規則無關的固定天期報酬（買價 → 第 N 根收盤）與 40 日內最大漲幅 / 最大跌幅，
用來衡量「吃貨後有沒有發動」，不受停損停利參數影響。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from src.backtest.trade_simulator import TradeResult, _to_date
from src.screener.accumulation import (
    ACC_MAX_HOLD_DAYS,
    ACC_STOP_BUFFER_PCT,
    ACC_TRAIL_ARM_PCT,
    AccFrame,
    AccumulationSignal,
)

MAX_HOLD_DAYS = ACC_MAX_HOLD_DAYS
LIMIT_UP_PCT = 9.5
FORWARD_HORIZONS = (5, 10, 20, 40)
EXCURSION_DAYS = 40

SKIP_LOCKED_LIMIT_UP = "locked_limit_up"
SKIP_NO_FORWARD_BARS = "no_forward_bars"
SKIP_ENTRY_BELOW_STOP = "entry_below_stop"
SKIP_BAD_PRICE = "bad_price"
SKIP_CHASE_GAP = "chase_gap"


@dataclass
class AccumulationTrade(TradeResult):
    exit_reason: str = "timeout"  # stop | trail_ma10 | timeout | open
    take_profit_price: Optional[float] = None  # 只有 half_tp_r 模式才有
    half_exit_date: Optional[date] = None
    half_exit_price: Optional[float] = None
    setup_date: Optional[date] = None  # 吃貨訊號日；突破進場時 signal_date 為突破日
    stop_loss_price: float = 0.0
    box_high: float = 0.0
    box_low: float = 0.0
    vol_ratio: float = 0.0
    active_days: int = 0
    window_avg_lots: float = 0.0
    base_avg_lots: float = 0.0
    price_change_pct: float = 0.0
    range_pct: float = 0.0
    close_pos: float = 0.0
    prior_ret_pct: Optional[float] = None
    pos_vs_high_pct: Optional[float] = None
    ma60_slope_pct: Optional[float] = None
    fwd_returns: Dict[int, Optional[float]] = field(default_factory=dict)
    mfe_pct: Optional[float] = None  # 40 日內最高價相對買價
    mae_pct: Optional[float] = None  # 40 日內最低價相對買價

    @property
    def is_open(self) -> bool:
        return self.exit_reason == "open"


def is_locked_limit_up(f: AccFrame, idx: int, limit_pct: float = LIMIT_UP_PCT) -> bool:
    prev = f.prev_close[idx]
    if not prev > 0:
        return False
    return bool(f.high[idx] == f.low[idx] and (f.open[idx] / prev - 1) * 100 >= limit_pct)


def _bench_price(benchmark_df: Optional[pd.DataFrame], day: pd.Timestamp, column: str) -> Optional[float]:
    if benchmark_df is None or benchmark_df.empty:
        return None
    eligible = benchmark_df.loc[: pd.Timestamp(day)]
    if eligible.empty:
        return None
    value = float(eligible.iloc[-1][column])
    return value if value > 0 else None


def _pct(value: float, base: float) -> float:
    return round((value / base - 1) * 100, 2)


def simulate_accumulation_trade(
    f: AccFrame,
    signal: AccumulationSignal,
    benchmark_df: Optional[pd.DataFrame] = None,
    max_hold_days: int = MAX_HOLD_DAYS,
    stop_buffer_pct: float = ACC_STOP_BUFFER_PCT,
    trail_arm_pct: float = ACC_TRAIL_ARM_PCT,
    trigger_idx: Optional[int] = None,
    max_entry_gap_pct: Optional[float] = None,
    half_tp_r: Optional[float] = None,
) -> Tuple[Optional[AccumulationTrade], Optional[str], Optional[int]]:
    """回傳 (交易, 略過原因, 出場 index)；交易為 None 時略過原因說明為何沒進場。

    trigger_idx：觸發進場的 K 棒（預設為吃貨訊號日本身），於下一根開盤買進。
    max_entry_gap_pct：買進開盤價高於箱頂超過此 % 就不買（不追高）。
    half_tp_r：改用 1.5R 先賣一半的出場（見模組說明）。
    """
    setup_idx = f.index.get_loc(signal.signal_date)
    sig_idx = setup_idx if trigger_idx is None else trigger_idx
    last_bar = len(f) - 1
    entry_idx = sig_idx + 1
    if entry_idx > last_bar:
        return None, SKIP_NO_FORWARD_BARS, None
    if is_locked_limit_up(f, entry_idx):
        return None, SKIP_LOCKED_LIMIT_UP, None

    entry_price = float(f.open[entry_idx])
    if max_entry_gap_pct is not None and entry_price > signal.box_high * (1 + max_entry_gap_pct / 100):
        return None, SKIP_CHASE_GAP, None
    stop_price = signal.box_low * (1 - stop_buffer_pct / 100)
    if entry_price <= stop_price:
        return None, SKIP_ENTRY_BELOW_STOP, None
    arm_price = entry_price * (1 + trail_arm_pct / 100)

    final_idx = min(entry_idx + max_hold_days - 1, last_bar)
    exit_idx, exit_reason = final_idx, "timeout" if final_idx == entry_idx + max_hold_days - 1 else "open"
    exit_price: Optional[float] = None
    take_profit: Optional[float] = None
    half_idx: Optional[int] = None
    half_price: Optional[float] = None
    if half_tp_r is not None:
        take_profit = entry_price + half_tp_r * (entry_price - stop_price)
        for i in range(entry_idx, final_idx + 1):
            o, h, low, close = f.open[i], f.high[i], f.low[i], f.close[i]
            if i > entry_idx:  # 買進當天以開盤價買進，開盤不再判斷
                if o <= stop_price:
                    exit_idx, exit_reason, exit_price = i, "stop", float(o)
                    break
                if half_idx is None and o >= take_profit:
                    half_idx, half_price = i, float(o)
            if low <= stop_price:
                exit_idx, exit_reason, exit_price = i, "stop", float(stop_price)
                break
            if half_idx is None and h >= take_profit:
                half_idx, half_price = i, float(take_profit)
            if half_idx is not None and not np.isnan(f.ma10[i]) and close < f.ma10[i]:
                exit_idx, exit_reason = i, "trail_ma10"
                break
    else:
        armed = False
        for i in range(entry_idx, final_idx + 1):
            close = f.close[i]
            if close < stop_price:
                exit_idx, exit_reason = i, "stop"
                break
            if close >= arm_price:
                armed = True
            if armed and close < f.ma10[i]:
                exit_idx, exit_reason = i, "trail_ma10"
                break

    if exit_price is None:
        exit_price = float(f.close[exit_idx])
    if not (entry_price > 0 and exit_price > 0):  # 資料缺值（NaN / 0）不計入
        return None, SKIP_BAD_PRICE, None
    stock_return = exit_price / entry_price - 1
    if half_price is not None:
        stock_return = 0.5 * (half_price / entry_price - 1) + 0.5 * stock_return

    entry_day, exit_day = f.index[entry_idx], f.index[exit_idx]
    bench_in = _bench_price(benchmark_df, entry_day, "open")
    bench_out = _bench_price(benchmark_df, exit_day, "close")
    bench_return = (bench_out / bench_in - 1) if bench_in and bench_out else 0.0
    alpha = stock_return - bench_return

    fwd: Dict[int, Optional[float]] = {}
    for n in FORWARD_HORIZONS:
        j = entry_idx + n - 1
        fwd[n] = _pct(f.close[j], entry_price) if j <= last_bar else None
    exc_end = entry_idx + EXCURSION_DAYS - 1
    if exc_end <= last_bar:
        mfe = _pct(f.high[entry_idx : exc_end + 1].max(), entry_price)
        mae = _pct(f.low[entry_idx : exc_end + 1].min(), entry_price)
    else:
        mfe = mae = None

    trade = AccumulationTrade(
        stock_code=signal.stock_code,
        signal_date=_to_date(f.index[sig_idx]),
        setup_date=_to_date(signal.signal_date),
        entry_date=_to_date(entry_day),
        entry_price=round(entry_price, 4),
        exit_date=_to_date(exit_day),
        exit_price=round(exit_price, 4),
        hold_days=exit_idx - entry_idx + 1,
        return_pct=round(stock_return * 100, 2),
        benchmark_return_pct=round(bench_return * 100, 2),
        alpha_pct=round(alpha * 100, 2),
        is_win=stock_return > 0,
        beat_benchmark=alpha > 0,
        exit_reason=exit_reason,
        stop_loss_price=round(stop_price, 4),
        take_profit_price=round(take_profit, 4) if take_profit is not None else None,
        half_exit_date=_to_date(f.index[half_idx]) if half_idx is not None else None,
        half_exit_price=round(half_price, 4) if half_price is not None else None,
        box_high=signal.box_high,
        box_low=signal.box_low,
        vol_ratio=signal.vol_ratio,
        active_days=signal.active_days,
        window_avg_lots=signal.window_avg_lots,
        base_avg_lots=signal.base_avg_lots,
        price_change_pct=signal.price_change_pct,
        range_pct=signal.range_pct,
        close_pos=signal.close_pos,
        prior_ret_pct=signal.prior_ret_pct,
        pos_vs_high_pct=signal.pos_vs_high_pct,
        ma60_slope_pct=signal.ma60_slope_pct,
        fwd_returns=fwd,
        mfe_pct=mfe,
        mae_pct=mae,
    )
    return trade, None, exit_idx
