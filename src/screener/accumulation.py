"""量增價平吃貨（低調吃貨）選股。

型態（以 4198 欣大健康 2026/11/16～12/7 為原型）：
冷門股成交量連續多日放大數倍到上百倍，股價卻被壓在窄幅箱型內，
收盤常收在當日高點附近，像是有人在下方掛單接貨又不讓價格跑掉；之後才發動。

訊號日 T（只用 T 以前的資料）：
1. 吃貨窗口 = 最近 ACC_WINDOW 根 K 棒（含 T）；基期 = 窗口之前的 ACC_BASE_DAYS 根
2. 放量：窗口均量 ≥ 基期均量 × ACC_MIN_VOL_RATIO
3. 連續性：窗口內至少 ACC_MIN_ACTIVE_DAYS 天的單日量 ≥ 基期均量 × ACC_ACTIVE_DAY_RATIO（排除單日爆量）
4. 價平：T 收盤相對窗口前一日收盤漲跌在 ±ACC_MAX_PRICE_CHANGE_PCT% 內
5. 窄幅：窗口最高 / 窗口最低 − 1 ≤ ACC_MAX_RANGE_PCT%
6. 流動性：窗口均量 ≥ ACC_MIN_WINDOW_AVG_SHARES（股）

輔助觀察欄位（不當作篩選條件，供回測分組）：
- close_pos：窗口內平均收盤位置 (收−低)/(高−低)，越接近 1 代表越常收在高點
- prior_ret_pct：窗口開始前 60 日漲跌幅（區分低檔吃貨 vs 高檔出貨）
- pos_vs_high_pct：T 收盤距 250 日最高的位置
- ma60_slope_pct：MA60 相對 ACC_WINDOW 根前的變化（%）；回測可選擇只做 ≥ 0（MA60 不往下）
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date
from functools import partial
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.data.price_fetcher import PriceFetcher
from src.indicators.moving_average import add_moving_averages
from src.screener.scan_runner import ScanRun, run_market_scan

logger = logging.getLogger(__name__)

ACC_WINDOW = 10
ACC_BASE_DAYS = 60
ACC_MIN_VOL_RATIO = 5.0
ACC_ACTIVE_DAY_RATIO = 3.0
ACC_MIN_ACTIVE_DAYS = 8
ACC_MAX_PRICE_CHANGE_PCT = 8.0
ACC_MAX_RANGE_PCT = 15.0
ACC_MIN_WINDOW_AVG_SHARES = 200_000  # 200 張
ACC_PRIOR_DAYS = 60
ACC_HIGH_LOOKBACK = 250
ACC_MIN_BARS = ACC_WINDOW + ACC_BASE_DAYS + 1
SHARES_PER_LOT = 1000
_BASE_FLOOR_SHARES = 1000.0  # 基期均量不足 1 張時以 1 張計，避免除以 0


@dataclass
class AccumulationSignal:
    stock_code: str
    signal_date: pd.Timestamp
    close: float
    box_high: float
    box_low: float
    vol_ratio: float
    active_days: int
    window_avg_lots: float
    base_avg_lots: float
    price_change_pct: float
    range_pct: float
    close_pos: float
    prior_ret_pct: Optional[float]
    pos_vs_high_pct: Optional[float]
    ma60_slope_pct: Optional[float] = None
    review_notes: List[str] = field(default_factory=list)


class AccFrame:
    """逐日判斷所需的欄位先一次算好（向量化），回測時每天只做查表。"""

    def __init__(self, df: pd.DataFrame):
        df = df.sort_index()
        if "ma10" not in df.columns:
            df = add_moving_averages(df)
        self.df = df
        self.index = df.index
        self.open = df["open"].to_numpy(dtype=float)
        self.high = df["high"].to_numpy(dtype=float)
        self.low = df["low"].to_numpy(dtype=float)
        self.close = df["close"].to_numpy(dtype=float)
        self.volume = df["volume"].to_numpy(dtype=float)
        self.ma10 = df["ma10"].to_numpy(dtype=float)
        ma60 = df["ma60"].astype(float)
        self.ma60_slope_pct = ((ma60 / ma60.shift(ACC_WINDOW) - 1) * 100).to_numpy()
        self.prev_close = np.concatenate(([np.nan], self.close[:-1]))

        vol = df["volume"].astype(float)
        w = ACC_WINDOW
        self.window_avg = vol.rolling(w, min_periods=w).mean().to_numpy()
        base = vol.shift(w).rolling(ACC_BASE_DAYS, min_periods=ACC_BASE_DAYS).mean()
        self.base_avg = base.to_numpy()
        base_floor = np.maximum(self.base_avg, _BASE_FLOOR_SHARES)
        self.vol_ratio = self.window_avg / base_floor

        n = len(df)
        self.active_days = np.zeros(n, dtype=int)
        if n >= w:
            windows = np.lib.stride_tricks.sliding_window_view(self.volume, w)  # 第 k 列 = 第 k..k+w-1 根
            thresholds = base_floor[w - 1 :] * ACC_ACTIVE_DAY_RATIO
            self.active_days[w - 1 :] = (windows >= thresholds[:, None]).sum(axis=1)

        close = df["close"].astype(float)
        self.box_high = df["high"].astype(float).rolling(w, min_periods=w).max().to_numpy()
        self.box_low = df["low"].astype(float).rolling(w, min_periods=w).min().to_numpy()
        self.price_change_pct = ((close / close.shift(w) - 1) * 100).to_numpy()
        self.range_pct = (self.box_high / self.box_low - 1) * 100

        spread = df["high"] - df["low"]
        pos = ((df["close"] - df["low"]) / spread.where(spread > 0)).fillna(0.5)
        self.close_pos = pos.rolling(w, min_periods=w).mean().to_numpy()
        self.prior_ret_pct = ((close.shift(w) / close.shift(w + ACC_PRIOR_DAYS) - 1) * 100).to_numpy()
        rolling_high = df["high"].astype(float).rolling(ACC_HIGH_LOOKBACK, min_periods=ACC_WINDOW).max()
        self.pos_vs_high_pct = ((close / rolling_high - 1) * 100).to_numpy()

        # 只看價平窄幅 + 流動性（不要求放量），供回測對照組使用
        self.box_only = (
            (np.abs(self.price_change_pct) <= ACC_MAX_PRICE_CHANGE_PCT)
            & (self.range_pct <= ACC_MAX_RANGE_PCT)
            & (self.window_avg >= ACC_MIN_WINDOW_AVG_SHARES)
            & ~np.isnan(self.base_avg)
        )
        self.passes = (
            self.box_only
            & (self.vol_ratio >= ACC_MIN_VOL_RATIO)
            & (self.active_days >= ACC_MIN_ACTIVE_DAYS)
        )

    def __len__(self) -> int:
        return len(self.index)


def _opt(value: float) -> Optional[float]:
    return None if np.isnan(value) else round(float(value), 2)


def evaluate_accumulation(
    f: AccFrame,
    idx: int,
    stock_code: str = "",
    require_volume: bool = True,
) -> Optional[AccumulationSignal]:
    """第 idx 根 K 棒是否為量增價平吃貨訊號。require_volume=False 只看價平窄幅（回測對照組）。"""
    mask = f.passes if require_volume else f.box_only
    if idx < ACC_MIN_BARS - 1 or idx >= len(f) or not mask[idx]:
        return None

    window_lots = f.window_avg[idx] / SHARES_PER_LOT
    base_lots = f.base_avg[idx] / SHARES_PER_LOT
    change = float(f.price_change_pct[idx])
    sign = "+" if change >= 0 else ""
    notes = [
        f"近{ACC_WINDOW}日均量 {window_lots:,.0f} 張 = 前{ACC_BASE_DAYS}日均量 {base_lots:,.1f} 張的 {f.vol_ratio[idx]:.0f}×",
        f"{f.active_days[idx]}/{ACC_WINDOW} 天量 ≥ {ACC_ACTIVE_DAY_RATIO:g}×基期",
        f"{ACC_WINDOW}日漲跌 {sign}{change:.1f}%｜箱型 {f.box_low[idx]:g}～{f.box_high[idx]:g}（{f.range_pct[idx]:.1f}%）",
        f"平均收盤位置 {f.close_pos[idx]:.2f}（1=收最高）",
    ]
    slope = f.ma60_slope_pct[idx]
    if not np.isnan(slope):
        notes.append(f"MA60 {ACC_WINDOW}日變化 {slope:+.1f}%" + ("" if slope >= 0 else "（往下）"))
    return AccumulationSignal(
        stock_code=stock_code,
        signal_date=f.index[idx],
        close=float(f.close[idx]),
        box_high=float(f.box_high[idx]),
        box_low=float(f.box_low[idx]),
        vol_ratio=round(float(f.vol_ratio[idx]), 1),
        active_days=int(f.active_days[idx]),
        window_avg_lots=round(float(window_lots), 1),
        base_avg_lots=round(float(base_lots), 1),
        price_change_pct=round(change, 2),
        range_pct=round(float(f.range_pct[idx]), 2),
        close_pos=round(float(f.close_pos[idx]), 2),
        prior_ret_pct=_opt(f.prior_ret_pct[idx]),
        pos_vs_high_pct=_opt(f.pos_vs_high_pct[idx]),
        ma60_slope_pct=_opt(f.ma60_slope_pct[idx]),
        review_notes=notes,
    )


# ---------------------------------------------------------------- 每日掃描


@dataclass
class AccumulationScanOutput:
    results: List[AccumulationSignal]
    price_data: Dict[str, pd.DataFrame]
    scan_date: date
    is_trading_day: bool


def _process_stock(
    stock_code: str,
    fetcher: PriceFetcher,
    end_date: Optional[date] = None,
) -> Tuple[str, Optional[AccumulationSignal], Optional[pd.DataFrame]]:
    df = fetcher.fetch(stock_code, end_date=end_date)
    if df is None or len(df) < ACC_MIN_BARS:
        return stock_code, None, df
    f = AccFrame(df)
    return stock_code, evaluate_accumulation(f, len(f) - 1, stock_code=stock_code), f.df


def scan_accumulation(
    max_workers: int = 8,
    stock_limit: Optional[int] = None,
    end_date: Optional[date] = None,
    trading_day: Optional[bool] = None,
) -> AccumulationScanOutput:
    run: ScanRun[AccumulationSignal] = run_market_scan(
        partial(_process_stock, end_date=end_date),
        max_workers=max_workers,
        stock_limit=stock_limit,
        end_date=end_date,
        desc="量增價平吃貨掃描",
        trading_day=trading_day,
    )
    results = sorted(run.results, key=lambda r: r.vol_ratio, reverse=True)
    logger.info("量增價平吃貨掃描：%d 檔符合 / %d 檔", len(results), run.total_codes)
    return AccumulationScanOutput(
        results=results,
        price_data=run.price_data,
        scan_date=run.scan_date,
        is_trading_day=run.is_trading_day,
    )
