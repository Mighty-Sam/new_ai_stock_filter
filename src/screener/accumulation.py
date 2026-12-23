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

每日推播（吃貨後放量突破，與回測的 breakout_entry 同一套規則）：
- 吃貨訊號（setup）出現後 ACC_BREAKOUT_WAIT_DAYS 根內，收盤 > 箱頂且量 ≥ 基期均量 × ACC_BREAKOUT_VOL_RATIO
  → 今日突破，參考隔日開盤進場；等待期間又出現新吃貨訊號就改用新箱型
- 有 setup 但尚未突破 → 吃貨中（觀察）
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

# 突破進場與出場（回測與每日推播共用）
ACC_BREAKOUT_WAIT_DAYS = 20  # 吃貨訊號後最多等幾根 K 棒突破箱頂
ACC_BREAKOUT_VOL_RATIO = 3.0  # 突破日成交量 ≥ 基期均量 × 此倍數
ACC_STOP_BUFFER_PCT = 3.0  # 停損：收盤 < 箱底 ×（1 − 此%）
ACC_TRAIL_ARM_PCT = 15.0  # 收盤曾漲到買價 + 此% 後，收盤跌破 MA10 出場
ACC_MAX_HOLD_DAYS = 40
_STATE_LOOKBACK = 80  # 每日判斷狀態時往回重播的 K 棒數

# 突破進場提醒（推播只提醒、不過濾）：回測加上這兩條，均報酬 +2.6% → +3.0%/筆、逐年都轉正，
# 但對照組也同樣改善，且門檻是事後挑的，證據偏弱。
ACC_MAX_ENTRY_GAP_PCT = 8.0  # 明日開盤高於箱頂超過此 % 不追
ACC_CLIMAX_VOL_X = 4.0  # 突破日量 > 吃貨窗口均量此倍數＝爆量

# 推播採用的出場（回測 --half-tp）：停損價不變（箱底 −3%）但改盤中觸價；碰 1.5R 先賣一半、剩下收盤破 MA10 出。
# 回測比原本出場每筆多 +0.3～+1.0%，拿掉最賺 10 筆後平均由負轉正（較不靠少數大漲股）；PF 約 1.5～1.6。
ACC_HALF_TP_R = 1.5
ACC_HALF_TP_MAX_HOLD_DAYS = 60

ACC_NOTE = (
    "觀察名單，非買進訊號。回測吃貨後放量突破＋1.5R 先賣一半（扣成本）："
    "2023/12–2026 勝率 51%、每筆 +3.5%，2021–2023 勝率 54%、每筆 +2.6%；2021、2022、2025 約打平"
)
ACC_EXIT_RULE_TEXT = (
    f"參考出場：盤中跌破停損價（箱底 −{ACC_STOP_BUFFER_PCT:g}%）全出；碰 {ACC_HALF_TP_R:g}R 停利先賣一半"
    f"（賣半前只看停損），剩下的收盤跌破 MA10 出場；最多持有 {ACC_HALF_TP_MAX_HOLD_DAYS} 日"
)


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


def stop_loss_price(setup: AccumulationSignal) -> float:
    return setup.box_low * (1 - ACC_STOP_BUFFER_PCT / 100)


def half_tp_price(entry_price: float, stop: float, r: float = ACC_HALF_TP_R) -> float:
    """先賣一半的停利價 = 買價 + r ×（買價 − 停損價）。"""
    return entry_price + r * (entry_price - stop)


def breakout_volume_x(f: AccFrame, idx: int, setup: AccumulationSignal) -> float:
    """突破日成交量 ÷ 吃貨窗口均量（> 數倍代表爆量）。"""
    window_shares = max(setup.window_avg_lots * SHARES_PER_LOT, _BASE_FLOOR_SHARES)
    return float(f.volume[idx]) / window_shares


def is_breakout(f: AccFrame, idx: int, setup: AccumulationSignal) -> bool:
    """收盤突破吃貨箱頂，且當日量 ≥ 基期均量 × ACC_BREAKOUT_VOL_RATIO。"""
    base_shares = max(setup.base_avg_lots * SHARES_PER_LOT, _BASE_FLOOR_SHARES)
    return bool(f.close[idx] > setup.box_high and f.volume[idx] >= base_shares * ACC_BREAKOUT_VOL_RATIO)


@dataclass
class AccumulationAlert:
    """每日推播用：今日突破（breakout）或吃貨中尚未突破（watching）。"""

    stock_code: str
    kind: str  # breakout | watching
    alert_date: pd.Timestamp
    close: float
    volume_lots: float
    setup: AccumulationSignal
    days_since_setup: int

    @property
    def is_breakout(self) -> bool:
        return self.kind == "breakout"

    @property
    def stop_loss_price(self) -> float:
        return stop_loss_price(self.setup)

    @property
    def below_box(self) -> bool:
        return self.close < self.setup.box_low

    @property
    def breakout_volume_x(self) -> float:
        """今日量 ÷ 吃貨窗口均量（與 breakout_volume_x() 相同口徑）。"""
        return self.volume_lots * SHARES_PER_LOT / max(self.setup.window_avg_lots * SHARES_PER_LOT, _BASE_FLOOR_SHARES)

    @property
    def is_climax(self) -> bool:
        return self.is_breakout and self.breakout_volume_x > ACC_CLIMAX_VOL_X

    @property
    def max_chase_price(self) -> float:
        """明日開盤高於此價（箱頂 + ACC_MAX_ENTRY_GAP_PCT%）不追。"""
        return self.setup.box_high * (1 + ACC_MAX_ENTRY_GAP_PCT / 100)

    @property
    def est_half_tp_price(self) -> Optional[float]:
        """以今日收盤當買價估算的 1.5R 停利價（實際依明日開盤價重算）；收盤不在停損之上則無。"""
        if not self.close > self.stop_loss_price:
            return None
        return round(half_tp_price(self.close, self.stop_loss_price), 2)

    @property
    def review_notes(self) -> List[str]:
        s = self.setup
        notes = [
            f"吃貨 {s.signal_date:%m/%d}：均量 {s.base_avg_lots:,.0f}→{s.window_avg_lots:,.0f} 張（{s.vol_ratio:.0f}×）",
            f"箱型 {s.box_low:.2f}～{s.box_high:.2f}（{s.range_pct:.1f}%）",
        ]
        if self.is_breakout:
            notes.append(
                f"今日收 {self.close:.2f} 突破箱頂，量 {self.volume_lots:,.0f} 張（吃貨均量 {self.breakout_volume_x:.1f}×）"
            )
            if self.is_climax:
                notes.append(f"⚠️ 爆量突破（>{ACC_CLIMAX_VOL_X:g}× 吃貨均量）")
            notes.append(f"不追高：明日開盤 > {self.max_chase_price:.2f}（箱頂 +{ACC_MAX_ENTRY_GAP_PCT:g}%）不追")
        notes.append(f"停損：盤中跌破 {self.stop_loss_price:.2f} 全出")
        if self.is_breakout and self.est_half_tp_price is not None:
            notes.append(f"{ACC_HALF_TP_R:g}R 停利 ≈ {self.est_half_tp_price:.2f} 先賣一半（依明日開盤價重算）")
        return notes


def accumulation_state(f: AccFrame, idx: int, stock_code: str = "") -> Optional[AccumulationAlert]:
    """第 idx 根 K 棒的吃貨狀態：重播最近 _STATE_LOOKBACK 根，規則與回測 breakout_entry 相同。

    突破過的 setup 視為已使用；之後要有新的吃貨訊號才會再出現，而且新吃貨窗口不能包含突破那根
    （否則突破隔天會因窗口仍是大量而又被當成「吃貨中」）。
    """
    if idx < ACC_MIN_BARS - 1 or idx >= len(f):
        return None
    setup: Optional[AccumulationSignal] = None
    setup_idx = -1
    last_breakout = -ACC_WINDOW - 1
    for i in range(max(ACC_MIN_BARS - 1, idx - _STATE_LOOKBACK), idx + 1):
        if setup is not None and i - setup_idx > ACC_BREAKOUT_WAIT_DAYS:
            setup = None
        if setup is not None and is_breakout(f, i, setup):
            if i == idx:
                return AccumulationAlert(
                    stock_code=stock_code,
                    kind="breakout",
                    alert_date=f.index[i],
                    close=float(f.close[i]),
                    volume_lots=float(f.volume[i]) / SHARES_PER_LOT,
                    setup=setup,
                    days_since_setup=i - setup_idx,
                )
            setup = None
            last_breakout = i
            continue
        if f.passes[i] and i - last_breakout >= ACC_WINDOW:
            signal = evaluate_accumulation(f, i, stock_code=stock_code)
            if signal is not None:
                setup, setup_idx = signal, i
    if setup is None:
        return None
    return AccumulationAlert(
        stock_code=stock_code,
        kind="watching",
        alert_date=f.index[idx],
        close=float(f.close[idx]),
        volume_lots=float(f.volume[idx]) / SHARES_PER_LOT,
        setup=setup,
        days_since_setup=idx - setup_idx,
    )


# ---------------------------------------------------------------- 每日掃描


@dataclass
class AccumulationScanOutput:
    breakouts: List[AccumulationAlert]
    watching: List[AccumulationAlert]
    price_data: Dict[str, pd.DataFrame]
    scan_date: date
    is_trading_day: bool
    stale_count: int = 0  # 資料未更新到最新交易日而略過的有訊號個股

    @property
    def all_alerts(self) -> List[AccumulationAlert]:
        return self.breakouts + self.watching


def _process_stock(
    stock_code: str,
    fetcher: PriceFetcher,
    end_date: Optional[date] = None,
) -> Tuple[str, Optional[AccumulationAlert], Optional[pd.DataFrame]]:
    df = fetcher.fetch(stock_code, end_date=end_date)
    if df is None or len(df) < ACC_MIN_BARS:
        return stock_code, None, df
    f = AccFrame(df)
    return stock_code, accumulation_state(f, len(f) - 1, stock_code=stock_code), f.df


def scan_accumulation(
    max_workers: int = 8,
    stock_limit: Optional[int] = None,
    end_date: Optional[date] = None,
    trading_day: Optional[bool] = None,
) -> AccumulationScanOutput:
    run: ScanRun[AccumulationAlert] = run_market_scan(
        partial(_process_stock, end_date=end_date),
        max_workers=max_workers,
        stock_limit=stock_limit,
        end_date=end_date,
        desc="量增價平吃貨掃描",
        trading_day=trading_day,
    )
    # 只保留最新 K 棒為全市場最新交易日的結果，避免資料落後的個股以舊日期混入
    latest = max((df.index[-1] for df in run.price_data.values() if len(df)), default=None)
    alerts = [a for a in run.results if a.alert_date == latest]
    stale = len(run.results) - len(alerts)
    if stale:
        logger.warning("量增價平吃貨：%d 檔有訊號但資料未更新到 %s，略過", stale, latest.date() if latest else "-")
    breakouts = sorted((a for a in alerts if a.is_breakout), key=lambda a: a.setup.vol_ratio, reverse=True)
    watching = sorted(
        (a for a in alerts if not a.is_breakout), key=lambda a: (a.below_box, -a.setup.vol_ratio)
    )
    logger.info(
        "量增價平吃貨掃描：今日突破 %d 檔、吃貨中 %d 檔 / %d 檔", len(breakouts), len(watching), run.total_codes
    )
    return AccumulationScanOutput(
        breakouts=breakouts,
        watching=watching,
        price_data=run.price_data,
        scan_date=run.scan_date,
        is_trading_day=run.is_trading_day,
        stale_count=stale,
    )
