"""高檔收斂洗盤選股（資安/PQC 題材優先）。

型態：第一段上漲（近 60 日漲幅 ≥ 40%）→ 高檔震盪 10～25 日、振幅收斂、低點墊高、
MA5/10/20 糾結、MA60 上彎、洗盤量縮 → 回測 5 日線轉強（進場 A）或帶量突破（進場 B）。

模糊字眼的量化方式（全部只用收盤後已知資料）：
- 第一段上漲：整理區起點 P = 整理區內的最高價，且為往前 60 根的最高價；P 往前 60 根最低價 → P 最高價漲幅 ≥ 40%
- 高檔震盪：P 之後不再創高，整理 10～25 根，整理區最低點守住當日 MA60
- 振幅越來越小、低點越來越高：整理區切前後兩半，後半振幅 < 前半 × 0.8，後半最低 > 前半最低
- 均線糾結：整理區最後 8 根內，曾有一天 (MA5/10/20 最大 − 最小) / 收盤 ≤ 3%
- MA60 往上：MA60 高於 5 根前
- 整理期間量縮：整理區內下跌日的平均量 < 上漲日的平均量（洗盤下跌時量縮）
- 整理區頂：整理區內最高收盤價；整理區中線：(P 最高價 + 整理區最低價) / 2

進場：
- A：回測日 R 盤中低點 ≤ MA5 × 1.01 且收盤 ≥ MA5；隔日 T 收盤 > R 收盤且 > MA5 → T 收盤買進，停損 R 低點
- B：收盤 > 整理區頂、量 ≥ 前 5 日均量 2 倍、漲幅 ≥ 3% → 隔日開盤買進（一字漲停放棄），停損突破 K 低點
- 觀察：今日剛好是回測日（明日收盤轉強即成立進場 A）
不碰：連續 3 根以上漲停（此處）；處置股、本益比遠高於同業（每日掃描另外排除，見 scan_high_base）。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date
from functools import partial
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from src.data.market_flags import fetch_disposal_codes, fetch_pe_ratios, industry_pe_medians
from src.data.monthly_revenue import get_revenue_yoy
from src.data.price_fetcher import PriceFetcher
from src.data.stock_metadata import StockMetadata, lookup_metadata
from src.indicators.moving_average import add_moving_averages
from src.screener.cyber_pqc_universe import CYBER_PQC_UNIVERSE, is_cyber_pqc
from src.screener.scan_runner import ScanRun, run_market_scan

logger = logging.getLogger(__name__)

HB_RALLY_LOOKBACK = 60
HB_RALLY_MIN_GAIN_PCT = 40.0
HB_BOX_MIN_BARS = 10
HB_BOX_MAX_BARS = 25
HB_RANGE_CONTRACTION_MAX = 0.8
HB_MA_CLUSTER_LOOKBACK = 8
HB_MA_CLUSTER_MAX_PCT = 3.0
HB_MA60_SLOPE_BARS = 5
HB_RETEST_TOUCH_TOL = 0.01
HB_BREAKOUT_VOL_MULT = 2.0
HB_BREAKOUT_MIN_GAIN_PCT = 3.0
HB_LIMIT_UP_PCT = 9.5
HB_MAX_CONSECUTIVE_LIMIT_UPS = 2  # 連續 3 根以上漲停不碰
HB_MIN_AVG_VOLUME_20D = 300_000  # 300 張（股數）；原策略未訂，只擋冷門股（普鴻 12/1 的 20 日均量僅 489 張）
HB_REVENUE_MIN_YOY_PCT = 15.0
HB_PE_MAX_MULT_OF_INDUSTRY = 2.0  # 本益比 > 同業中位數 2 倍視為「明顯高過同業」
HB_RESONANCE_MIN_GAIN_PCT = 2.0
HB_RESONANCE_MIN_COUNT = 2
HB_MIN_BARS = 130
# 高勝率組合：訊號日收盤離停損 ≥ 8%，出場改為 1.5R 先賣一半（賣半前只看停損）、其餘收盤破 MA10
HB_HIGH_WIN_MIN_RISK_PCT = 8.0
HB_HALF_TP_R = 1.5
# 買進隔天（賣半前）：開盤比前收低 ≥ 2% → 開盤停損；收黑且實體 ≥ 前收 3% → 收盤停損
HB_EARLY_GAP_PCT = 2.0
HB_EARLY_BLACK_BODY_PCT = 3.0

KIND_A = "A"
KIND_B = "B"
KIND_AB = "A+B"
KIND_WATCH = "watch"
KIND_LABELS = {
    KIND_AB: "進場A+B",
    KIND_A: "進場A 回測轉強",
    KIND_B: "進場B 帶量突破",
    KIND_WATCH: "觀察 今日回測5日線",
}
_KIND_ORDER = {KIND_AB: 0, KIND_A: 1, KIND_B: 2, KIND_WATCH: 3}
TRADE_KINDS = (KIND_A, KIND_B, KIND_AB)

EXIT_RULE_TEXT = "出場：收盤破停損全出｜收盤破 MA5 減碼一半｜收盤破 MA10 全出"
HB_NOTE = (
    "觀察名單，非買進訊號：全市場回測扣成本後約打平"
    "（2023/12–2026 勝率 28.5%、2021–2023 勝率 27.7%），獲利集中在少數大漲股；"
    "兩段期間都較好的只有「收盤站上整理區頂」"
)

HB_HIGH_WIN_EXIT_TEXT = (
    "🎯 高勝率組合出場：盤中碰 1.5R 停利先賣一半；賣半前只看停損（盤中跌破全出），"
    f"賣半後剩下的收盤破 MA10 出；買進隔天開低 ≥ {HB_EARLY_GAP_PCT:g}% 開盤停損、"
    f"收黑 K 實體 ≥ {HB_EARLY_BLACK_BODY_PCT:g}% 收盤停損"
)
HB_HIGH_WIN_NOTE = (
    "訊號日收盤離停損 ≥ 8%。回測扣成本：保留期 2017/6–2020 PF 1.55、勝率 38%、每筆 +2.4%；"
    "2021–2026 兩段 PF 1.31～1.63。未達 PF 2.0，獲利集中在少數大漲股，虧損單約 −8%，部位要小"
)


@dataclass
class HighBaseBox:
    start_date: pd.Timestamp
    end_date: pd.Timestamp
    length: int
    peak_high: float
    rally_low: float
    rally_gain_pct: float
    top_close: float
    low: float
    mid: float
    range_first_pct: float
    range_second_pct: float
    ma_spread_min_pct: float
    down_volume_avg: float
    up_volume_avg: float


@dataclass
class HighBaseSignal:
    stock_code: str
    kind: str
    signal_date: pd.Timestamp
    open: float
    high: float
    low: float
    close: float
    volume: float
    ma5: float
    ma10: float
    ma20: float
    ma60: float
    daily_gain_pct: float
    volume_ratio_5d: float
    box: HighBaseBox
    stop_loss_price: float
    alt_stop_price: Optional[float]
    above_box_top: bool
    risk_pct: float
    retest_date: Optional[pd.Timestamp] = None
    retest_low: Optional[float] = None
    theme: bool = False
    revenue_label: Optional[str] = None
    revenue_yoy_pct: Optional[float] = None
    resonance_count: Optional[int] = None
    pe_ratio: Optional[float] = None
    industry_pe_median: Optional[float] = None
    review_notes: List[str] = field(default_factory=list)

    @property
    def kind_label(self) -> str:
        return KIND_LABELS.get(self.kind, self.kind)

    @property
    def is_trade(self) -> bool:
        return self.kind in TRADE_KINDS

    @property
    def entry_rule(self) -> str:
        if self.kind in (KIND_A, KIND_AB):
            return f"今日收盤 {self.close:.2f} 買進（盤後才看到則明日開盤前重新評估）"
        if self.kind == KIND_B:
            return "明日開盤買進；一字漲停買不到就放棄"
        return f"明日收盤 > {self.close:.2f} 且站上 MA5 即成立進場A"

    @property
    def is_high_win_setup(self) -> bool:
        return self.is_trade and self.risk_pct >= HB_HIGH_WIN_MIN_RISK_PCT

    @property
    def half_tp_price(self) -> float:
        """以今日收盤估的 1.5R 停利價；進場B 實際以隔日開盤價重算。"""
        return round(self.close + HB_HALF_TP_R * (self.close - self.stop_loss_price), 2)

    @property
    def early_gap_price(self) -> Optional[float]:
        """進場A / A+B 以今日收盤買進：明日開盤低於此價就停損；進場B 要等明日買進後才知道。"""
        if self.kind not in (KIND_A, KIND_AB):
            return None
        return round(self.close * (1 - HB_EARLY_GAP_PCT / 100), 2)

    @property
    def stars(self) -> int:
        score = int(self.above_box_top)
        score += int(self.resonance_count is not None and self.resonance_count >= HB_RESONANCE_MIN_COUNT)
        score += int(self.revenue_yoy_pct is not None and self.revenue_yoy_pct > HB_REVENUE_MIN_YOY_PCT)
        return score


@dataclass
class HighBaseExclusion:
    stock_code: str
    reason: str


@dataclass
class HighBaseScanOutput:
    theme_hits: List[HighBaseSignal]
    other_hits: List[HighBaseSignal]
    excluded: List[HighBaseExclusion]
    price_data: Dict[str, pd.DataFrame]
    scan_date: date
    is_trading_day: bool
    resonance_codes: List[str] = field(default_factory=list)
    checks_skipped: List[str] = field(default_factory=list)

    @property
    def all_hits(self) -> List[HighBaseSignal]:
        return self.theme_hits + self.other_hits


class HBFrame:
    """預先抽出 numpy 陣列並快取整理區判斷，供逐日回測重複呼叫。"""

    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.index = df.index
        self.open = df["open"].to_numpy(dtype=float)
        self.high = df["high"].to_numpy(dtype=float)
        self.low = df["low"].to_numpy(dtype=float)
        self.close = df["close"].to_numpy(dtype=float)
        self.volume = df["volume"].to_numpy(dtype=float)
        self.ma5 = df["ma5"].to_numpy(dtype=float)
        self.ma10 = df["ma10"].to_numpy(dtype=float)
        self.ma20 = df["ma20"].to_numpy(dtype=float)
        self.ma60 = df["ma60"].to_numpy(dtype=float)
        self.prev_close = np.concatenate(([np.nan], self.close[:-1]))
        self._boxes: Dict[int, Optional[HighBaseBox]] = {}

    def __len__(self) -> int:
        return len(self.close)

    def box(self, end_idx: int) -> Optional[HighBaseBox]:
        if end_idx not in self._boxes:
            self._boxes[end_idx] = find_box(self, end_idx)
        return self._boxes[end_idx]


def prepare_frame(df: pd.DataFrame) -> pd.DataFrame:
    """去掉量為 0 的 K 棒（yfinance 會補 O=H=L=C、量 0 的空白日）後計算均線。"""
    work = df[df["volume"] > 0]
    return add_moving_averages(work)


def find_box(f: HBFrame, end_idx: int) -> Optional[HighBaseBox]:
    """檢查以 end_idx 為最後一根的高檔收斂整理區是否成立。"""
    e = end_idx
    first_candidate = e - HB_BOX_MAX_BARS + 1
    last_candidate = e - HB_BOX_MIN_BARS + 1
    if first_candidate - HB_RALLY_LOOKBACK < 0 or e >= len(f):
        return None

    p = first_candidate + int(np.argmax(f.high[first_candidate : last_candidate + 1]))
    peak_high = f.high[p]
    if f.high[p + 1 : e + 1].max() > peak_high:
        return None  # 整理期間創新高 → 不是整理

    rally_start = p - HB_RALLY_LOOKBACK + 1
    if f.high[rally_start:p].max() > peak_high:
        return None  # P 不是第一段上漲的高點（整理區比 25 根還長）
    rally_low = f.low[rally_start : p + 1].min()
    if not rally_low > 0:
        return None
    rally_gain_pct = (peak_high / rally_low - 1) * 100
    if rally_gain_pct < HB_RALLY_MIN_GAIN_PCT:
        return None

    box_low_idx = p + int(np.argmin(f.low[p : e + 1]))
    box_low = f.low[box_low_idx]
    ma60_at_low = f.ma60[box_low_idx]
    if np.isnan(ma60_at_low) or box_low < ma60_at_low:
        return None  # 洗盤跌破季線 → 不算高檔

    length = e - p + 1
    half = length // 2
    first_hi, first_lo = f.high[p : p + half].max(), f.low[p : p + half].min()
    second_hi, second_lo = f.high[p + half : e + 1].max(), f.low[p + half : e + 1].min()
    range_first = first_hi - first_lo
    range_second = second_hi - second_lo
    if range_first <= 0 or range_second >= range_first * HB_RANGE_CONTRACTION_MAX:
        return None
    if second_lo <= first_lo:
        return None

    cluster_start = e - HB_MA_CLUSTER_LOOKBACK + 1
    mas = np.vstack(
        (f.ma5[cluster_start : e + 1], f.ma10[cluster_start : e + 1], f.ma20[cluster_start : e + 1])
    )
    if np.isnan(mas).any():
        return None
    spreads = (mas.max(axis=0) - mas.min(axis=0)) / f.close[cluster_start : e + 1] * 100
    ma_spread_min = float(spreads.min())
    if ma_spread_min > HB_MA_CLUSTER_MAX_PCT:
        return None

    ma60_now, ma60_before = f.ma60[e], f.ma60[e - HB_MA60_SLOPE_BARS]
    if np.isnan(ma60_now) or np.isnan(ma60_before) or ma60_now <= ma60_before:
        return None

    change = f.close[p : e + 1] - f.prev_close[p : e + 1]
    vols = f.volume[p : e + 1]
    down, up = vols[change < 0], vols[change > 0]
    if len(down) == 0 or len(up) == 0:
        return None
    down_avg, up_avg = float(down.mean()), float(up.mean())
    if down_avg >= up_avg:
        return None

    return HighBaseBox(
        start_date=f.index[p],
        end_date=f.index[e],
        length=length,
        peak_high=round(float(peak_high), 2),
        rally_low=round(float(rally_low), 2),
        rally_gain_pct=round(float(rally_gain_pct), 1),
        top_close=round(float(f.close[p : e + 1].max()), 2),
        low=round(float(box_low), 2),
        mid=round(float((peak_high + box_low) / 2), 2),
        range_first_pct=round(float(range_first / first_lo * 100), 1),
        range_second_pct=round(float(range_second / second_lo * 100), 1),
        ma_spread_min_pct=round(ma_spread_min, 2),
        down_volume_avg=down_avg,
        up_volume_avg=up_avg,
    )


def consecutive_limit_ups(f: HBFrame, idx: int, limit_pct: float = HB_LIMIT_UP_PCT) -> int:
    count = 0
    j = idx
    while j >= 1 and f.prev_close[j] > 0 and (f.close[j] / f.prev_close[j] - 1) * 100 >= limit_pct:
        count += 1
        j -= 1
    return count


def _is_retest(f: HBFrame, idx: int) -> bool:
    ma5 = f.ma5[idx]
    if np.isnan(ma5):
        return False
    return f.low[idx] <= ma5 * (1 + HB_RETEST_TOUCH_TOL) and f.close[idx] >= ma5


def _box_notes(box: HighBaseBox) -> List[str]:
    return [
        f"第一段上漲 +{box.rally_gain_pct:.1f}%（{box.rally_low:.2f} → {box.peak_high:.2f}）",
        f"整理 {box.length} 日 {box.start_date:%m/%d}～{box.end_date:%m/%d}，"
        f"振幅 {box.range_first_pct:.1f}% → {box.range_second_pct:.1f}%，低點墊高",
        f"均線糾結：三線乖離最小 {box.ma_spread_min_pct:.1f}% | 量縮：跌日均量 "
        f"{box.down_volume_avg / 1000:,.0f} 張 < 漲日 {box.up_volume_avg / 1000:,.0f} 張",
        f"整理區頂（最高收盤）{box.top_close:.2f}｜中線 {box.mid:.2f}｜低 {box.low:.2f}",
    ]


def evaluate_high_base(
    data: pd.DataFrame | HBFrame,
    idx: Optional[int] = None,
    stock_code: str = "",
) -> Optional[HighBaseSignal]:
    """評估 idx（預設最後一根）當天的訊號；data 需已含 MA（見 prepare_frame）。"""
    f = data if isinstance(data, HBFrame) else HBFrame(data)
    i = len(f) - 1 if idx is None else idx
    if i < HB_MIN_BARS - 1 or i >= len(f):
        return None

    close, low = f.close[i], f.low[i]
    if not (close > 0 and low > 0 and f.prev_close[i] > 0 and f.volume[i] > 0):
        return None
    if f.volume[i - 19 : i + 1].mean() < HB_MIN_AVG_VOLUME_20D:
        return None
    limit_ups = consecutive_limit_ups(f, i)
    if limit_ups > HB_MAX_CONSECUTIVE_LIMIT_UPS:
        return None

    daily_gain_pct = float((close / f.prev_close[i] - 1) * 100)
    prior_vol = f.volume[i - 5 : i].mean()
    volume_ratio = float(f.volume[i] / prior_vol) if prior_vol > 0 else 0.0

    kind: Optional[str] = None
    box = f.box(i - 1)
    retest_idx: Optional[int] = None
    if box is not None:
        r = i - 1
        is_a = _is_retest(f, r) and close > f.close[r] and close > f.ma5[i]
        is_b = (
            close > box.top_close
            and volume_ratio >= HB_BREAKOUT_VOL_MULT
            and daily_gain_pct >= HB_BREAKOUT_MIN_GAIN_PCT
        )
        if is_a and is_b:
            kind = KIND_AB
        elif is_a:
            kind = KIND_A
        elif is_b:
            kind = KIND_B
        if is_a:
            retest_idx = r

    if kind is None:
        box = f.box(i)
        if box is None or not _is_retest(f, i):
            return None
        kind = KIND_WATCH

    if kind in (KIND_A, KIND_AB):
        stop = float(f.low[retest_idx])
        alt_stop = None
    elif kind == KIND_B:
        stop = float(low)
        alt_stop = box.mid
    else:
        stop = float(low)
        alt_stop = None

    above_top = kind != KIND_WATCH and close >= box.top_close
    risk_pct = float((close - stop) / close * 100)

    notes = _box_notes(box)
    if retest_idx is not None:
        notes.append(
            f"回測日 {f.index[retest_idx]:%m/%d}：低 {f.low[retest_idx]:.2f} 碰 MA5 "
            f"{f.ma5[retest_idx]:.2f}，收 {f.close[retest_idx]:.2f} 守住"
        )
    if kind in (KIND_B, KIND_AB):
        notes.append(f"突破：收盤 {close:.2f} > 整理區頂 {box.top_close:.2f}，量 {volume_ratio:.1f}× 5日均量")
    if kind == KIND_WATCH:
        notes.append(f"今日低 {low:.2f} 碰 MA5 {f.ma5[i]:.2f}，收 {close:.2f} 守住")
    notes.append(
        f"停損：收盤跌破 {stop:.2f}（風險 {risk_pct:.1f}%）"
        + (f"｜備選：整理區中線 {alt_stop:.2f}" if alt_stop else "")
    )

    return HighBaseSignal(
        stock_code=stock_code,
        kind=kind,
        signal_date=f.index[i],
        open=round(float(f.open[i]), 2),
        high=round(float(f.high[i]), 2),
        low=round(float(low), 2),
        close=round(float(close), 2),
        volume=float(f.volume[i]),
        ma5=round(float(f.ma5[i]), 2),
        ma10=round(float(f.ma10[i]), 2),
        ma20=round(float(f.ma20[i]), 2),
        ma60=round(float(f.ma60[i]), 2),
        daily_gain_pct=round(daily_gain_pct, 2),
        volume_ratio_5d=round(volume_ratio, 2),
        box=box,
        stop_loss_price=round(stop, 2),
        alt_stop_price=alt_stop,
        above_box_top=bool(above_top),
        risk_pct=round(risk_pct, 1),
        retest_date=f.index[retest_idx] if retest_idx is not None else None,
        retest_low=round(float(f.low[retest_idx]), 2) if retest_idx is not None else None,
        theme=is_cyber_pqc(stock_code),
        review_notes=notes,
    )


def prepare_market_regime(benchmark_df: Optional[pd.DataFrame]) -> Optional[pd.Series]:
    """0050 大盤濾網（同長下影線反轉）：收盤 > MA20 且 MA20 > MA60 → True。均線暖身不足的日子不列入。"""
    if benchmark_df is None or benchmark_df.empty:
        return None
    close = benchmark_df["close"].astype(float)
    ma20 = close.rolling(20, min_periods=20).mean()
    ma60 = close.rolling(60, min_periods=60).mean()
    valid = ma60.notna()
    regime = ((close > ma20) & (ma20 > ma60))[valid]
    return regime.sort_index()


def market_regime_ok(regime: Optional[pd.Series], as_of: pd.Timestamp) -> Optional[bool]:
    """as_of 當天（或之前最近一個交易日）的大盤濾網；無資料回傳 None（不檢查）。"""
    if regime is None or regime.empty:
        return None
    pos = regime.index.searchsorted(pd.Timestamp(as_of), side="right") - 1
    if pos < 0:
        return None
    return bool(regime.iloc[pos])


def is_strengthening(df: pd.DataFrame) -> bool:
    """族群共振用的「轉強」：當日漲 ≥ 2% 且收盤站上 MA5/10/20。"""
    if df is None or len(df) < 21:
        return False
    row, prev = df.iloc[-1], df.iloc[-2]
    try:
        gain = (row["close"] / prev["close"] - 1) * 100
        return bool(
            gain >= HB_RESONANCE_MIN_GAIN_PCT
            and row["close"] > row["ma5"]
            and row["close"] > row["ma10"]
            and row["close"] > row["ma20"]
        )
    except (KeyError, ZeroDivisionError, TypeError):
        return False


def _process_high_base_stock(
    stock_code: str,
    fetcher: PriceFetcher,
    end_date: Optional[date] = None,
) -> Tuple[str, Optional[HighBaseSignal], Optional[pd.DataFrame]]:
    df = fetcher.fetch(stock_code, end_date=end_date)
    if df is None:
        return stock_code, None, None
    df = prepare_frame(df)
    return stock_code, evaluate_high_base(df, stock_code=stock_code), df


def sort_high_base_signals(signals: List[HighBaseSignal]) -> List[HighBaseSignal]:
    return sorted(
        signals,
        key=lambda s: (not s.is_high_win_setup, _KIND_ORDER.get(s.kind, 9), -s.stars, s.risk_pct),
    )


def apply_daily_filters(
    signals: List[HighBaseSignal],
    price_data: Dict[str, pd.DataFrame],
    scan_date: date,
    metadata: Optional[Dict[str, StockMetadata]] = None,
    disposal_codes: Optional[Set[str]] = None,
    pe_ratios: Optional[Dict[str, float]] = None,
    revenue_lookup=get_revenue_yoy,
) -> Tuple[List[HighBaseSignal], List[HighBaseSignal], List[HighBaseExclusion], List[str], List[str]]:
    """處置/本益比排除、族群共振、月營收，再分成題材股與其他族群。"""
    meta = metadata or {}
    skipped: List[str] = []
    if disposal_codes is None:
        skipped.append("處置股")
    if pe_ratios is None:
        skipped.append("本益比")
    pe_medians = industry_pe_medians(pe_ratios, meta) if pe_ratios else {}

    latest = max((df.index[-1] for df in price_data.values() if len(df)), default=None)
    resonance = sorted(
        code
        for code in CYBER_PQC_UNIVERSE
        if code in price_data
        and len(price_data[code])
        and price_data[code].index[-1] == latest
        and is_strengthening(price_data[code])
    )

    kept: List[HighBaseSignal] = []
    excluded: List[HighBaseExclusion] = []
    for s in signals:
        if disposal_codes is not None and s.stock_code in disposal_codes:
            excluded.append(HighBaseExclusion(s.stock_code, "處置中"))
            continue
        industry = lookup_metadata(meta, s.stock_code).industry
        s.pe_ratio = (pe_ratios or {}).get(s.stock_code)
        s.industry_pe_median = pe_medians.get(industry)
        if (
            s.pe_ratio is not None
            and s.industry_pe_median
            and s.pe_ratio > s.industry_pe_median * HB_PE_MAX_MULT_OF_INDUSTRY
        ):
            excluded.append(
                HighBaseExclusion(
                    s.stock_code,
                    f"本益比 {s.pe_ratio:.1f} > 同業中位數 {s.industry_pe_median:.1f} × {HB_PE_MAX_MULT_OF_INDUSTRY:g}",
                )
            )
            continue
        kept.append(s)

    theme_hits: List[HighBaseSignal] = []
    other_hits: List[HighBaseSignal] = []
    for s in kept:
        yoy = revenue_lookup(s.stock_code, scan_date) if revenue_lookup else None
        if yoy is not None:
            s.revenue_label = yoy.label
            s.revenue_yoy_pct = yoy.yoy_pct
            s.review_notes.append(f"月營收 {yoy.label} 年增 {yoy.yoy_pct:+.1f}%")
        else:
            s.review_notes.append("月營收：未取得，未檢查")
        if s.theme:
            s.resonance_count = len(resonance)
            s.review_notes.append(
                f"族群共振：資安/PQC 今日轉強 {len(resonance)} 檔"
                + ("（加分）" if len(resonance) >= HB_RESONANCE_MIN_COUNT else "")
            )
            if s.revenue_yoy_pct is not None and s.revenue_yoy_pct <= HB_REVENUE_MIN_YOY_PCT:
                s.review_notes.append(f"⚠️ 月營收年增未超過 {HB_REVENUE_MIN_YOY_PCT:.0f}%，移出題材主清單")
                other_hits.append(s)
            else:
                theme_hits.append(s)
        else:
            other_hits.append(s)

    return (
        sort_high_base_signals(theme_hits),
        sort_high_base_signals(other_hits),
        excluded,
        resonance,
        skipped,
    )


def scan_high_base(
    max_workers: int = 8,
    stock_limit: Optional[int] = None,
    end_date: Optional[date] = None,
    trading_day: Optional[bool] = None,
    metadata: Optional[Dict[str, StockMetadata]] = None,
) -> HighBaseScanOutput:
    run: ScanRun[HighBaseSignal] = run_market_scan(
        partial(_process_high_base_stock, end_date=end_date),
        max_workers=max_workers,
        stock_limit=stock_limit,
        end_date=end_date,
        desc="高檔收斂洗盤掃描",
        trading_day=trading_day,
    )

    disposal = fetch_disposal_codes(run.scan_date) if run.results else set()
    pe_ratios = fetch_pe_ratios() if run.results else {}
    theme_hits, other_hits, excluded, resonance, skipped = apply_daily_filters(
        run.results,
        run.price_data,
        run.scan_date,
        metadata=metadata,
        disposal_codes=disposal,
        pe_ratios=pe_ratios,
    )
    logger.info(
        "高檔收斂洗盤：題材 %d / 其他 %d / 排除 %d（共 %d 檔）",
        len(theme_hits),
        len(other_hits),
        len(excluded),
        run.total_codes,
    )
    return HighBaseScanOutput(
        theme_hits=theme_hits,
        other_hits=other_hits,
        excluded=excluded,
        price_data=run.price_data,
        scan_date=run.scan_date,
        is_trading_day=run.is_trading_day,
        resonance_codes=resonance,
        checks_skipped=skipped,
    )
