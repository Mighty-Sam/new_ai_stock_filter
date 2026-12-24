"""三重底 → 突破 → 回踩 ≥ 8% → 再突破：每日掃描。

規則與 data/prereg_base_retest_20261224.md 登記版相同（scripts/run_base_retest_backtest.py --stop pull）：

  底部：突破日 X 前 60 根的 最高/最低-1 ≤ 35%，且有三個底（最低 ≤ 底部低點×1.05 的 K 棒，相隔 ≥ 10 根算新的一段）
  X 日：第一次收盤 > 底部最高；前 20 日均量 ≥ 500,000 股
  再突破 K：X 後 30 根內，第一根收盤 > 突破後高點 H，且從 H 拉回的最低 ≤ H×0.92、≥ 底部最高×0.90；
           途中收盤 < 底部最高×0.90 則作廢
  進場：K 隔天開盤（開盤鎖漲停不追）；停損 = 回踩最低；持有 20 根收盤出

只用收盤後已知資料。另外標記「打底量縮」（底部 60 根均量 ≤ 再往前 120 根均量），
這個條件尚未驗證，只用來前瞻記錄，不影響是否列入訊號。

回傳兩種結果：
  signal：今天（最後一根）就是 K，明天開盤進場
  setup：回踩已 ≥ 8% 且守住底部最高×0.90、還在 30 根期限內，收盤 > H 即觸發
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, asdict
from datetime import date
from functools import partial
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from src.data.price_fetcher import PriceFetcher
from src.screener.scan_runner import ScanRun, run_market_scan

logger = logging.getLogger(__name__)

MIN_AVG_VOL = 500_000
BASE_DAYS = 60
BASE_MAX_RANGE = 35.0
BOTTOM_TOL = 0.05
BOTTOM_GAP = 10
PULLBACK_MIN = 0.08
RETEST_FLOOR = 0.90
MAX_WAIT = 30
HOLD_DAYS = 20
VOL_DRY_MAX = 1.0
FETCH_DAYS = 420
FULL_ROWS = 260  # 約一年，量縮比（60 根 vs 前 120 根）才算得完整
MIN_ROWS = BASE_DAYS + 40


@dataclass
class BaseRetestHit:
    code: str
    kind: str  # "signal" | "setup"
    as_of: str
    x_date: str
    base_high: float
    base_low: float
    base_range: float
    bottoms: int
    post_high: float  # H：突破後高點；setup 的觸發條件是收盤 > H
    pull_low: float  # 目前的回踩最低（signal 的停損）
    pullback_pct: float  # 從 H 拉回的幅度
    floor: float  # 底部最高×0.90，收盤跌破作廢
    close: float
    risk_pct: float  # 以今日收盤估算的停損距離（實際以明日開盤為準）
    days_left: int  # 距 30 根期限還剩幾根（signal 為 0）
    base_vol_ratio: Optional[float]
    vol_dry: Optional[bool]
    k_date: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df[["open", "high", "low", "close", "volume"]].dropna()
    df = df[(df["close"] > 0) & (df["volume"] > 0)]
    return df[~df.index.duplicated(keep="last")].sort_index()


def _bottom_clusters(lows: np.ndarray, base_lo: float) -> int:
    hits = np.flatnonzero(lows <= base_lo * (1 + BOTTOM_TOL))
    if len(hits) == 0:
        return 0
    return 1 + int((np.diff(hits) >= BOTTOM_GAP).sum())


def _base_vol_ratio(v: np.ndarray, X: int) -> Optional[float]:
    if X - BASE_DAYS <= 20:
        return None
    prior = v[max(0, X - 3 * BASE_DAYS) : X - BASE_DAYS].mean()
    return float(v[X - BASE_DAYS : X].mean() / prior) if prior > 0 else None


def find_base_retest(df: pd.DataFrame, code: str = "") -> List[BaseRetestHit]:
    """以 df 最後一根為「今天」，找出今日訊號與觀察名單。"""
    df = _clean(df)
    n = len(df)
    if n < BASE_DAYS + 22:
        return []
    o, h, l, c, v = (df[k].to_numpy(float) for k in ["open", "high", "low", "close", "volume"])
    idx = df.index
    last = n - 1
    prior_av = pd.Series(v).shift(1).rolling(20).mean().to_numpy()

    hits: List[BaseRetestHit] = []
    seen_signal = False
    seen_setup = False
    for X in range(max(BASE_DAYS + 1, last - MAX_WAIT), last):
        base_hi, base_lo = h[X - BASE_DAYS : X].max(), l[X - BASE_DAYS : X].min()
        if not (c[X] > base_hi and c[X - 1] <= base_hi):
            continue
        base_range = (base_hi / base_lo - 1) * 100
        if not (base_range <= BASE_MAX_RANGE and prior_av[X] >= MIN_AVG_VOL):
            continue
        bottoms = _bottom_clusters(l[X - BASE_DAYS : X], base_lo)
        if bottoms < 3:
            continue

        floor = base_hi * RETEST_FLOOR
        H, h_idx, K, dead = h[X], X, None, False
        end_j = min(X + MAX_WAIT, last)
        for j in range(X + 1, end_j + 1):
            if c[j] < floor:
                dead = True
                break
            pull_lo = l[h_idx + 1 : j].min() if j > h_idx + 1 else np.inf
            if c[j] > H and pull_lo <= H * (1 - PULLBACK_MIN) and pull_lo >= floor:
                K = j
                break
            if h[j] > H:
                H, h_idx = h[j], j
        if dead or (K is not None and K != last):
            continue

        ratio = _base_vol_ratio(v, X)
        common = dict(
            code=code, as_of=idx[last].date().isoformat(), x_date=idx[X].date().isoformat(),
            base_high=round(base_hi, 2), base_low=round(base_lo, 2), base_range=round(base_range, 1),
            bottoms=bottoms, post_high=round(H, 2), floor=round(floor, 2), close=round(c[last], 2),
            base_vol_ratio=None if ratio is None else round(ratio, 2),
            vol_dry=None if ratio is None else ratio <= VOL_DRY_MAX,
        )
        if K == last:
            if seen_signal:
                continue
            seen_signal = True
            stop = l[h_idx + 1 : K].min()
            hits.append(BaseRetestHit(
                kind="signal", pull_low=round(stop, 2), pullback_pct=round((1 - stop / H) * 100, 1),
                risk_pct=round((1 - stop / c[last]) * 100, 1), days_left=0,
                k_date=idx[K].date().isoformat(), **common,
            ))
            continue
        # 尚未觸發：還在期限內、回踩已夠深且守住 floor 才列觀察
        if X + MAX_WAIT <= last or seen_setup:
            continue
        pull_lo = l[h_idx + 1 : last + 1].min() if last > h_idx else np.inf
        if not (pull_lo <= H * (1 - PULLBACK_MIN) and pull_lo >= floor):
            continue
        seen_setup = True
        hits.append(BaseRetestHit(
            kind="setup", pull_low=round(pull_lo, 2), pullback_pct=round((1 - pull_lo / H) * 100, 1),
            risk_pct=round((1 - pull_lo / H) * 100, 1), days_left=X + MAX_WAIT - last, **common,
        ))
    return hits


def _process_stock(code: str, fetcher: PriceFetcher, end_date: Optional[date] = None
                   ) -> Tuple[str, Optional[List[BaseRetestHit]], Optional[pd.DataFrame]]:
    try:
        # 先要求約一年的資料（快取不足會補抓）；新上市股票不到一年就退回較短門檻，照樣掃描
        df = fetcher.fetch(code, days=FETCH_DAYS, end_date=end_date, min_rows=FULL_ROWS)
        if df is None:
            df = fetcher.fetch(code, days=FETCH_DAYS, end_date=end_date, min_rows=MIN_ROWS)
    except Exception as exc:  # 單檔失敗不影響整體
        logger.debug("%s 抓價失敗：%s", code, exc)
        return code, None, None
    if df is None or df.empty:
        return code, None, None
    hits = find_base_retest(df, code)
    return code, (hits or None), None


def scan_base_retest(max_workers: int = 8, stock_limit: Optional[int] = None,
                     end_date: Optional[date] = None, trading_day: Optional[bool] = None
                     ) -> ScanRun[List[BaseRetestHit]]:
    return run_market_scan(
        partial(_process_stock, end_date=end_date),
        max_workers=max_workers,
        stock_limit=stock_limit,
        end_date=end_date,
        desc="三重底回踩掃描",
        trading_day=trading_day,
    )


def latest_hits(run: ScanRun[List[BaseRetestHit]]) -> List[BaseRetestHit]:
    """攤平結果，只留資料日期等於最新交易日的（停牌或抓價落後的股票不列入）。"""
    hits = [h for hs in run.results for h in hs]
    if not hits:
        return []
    newest = max(h.as_of for h in hits)
    return [h for h in hits if h.as_of == newest]
