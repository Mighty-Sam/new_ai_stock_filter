"""長期杯柄（杯 ≥ 250 根）→ 杯柄突破：每日掃描。

規則 = scripts/run_cup_handle_backtest.py 的 E2，參數取 BASE_PARAMS 但杯內淨空改 1.00
（data/prereg_cup_handle_sensitivity_20261225.md 的 clear100 變體；
回測 2010–2026 扣成本 n=723、PF 1.70、三段 1.63 / 1.84 / 1.67、勝率 52%，+20% 停利 / 杯柄低停損 / 最多 60 根）。

對今天 t：
  右杯緣 R = [t-120, t-5] 最高點，HR = h[R]；杯柄長度 t-R ∈ [10, 120]
  左杯緣 L = [R-500, R-200] 最高點，HL；HR/HL ∈ [0.85, 1.15]；R-L ≥ 250
  杯內 (L+20, R-20) 最高 ≤ min(HL, HR)
  杯底 CL = (L, R) 最低；杯深 1 - CL/min(HL,HR) ∈ [20%, 55%]；杯底位置 ∈ [0.2, 0.8]
  杯柄低 = (R, t) 最低；杯柄深 1 - 杯柄低/HR ∈ [5%, 25%]；杯柄低在杯子上半部（(杯柄低-CL)/(HR-CL) ≥ 0.5）
  訊號：收盤 > 前 20 根最高、前一天沒有同樣突破、收盤 ≤ HR、當天量 ≥ 500 張；每個右杯緣只取第一次
  進場：隔天開盤（鎖漲停或開盤 ≤ 停損就不買）；停損 = 杯柄低；+20% 停利；最多 60 個交易日

回傳兩種結果：
  signal：今天就是訊號，明天開盤進場
  setup ：杯與杯柄目前都成立、這個右杯緣還沒用過，明天收盤 > 觸發價（近 20 根最高）且 ≤ 右杯緣、量 ≥ 500 張就成為訊號
          （杯柄低以今天為止計；明天若跌破杯柄低使杯柄過深，條件可能不再成立）
價格為還原權息價，停損與觸發價若剛好跨過除權息日，和券商報價會有差距。

另外標記「底部安靜程度」= 左杯緣到訊號日前一天的日報酬標準差（%），只做前瞻紀錄、不影響是否列入。
分界取回測 721 筆的三分位（data/prereg_base_quality_hypotheses_20261225.md）：≤ 1.65 安靜、> 2.12 震盪、其餘普通。
回測中安靜組 PF 2.16 / 震盪組 1.45，但三段不一致，未通過預先登記，所以只記錄。
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from datetime import date
from functools import partial
from typing import List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from src.data.price_fetcher import PriceFetcher
from src.screener.scan_runner import ScanRun, run_market_scan

logger = logging.getLogger(__name__)

HANDLE_MIN, HANDLE_MAX = 10, 120
LEFT_MAX, LEFT_MIN = 500, 200
CUP_MIN_BARS = 250
RIM_TOL = 0.15
CLEAR = 1.00
DEPTH_MIN, DEPTH_MAX = 0.20, 0.55
POS_MIN, POS_MAX = 0.2, 0.8
HANDLE_DEPTH_MIN, HANDLE_DEPTH_MAX = 0.05, 0.25
HANDLE_POS_MIN = 0.5
BREAKOUT_LOOKBACK = 20
MIN_SIG_VOL = 500_000  # 股
TAKE_PROFIT = 0.20
MAX_HOLD = 60
QUIET_MAX = 1.65  # 底部日報酬標準差 ≤ 此值 = 安靜
NOISY_MIN = 2.12  # > 此值 = 震盪
FETCH_DAYS = 700  # 約 760 根，足夠涵蓋 120 + 500 根回看
FULL_ROWS = 640
MIN_ROWS = 450  # 回測從第 450 根起算；不足就不可能成形


@dataclass
class CupHandleHit:
    code: str
    kind: str  # "signal" | "setup"
    as_of: str
    l_date: str
    cl_date: str
    r_date: str
    rim_left: float
    rim_right: float  # HR：收盤必須 ≤ 這個價
    cup_low: float
    cup_depth_pct: float
    cup_bars: int
    handle_low: float  # 停損
    handle_depth_pct: float
    handle_bars: int
    trigger: float  # 近 20 根最高：收盤 > 這個價才算突破
    close: float
    volume_lots: float
    risk_pct: float  # 以今日收盤估的停損距離（實際以明日開盤為準）
    base_vol_pct: float  # 底部日報酬標準差（%），左杯緣到訊號日前一天
    base_quiet: str  # "安靜" | "普通" | "震盪"（未驗證，只做紀錄）

    def to_dict(self) -> dict:
        return asdict(self)


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df[["open", "high", "low", "close", "volume"]].dropna()
    df = df[(df["close"] > 0) & (df["volume"] > 0)]
    return df[~df.index.duplicated(keep="last")].sort_index()


def base_quietness(c: np.ndarray, L: int, t: int) -> Tuple[float, str]:
    """左杯緣 L 到 t-1 的日報酬標準差（%）與分級；t 是訊號日（觀察名單用 last+1）。"""
    seg = c[L : t]
    ret = seg[1:] / seg[:-1] - 1
    vol = float(np.std(ret) * 100) if len(ret) > 1 else float("nan")
    label = "安靜" if vol <= QUIET_MAX else ("震盪" if vol > NOISY_MIN else "普通")
    return round(vol, 2), label


def _cup(h: np.ndarray, l: np.ndarray, t: int) -> Optional[dict]:
    """以 t 為訊號日（杯柄 = (R, t)）檢查杯與杯柄；不看突破與成交量。"""
    if t - HANDLE_MAX < 0:
        return None
    R = t - HANDLE_MAX + int(np.argmax(h[t - HANDLE_MAX : t - 4]))
    HR = h[R]
    if not (HANDLE_MIN <= t - R <= HANDLE_MAX):
        return None
    a, b = R - LEFT_MAX, R - LEFT_MIN
    if a < 0:
        return None
    L = a + int(np.argmax(h[a : b + 1]))
    HL = h[L]
    if not (1 - RIM_TOL <= HR / HL <= 1 + RIM_TOL and R - L >= CUP_MIN_BARS):
        return None
    rim = min(HL, HR)
    if h[L + 20 : R - 19].max() > CLEAR * rim:
        return None
    cl_i = L + 1 + int(np.argmin(l[L + 1 : R]))
    CL = l[cl_i]
    depth = 1 - CL / rim
    if not (DEPTH_MIN <= depth <= DEPTH_MAX and POS_MIN <= (cl_i - L) / (R - L) <= POS_MAX):
        return None
    hlow = l[R + 1 : t].min()
    hdepth = 1 - hlow / HR
    if not (HANDLE_DEPTH_MIN <= hdepth <= HANDLE_DEPTH_MAX and (hlow - CL) / (HR - CL) >= HANDLE_POS_MIN):
        return None
    return dict(L=L, CL=cl_i, R=R, HL=HL, HR=HR, cup_low=CL, depth=depth, hlow=hlow, hdepth=hdepth)


def _breakout(h: np.ndarray, c: np.ndarray, t: int) -> bool:
    lb = BREAKOUT_LOOKBACK
    return bool(c[t] > h[t - lb : t].max() and not c[t - 1] > h[t - lb - 1 : t - 1].max())


def signal_events(df: pd.DataFrame, t_from: int = 0) -> List[Tuple[int, dict]]:
    """回傳 [t_from, 最後一根] 內所有訊號 (t, cup)。用 t_from ≥ 0 時，「每個右杯緣只取第一次」
    只看 t_from 之後；從 last-HANDLE_MAX-5 開始就足以涵蓋今天可能用到的右杯緣。"""
    df = _clean(df)
    h, l, c, v = (df[k].to_numpy(float) for k in ["high", "low", "close", "volume"])
    n = len(c)
    used: Set[int] = set()
    out = []
    for t in range(max(450, HANDLE_MAX + 1, BREAKOUT_LOOKBACK + 1, t_from), n):
        if v[t] < MIN_SIG_VOL or not _breakout(h, c, t):
            continue
        cup = _cup(h, l, t)
        if cup is None or c[t] > cup["HR"] or cup["R"] in used:
            continue
        used.add(cup["R"])
        out.append((t, cup))
    return out


def find_cup_handle(df: pd.DataFrame, code: str = "") -> List[CupHandleHit]:
    """以 df 最後一根為「今天」，找出今日訊號與觀察名單。"""
    df = _clean(df)
    n = len(df)
    if n < MIN_ROWS:
        return []
    h, l, c, v = (df[k].to_numpy(float) for k in ["high", "low", "close", "volume"])
    idx = df.index
    last = n - 1
    d = lambda i: idx[i].date().isoformat()
    events = signal_events(df, t_from=last - HANDLE_MAX - 5)
    used = {cup["R"] for _, cup in events}

    def hit(kind: str, cup: dict, t: int, trigger: float) -> CupHandleHit:
        r2 = lambda x: round(float(x), 2)
        bvol, quiet = base_quietness(c, cup["L"], t)
        return CupHandleHit(
            code=code, kind=kind, as_of=d(last), l_date=d(cup["L"]), cl_date=d(cup["CL"]), r_date=d(cup["R"]),
            rim_left=r2(cup["HL"]), rim_right=r2(cup["HR"]), cup_low=r2(cup["cup_low"]),
            cup_depth_pct=round(float(cup["depth"]) * 100, 1), cup_bars=int(cup["R"] - cup["L"]),
            handle_low=r2(cup["hlow"]), handle_depth_pct=round(float(cup["hdepth"]) * 100, 1),
            handle_bars=int(t - cup["R"] - 1), trigger=r2(trigger), close=r2(c[last]),
            volume_lots=float(round(v[last] / 1000)), risk_pct=round(float(1 - cup["hlow"] / c[last]) * 100, 1),
            base_vol_pct=bvol, base_quiet=quiet,
        )

    hits: List[CupHandleHit] = []
    for t, cup in events:
        if t == last:
            hits.append(hit("signal", cup, t, h[t - BREAKOUT_LOOKBACK : t].max()))
    if hits:
        return hits

    # 觀察名單：假設明天 t* = last+1 是訊號日，用今天為止的資料檢查杯與杯柄
    lb = BREAKOUT_LOOKBACK
    if c[last] > h[last - lb : last].max():  # 今天已經收盤突破，明天不會是「第一天」突破
        return []
    h_ext = np.append(h, np.nan)
    l_ext = np.append(l, np.inf)  # 杯柄低只看到今天
    cup = _cup(h_ext, l_ext, last + 1)
    if cup is None or cup["R"] in used:
        return []
    trigger = h[last + 1 - lb : last + 1].max()
    if trigger >= cup["HR"]:  # 收盤要 > 觸發價且 ≤ 右杯緣，空間不存在
        return []
    return [hit("setup", cup, last + 1, trigger)]


def _process_stock(code: str, fetcher: PriceFetcher, end_date: Optional[date] = None
                   ) -> Tuple[str, Optional[List[CupHandleHit]], Optional[pd.DataFrame]]:
    try:
        df = fetcher.fetch(code, days=FETCH_DAYS, end_date=end_date, min_rows=FULL_ROWS)
        if df is None:
            df = fetcher.fetch(code, days=FETCH_DAYS, end_date=end_date, min_rows=MIN_ROWS)
    except Exception as exc:  # 單檔失敗不影響整體
        logger.debug("%s 抓價失敗：%s", code, exc)
        return code, None, None
    if df is None or df.empty:
        return code, None, None
    hits = find_cup_handle(df, code)
    return code, (hits or None), None


def scan_cup_handle(max_workers: int = 8, stock_limit: Optional[int] = None,
                    end_date: Optional[date] = None, trading_day: Optional[bool] = None
                    ) -> ScanRun[List[CupHandleHit]]:
    return run_market_scan(
        partial(_process_stock, end_date=end_date),
        max_workers=max_workers,
        stock_limit=stock_limit,
        end_date=end_date,
        desc="長期杯柄掃描",
        trading_day=trading_day,
    )


def latest_hits(run: ScanRun[List[CupHandleHit]]) -> List[CupHandleHit]:
    """攤平結果，只留資料日期等於最新交易日的（停牌或抓價落後的股票不列入）。"""
    hits = [h for hs in run.results for h in hs]
    if not hits:
        return []
    newest = max(h.as_of for h in hits)
    return [h for h in hits if h.as_of == newest]
