"""型態相似度比對（以圖搜圖）。

把使用者記下的「起爆點樣板」（某檔股票、某日為止的最近 PM_WINDOW 根 K 棒）存成特徵，
每天拿全市場每檔最新 PM_WINDOW 根去比，列出最像的股票；回測與每日掃描共用同一套相似度。

特徵（窗口 = 截止日含當日往前 PM_WINDOW 根，皆為截止日收盤後已知資料）：
1. 價格形狀：log(收盤) z 標準化 → 與股價高低無關
2. 量能形狀：log(5 日均量) z 標準化 → 與股本大小無關，保留量縮 / 試單爆量的相對位置
   （單日量太跳，先平滑 PM_VOL_SMOOTH 日，相關係數才有鑑別度）
3. 均線糾結曲線：每日 max(MA5, MA20, MA60) / min(...) − 1（不標準化，比的是收斂程度）
4. 純量：窗口振幅（最高 / 最低 − 1）、截止日收盤距窗口最高、MA60 近 20 日斜率

相似度（0～100）：價格、量能用 Pearson 相關（負相關算 0）；均線曲線與純量用 exp(−距離 / 尺度)；
依 PM_WEIGHTS 加權。價格整體乘以常數、成交量整體乘以常數，分數不變。
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import date
from functools import partial
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from src.data.price_fetcher import PriceFetcher
from src.screener.scan_runner import ScanRun, run_market_scan

logger = logging.getLogger(__name__)

PM_WINDOW = 60
PM_MA_PERIODS = (5, 20, 60)
PM_SLOPE_DAYS = 20
# 窗口第一根就要有 MA60：需要 PM_WINDOW + 59 根
PM_MIN_BARS = PM_WINDOW + max(PM_MA_PERIODS) - 1
PM_CHART_BARS = 120  # 樣板存下的 K 棒數（畫對照圖用，含 MA60 暖身）

PM_WEIGHTS = {"price": 0.35, "volume": 0.20, "ma_spread": 0.25, "scalars": 0.20}
PM_VOL_SMOOTH = 5
# 尺度依全市場分布校準：均線糾結曲線平均差 6 個百分點 → 該項約 0.37（前 1% 相似者約 0.03～0.04）
PM_MA_SPREAD_SCALE = 0.06
PM_SCALAR_SCALES = np.array([0.15, 0.08, 0.05])  # 振幅、距高點、MA60 斜率
SCALAR_NAMES = ("振幅", "距窗口高點", "MA60 斜率")

# 門檻依回測分數分層決定（README）：全市場流動股票日中 ≥ 65 分約占前 0.2%
PM_MIN_SCORE = 65.0
PM_TOP_N = 10
PM_LIQ_DAYS = 20
PM_MIN_AVG_SHARES = 200_000  # 近 20 日均量 ≥ 200 張
SHARES_PER_LOT = 1000

PM_TEMPLATES_PATH = Path("data/pattern_templates.json")

PM_NOTE = (
    "觀察名單，非買進訊號。回測 4722 樣板 ≥ 65 分、隔日開盤買持有 40 日（未扣成本）："
    "2021–2023 均 +5.1%（基準 +2.7%）、2023/12–2026 均 +5.4%（基準 +1.6%），"
    "但 2019–2020 與基準持平（+4.1%）；證據偏弱，新樣板要先回測再啟用"
)


# ---------------------------------------------------------------- 特徵


@dataclass
class PatternFeatures:
    """單一窗口的特徵。"""

    price: np.ndarray  # (W,) z 標準化 log 收盤
    volume: np.ndarray  # (W,) z 標準化 log 5 日均量
    ma_spread: np.ndarray  # (W,) 均線糾結曲線
    scalars: np.ndarray  # (3,) 振幅、距窗口高點、MA60 斜率

    def to_dict(self) -> dict:
        return {k: [round(float(x), 6) for x in getattr(self, k)] for k in ("price", "volume", "ma_spread", "scalars")}

    @classmethod
    def from_dict(cls, d: dict) -> "PatternFeatures":
        return cls(*(np.asarray(d[k], dtype=float) for k in ("price", "volume", "ma_spread", "scalars")))


def _zscore_rows(x: np.ndarray) -> np.ndarray:
    """逐列 z 標準化；整列為常數（標準差 0）時回傳 0，代表沒有形狀。"""
    mean = x.mean(axis=-1, keepdims=True)
    std = x.std(axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = (x - mean) / std
    return np.where(std > 1e-12, z, 0.0)


def _components(
    price: np.ndarray, volume: np.ndarray, spread: np.ndarray, scalars: np.ndarray, tf: PatternFeatures
) -> Dict[str, np.ndarray]:
    """各項相似度（0～1）。輸入可為單一窗口 (W,) 或多個窗口 (k, W)，沿最後一軸計算。"""
    w = price.shape[-1]
    return {
        "price": np.clip(price @ tf.price / w, 0.0, 1.0),
        "volume": np.clip(volume @ tf.volume / w, 0.0, 1.0),
        "ma_spread": np.exp(-np.abs(spread - tf.ma_spread).mean(axis=-1) / PM_MA_SPREAD_SCALE),
        "scalars": np.exp(-(np.abs(scalars - tf.scalars) / PM_SCALAR_SCALES).mean(axis=-1)),
    }


def _score(comp: Dict[str, np.ndarray]) -> np.ndarray:
    return 100 * sum(PM_WEIGHTS[k] * comp[k] for k in PM_WEIGHTS)


class PatternFrame:
    """一檔股票的 K 棒，預先算好每個可比對窗口的特徵（窗口截止於 index i）。"""

    def __init__(self, df: pd.DataFrame, window: int = PM_WINDOW):
        self.df = df
        self.window = window
        self.index = df.index
        close = df["close"].to_numpy(dtype=float)
        high = df["high"].to_numpy(dtype=float)
        low = df["low"].to_numpy(dtype=float)
        volume = df["volume"].to_numpy(dtype=float)
        self.close, self.volume = close, volume
        n = len(df)
        self.n = n

        closes = pd.Series(close)
        mas = np.vstack([closes.rolling(p, min_periods=p).mean().to_numpy() for p in PM_MA_PERIODS])
        with np.errstate(invalid="ignore", divide="ignore"):
            spread = mas.max(axis=0) / mas.min(axis=0) - 1
        ma60 = mas[-1]
        self.avg_shares = pd.Series(volume).rolling(PM_LIQ_DAYS, min_periods=PM_LIQ_DAYS).mean().to_numpy()

        # 第 k 個窗口截止於 index first + k
        self.first = window + max(PM_MA_PERIODS) - 2
        if n <= self.first:
            self.valid = np.zeros(n, dtype=bool)
            self._price = self._volume = self._spread = np.empty((0, window))
            self._scalars = np.empty((0, 3))
            return
        with np.errstate(invalid="ignore", divide="ignore"):
            log_close = np.log(np.where(close > 0, close, np.nan))
            vol_avg = pd.Series(np.maximum(volume, 1.0)).rolling(PM_VOL_SMOOTH, min_periods=PM_VOL_SMOOTH).mean()
            log_vol = np.log(vol_avg.to_numpy())
        lc = sliding_window_view(log_close, window)[self.first - window + 1 :]
        lv = sliding_window_view(log_vol, window)[self.first - window + 1 :]
        sp = sliding_window_view(spread, window)[self.first - window + 1 :]
        hi = sliding_window_view(high, window)[self.first - window + 1 :].max(axis=1)
        lo = sliding_window_view(low, window)[self.first - window + 1 :].min(axis=1)
        end_close = close[self.first :]
        ma_now = ma60[self.first :]
        ma_prev = ma60[self.first - PM_SLOPE_DAYS : n - PM_SLOPE_DAYS]
        with np.errstate(invalid="ignore", divide="ignore"):
            amplitude = hi / lo - 1
            vs_high = end_close / hi - 1
            slope = ma_now / ma_prev - 1
        self._price = _zscore_rows(lc)
        self._volume = _zscore_rows(lv)
        self._spread = sp
        self._scalars = np.column_stack([amplitude, vs_high, slope])

        ok = (
            np.isfinite(lc).all(axis=1)
            & np.isfinite(lv).all(axis=1)
            & np.isfinite(sp).all(axis=1)
            & np.isfinite(self._scalars).all(axis=1)
        )
        self.valid = np.zeros(n, dtype=bool)
        self.valid[self.first :] = ok

    def __len__(self) -> int:
        return self.n

    def liquid(self, idx: int) -> bool:
        v = self.avg_shares[idx]
        return bool(np.isfinite(v) and v >= PM_MIN_AVG_SHARES)

    def features_at(self, idx: int) -> Optional[PatternFeatures]:
        if idx < 0 or idx >= self.n or not self.valid[idx]:
            return None
        k = idx - self.first
        return PatternFeatures(
            self._price[k].copy(), self._volume[k].copy(), self._spread[k].copy(), self._scalars[k].copy()
        )

    def components(self, tf: PatternFeatures) -> Dict[str, np.ndarray]:
        """每個窗口對樣板的各項相似度（0～1），長度 n；無法計算的位置為 NaN。"""
        out = {k: np.full(self.n, np.nan) for k in PM_WEIGHTS}
        if len(self._price) == 0:
            return out
        comp = _components(self._price, self._volume, self._spread, self._scalars, tf)
        for key, arr in comp.items():
            col = out[key]
            col[self.first :] = arr
            col[~self.valid] = np.nan
        return out

    def scores(self, tf: PatternFeatures) -> np.ndarray:
        """每個窗口對樣板的相似度分數（0～100），長度 n；無法計算的位置為 NaN。"""
        return _score(self.components(tf))


def similarity(a: PatternFeatures, b: PatternFeatures) -> float:
    """兩個窗口特徵的相似度（0～100），與 PatternFrame.scores 同一公式。"""
    return float(_score(_components(a.price, a.volume, a.ma_spread, a.scalars, b)))


# ---------------------------------------------------------------- 樣板


@dataclass
class PatternTemplate:
    stock_code: str
    end_date: date
    features: PatternFeatures
    ohlcv: pd.DataFrame  # 截止日（含）往前 PM_CHART_BARS 根，畫對照圖用
    note: str = ""
    enabled: bool = True  # 每日推播只用啟用的樣板；回測一律可跑（先回測、有效再啟用）

    @property
    def id(self) -> str:
        return f"{self.stock_code}@{self.end_date.isoformat()}"

    @property
    def label(self) -> str:
        return f"{self.stock_code} {self.end_date:%Y/%m/%d}"

    def to_dict(self) -> dict:
        bars = self.ohlcv.reset_index()
        bars.columns = ["date", *self.ohlcv.columns]
        return {
            "stock_code": self.stock_code,
            "end_date": self.end_date.isoformat(),
            "note": self.note,
            "enabled": self.enabled,
            "window": len(self.features.price),
            "features": self.features.to_dict(),
            "ohlcv": [
                [pd.Timestamp(r["date"]).date().isoformat(), *(round(float(r[c]), 4) for c in self.ohlcv.columns)]
                for _, r in bars.iterrows()
            ],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "PatternTemplate":
        cols = ["open", "high", "low", "close", "volume"]
        rows = d.get("ohlcv") or []
        ohlcv = pd.DataFrame(
            [r[1:] for r in rows], columns=cols, index=pd.DatetimeIndex([r[0] for r in rows], name="Date")
        )
        return cls(
            stock_code=str(d["stock_code"]),
            end_date=date.fromisoformat(d["end_date"]),
            features=PatternFeatures.from_dict(d["features"]),
            ohlcv=ohlcv,
            note=d.get("note", ""),
            enabled=bool(d.get("enabled", True)),
        )


def build_template(stock_code: str, df: pd.DataFrame, end_date: date, note: str = "") -> PatternTemplate:
    """用截止日（含）以前的 K 棒建立樣板；截止日不是交易日時取之前最近的交易日。"""
    upto = df.loc[: pd.Timestamp(end_date)]
    if upto.empty:
        raise ValueError(f"{stock_code} 在 {end_date} 以前沒有資料")
    f = PatternFrame(upto)
    feats = f.features_at(len(f) - 1)
    if feats is None:
        raise ValueError(f"{stock_code} 截至 {end_date} 的資料不足 {PM_MIN_BARS} 根或有缺值，無法建立樣板")
    actual = upto.index[-1].date()
    ohlcv = upto[["open", "high", "low", "close", "volume"]].tail(PM_CHART_BARS)
    return PatternTemplate(stock_code=stock_code, end_date=actual, features=feats, ohlcv=ohlcv, note=note)


def load_templates(path: Path = PM_TEMPLATES_PATH, strict: bool = False) -> List[PatternTemplate]:
    """讀樣板檔。預設容錯（壞檔回 []、壞樣板略過），每日推播不會因此中斷；
    strict=True 時遇到任何問題就丟 ValueError，給會覆寫樣板檔的指令用，避免把讀不到的樣板寫掉。"""
    if not path.exists():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        entries = raw.get("templates", [])
        if not isinstance(entries, list):
            raise ValueError("templates 不是陣列")
    except (OSError, ValueError, AttributeError) as exc:
        if strict:
            raise ValueError(f"樣板檔 {path} 讀取失敗：{exc}") from exc
        logger.error("樣板檔 %s 讀取失敗（%s），視為沒有樣板", path, exc)
        return []
    templates = []
    for d in entries:
        try:
            if d.get("window", PM_WINDOW) != PM_WINDOW:
                raise ValueError(f"窗口 {d.get('window')} ≠ {PM_WINDOW}（請重新加入）")
            t = PatternTemplate.from_dict(d)
            if len(t.features.price) != PM_WINDOW or len(t.features.scalars) != 3:
                raise ValueError("特徵長度不符")
            templates.append(t)
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            code = d.get("stock_code", "?") if isinstance(d, dict) else "?"
            if strict:
                raise ValueError(f"樣板 {code} 格式錯誤：{exc}") from exc
            logger.warning("樣板 %s 格式錯誤（%s），略過", code, exc)
    return templates


def save_templates(templates: Sequence[PatternTemplate], path: Path = PM_TEMPLATES_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # 一個樣板一行，git diff 才看得出新增 / 移除了哪個樣板
    lines = [json.dumps(t.to_dict(), ensure_ascii=False, separators=(",", ":")) for t in templates]
    body = ",\n".join(lines)
    path.write_text(f'{{"window": {PM_WINDOW}, "templates": [\n{body}\n]}}\n', encoding="utf-8")


def excluded_span(f: PatternFrame, stock_code: str, template: PatternTemplate) -> Optional[Tuple[int, int]]:
    """樣板股自己在樣板截止日前後 PM_WINDOW 根（窗口有重疊）不能算命中；回傳排除的 index 區間（含）。"""
    if stock_code != template.stock_code or f.n == 0:
        return None
    end = pd.Timestamp(template.end_date)
    margin = pd.Timedelta(days=f.window * 2)  # 約 PM_WINDOW 根交易日的日曆天數上限
    if end < f.index[0] - margin or end > f.index[-1] + margin:
        return None  # 樣板日期離這段資料太遠，窗口不可能重疊
    pos = int(f.index.searchsorted(end))
    return pos - f.window, pos + f.window


# ---------------------------------------------------------------- 命中


@dataclass
class PatternHit:
    stock_code: str
    alert_date: pd.Timestamp
    score: float
    template: PatternTemplate
    components: Dict[str, float]
    close: float
    volume_lots: float
    ma_spread_pct: float
    vs_high_pct: float
    scores_by_template: Dict[str, float] = field(default_factory=dict)

    @property
    def review_notes(self) -> List[str]:
        c = self.components
        return [
            f"最像樣板 {self.template.label}：{self.score:.0f} 分",
            f"價格形狀 {c['price'] * 100:.0f}｜量能形狀 {c['volume'] * 100:.0f}"
            f"｜均線糾結 {c['ma_spread'] * 100:.0f}｜振幅/位置 {c['scalars'] * 100:.0f}",
            f"均線差距 {self.ma_spread_pct:.1f}%｜距 {PM_WINDOW} 日高 {self.vs_high_pct:+.1f}%",
        ]


def match_at(
    f: PatternFrame, idx: int, stock_code: str, templates: Sequence[PatternTemplate]
) -> Optional[PatternHit]:
    """第 idx 根對所有樣板取最高分；不檢查門檻與流動性（由呼叫端決定）。"""
    feats = f.features_at(idx)
    if feats is None:
        return None
    best: Optional[Tuple[float, PatternTemplate, Dict[str, float]]] = None
    by_template: Dict[str, float] = {}
    for t in templates:
        span = excluded_span(f, stock_code, t)
        if span is not None and span[0] <= idx <= span[1]:
            continue
        comp = {
            k: float(v)
            for k, v in _components(feats.price, feats.volume, feats.ma_spread, feats.scalars, t.features).items()
        }
        score = float(_score(comp))
        by_template[t.id] = round(score, 1)
        if best is None or score > best[0]:
            best = (score, t, comp)
    if best is None:
        return None
    score, t, comp = best
    return PatternHit(
        stock_code=stock_code,
        alert_date=f.index[idx],
        score=round(score, 1),
        template=t,
        components=comp,
        close=float(f.close[idx]),
        volume_lots=float(f.volume[idx]) / SHARES_PER_LOT,
        ma_spread_pct=round(float(feats.ma_spread[-1]) * 100, 2),
        vs_high_pct=round(float(feats.scalars[1]) * 100, 2),
        scores_by_template=by_template,
    )


# ---------------------------------------------------------------- 每日掃描


@dataclass
class PatternScanOutput:
    hits: List[PatternHit]
    price_data: Dict[str, pd.DataFrame]
    scan_date: date
    is_trading_day: bool
    template_count: int
    candidates: int = 0  # 分數 ≥ 門檻的總檔數（推播只列前 PM_TOP_N）
    stale_count: int = 0
    min_score: float = PM_MIN_SCORE


def _process_stock(
    stock_code: str,
    fetcher: PriceFetcher,
    templates: Sequence[PatternTemplate],
    end_date: Optional[date] = None,
    min_score: float = PM_MIN_SCORE,
) -> Tuple[str, Optional[PatternHit], Optional[pd.DataFrame]]:
    df = fetcher.fetch(stock_code, end_date=end_date)
    if df is None or len(df) < PM_MIN_BARS:
        return stock_code, None, df
    f = PatternFrame(df)
    idx = len(f) - 1
    if not f.liquid(idx):
        return stock_code, None, df
    hit = match_at(f, idx, stock_code, templates)
    if hit is None or hit.score < min_score:
        return stock_code, None, df
    return stock_code, hit, df


def scan_pattern_match(
    max_workers: int = 8,
    stock_limit: Optional[int] = None,
    end_date: Optional[date] = None,
    trading_day: Optional[bool] = None,
    templates: Optional[Sequence[PatternTemplate]] = None,
    min_score: float = PM_MIN_SCORE,
    top_n: int = PM_TOP_N,
) -> PatternScanOutput:
    if templates is None:
        templates = [t for t in load_templates() if t.enabled]
    templates = list(templates)
    if not templates:
        logger.warning(
            "型態相似度比對：沒有啟用的樣板（%s），略過；用 scripts/run_pattern_match.py --add / --enable", PM_TEMPLATES_PATH
        )
        return PatternScanOutput([], {}, end_date or date.today(), bool(trading_day), 0, min_score=min_score)
    run: ScanRun[PatternHit] = run_market_scan(
        partial(_process_stock, templates=templates, end_date=end_date, min_score=min_score),
        max_workers=max_workers,
        stock_limit=stock_limit,
        end_date=end_date,
        desc="型態相似度比對",
        trading_day=trading_day,
    )
    latest = max((df.index[-1] for df in run.price_data.values() if len(df)), default=None)
    fresh = [h for h in run.results if h.alert_date == latest]
    stale = len(run.results) - len(fresh)
    if stale:
        logger.warning("型態相似度比對：%d 檔資料未更新到 %s，略過", stale, latest.date() if latest else "-")
    ranked = sorted(fresh, key=lambda h: h.score, reverse=True)
    logger.info(
        "型態相似度比對：%d 個樣板，≥ %.0f 分 %d 檔，列出前 %d", len(templates), min_score, len(ranked), top_n
    )
    return PatternScanOutput(
        hits=ranked[:top_n],
        price_data=run.price_data,
        scan_date=run.scan_date,
        is_trading_day=run.is_trading_day,
        template_count=len(templates),
        candidates=len(ranked),
        stale_count=stale,
        min_score=min_score,
    )
