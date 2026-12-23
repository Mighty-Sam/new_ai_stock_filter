"""型態相似度比對 歷史回測（全市場，每個樣板分開算，另算「所有樣板取最高分」）。

- 每檔逐日算最近 PM_WINDOW 根對樣板的相似度（只用當天以前的資料）；分數 ≥ 門檻且流動性夠 → 命中
- 同一檔、同一樣板命中後 PM_COOLDOWN_DAYS 根內不重複計（避免連續好幾天算同一段型態）
- 樣板股自己在樣板截止日前後 PM_WINDOW 根不算（excluded_span），避免自己比到自己
- 命中隔天開盤進場，統計固定天期報酬（20 / 40 日收盤）與 40 日內最大漲幅；不模擬停損停利
- 基準：同流動性門檻的所有股票日，隔天開盤進場的同口徑報酬
- 分數分層（PM_SCORE_BUCKETS）：每一層各自偵測「分數落在該層的第一天」（同樣有冷卻期），看分數越高是否越準
  （不能用最低門檻偵測再分層：分數是逐日爬升的，冷卻期會把後面更高分的日子吃掉，幾乎全落在最低層）
- 事後選樣偏誤：樣板是因為「之後大漲」才被挑中，同一段時間其他股票也會搭上同一波行情。
  因此所有股票在樣板期間（樣板截止日前 PM_WINDOW 根～後 EXCURSION_DAYS 根）都不算命中，基準也排除這些日子
"""

from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.backtest.accumulation_backtest import load_history
from src.data.price_fetcher import _load_price_cache
from src.data.stock_list import get_stock_list
from src.screener.pattern_match import (
    PM_MIN_AVG_SHARES,
    PM_MIN_SCORE,
    PM_WINDOW,
    PatternFrame,
    PatternTemplate,
    excluded_span,
)

logger = logging.getLogger(__name__)

HISTORY_YEARS = 5
PM_COOLDOWN_DAYS = 20
FORWARD_HORIZONS = (20, 40)
EXCURSION_DAYS = 40
MFE_THRESHOLDS = (20, 30, 50)
PM_BUCKET_FLOOR = 55.0
PM_SCORE_BUCKETS = ((55, 60), (60, 65), (65, 70), (70, 75), (75, 101))
ALL_TEMPLATES = "全部樣板（取最高分）"
OUTPUT_DIR = Path("data")


@dataclass
class PatternBacktestHit:
    stock_code: str
    template_id: str
    signal_date: date
    score: float
    entry_date: Optional[date]
    entry_price: Optional[float]
    fwd20_pct: Optional[float]
    fwd40_pct: Optional[float]
    mfe40_pct: Optional[float]


def _pct(value: float, base: float) -> Optional[float]:
    if not (np.isfinite(value) and np.isfinite(base) and base > 0):
        return None
    return round((value / base - 1) * 100, 2)


def _forward(f: PatternFrame, df: pd.DataFrame, idx: int) -> Tuple[Optional[date], Optional[float], Dict[str, Optional[float]]]:
    """訊號日 idx → 隔天開盤進場；回傳進場日、進場價、固定天期報酬與 40 日內最大漲幅（資料不足為 None）。"""
    entry = idx + 1
    out: Dict[str, Optional[float]] = {f"fwd{h}_pct": None for h in FORWARD_HORIZONS}
    out["mfe40_pct"] = None
    if entry >= f.n:
        return None, None, out
    entry_price = float(df["open"].iloc[entry])
    if not entry_price > 0:
        return None, None, out
    close = f.close
    for h in FORWARD_HORIZONS:
        j = entry + h - 1
        if j < f.n:
            out[f"fwd{h}_pct"] = _pct(close[j], entry_price)
    end = entry + EXCURSION_DAYS - 1
    if end < f.n:
        out["mfe40_pct"] = _pct(float(df["high"].iloc[entry : end + 1].max()), entry_price)
    return f.index[entry].date(), round(entry_price, 4), out


def detect_hits(
    scores: np.ndarray,
    eligible: np.ndarray,
    threshold: float,
    cooldown: int = PM_COOLDOWN_DAYS,
) -> List[int]:
    """分數 ≥ threshold 且 eligible 的 index；命中後 cooldown 根內不再算。"""
    hits: List[int] = []
    next_ok = -1
    candidates = np.flatnonzero(eligible & np.isfinite(scores) & (scores >= threshold))
    for i in candidates:
        if i < next_ok:
            continue
        hits.append(int(i))
        next_ok = i + cooldown
    return hits


def template_period_span(f: PatternFrame, template: PatternTemplate) -> Optional[Tuple[int, int]]:
    """樣板期間（任何股票）：樣板截止日前 PM_WINDOW 根～後 EXCURSION_DAYS 根；回傳 index 區間（含），不重疊為 None。"""
    if f.n == 0:
        return None
    end = pd.Timestamp(template.end_date)
    pos = int(f.index.searchsorted(end))
    lo, hi = pos - PM_WINDOW, pos + EXCURSION_DAYS
    if hi < 0 or lo > f.n - 1:
        return None
    # 樣板日期在這段資料之外太遠時 searchsorted 會貼在頭尾，用日曆天再確認一次
    if end < f.index[0] - pd.Timedelta(days=EXCURSION_DAYS * 2) or end > f.index[-1] + pd.Timedelta(days=PM_WINDOW * 2):
        return None
    return max(lo, 0), min(hi, f.n - 1)


def _eligible_mask(f: PatternFrame, start_date: date, end_date: date) -> np.ndarray:
    days = f.index.normalize()
    in_range = (days >= pd.Timestamp(start_date)) & (days <= pd.Timestamp(end_date))
    liquid = np.nan_to_num(f.avg_shares, nan=0.0) >= PM_MIN_AVG_SHARES
    return np.asarray(in_range) & liquid & f.valid


def backtest_frame(
    stock_code: str,
    df: pd.DataFrame,
    templates: Sequence[PatternTemplate],
    start_date: date,
    end_date: date,
    threshold: float = PM_MIN_SCORE,
    bucket_floor: float = PM_BUCKET_FLOOR,
) -> Tuple[Dict[str, List[PatternBacktestHit]], Dict[str, List[PatternBacktestHit]], Dict[str, float]]:
    """回傳（門檻命中 {樣板 id: hits}、分層用命中 {樣板 id: hits}、基準累計）。"""
    f = PatternFrame(df)
    eligible = _eligible_mask(f, start_date, end_date)
    # 任一樣板的樣板期間：所有樣板的命中與基準都排除同一批日子，否則多樣板回測時
    # 樣板 B 的命中會吃到樣板 A 事後挑選的那波行情，基準卻排除掉
    in_any_period = np.zeros(f.n, dtype=bool)
    for t in templates:
        period = template_period_span(f, t)
        if period is not None:
            lo, hi = max(period[0], 0), min(period[1], f.n - 1)
            if lo <= hi:
                in_any_period[lo : hi + 1] = True
    per_template: Dict[str, np.ndarray] = {}
    for t in templates:
        scores = f.scores(t.features)
        scores[in_any_period] = np.nan
        span = excluded_span(f, stock_code, t)
        if span is not None:
            lo, hi = max(span[0], 0), min(span[1], f.n - 1)
            if lo <= hi:
                scores[lo : hi + 1] = np.nan
        per_template[t.id] = scores
    if per_template:
        stacked = np.vstack(list(per_template.values()))
        with np.errstate(invalid="ignore"):
            best = np.where(np.isnan(stacked).all(axis=0), np.nan, np.nanmax(np.nan_to_num(stacked, nan=-1.0), axis=0))
        per_template[ALL_TEMPLATES] = best

    def collect(level: float, below: float = np.inf) -> Dict[str, List[PatternBacktestHit]]:
        out: Dict[str, List[PatternBacktestHit]] = {}
        for tid, scores in per_template.items():
            rows = []
            with np.errstate(invalid="ignore"):
                mask = eligible & (scores < below)
            for i in detect_hits(scores, mask, level):
                entry_date, entry_price, fwd = _forward(f, df, i)
                rows.append(
                    PatternBacktestHit(
                        stock_code=stock_code,
                        template_id=tid,
                        signal_date=f.index[i].date(),
                        score=round(float(scores[i]), 1),
                        entry_date=entry_date,
                        entry_price=entry_price,
                        fwd20_pct=fwd["fwd20_pct"],
                        fwd40_pct=fwd["fwd40_pct"],
                        mfe40_pct=fwd["mfe40_pct"],
                    )
                )
            out[tid] = rows
        return out

    bucketed: Dict[str, List[PatternBacktestHit]] = {tid: [] for tid in per_template}
    for lo, hi in PM_SCORE_BUCKETS:
        if hi <= bucket_floor:
            continue
        for tid, rows in collect(max(lo, bucket_floor), hi).items():
            bucketed[tid].extend(rows)
    return collect(threshold), bucketed, baseline_counts(f, df, eligible & ~in_any_period)


# ---------------------------------------------------------------- 基準


def _new_baseline() -> Dict[str, float]:
    keys = [f"{k}_fwd{h}" for h in FORWARD_HORIZONS for k in ("n", "sum", "pos")]
    keys += ["n_mfe"] + [f"mfe_ge_{t}" for t in MFE_THRESHOLDS]
    return {k: 0.0 for k in keys}


def baseline_counts(f: PatternFrame, df: pd.DataFrame, eligible: np.ndarray) -> Dict[str, float]:
    """同流動性、同期間、可比對的所有股票日：隔天開盤買、持有 20 / 40 日報酬與 40 日內最大漲幅。"""
    out = _new_baseline()
    n = f.n
    opens = df["open"].to_numpy(dtype=float)
    highs = df["high"].to_numpy(dtype=float)
    entry_open = np.full(n, np.nan)
    entry_open[:-1] = opens[1:]
    for h in FORWARD_HORIZONS:
        exit_close = np.full(n, np.nan)
        if n > h:
            exit_close[: n - h] = f.close[h:]  # 訊號日 i → 進場 i+1 → 第 h 根收盤 = i+h
        ok = eligible & (entry_open > 0) & np.isfinite(exit_close)
        r = exit_close[ok] / entry_open[ok] - 1
        out[f"n_fwd{h}"] = float(ok.sum())
        out[f"sum_fwd{h}"] = float(r.sum() * 100)
        out[f"pos_fwd{h}"] = float((r > 0).sum())
    d = EXCURSION_DAYS
    if n > d:
        windows = np.lib.stride_tricks.sliding_window_view(highs, d).max(axis=1)  # 第 k 列 = k..k+d-1
        max_high = np.full(n, np.nan)
        max_high[: len(windows) - 1] = windows[1:]
        ok = eligible & (entry_open > 0) & np.isfinite(max_high)
        mfe = (max_high[ok] / entry_open[ok] - 1) * 100
        out["n_mfe"] = float(ok.sum())
        for t in MFE_THRESHOLDS:
            out[f"mfe_ge_{t}"] = float((mfe >= t).sum())
    return out


def summarize_baseline(acc: Dict[str, float]) -> Dict[str, Optional[float]]:
    res: Dict[str, Optional[float]] = {"stock_days": int(acc["n_fwd20"])}
    for h in FORWARD_HORIZONS:
        if acc[f"n_fwd{h}"]:
            res[f"fwd{h}_avg_pct"] = round(acc[f"sum_fwd{h}"] / acc[f"n_fwd{h}"], 2)
            res[f"fwd{h}_win_rate"] = round(acc[f"pos_fwd{h}"] / acc[f"n_fwd{h}"] * 100, 1)
    if acc["n_mfe"]:
        for t in MFE_THRESHOLDS:
            res[f"mfe40_ge_{t}_rate"] = round(acc[f"mfe_ge_{t}"] / acc["n_mfe"] * 100, 1)
    return res


# ---------------------------------------------------------------- 統計


def group_stats(hits: Iterable[PatternBacktestHit]) -> Dict[str, Optional[float]]:
    rows = list(hits)
    stats: Dict[str, Optional[float]] = {"n": len(rows)}
    if not rows:
        return stats
    for h in FORWARD_HORIZONS:
        vals = pd.Series([getattr(r, f"fwd{h}_pct") for r in rows], dtype=float).dropna()
        if len(vals):
            stats[f"fwd{h}_n"] = int(len(vals))
            stats[f"fwd{h}_avg_pct"] = round(float(vals.mean()), 2)
            stats[f"fwd{h}_median_pct"] = round(float(vals.median()), 2)
            stats[f"fwd{h}_win_rate"] = round(float((vals > 0).mean() * 100), 1)
    mfe = pd.Series([r.mfe40_pct for r in rows], dtype=float).dropna()
    if len(mfe):
        stats["mfe40_n"] = int(len(mfe))
        for t in MFE_THRESHOLDS:
            stats[f"mfe40_ge_{t}_rate"] = round(float((mfe >= t).mean() * 100), 1)
    return stats


def bucket_stats(hits: Sequence[PatternBacktestHit]) -> Dict[str, Dict[str, Optional[float]]]:
    out = {}
    for lo, hi in PM_SCORE_BUCKETS:
        label = f"{lo}～{hi}" if hi <= 100 else f"≥ {lo}"
        out[label] = group_stats(h for h in hits if lo <= h.score < hi)
    return out


def output_paths(start_date: date, end_date: date, full_run: bool) -> Tuple[Path, Path]:
    suffix = f"_{start_date:%Y%m%d}_{end_date:%Y%m%d}" + ("" if full_run else "_subset")
    return (
        OUTPUT_DIR / f"pattern_match_backtest_summary{suffix}.json",
        OUTPUT_DIR / f"pattern_match_backtest_hits{suffix}.csv",
    )


def run_pattern_backtest(
    templates: Sequence[PatternTemplate],
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
    history_years: int = HISTORY_YEARS,
    threshold: float = PM_MIN_SCORE,
    max_workers: int = 8,
    codes: Optional[List[str]] = None,
    stock_limit: Optional[int] = None,
    cache_only: bool = False,
) -> dict:
    if not templates:
        raise ValueError("沒有樣板：先用 scripts/run_pattern_match.py --add 加入")
    end_date = end_date or date.today()
    start_date = start_date or (end_date - timedelta(days=365 * history_years))
    universe = codes or sorted(get_stock_list().keys())
    if stock_limit:
        universe = universe[:stock_limit]
    # 窗口 + MA60 暖身約 120 根交易日，往前多抓約 200 個日曆天
    history_start = start_date - timedelta(days=200)

    def load(code: str) -> Optional[pd.DataFrame]:
        if cache_only:
            df = _load_price_cache(code)
            if df is not None and len(df) and df.index[0] > pd.Timestamp(history_start):
                logger.debug("%s 快取起點 %s 晚於暖身起點", code, df.index[0].date())
            return df
        return load_history(code, history_start)

    def one(code: str):
        df = load(code)
        if df is None or df.empty:
            return code, None
        df = df.loc[: pd.Timestamp(end_date) + pd.Timedelta(days=90)]  # 保留訊號後 40 根算報酬
        return code, backtest_frame(code, df, templates, start_date, end_date, threshold=threshold)

    keys = [t.id for t in templates] + ([ALL_TEMPLATES] if templates else [])
    hits: Dict[str, List[PatternBacktestHit]] = {k: [] for k in keys}
    floor_hits: Dict[str, List[PatternBacktestHit]] = {k: [] for k in keys}
    baseline = _new_baseline()
    with_data = 0
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(one, c) for c in universe]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="型態相似度回測"):
            try:
                code, res = fut.result()
            except Exception as exc:  # 單檔資料異常不影響整體
                logger.debug("回測失敗：%s", exc)
                continue
            if res is None:
                continue
            with_data += 1
            th, fl, base = res
            for k in keys:
                hits[k].extend(th.get(k, []))
                floor_hits[k].extend(fl.get(k, []))
            for k, v in base.items():
                baseline[k] += v

    by_template = {}
    for k in keys:
        rows = sorted(hits[k], key=lambda h: (h.signal_date, h.stock_code))
        by_template[k] = {
            "all": group_stats(rows),
            "by_year": {
                str(y): group_stats(h for h in rows if h.signal_date.year == y)
                for y in sorted({h.signal_date.year for h in rows})
            },
            "buckets": bucket_stats(floor_hits[k]),
        }
    summary = {
        "updated_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "window": [start_date.isoformat(), end_date.isoformat()],
        "pattern_window": PM_WINDOW,
        "threshold": threshold,
        "bucket_floor": PM_BUCKET_FLOOR,
        "template_period_excluded": f"樣板截止日前 {PM_WINDOW} 根～後 {EXCURSION_DAYS} 根（所有股票，含基準）",
        "cooldown_days": PM_COOLDOWN_DAYS,
        "stocks_scanned": len(universe),
        "stocks_with_data": with_data,
        "cache_only": cache_only,
        "templates": [{"id": t.id, "note": t.note} for t in templates],
        "baseline": summarize_baseline(baseline),
        "by_template": by_template,
    }
    full = codes is None and stock_limit is None
    summary_path, hits_path = output_paths(start_date, end_date, full)
    summary["summary_path"], summary["hits_path"] = str(summary_path), str(hits_path)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    all_rows = [asdict(h) for k in keys for h in sorted(hits[k], key=lambda h: (h.signal_date, h.stock_code))]
    pd.DataFrame(all_rows).to_csv(hits_path, index=False, encoding="utf-8-sig")
    return summary
