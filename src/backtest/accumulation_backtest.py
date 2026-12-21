"""量增價平吃貨 歷史回測（全市場 walk-forward）。

- 每檔逐日評估，只用當天以前的資料；同一檔持倉期間不重複進場
- 統計只算已出場的交易；資料結束仍持有的部位另列（open）
- 另算「同流動性門檻的所有股票日」當基準（baseline），比較訊號後的報酬與發動機率是否真的比較高
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import date, timedelta
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.backtest.accumulation_simulator import (
    EXCURSION_DAYS,
    FORWARD_HORIZONS,
    MAX_HOLD_DAYS,
    AccumulationTrade,
    simulate_accumulation_trade,
)
from src.data.benchmark import fetch_benchmark
from src.data.price_fetcher import PriceFetcher, _load_price_cache
from src.data.stock_list import get_stock_list
from src.screener.accumulation import (
    ACC_MIN_BARS,
    ACC_MIN_WINDOW_AVG_SHARES,
    AccFrame,
    evaluate_accumulation,
)

logger = logging.getLogger(__name__)

HISTORY_YEARS = 5
ROUND_TRIP_COST_PCT = 0.585  # 手續費 0.1425%×2 + 證交稅 0.3%（未計折讓）
MFE_THRESHOLDS = (20, 30, 50)
SUMMARY_PATH = Path("data/accumulation_backtest_summary.json")
TRADES_PATH = Path("data/accumulation_backtest_trades.csv")


def output_paths(full_run: bool) -> Tuple[Path, Path]:
    """子集合回測（--codes / --limit）另存，避免覆蓋全市場結果。"""
    if full_run:
        return SUMMARY_PATH, TRADES_PATH
    return (
        SUMMARY_PATH.with_name("accumulation_backtest_summary_subset.json"),
        TRADES_PATH.with_name("accumulation_backtest_trades_subset.csv"),
    )


def resolve_backtest_window(
    history_years: int = HISTORY_YEARS,
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
) -> Tuple[date, date]:
    end = end_date or date.today()
    start = start_date or (end - timedelta(days=365 * history_years))
    return start, end


# ---------------------------------------------------------------- 基準（所有股票日）


def _new_baseline() -> Dict[str, float]:
    keys = ["n_fwd20", "sum_fwd20", "pos_fwd20", "n_mfe"] + [f"mfe_ge_{t}" for t in MFE_THRESHOLDS]
    return {k: 0.0 for k in keys}


def baseline_counts(f: AccFrame, start_date: date, end_date: date) -> Dict[str, float]:
    """同流動性門檻（近 10 日均量 ≥ 200 張）的所有股票日：T+1 開盤買、持有 20 日報酬與 40 日最大漲幅。"""
    out = _new_baseline()
    n = len(f)
    days = np.array([d.date() for d in f.index])
    eligible = (
        (days >= start_date)
        & (days <= end_date)
        & (f.window_avg >= ACC_MIN_WINDOW_AVG_SHARES)
        & (np.arange(n) >= ACC_MIN_BARS - 1)
    )
    entry_open = np.full(n, np.nan)
    entry_open[:-1] = f.open[1:]

    h = 20
    exit_close = np.full(n, np.nan)
    if n > h:
        exit_close[: n - h] = f.close[h:]
    valid = eligible & (entry_open > 0) & ~np.isnan(exit_close)
    r = exit_close[valid] / entry_open[valid] - 1
    out["n_fwd20"] = float(valid.sum())
    out["sum_fwd20"] = float(r.sum() * 100)
    out["pos_fwd20"] = float((r > 0).sum())

    d = EXCURSION_DAYS
    if n > d:
        highs = np.lib.stride_tricks.sliding_window_view(f.high, d).max(axis=1)  # 第 k 列 = k..k+d-1
        max_high = np.full(n, np.nan)
        max_high[: len(highs) - 1] = highs[1:]  # 訊號日 i → 進場日 i+1 起算 40 根
        valid = eligible & (entry_open > 0) & ~np.isnan(max_high)
        mfe = (max_high[valid] / entry_open[valid] - 1) * 100
        out["n_mfe"] = float(valid.sum())
        for t in MFE_THRESHOLDS:
            out[f"mfe_ge_{t}"] = float((mfe >= t).sum())
    return out


def summarize_baseline(acc: Dict[str, float]) -> Dict[str, Optional[float]]:
    res: Dict[str, Optional[float]] = {"stock_days": int(acc["n_fwd20"])}
    if acc["n_fwd20"]:
        res["fwd20_avg_pct"] = round(acc["sum_fwd20"] / acc["n_fwd20"], 2)
        res["fwd20_win_rate"] = round(acc["pos_fwd20"] / acc["n_fwd20"] * 100, 1)
    if acc["n_mfe"]:
        for t in MFE_THRESHOLDS:
            res[f"mfe40_ge_{t}_rate"] = round(acc[f"mfe_ge_{t}"] / acc["n_mfe"] * 100, 1)
    return res


# ---------------------------------------------------------------- 單檔回測


def backtest_frame(
    stock_code: str,
    df: pd.DataFrame,
    benchmark_df: Optional[pd.DataFrame],
    start_date: date,
    end_date: date,
    max_hold_days: int = MAX_HOLD_DAYS,
) -> Tuple[List[AccumulationTrade], Counter, Dict[str, float]]:
    f = AccFrame(df)
    trades: List[AccumulationTrade] = []
    skipped: Counter = Counter()
    busy_until = -1
    for i in np.flatnonzero(f.passes):
        day = f.index[i].date()
        if day < start_date or day > end_date or i <= busy_until:
            continue
        signal = evaluate_accumulation(f, int(i), stock_code=stock_code)
        if signal is None:
            continue
        trade, skip_reason, exit_idx = simulate_accumulation_trade(
            f, signal, benchmark_df, max_hold_days=max_hold_days
        )
        if trade is None:
            skipped[skip_reason] += 1
            continue
        trades.append(trade)
        busy_until = exit_idx if exit_idx is not None else len(f)
    return trades, skipped, baseline_counts(f, start_date, end_date)


def _backtest_single_stock(
    stock_code: str,
    benchmark_df: pd.DataFrame,
    start_date: date,
    end_date: date,
    max_hold_days: int,
) -> Tuple[List[AccumulationTrade], Counter, Dict[str, float], bool]:
    # 回測直接用 72 小時內的價格快取；快取較短多半是近年才上市，本來就沒有更早的資料，不必重抓
    df = _load_price_cache(stock_code)
    if df is None or df.empty:
        fetcher = PriceFetcher(delay=0.05)
        days = (date.today() - start_date).days + 150
        df = fetcher.fetch(stock_code, days=days, end_date=date.today(), min_rows=ACC_MIN_BARS + 5)
    if df is None or len(df) < ACC_MIN_BARS + 5:
        return [], Counter(), _new_baseline(), False
    trades, skipped, base = backtest_frame(
        stock_code, df, benchmark_df, start_date, end_date, max_hold_days=max_hold_days
    )
    return trades, skipped, base, True


# ---------------------------------------------------------------- 統計


def group_stats(trades: Iterable[AccumulationTrade]) -> Dict[str, Optional[float]]:
    rows = list(trades)
    if not rows:
        return {"n": 0}
    returns = pd.Series([t.return_pct for t in rows])
    wins, losses = returns[returns > 0], returns[returns <= 0]
    gross_loss = abs(losses.sum())
    stats: Dict[str, Optional[float]] = {
        "n": len(rows),
        "win_rate": round(float((returns > 0).mean() * 100), 1),
        "avg_return_pct": round(float(returns.mean()), 2),
        "avg_return_net_pct": round(float(returns.mean() - ROUND_TRIP_COST_PCT), 2),
        "median_return_pct": round(float(returns.median()), 2),
        "avg_win_pct": round(float(wins.mean()), 2) if len(wins) else 0.0,
        "avg_loss_pct": round(float(losses.mean()), 2) if len(losses) else 0.0,
        "profit_factor": round(float(wins.sum() / gross_loss), 2) if gross_loss > 0 else None,
        "avg_hold_days": round(float(pd.Series([t.hold_days for t in rows]).mean()), 1),
        "beat_0050_rate": round(float(pd.Series([t.beat_benchmark for t in rows]).mean() * 100), 1),
        "avg_alpha_pct": round(float(pd.Series([t.alpha_pct for t in rows]).mean()), 2),
    }
    for h in FORWARD_HORIZONS:
        vals = pd.Series([t.fwd_returns.get(h) for t in rows], dtype=float).dropna()
        if len(vals):
            stats[f"fwd{h}_avg_pct"] = round(float(vals.mean()), 2)
            stats[f"fwd{h}_median_pct"] = round(float(vals.median()), 2)
            stats[f"fwd{h}_win_rate"] = round(float((vals > 0).mean() * 100), 1)
    mfe = pd.Series([t.mfe_pct for t in rows], dtype=float).dropna()
    if len(mfe):
        for th in MFE_THRESHOLDS:
            stats[f"mfe40_ge_{th}_rate"] = round(float((mfe >= th).mean() * 100), 1)
    return stats


def _split(
    closed: List[AccumulationTrade],
    name: str,
    pred: Callable[[AccumulationTrade], bool],
) -> Tuple[str, Dict[str, Optional[float]]]:
    return name, group_stats(t for t in closed if pred(t))


def summarize(
    trades: List[AccumulationTrade],
    skipped: Counter,
    baseline: Dict[str, float],
    stocks_scanned: int,
    stocks_with_data: int,
    start_date: date,
    end_date: date,
    max_hold_days: int,
) -> dict:
    closed = [t for t in trades if not t.is_open]
    open_trades = [t for t in trades if t.is_open]

    def prior(t: AccumulationTrade) -> float:
        return t.prior_ret_pct if t.prior_ret_pct is not None else 0.0

    def from_high(t: AccumulationTrade) -> float:
        return t.pos_vs_high_pct if t.pos_vs_high_pct is not None else 0.0

    splits = [
        _split(closed, "冷門股（基期均量 < 50 張）", lambda t: t.base_avg_lots < 50),
        _split(closed, "非冷門股（基期均量 ≥ 50 張）", lambda t: t.base_avg_lots >= 50),
        _split(closed, "放量 ≥ 20×", lambda t: t.vol_ratio >= 20),
        _split(closed, "放量 5～20×", lambda t: t.vol_ratio < 20),
        _split(closed, "平均收盤位置 ≥ 0.6（常收高）", lambda t: t.close_pos >= 0.6),
        _split(closed, "平均收盤位置 < 0.6", lambda t: t.close_pos < 0.6),
        _split(closed, "前 60 日跌（低檔）", lambda t: prior(t) <= 0),
        _split(closed, "前 60 日漲 0～30%", lambda t: 0 < prior(t) <= 30),
        _split(closed, "前 60 日漲 > 30%（高檔）", lambda t: prior(t) > 30),
        _split(closed, "距 250 日高 ≤ −30%", lambda t: from_high(t) <= -30),
        _split(closed, "距 250 日高 −30%～−10%", lambda t: -30 < from_high(t) <= -10),
        _split(closed, "距 250 日高 > −10%（接近新高）", lambda t: from_high(t) > -10),
    ]
    groups = {"全部（已出場）": group_stats(closed), **dict(splits)}
    by_year = {
        str(year): group_stats(t for t in closed if t.signal_date.year == year)
        for year in sorted({t.signal_date.year for t in closed})
    }
    return {
        "updated_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "window": [start_date.isoformat(), end_date.isoformat()],
        "stocks_scanned": stocks_scanned,
        "stocks_with_data": stocks_with_data,
        "round_trip_cost_pct": ROUND_TRIP_COST_PCT,
        "max_hold_days": max_hold_days,
        "baseline": summarize_baseline(baseline),
        "groups": groups,
        "by_year": by_year,
        "exit_reasons": dict(Counter(t.exit_reason for t in closed)),
        "skipped": dict(skipped),
        "open_positions": [
            {
                "stock_code": t.stock_code,
                "signal_date": t.signal_date.isoformat(),
                "entry_price": t.entry_price,
                "last_date": t.exit_date.isoformat(),
                "mark_return_pct": t.return_pct,
            }
            for t in open_trades
        ],
    }


def save_trades_csv(trades: List[AccumulationTrade], path: Path = TRADES_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for t in trades:
        row = asdict(t)
        fwd = row.pop("fwd_returns")
        for h in FORWARD_HORIZONS:
            row[f"fwd{h}_pct"] = fwd.get(h)
        for key in ("signal_date", "entry_date", "exit_date"):
            row[key] = row[key].isoformat()
        rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")


def run_accumulation_backtest(
    max_workers: int = 8,
    stock_limit: Optional[int] = None,
    codes: Optional[List[str]] = None,
    history_years: int = HISTORY_YEARS,
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
    max_hold_days: int = MAX_HOLD_DAYS,
) -> dict:
    start_date, end_date = resolve_backtest_window(history_years, start_date, end_date)
    benchmark_df = fetch_benchmark(days=(date.today() - start_date).days + 400)

    universe = codes or sorted(get_stock_list().keys())
    if stock_limit:
        universe = universe[:stock_limit]

    all_trades: List[AccumulationTrade] = []
    skipped: Counter = Counter()
    baseline = _new_baseline()
    stocks_with_data = 0
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(
                _backtest_single_stock, code, benchmark_df, start_date, end_date, max_hold_days
            ): code
            for code in universe
        }
        for future in tqdm(as_completed(futures), total=len(futures), desc="量增價平吃貨回測"):
            try:
                trades, skip, base, had_data = future.result()
            except Exception as exc:
                logger.debug("回測失敗 %s: %s", futures[future], exc)
                continue
            stocks_with_data += int(had_data)
            skipped.update(skip)
            for k, v in base.items():
                baseline[k] += v
            all_trades.extend(trades)

    all_trades.sort(key=lambda t: (t.signal_date, t.stock_code))
    summary = summarize(
        all_trades, skipped, baseline, len(universe), stocks_with_data, start_date, end_date, max_hold_days
    )
    is_full = codes is None and stock_limit is None
    summary["scope"] = "full" if is_full else "subset"
    summary_path, trades_path = output_paths(is_full)
    summary["summary_path"], summary["trades_path"] = str(summary_path), str(trades_path)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    save_trades_csv(all_trades, trades_path)
    logger.info(
        "量增價平吃貨回測完成：%d/%d 檔有資料，%d 筆交易（%d 筆仍持有）",
        stocks_with_data,
        len(universe),
        len(all_trades),
        len(summary["open_positions"]),
    )
    return summary
