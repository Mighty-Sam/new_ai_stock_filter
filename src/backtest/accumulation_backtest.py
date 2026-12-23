"""量增價平吃貨 歷史回測（全市場 walk-forward）。

- 每檔逐日評估，只用當天以前的資料；同一檔持倉期間不重複進場
- 統計只算已出場的交易；資料結束仍持有的部位另列（open）
- 另算「同流動性門檻的所有股票日」當基準（baseline），比較訊號後的報酬與發動機率是否真的比較高
- AccConfig 選擇規則變體：ma60_filter（MA60 不往下才算訊號）、breakout_entry（等收盤突破箱頂且放量才進場）；
  多個變體共用同一次資料讀取（--compare）
- 對照組（require_accumulation=False）：任何價平窄幅箱型都算 setup、不要求先前連續放量，進出場規則相同，
  用來判斷改善是來自「吃貨」還是只是「放量突破箱型」本身（--control）
- 突破進場過濾（--entry-filters）：max_entry_gap_pct 開盤高於箱頂超過此 % 不追；
  max_breakout_vol_x 突破日量超過吃貨窗口均量此倍數（爆量）不追；被略過的突破同樣用掉該次 setup
- 出場（--half-tp）：half_tp_r 改用「盤中停損＋碰 1.5R 先賣一半、剩下收盤破 MA10 出」，最長持有 60 日
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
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
from src.data.price_fetcher import PriceFetcher, _load_price_cache, _save_price_cache
from src.data.stock_list import get_stock_list
from src.screener.accumulation import (
    ACC_BREAKOUT_WAIT_DAYS,
    ACC_HALF_TP_MAX_HOLD_DAYS,
    ACC_HALF_TP_R,
    ACC_CLIMAX_VOL_X,
    ACC_MAX_ENTRY_GAP_PCT,
    ACC_WINDOW,
    ACC_MIN_BARS,
    ACC_MIN_WINDOW_AVG_SHARES,
    AccFrame,
    AccumulationSignal,
    breakout_volume_x,
    evaluate_accumulation,
    is_breakout,
)

logger = logging.getLogger(__name__)

HISTORY_YEARS = 5
ROUND_TRIP_COST_PCT = 0.585  # 手續費 0.1425%×2 + 證交稅 0.3%（未計折讓）
MFE_THRESHOLDS = (20, 30, 50)
SUMMARY_PATH = Path("data/accumulation_backtest_summary.json")
TRADES_PATH = Path("data/accumulation_backtest_trades.csv")


@dataclass(frozen=True)
class AccConfig:
    ma60_filter: bool = False
    breakout_entry: bool = False
    require_accumulation: bool = True
    max_entry_gap_pct: Optional[float] = None
    max_breakout_vol_x: Optional[float] = None
    half_tp_r: Optional[float] = None
    max_hold_days: Optional[int] = None  # 指定時覆蓋 run 的 max_hold_days

    def hold_days(self, default: int) -> int:
        return self.max_hold_days if self.max_hold_days is not None else default

    @property
    def tag(self) -> Optional[str]:
        parts = [
            name
            for name, on in (
                ("control", not self.require_accumulation),
                ("ma60", self.ma60_filter),
                ("breakout", self.breakout_entry),
            )
            if on
        ]
        if self.max_entry_gap_pct is not None:
            parts.append(f"gap{self.max_entry_gap_pct:g}")
        if self.max_breakout_vol_x is not None:
            parts.append(f"vol{self.max_breakout_vol_x:g}")
        if self.half_tp_r is not None:
            parts.append(f"htp{self.half_tp_r:g}")
        if self.max_hold_days is not None:
            parts.append(f"hold{self.max_hold_days}")
        return "_".join(parts) or None

    @property
    def label(self) -> str:
        parts = [name for name, on in (("MA60不往下", self.ma60_filter), ("突破箱頂進場", self.breakout_entry)) if on]
        if self.max_entry_gap_pct is not None:
            parts.append(f"不追高>{self.max_entry_gap_pct:g}%")
        if self.max_breakout_vol_x is not None:
            parts.append(f"不追爆量>{self.max_breakout_vol_x:g}×")
        if self.half_tp_r is not None:
            parts.append(f"{self.half_tp_r:g}R 先賣一半")
        if self.max_hold_days is not None:
            parts.append(f"持有上限 {self.max_hold_days} 日")
        label = " + ".join(parts) or "原始規則（訊號隔日進場）"
        return label if self.require_accumulation else f"對照組：任何窄幅箱型（不要求吃貨）{label}"


COMPARE_CONFIGS = (
    AccConfig(),
    AccConfig(ma60_filter=True),
    AccConfig(breakout_entry=True),
    AccConfig(ma60_filter=True, breakout_entry=True),
)
CONTROL_CONFIGS = (
    AccConfig(breakout_entry=True),
    AccConfig(breakout_entry=True, require_accumulation=False),
)
HALF_TP_CONFIG = AccConfig(
    breakout_entry=True, half_tp_r=ACC_HALF_TP_R, max_hold_days=ACC_HALF_TP_MAX_HOLD_DAYS
)
HALF_TP_CONFIGS = (AccConfig(breakout_entry=True), HALF_TP_CONFIG)
ENTRY_GAP_PCT = ACC_MAX_ENTRY_GAP_PCT
BREAKOUT_VOL_X = ACC_CLIMAX_VOL_X
ENTRY_FILTER_CONFIGS = (
    AccConfig(breakout_entry=True),
    AccConfig(breakout_entry=True, max_entry_gap_pct=ENTRY_GAP_PCT),
    AccConfig(breakout_entry=True, max_breakout_vol_x=BREAKOUT_VOL_X),
    AccConfig(breakout_entry=True, max_entry_gap_pct=ENTRY_GAP_PCT, max_breakout_vol_x=BREAKOUT_VOL_X),
    AccConfig(breakout_entry=True, require_accumulation=False),
    AccConfig(
        breakout_entry=True,
        require_accumulation=False,
        max_entry_gap_pct=ENTRY_GAP_PCT,
        max_breakout_vol_x=BREAKOUT_VOL_X,
    ),
)


def output_paths(full_run: bool, tag: Optional[str] = None) -> Tuple[Path, Path]:
    """規則變體加上 tag；子集合回測（--codes / --limit）另存，避免覆蓋全市場結果。"""
    suffix = "".join(f"_{part}" for part in (tag, None if full_run else "subset") if part)
    return (
        SUMMARY_PATH.with_name(f"accumulation_backtest_summary{suffix}.json"),
        TRADES_PATH.with_name(f"accumulation_backtest_trades{suffix}.csv"),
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
    config: AccConfig = AccConfig(),
    frame: Optional[AccFrame] = None,
) -> Tuple[List[AccumulationTrade], Counter, Dict[str, float]]:
    """單檔逐日掃描 + 模擬。

    breakout_entry：吃貨訊號（setup）出現後，ACC_BREAKOUT_WAIT_DAYS 根內收盤突破箱頂且放量才進場（is_breakout）；
    等待期間又出現新的吃貨訊號就改用新的箱型（箱型隨吃貨延續而更新）。
    突破後（不論是否進場）新的吃貨窗口不能包含突破那根，與每日推播 accumulation_state 相同；
    否則略過爆量突破後，隔天窗口仍含爆量 K 棒，又會立刻形成新 setup 追高進場。
    """
    f = frame if frame is not None else AccFrame(df)
    trades: List[AccumulationTrade] = []
    skipped: Counter = Counter()
    busy_until = -1
    setup: Optional[AccumulationSignal] = None
    setup_idx = -1
    last_breakout = -ACC_WINDOW - 1

    def take(signal: AccumulationSignal, trigger_idx: Optional[int]) -> None:
        nonlocal busy_until
        trade, skip_reason, exit_idx = simulate_accumulation_trade(
            f,
            signal,
            benchmark_df,
            max_hold_days=config.hold_days(max_hold_days),
            trigger_idx=trigger_idx,
            max_entry_gap_pct=config.max_entry_gap_pct,
            half_tp_r=config.half_tp_r,
        )
        if trade is None:
            skipped[skip_reason] += 1
            return
        trades.append(trade)
        busy_until = exit_idx if exit_idx is not None else len(f)

    for i in range(ACC_MIN_BARS - 1, len(f)):
        day = f.index[i].date()
        if day > end_date:
            break
        if i <= busy_until:
            continue

        if config.breakout_entry and setup is not None:
            if i - setup_idx > ACC_BREAKOUT_WAIT_DAYS:
                skipped["no_breakout"] += 1
                setup = None
            elif is_breakout(f, i, setup):
                vol_x = config.max_breakout_vol_x
                if vol_x is not None and breakout_volume_x(f, i, setup) > vol_x:
                    skipped["climax_volume"] += 1
                else:
                    take(setup, trigger_idx=i)
                setup = None
                last_breakout = i
                continue

        mask = f.passes if config.require_accumulation else f.box_only
        if day < start_date or not mask[i]:
            continue
        if config.breakout_entry and i - last_breakout < ACC_WINDOW:
            continue
        signal = evaluate_accumulation(f, i, stock_code=stock_code, require_volume=config.require_accumulation)
        if signal is None:
            continue
        if config.ma60_filter and (signal.ma60_slope_pct is None or signal.ma60_slope_pct < 0):
            skipped["ma60_falling"] += 1
            continue
        if config.breakout_entry:
            setup, setup_idx = signal, i
        else:
            take(signal, trigger_idx=None)

    if setup is not None:
        skipped["breakout_pending"] += 1
    return trades, skipped, baseline_counts(f, start_date, end_date)


def load_history(stock_code: str, start_date: date) -> Optional[pd.DataFrame]:
    """回測用的長歷史日線。

    先用 72 小時內的價格快取；快取涵蓋不到暖身期就繞過快取重抓並寫回。每日掃描（PriceFetcher 預設 200 天）
    會把長歷史快取覆寫成短資料，而 PriceFetcher.fetch 只要快取夠新就直接回傳，所以這裡必須 use_cache=False。
    近年才上市的個股重抓後仍然較短，屬正常。
    """
    warmup_start = pd.Timestamp(start_date - timedelta(days=150))
    df = _load_price_cache(stock_code)
    if df is not None and not df.empty and df.index[0] <= warmup_start:
        return df
    fetcher = PriceFetcher(delay=0.05)
    days = (date.today() - start_date).days + 150
    fresh = fetcher.fetch(
        stock_code, days=days, end_date=date.today(), min_rows=ACC_MIN_BARS + 5, use_cache=False
    )
    if fresh is None or fresh.empty:
        return df
    if df is None or df.empty or fresh.index[0] < df.index[0]:
        _save_price_cache(stock_code, fresh)
        return fresh
    return df


def _backtest_single_stock(
    stock_code: str,
    benchmark_df: pd.DataFrame,
    start_date: date,
    end_date: date,
    max_hold_days: int,
    configs: Tuple[AccConfig, ...],
) -> Tuple[Dict[AccConfig, Tuple[List[AccumulationTrade], Counter]], Dict[str, float], bool]:
    df = load_history(stock_code, start_date)
    if df is None or len(df) < ACC_MIN_BARS + 5:
        return {}, _new_baseline(), False
    frame = AccFrame(df)
    results: Dict[AccConfig, Tuple[List[AccumulationTrade], Counter]] = {}
    base: Dict[str, float] = _new_baseline()
    for config in configs:
        trades, skipped, base = backtest_frame(
            stock_code, df, benchmark_df, start_date, end_date,
            max_hold_days=max_hold_days, config=config, frame=frame,
        )
        results[config] = (trades, skipped)
    return results, base, True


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
        _split(closed, "MA60 不往下", lambda t: t.ma60_slope_pct is not None and t.ma60_slope_pct >= 0),
        _split(closed, "MA60 往下", lambda t: t.ma60_slope_pct is not None and t.ma60_slope_pct < 0),
        _split(closed, "冷門股 + 放量 ≥ 20×", lambda t: t.base_avg_lots < 50 and t.vol_ratio >= 20),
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
        for key in ("signal_date", "setup_date", "entry_date", "exit_date", "half_exit_date"):
            row[key] = row[key].isoformat() if row[key] else ""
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
    configs: Iterable[AccConfig] = (AccConfig(),),
) -> Dict[AccConfig, dict]:
    """全市場回測；多個 configs 共用同一次資料讀取，回傳 {config: summary}。"""
    configs = tuple(configs)
    start_date, end_date = resolve_backtest_window(history_years, start_date, end_date)
    benchmark_df = fetch_benchmark(days=(date.today() - start_date).days + 400)

    universe = codes or sorted(get_stock_list().keys())
    if stock_limit:
        universe = universe[:stock_limit]

    all_trades: Dict[AccConfig, List[AccumulationTrade]] = {c: [] for c in configs}
    skipped: Dict[AccConfig, Counter] = {c: Counter() for c in configs}
    baseline = _new_baseline()
    stocks_with_data = 0
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(
                _backtest_single_stock, code, benchmark_df, start_date, end_date, max_hold_days, configs
            ): code
            for code in universe
        }
        for future in tqdm(as_completed(futures), total=len(futures), desc="量增價平吃貨回測"):
            try:
                per_config, base, had_data = future.result()
            except Exception as exc:
                logger.debug("回測失敗 %s: %s", futures[future], exc)
                continue
            stocks_with_data += int(had_data)
            for k, v in base.items():
                baseline[k] += v
            for config, (trades, skip) in per_config.items():
                all_trades[config].extend(trades)
                skipped[config].update(skip)

    is_full = codes is None and stock_limit is None
    summaries: Dict[AccConfig, dict] = {}
    for config in configs:
        trades = sorted(all_trades[config], key=lambda t: (t.signal_date, t.stock_code))
        summary = summarize(
            trades, skipped[config], baseline, len(universe), stocks_with_data, start_date, end_date,
            config.hold_days(max_hold_days),
        )
        summary["scope"] = "full" if is_full else "subset"
        summary["config"] = {"label": config.label, **asdict(config)}
        summary_path, trades_path = output_paths(is_full, config.tag)
        summary["summary_path"], summary["trades_path"] = str(summary_path), str(trades_path)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        save_trades_csv(trades, trades_path)
        summaries[config] = summary
        logger.info(
            "量增價平吃貨回測（%s）：%d/%d 檔有資料，%d 筆交易（%d 筆仍持有）",
            config.label,
            stocks_with_data,
            len(universe),
            len(trades),
            len(summary["open_positions"]),
        )
    return summaries
