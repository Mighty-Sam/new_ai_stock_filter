"""高檔收斂洗盤 歷史回測（全市場 walk-forward）。

- 每檔逐日評估，只用當天以前的資料；同一檔持倉期間不重複進場
- 處置股、本益比、族群共振沒有逐日歷史資料，回測不套用（每日掃描才套用）
- 月營收年增可選擇套用（--with-revenue），以公布日判斷當時是否已知
- 統計只算已出場的交易；資料結束仍持有的部位另列（open）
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

import pandas as pd
from tqdm import tqdm

from src.backtest.high_base_simulator import (
    DEFAULT_TRAIL_EXIT_MA,
    MAX_HOLD_DAYS,
    HighBaseTrade,
    simulate_high_base_trade,
)
from src.data.benchmark import fetch_benchmark
from src.data.monthly_revenue import fetch_monthly_revenue, revenue_yoy_as_of
from src.data.price_fetcher import PriceFetcher, _load_price_cache
from src.data.stock_list import get_stock_list
from src.screener.high_base import (
    HB_EARLY_BLACK_BODY_PCT,
    HB_EARLY_GAP_PCT,
    HB_MIN_BARS,
    HB_REVENUE_MIN_YOY_PCT,
    TRADE_KINDS,
    HBFrame,
    evaluate_high_base,
    market_regime_ok,
    prepare_market_regime,
    prepare_frame,
)

logger = logging.getLogger(__name__)

HISTORY_YEARS = 3
CACHE_TTL_HOURS = 24
ROUND_TRIP_COST_PCT = 0.585  # 手續費 0.1425%×2 + 證交稅 0.3%（未計折讓）
SUMMARY_PATH = Path("data/high_base_backtest_summary.json")
TRADES_PATH = Path("data/high_base_backtest_trades.csv")


def output_paths(tag: Optional[str] = None) -> Tuple[Path, Path]:
    """非預設設定（只做部分進場、改出場均線）加上 tag，避免覆蓋預設回測結果。"""
    if not tag:
        return SUMMARY_PATH, TRADES_PATH
    return (
        Path(f"data/high_base_backtest_summary_{tag}.json"),
        Path(f"data/high_base_backtest_trades_{tag}.csv"),
    )


def _num(value: float) -> str:
    return f"{value:g}"


def config_tag(
    entry_kinds: Optional[Iterable[str]],
    trail_exit_ma: str,
    market_filter: bool = False,
    min_risk_pct: Optional[float] = None,
    half_tp_r: Optional[float] = None,
    early_exit: bool = False,
) -> Optional[str]:
    kinds = tuple(sorted(entry_kinds)) if entry_kinds else tuple(sorted(TRADE_KINDS))
    parts = []
    if kinds != tuple(sorted(TRADE_KINDS)) or trail_exit_ma != DEFAULT_TRAIL_EXIT_MA:
        parts.append("-".join(k.replace("+", "") for k in kinds).lower() + f"_{trail_exit_ma}")
    if market_filter:
        parts.append("mkt")
    if min_risk_pct is not None:
        parts.append(f"risk{_num(min_risk_pct)}")
    if half_tp_r is not None:
        parts.append(f"htp{_num(half_tp_r)}")
    if early_exit:
        parts.append("early")
    return "_".join(parts) or None


def resolve_backtest_window(
    history_years: int = HISTORY_YEARS,
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
) -> Tuple[date, date]:
    end = end_date or date.today()
    start = start_date or (end - timedelta(days=365 * history_years))
    return start, end


def backtest_frame(
    stock_code: str,
    df: pd.DataFrame,
    benchmark_df: Optional[pd.DataFrame],
    start_date: date,
    end_date: date,
    max_hold_days: int = MAX_HOLD_DAYS,
    entry_kinds: Optional[Iterable[str]] = None,
    trail_exit_ma: str = DEFAULT_TRAIL_EXIT_MA,
    market_regime: Optional[pd.Series] = None,
    max_open_ma5_gap_pct: Optional[float] = None,
    weak_close_exit: bool = False,
    min_risk_pct: Optional[float] = None,
    half_tp_r: Optional[float] = None,
    early_exit: bool = False,
) -> Tuple[List[HighBaseTrade], Counter]:
    """單檔逐日掃描 + 模擬；df 為原始 OHLCV。entry_kinds 限定要交易的進場類型（預設全部）。

    min_risk_pct：訊號日收盤離停損價的距離（%）不到此值就不做；half_tp_r：見 simulate_high_base_trade；
    early_exit：買進隔天開低 ≥ HB_EARLY_GAP_PCT% 或收黑 K 實體 ≥ HB_EARLY_BLACK_BODY_PCT% 就停損（需 half_tp_r）。
    """
    allowed = set(entry_kinds) if entry_kinds else set(TRADE_KINDS)
    f = HBFrame(prepare_frame(df))
    trades: List[HighBaseTrade] = []
    skipped: Counter = Counter()
    busy_until = -1
    for i in range(HB_MIN_BARS - 1, len(f)):
        day = f.index[i].date()
        if day < start_date:
            continue
        if day > end_date:
            break
        if i <= busy_until:
            continue
        signal = evaluate_high_base(f, i, stock_code=stock_code)
        if signal is None or signal.kind not in allowed:
            continue
        if market_regime_ok(market_regime, f.index[i]) is False:
            skipped["market_filter"] += 1
            continue
        if min_risk_pct is not None and signal.risk_pct < min_risk_pct:
            skipped["risk_below_min"] += 1
            continue
        trade, skip_reason, exit_idx = simulate_high_base_trade(
            f,
            signal,
            benchmark_df,
            max_hold_days=max_hold_days,
            trail_exit_ma=trail_exit_ma,
            max_open_ma5_gap_pct=max_open_ma5_gap_pct,
            weak_close_exit=weak_close_exit,
            half_tp_r=half_tp_r,
            early_gap_pct=HB_EARLY_GAP_PCT if early_exit else None,
            early_black_pct=HB_EARLY_BLACK_BODY_PCT if early_exit else None,
        )
        if trade is None:
            skipped[skip_reason] += 1
            continue
        trades.append(trade)
        busy_until = exit_idx if exit_idx is not None else len(f)
    return trades, skipped


def _backtest_single_stock(
    stock_code: str,
    benchmark_df: pd.DataFrame,
    start_date: date,
    end_date: date,
    max_hold_days: int,
    entry_kinds: Optional[Iterable[str]] = None,
    trail_exit_ma: str = DEFAULT_TRAIL_EXIT_MA,
    market_regime: Optional[pd.Series] = None,
    min_risk_pct: Optional[float] = None,
    half_tp_r: Optional[float] = None,
    early_exit: bool = False,
) -> Tuple[List[HighBaseTrade], Counter, bool]:
    # 先用 72 小時內的價格快取（需涵蓋回測起點前的暖身期）；PriceFetcher 在快取落後今日時一律重抓，
    # 那是給每日掃描用的規則，回測沒必要每次重新下載全市場。
    warmup_start = pd.Timestamp(start_date - timedelta(days=260))
    df = _load_price_cache(stock_code)
    if df is None or df.empty or df.index[0] > warmup_start:
        fetcher = PriceFetcher(delay=0.05)
        days = (date.today() - start_date).days + 260
        df = fetcher.fetch(stock_code, days=days, end_date=date.today(), min_rows=HB_MIN_BARS + 5)
    if df is None or len(df) < HB_MIN_BARS + 5:
        return [], Counter(), False
    trades, skipped = backtest_frame(
        stock_code,
        df,
        benchmark_df,
        start_date,
        end_date,
        max_hold_days=max_hold_days,
        entry_kinds=entry_kinds,
        trail_exit_ma=trail_exit_ma,
        market_regime=market_regime,
        min_risk_pct=min_risk_pct,
        half_tp_r=half_tp_r,
        early_exit=early_exit,
    )
    return trades, skipped, True


def attach_revenue(
    trades: List[HighBaseTrade],
    fetch: Callable[[str], Optional[pd.DataFrame]] = fetch_monthly_revenue,
) -> int:
    """替每筆交易補上訊號日當時已公布的月營收年增；回傳取得資料的檔數。"""
    by_code: Dict[str, List[HighBaseTrade]] = {}
    for t in trades:
        by_code.setdefault(t.stock_code, []).append(t)
    fetched = 0
    for code, items in tqdm(by_code.items(), desc="月營收"):
        revenue_df = fetch(code)
        if revenue_df is None or revenue_df.empty:
            continue
        fetched += 1
        for t in items:
            yoy = revenue_yoy_as_of(revenue_df, t.signal_date)
            t.revenue_yoy_pct = yoy.yoy_pct if yoy else None
    return fetched


def group_stats(trades: Iterable[HighBaseTrade]) -> Dict[str, float]:
    rows = list(trades)
    if not rows:
        return {"n": 0}
    returns = pd.Series([t.return_pct for t in rows])
    wins, losses = returns[returns > 0], returns[returns <= 0]
    gross_loss = abs(losses.sum())
    return {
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


def summarize(
    trades: List[HighBaseTrade],
    skipped: Counter,
    stocks_scanned: int,
    stocks_with_data: int,
    start_date: date,
    end_date: date,
    with_revenue: bool,
) -> dict:
    closed = [t for t in trades if not t.is_open]
    open_trades = [t for t in trades if t.is_open]
    groups: Dict[str, Dict[str, float]] = {
        "全部（已出場）": group_stats(closed),
        "進場A": group_stats(t for t in closed if t.entry_type == "A"),
        "進場B": group_stats(t for t in closed if t.entry_type == "B"),
        "進場A+B 同日": group_stats(t for t in closed if t.entry_type == "A+B"),
        "A 類且收盤站上整理區頂": group_stats(
            t for t in closed if t.entry_type in ("A", "A+B") and t.above_box_top
        ),
        "A 類未站上整理區頂": group_stats(
            t for t in closed if t.entry_type in ("A", "A+B") and not t.above_box_top
        ),
        "資安/PQC 題材股": group_stats(t for t in closed if t.theme),
    }
    if with_revenue:
        groups[f"月營收年增 > {HB_REVENUE_MIN_YOY_PCT:.0f}%"] = group_stats(
            t for t in closed if t.revenue_yoy_pct is not None and t.revenue_yoy_pct > HB_REVENUE_MIN_YOY_PCT
        )
        groups[f"月營收年增 ≤ {HB_REVENUE_MIN_YOY_PCT:.0f}%"] = group_stats(
            t for t in closed if t.revenue_yoy_pct is not None and t.revenue_yoy_pct <= HB_REVENUE_MIN_YOY_PCT
        )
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
        "max_hold_days": MAX_HOLD_DAYS,
        "groups": groups,
        "by_year": by_year,
        "exit_reasons": dict(Counter(t.exit_reason for t in closed)),
        "half_exits": sum(1 for t in closed if t.half_exit_date is not None),
        "skipped": dict(skipped),
        "open_positions": [
            {
                "stock_code": t.stock_code,
                "entry_type": t.entry_type,
                "entry_date": t.entry_date.isoformat(),
                "entry_price": t.entry_price,
                "last_date": t.exit_date.isoformat(),
                "mark_return_pct": t.return_pct,
                "half_exited": t.half_exit_date is not None,
            }
            for t in open_trades
        ],
    }


def save_trades_csv(trades: List[HighBaseTrade], path: Path = TRADES_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for t in trades:
        row = asdict(t)
        for key in ("signal_date", "entry_date", "exit_date", "half_exit_date"):
            row[key] = row[key].isoformat() if row[key] else ""
        rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")


def run_high_base_backtest(
    max_workers: int = 8,
    stock_limit: Optional[int] = None,
    codes: Optional[List[str]] = None,
    history_years: int = HISTORY_YEARS,
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
    max_hold_days: int = MAX_HOLD_DAYS,
    with_revenue: bool = False,
    entry_kinds: Optional[Iterable[str]] = None,
    trail_exit_ma: str = DEFAULT_TRAIL_EXIT_MA,
    market_filter: bool = False,
    min_risk_pct: Optional[float] = None,
    half_tp_r: Optional[float] = None,
    early_exit: bool = False,
) -> dict:
    if early_exit and half_tp_r is None:
        raise ValueError("early_exit 需搭配 half_tp_r 使用")
    tag = config_tag(entry_kinds, trail_exit_ma, market_filter, min_risk_pct, half_tp_r, early_exit)
    explicit_window = start_date is not None or end_date is not None
    is_full_run = codes is None and stock_limit is None and not explicit_window and tag is None
    start_date, end_date = resolve_backtest_window(history_years, start_date, end_date)
    if explicit_window:
        period = f"{start_date:%Y%m%d}_{end_date:%Y%m%d}"
        tag = f"{tag}_{period}" if tag else period
    summary_path, trades_path = output_paths(tag)
    benchmark_df = fetch_benchmark(days=(date.today() - start_date).days + 400)
    market_regime = prepare_market_regime(benchmark_df) if market_filter else None

    universe = codes or sorted(get_stock_list().keys())
    if stock_limit:
        universe = universe[:stock_limit]

    all_trades: List[HighBaseTrade] = []
    skipped: Counter = Counter()
    stocks_with_data = 0
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(
                _backtest_single_stock,
                code,
                benchmark_df,
                start_date,
                end_date,
                max_hold_days,
                entry_kinds,
                trail_exit_ma,
                market_regime,
                min_risk_pct,
                half_tp_r,
                early_exit,
            ): code
            for code in universe
        }
        for future in tqdm(as_completed(futures), total=len(futures), desc="高檔收斂洗盤回測"):
            try:
                trades, skip, had_data = future.result()
            except Exception as exc:
                logger.debug("回測失敗 %s: %s", futures[future], exc)
                continue
            stocks_with_data += int(had_data)
            skipped.update(skip)
            all_trades.extend(trades)

    all_trades.sort(key=lambda t: (t.signal_date, t.stock_code))
    if with_revenue and all_trades:
        fetched = attach_revenue(all_trades)
        logger.info("月營收：%d 檔取得資料", fetched)

    summary = summarize(
        all_trades, skipped, len(universe), stocks_with_data, start_date, end_date, with_revenue
    )
    summary["scope"] = "full" if is_full_run else "subset"
    summary["entry_kinds"] = sorted(entry_kinds) if entry_kinds else sorted(TRADE_KINDS)
    summary["trail_exit_ma"] = trail_exit_ma
    summary["market_filter"] = market_filter
    summary["min_risk_pct"] = min_risk_pct
    summary["half_tp_r"] = half_tp_r
    summary["early_exit"] = early_exit
    summary["summary_path"] = str(summary_path)
    summary["trades_path"] = str(trades_path)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    save_trades_csv(all_trades, trades_path)
    logger.info(
        "高檔收斂洗盤回測完成：%d/%d 檔有資料，%d 筆交易（%d 筆仍持有）",
        stocks_with_data,
        len(universe),
        len(all_trades),
        len(summary["open_positions"]),
    )
    return summary


def load_cached_summary() -> Optional[dict]:
    """24 小時內的全市場回測摘要；子集合回測（--codes/--limit/--from）不當作快取。"""
    if not SUMMARY_PATH.exists():
        return None
    age = pd.Timestamp.now() - pd.Timestamp(SUMMARY_PATH.stat().st_mtime, unit="s")
    if age.total_seconds() > CACHE_TTL_HOURS * 3600:
        return None
    try:
        summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    except Exception:
        return None
    return summary if summary.get("scope") == "full" else None
