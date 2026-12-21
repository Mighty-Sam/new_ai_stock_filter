#!/usr/bin/env python3
"""高檔收斂洗盤 歷史回測 CLI。"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.backtest.high_base_backtest import (  # noqa: E402
    SUMMARY_PATH,
    TRADES_PATH,
    load_cached_summary,
    run_high_base_backtest,
)
from src.backtest.high_base_simulator import (  # noqa: E402
    DEFAULT_TRAIL_EXIT_MA,
    MAX_HOLD_DAYS,
    TRAIL_EXIT_MAS,
)
from src.screener.high_base import (  # noqa: E402
    HB_EARLY_BLACK_BODY_PCT,
    HB_EARLY_GAP_PCT,
    HB_HALF_TP_R,
    HB_HIGH_WIN_MIN_RISK_PCT,
    TRADE_KINDS,
)
from src.screener.cyber_pqc_universe import CYBER_PQC_UNIVERSE  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def _fmt_group(name: str, g: dict) -> str:
    if not g or g.get("n", 0) == 0:
        return f"{name}：無樣本"
    pf = g["profit_factor"]
    return (
        f"{name}：n={g['n']} | 勝率 {g['win_rate']}% | 均報酬 {g['avg_return_pct']:+.2f}%"
        f"（扣成本 {g['avg_return_net_pct']:+.2f}%）| 中位數 {g['median_return_pct']:+.2f}%"
        f" | 均賺 {g['avg_win_pct']:+.2f}% / 均賠 {g['avg_loss_pct']:+.2f}%"
        f" | PF {pf if pf is not None else 'N/A'} | 均持有 {g['avg_hold_days']} 日"
        f" | 贏0050 {g['beat_0050_rate']}%"
    )


def print_summary(summary: dict) -> None:
    print()
    print("=== 高檔收斂洗盤 歷史回測 ===")
    print(
        f"區間 {summary['window'][0]} ～ {summary['window'][1]}｜"
        f"{summary['stocks_with_data']}/{summary['stocks_scanned']} 檔有資料｜"
        f"最長持有 {summary['max_hold_days']} 日｜成本 {summary['round_trip_cost_pct']}%/趟"
    )
    trail = summary.get("trail_exit_ma", DEFAULT_TRAIL_EXIT_MA).upper()
    half_tp_r = summary.get("half_tp_r")
    exit_text = (
        f"{half_tp_r:g}R 先賣一半（賣半前只看盤中停損），其餘收盤破 {trail} 出"
        if half_tp_r is not None
        else f"收盤破 MA5 減碼一半，破 {trail} 全出"
    )
    if summary.get("early_exit"):
        exit_text += f"；買進隔天開低 ≥ {HB_EARLY_GAP_PCT:g}% 或收黑 K 實體 ≥ {HB_EARLY_BLACK_BODY_PCT:g}% 就停損"
    min_risk = summary.get("min_risk_pct")
    print(
        f"進場：{'、'.join(summary.get('entry_kinds', TRADE_KINDS))}｜{exit_text}"
        + ("｜0050 大盤濾網" if summary.get("market_filter") else "")
        + (f"｜停損距離 ≥ {min_risk:g}%" if min_risk is not None else "")
    )
    for name, g in summary["groups"].items():
        print(_fmt_group(name, g))
    print()
    print("各年度：")
    for year, g in summary["by_year"].items():
        print("  " + _fmt_group(year, g))
    print()
    half_label = "碰到停利賣一半" if half_tp_r is not None else "曾減碼一半"
    print(f"出場原因：{summary['exit_reasons']}｜{half_label}：{summary['half_exits']} 筆")
    if summary["skipped"]:
        print(f"未進場：{summary['skipped']}（locked_limit_up = 進場B 隔日一字漲停放棄）")
    if summary["open_positions"]:
        print(f"仍持有 {len(summary['open_positions'])} 筆（不計入統計）：")
        for p in summary["open_positions"]:
            print(
                f"  {p['stock_code']} {p['entry_type']} {p['entry_date']} 買 {p['entry_price']} → "
                f"{p['last_date']} 估 {p['mark_return_pct']:+.2f}%"
                + ("（已減碼一半）" if p["half_exited"] else "")
            )
    print()
    print(f"明細：{summary.get('trades_path', TRADES_PATH)}")
    print(f"摘要：{summary.get('summary_path', SUMMARY_PATH)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="高檔收斂洗盤歷史回測")
    parser.add_argument("--refresh", action="store_true", help="忽略 24 小時快取，強制重跑")
    parser.add_argument("--limit", type=int, default=None, help="限制回測檔數（測試用）")
    parser.add_argument("--years", type=int, default=3, help="回測年數（未指定 --from 時使用）")
    parser.add_argument("--from", dest="from_date", type=date.fromisoformat, default=None, metavar="YYYY-MM-DD")
    parser.add_argument("--to", dest="to_date", type=date.fromisoformat, default=None, metavar="YYYY-MM-DD")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-hold", type=int, default=MAX_HOLD_DAYS, help="最長持有交易日")
    parser.add_argument("--codes", type=str, default=None, help="只回測指定股號，逗號分隔")
    parser.add_argument("--theme-only", action="store_true", help="只回測資安/PQC 題材清單")
    parser.add_argument("--with-revenue", action="store_true", help="補上當時已公布的月營收年增並分組統計")
    parser.add_argument(
        "--entry-kinds",
        type=str,
        default=None,
        help=f"只交易指定進場類型，逗號分隔（{','.join(TRADE_KINDS)}）；例：--entry-kinds A+B",
    )
    parser.add_argument(
        "--trail-ma",
        choices=TRAIL_EXIT_MAS,
        default=DEFAULT_TRAIL_EXIT_MA,
        help="收盤跌破哪條均線全部出清（預設 ma10）",
    )
    parser.add_argument(
        "--market-filter",
        action="store_true",
        help="0050 大盤濾網：訊號日 0050 收盤 > MA20 且 MA20 > MA60 才進場",
    )
    parser.add_argument(
        "--min-risk",
        type=float,
        default=None,
        metavar="PCT",
        help="只做訊號日收盤離停損價 ≥ PCT%% 的交易；例：--min-risk 8",
    )
    parser.add_argument(
        "--half-tp",
        type=float,
        default=None,
        metavar="R",
        help="出場改為 R 倍停損距離先賣一半（賣半前只看盤中停損），其餘收盤破 --trail-ma 出；例：--half-tp 1.5",
    )
    parser.add_argument(
        "--early-exit",
        action="store_true",
        help=(
            f"買進隔天（賣半前）開低 ≥ {HB_EARLY_GAP_PCT:g}% 開盤停損、收黑 K 實體 ≥ "
            f"{HB_EARLY_BLACK_BODY_PCT:g}% 收盤停損；需搭配 --half-tp"
        ).replace("%", "%%"),
    )
    parser.add_argument(
        "--high-win",
        action="store_true",
        help=(
            f"高勝率組合：等同 --min-risk {HB_HIGH_WIN_MIN_RISK_PCT:g} --half-tp {HB_HALF_TP_R:g} --early-exit"
        ),
    )
    args = parser.parse_args()
    if args.high_win:
        args.min_risk = HB_HIGH_WIN_MIN_RISK_PCT if args.min_risk is None else args.min_risk
        args.half_tp = HB_HALF_TP_R if args.half_tp is None else args.half_tp
        args.early_exit = True
    if args.early_exit and args.half_tp is None:
        parser.error("--early-exit 需搭配 --half-tp（或用 --high-win）")
    return args


def main() -> int:
    load_dotenv()
    args = parse_args()
    codes = None
    if args.codes:
        codes = [c.strip() for c in args.codes.split(",") if c.strip()]
    elif args.theme_only:
        codes = sorted(CYBER_PQC_UNIVERSE)

    entry_kinds = None
    if args.entry_kinds:
        entry_kinds = [k.strip().upper() for k in args.entry_kinds.split(",") if k.strip()]
        unknown = set(entry_kinds) - set(TRADE_KINDS)
        if unknown:
            print(f"未知的進場類型：{sorted(unknown)}，可用 {TRADE_KINDS}")
            return 2

    full_run = not (
        codes
        or args.limit
        or args.from_date
        or args.to_date
        or args.with_revenue
        or entry_kinds
        or args.trail_ma != DEFAULT_TRAIL_EXIT_MA
        or args.market_filter
        or args.min_risk is not None
        or args.half_tp is not None
        or args.early_exit
    )
    cached = load_cached_summary() if full_run and not args.refresh else None
    if cached is not None:
        print("（使用 24 小時內的快取，--refresh 可重跑）")
        print_summary(cached)
        return 0

    summary = run_high_base_backtest(
        max_workers=args.workers,
        stock_limit=args.limit,
        codes=codes,
        history_years=args.years,
        start_date=args.from_date,
        end_date=args.to_date,
        max_hold_days=args.max_hold,
        with_revenue=args.with_revenue,
        entry_kinds=entry_kinds,
        trail_exit_ma=args.trail_ma,
        market_filter=args.market_filter,
        min_risk_pct=args.min_risk,
        half_tp_r=args.half_tp,
        early_exit=args.early_exit,
    )
    print_summary(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
