#!/usr/bin/env python3
"""量增價平吃貨：歷史回測 / 今日掃描 CLI。

  python scripts/run_accumulation_backtest.py                 # 近 5 年全市場回測
  python scripts/run_accumulation_backtest.py --codes 4198    # 只回測指定個股
  python scripts/run_accumulation_backtest.py --ma60-filter --breakout   # 規則變體
  python scripts/run_accumulation_backtest.py --compare       # 4 種規則組合一次比較
  python scripts/run_accumulation_backtest.py --control       # 突破進場 vs 不要求吃貨的對照組
  python scripts/run_accumulation_backtest.py --entry-filters # 突破進場 ± 不追高 / 不追爆量，含對照組
  python scripts/run_accumulation_backtest.py --breakout --half-tp 1.5   # 1.5R 先賣一半出場（推播採用）
  python scripts/run_accumulation_backtest.py --compare-exit  # 突破進場：原本出場 vs 1.5R 先賣一半
  python scripts/run_accumulation_backtest.py --scan          # 掃描今日符合的個股
"""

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

from src.backtest.accumulation_backtest import (  # noqa: E402
    COMPARE_CONFIGS,
    CONTROL_CONFIGS,
    ENTRY_FILTER_CONFIGS,
    HALF_TP_CONFIGS,
    HISTORY_YEARS,
    AccConfig,
    MFE_THRESHOLDS,
    SUMMARY_PATH,
    TRADES_PATH,
    run_accumulation_backtest,
)
from src.backtest.accumulation_simulator import FORWARD_HORIZONS, MAX_HOLD_DAYS  # noqa: E402
from src.data.stock_list import get_stock_list  # noqa: E402
from src.data.stock_metadata import get_stock_metadata  # noqa: E402
from src.notify.telegram_client import TelegramClient  # noqa: E402
from src.screener.accumulation import ACC_HALF_TP_MAX_HOLD_DAYS, scan_accumulation  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def _fmt(value, suffix: str = "%") -> str:
    if value is None:
        return "-"
    return f"{value:+.2f}{suffix}" if suffix == "%" else f"{value}{suffix}"


def format_group(name: str, s: dict) -> str:
    if not s.get("n"):
        return f"{name}：無交易"
    fwd = " ".join(
        f"{h}日 {_fmt(s.get(f'fwd{h}_avg_pct'))}/{s.get(f'fwd{h}_win_rate', '-')}%" for h in FORWARD_HORIZONS
    )
    mfe = " ".join(f"≥{t}% {s.get(f'mfe40_ge_{t}_rate', '-')}%" for t in MFE_THRESHOLDS)
    return (
        f"{name}（n={s['n']}）\n"
        f"    出場規則：勝率 {s['win_rate']}% | 均報酬 {_fmt(s['avg_return_pct'])}"
        f"（扣成本 {_fmt(s['avg_return_net_pct'])}）| 中位數 {_fmt(s['median_return_pct'])}"
        f" | 均賺 {_fmt(s['avg_win_pct'])} / 均賠 {_fmt(s['avg_loss_pct'])}"
        f" | PF {s['profit_factor']} | 均持有 {s['avg_hold_days']} 日 | 贏0050 {s['beat_0050_rate']}%\n"
        f"    固定天期 均報酬/勝率：{fwd}\n"
        f"    40 日內最大漲幅：{mfe}"
    )


def print_summary(summary: dict) -> None:
    print()
    print(f"=== 量增價平吃貨 歷史回測：{summary['config']['label']} ===")
    print(
        f"期間 {summary['window'][0]} ~ {summary['window'][1]}，"
        f"{summary['stocks_with_data']}/{summary['stocks_scanned']} 檔有資料，"
        f"最長持有 {summary['max_hold_days']} 日"
    )
    b = summary["baseline"]
    if b.get("stock_days"):
        mfe = " ".join(f"≥{t}% {b.get(f'mfe40_ge_{t}_rate')}%" for t in MFE_THRESHOLDS)
        print(
            f"基準（所有均量 ≥ 200 張的股票日，n={b['stock_days']:,}）："
            f"20日 {_fmt(b.get('fwd20_avg_pct'))}/{b.get('fwd20_win_rate')}% | 40 日內最大漲幅 {mfe}"
        )
    print()
    for name, s in summary["groups"].items():
        print(format_group(name, s))
    print()
    print("--- 逐年 ---")
    for year, s in summary["by_year"].items():
        print(format_group(year, s))
    print()
    print(f"出場原因：{summary['exit_reasons']}")
    print(f"略過：{summary['skipped']}")
    if summary["open_positions"]:
        print(f"仍持有 {len(summary['open_positions'])} 筆：")
        for p in summary["open_positions"]:
            print(f"  {p['stock_code']} 訊號 {p['signal_date']} 買 {p['entry_price']:g} → 目前 {_fmt(p['mark_return_pct'])}")
    print()
    print(f"明細：{summary.get('trades_path', TRADES_PATH)}")
    print(f"摘要：{summary.get('summary_path', SUMMARY_PATH)}")


COMPARE_COLS = (
    ("n", "筆數", "{}"),
    ("win_rate", "勝率", "{}%"),
    ("avg_return_net_pct", "扣成本均報酬", "{:+.2f}%"),
    ("median_return_pct", "中位數", "{:+.2f}%"),
    ("profit_factor", "PF", "{}"),
    ("fwd20_avg_pct", "20日均報酬", "{:+.2f}%"),
    ("mfe40_ge_30_rate", "40日內≥30%", "{}%"),
)


def print_comparison(summaries: dict) -> None:
    print()
    print("=== 規則組合比較（全部已出場交易）===")
    print("組合".ljust(26) + "".join(title.rjust(12) for _, title, _ in COMPARE_COLS))
    for config, summary in summaries.items():
        s = summary["groups"]["全部（已出場）"]
        cells = [
            (fmt.format(s[key]) if s.get(key) is not None else "-") if s.get("n") else "-"
            for key, _, fmt in COMPARE_COLS
        ]
        width = max(26, len(config.label) + 2)
        print(config.label.ljust(width - sum(1 for ch in config.label if ord(ch) > 127)) + "".join(c.rjust(12) for c in cells))
    print()
    print("各年扣成本均報酬（筆數）：")
    for config, summary in summaries.items():
        years = " ".join(
            f"{y}:{s['avg_return_net_pct']:+.1f}%({s['n']})" for y, s in summary["by_year"].items() if s.get("n")
        )
        print(f"  {config.label}：{years}")


def run_scan(args: argparse.Namespace) -> int:
    """印出與 Telegram 推播相同的摘要（不推播）。"""
    output = scan_accumulation(max_workers=args.workers, stock_limit=args.limit, trading_day=True)
    print()
    print(
        TelegramClient().format_accumulation_summary(
            output.breakouts,
            output.watching,
            get_stock_list(),
            output.scan_date.isoformat(),
            metadata=get_stock_metadata(),
            stale_count=output.stale_count,
        )
    )
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="量增價平吃貨 回測 / 掃描")
    parser.add_argument("--scan", action="store_true", help="掃描今日符合的個股（不跑回測）")
    parser.add_argument("--limit", type=int, default=None, help="限制檔數（測試用）")
    parser.add_argument("--codes", type=str, default=None, help="只回測指定代號，逗號分隔")
    parser.add_argument("--workers", type=int, default=8, help="平行執行緒數")
    parser.add_argument("--years", type=int, default=HISTORY_YEARS, help="回測年數")
    parser.add_argument("--from", dest="from_date", type=date.fromisoformat, default=None, help="起始日 YYYY-MM-DD")
    parser.add_argument("--to", dest="to_date", type=date.fromisoformat, default=None, help="結束日 YYYY-MM-DD")
    parser.add_argument(
        "--max-hold",
        type=int,
        default=None,
        help=f"最長持有交易日（預設 {MAX_HOLD_DAYS}；--half-tp 預設 {ACC_HALF_TP_MAX_HOLD_DAYS}）",
    )
    parser.add_argument(
        "--half-tp",
        type=float,
        default=None,
        metavar="R",
        help="出場改成盤中停損＋碰 R 倍風險先賣一半、剩下收盤破 MA10 出（推播用 1.5）",
    )
    parser.add_argument("--compare-exit", action="store_true", help="突破進場：原本出場 vs 1.5R 先賣一半")
    parser.add_argument("--ma60-filter", action="store_true", help="只做 MA60 不往下的訊號")
    parser.add_argument("--breakout", action="store_true", help="等收盤突破箱頂且放量才進場")
    parser.add_argument("--compare", action="store_true", help="一次跑 4 種規則組合並比較")
    parser.add_argument("--control", action="store_true", help="突破進場 vs 任何窄幅箱型突破（不要求吃貨）對照組")
    parser.add_argument(
        "--entry-filters", action="store_true", help="突破進場 ± 不追高（開盤 > 箱頂 8%）/ 不追爆量（> 4×），含對照組"
    )
    return parser.parse_args()


def main() -> int:
    load_dotenv()
    args = parse_args()
    if args.scan:
        return run_scan(args)
    if args.compare_exit:
        configs = HALF_TP_CONFIGS
    elif args.entry_filters:
        configs = ENTRY_FILTER_CONFIGS
    elif args.control:
        configs = CONTROL_CONFIGS
    elif args.compare:
        configs = COMPARE_CONFIGS
    else:
        hold = (args.max_hold or ACC_HALF_TP_MAX_HOLD_DAYS) if args.half_tp is not None else None
        configs = (
            AccConfig(args.ma60_filter, args.breakout, half_tp_r=args.half_tp, max_hold_days=hold),
        )
    summaries = run_accumulation_backtest(
        max_workers=args.workers,
        stock_limit=args.limit,
        codes=args.codes.split(",") if args.codes else None,
        history_years=args.years,
        start_date=args.from_date,
        end_date=args.to_date,
        max_hold_days=args.max_hold or MAX_HOLD_DAYS,
        configs=configs,
    )
    for summary in summaries.values():
        print_summary(summary)
    if len(summaries) > 1:
        print_comparison(summaries)
    return 0


if __name__ == "__main__":
    sys.exit(main())
