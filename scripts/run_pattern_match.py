#!/usr/bin/env python3
"""型態相似度比對（以圖搜圖）：樣板管理 / 回測 / 今日掃描。

  python scripts/run_pattern_match.py --add 4722 2025-08-08 --note 國精化   # 新增樣板（截止日＝起漲前一天）
  python scripts/run_pattern_match.py --list                                 # 列出樣板
  python scripts/run_pattern_match.py --remove 4722@2025-08-08               # 移除樣板
  python scripts/run_pattern_match.py --disable 6175@2026-04-07              # 停用（不進每日推播，仍可回測）
  python scripts/run_pattern_match.py --enable 6175@2026-04-07               # 啟用
  python scripts/run_pattern_match.py --backtest                             # 近 5 年全市場回測
  python scripts/run_pattern_match.py --backtest --from 2021-01-01 --to 2023-12-21 --cache-only
  python scripts/run_pattern_match.py --scan                                 # 印出今日推播內容（不推播）
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.backtest.accumulation_backtest import load_history  # noqa: E402
from src.backtest.pattern_match_backtest import (  # noqa: E402
    FORWARD_HORIZONS,
    HISTORY_YEARS,
    MFE_THRESHOLDS,
    run_pattern_backtest,
)
from src.data.price_fetcher import _load_price_cache  # noqa: E402
from src.data.stock_list import get_stock_list  # noqa: E402
from src.data.stock_metadata import get_stock_metadata  # noqa: E402
from src.notify.telegram_client import TelegramClient  # noqa: E402
from src.screener.pattern_match import (  # noqa: E402
    PM_MIN_SCORE,
    PM_TEMPLATES_PATH,
    PM_WINDOW,
    PatternTemplate,
    build_template,
    load_templates,
    save_templates,
    scan_pattern_match,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def _fmt(v, suffix: str = "%") -> str:
    if v is None:
        return "-"
    return f"{v:+.2f}{suffix}" if suffix == "%" else f"{v}{suffix}"


def format_stats(name: str, s: dict) -> str:
    if not s.get("n"):
        return f"{name}：無命中"
    fwd = " | ".join(
        f"{h}日 均 {_fmt(s.get(f'fwd{h}_avg_pct'))} 中位 {_fmt(s.get(f'fwd{h}_median_pct'))} 勝率 {s.get(f'fwd{h}_win_rate', '-')}%"
        for h in FORWARD_HORIZONS
    )
    mfe = " ".join(f"≥{t}% {s.get(f'mfe40_ge_{t}_rate', '-')}%" for t in MFE_THRESHOLDS)
    return f"{name}（n={s['n']}）\n    {fwd}\n    40 日內最大漲幅 {mfe}"


def print_backtest(summary: dict) -> None:
    print()
    print(f"=== 型態相似度比對 回測：{summary['window'][0]} ~ {summary['window'][1]} ===")
    print(
        f"{summary['stocks_with_data']}/{summary['stocks_scanned']} 檔有資料｜窗口 {summary['pattern_window']} 根｜"
        f"門檻 {summary['threshold']:g} 分｜命中後 {summary['cooldown_days']} 根不重複計"
        + ("｜只用價格快取" if summary.get("cache_only") else "")
    )
    b = summary["baseline"]
    if b.get("stock_days"):
        mfe = " ".join(f"≥{t}% {b.get(f'mfe40_ge_{t}_rate')}%" for t in MFE_THRESHOLDS)
        print(
            f"基準（同流動性所有股票日 n={b['stock_days']:,}）：20日 均 {_fmt(b.get('fwd20_avg_pct'))} "
            f"勝率 {b.get('fwd20_win_rate')}%｜40日 均 {_fmt(b.get('fwd40_avg_pct'))} 勝率 {b.get('fwd40_win_rate')}%"
            f"｜40 日內最大漲幅 {mfe}"
        )
    for tid, res in summary["by_template"].items():
        print()
        print(format_stats(f"【{tid}】門檻命中", res["all"]))
        years = " ".join(
            f"{y}:{_fmt(s.get('fwd20_avg_pct'))}({s['n']})" for y, s in res["by_year"].items() if s.get("n")
        )
        if years:
            print(f"    各年 20 日均報酬（筆數）：{years}")
        print(f"    分數分層（≥ {summary['bucket_floor']:g} 分起算）：")
        for label, s in res["buckets"].items():
            print("      " + format_stats(label, s).replace("\n", "\n      "))
    print()
    print(f"摘要：{summary['summary_path']}")
    print(f"明細：{summary['hits_path']}")


def _load_for_write() -> Optional[List[PatternTemplate]]:
    """會覆寫樣板檔的指令用嚴格模式讀，讀不完整就不寫，避免把其他樣板蓋掉。"""
    try:
        return load_templates(strict=True)
    except ValueError as exc:
        print(f"{exc}\n請先修好 {PM_TEMPLATES_PATH}（或用 git 還原）再執行，這次沒有寫入任何變更")
        return None


def cmd_add(args: argparse.Namespace) -> int:
    code, end = args.add[0], date.fromisoformat(args.add[1])
    templates = _load_for_write()
    if templates is None:
        return 1
    start = end - timedelta(days=int(PM_WINDOW * 3.5))
    df = _load_price_cache(code) if args.cache_only else load_history(code, start)
    if df is None or df.empty:
        print(f"抓不到 {code} 的價格資料")
        return 1
    t = build_template(code, df, end, note=args.note or get_stock_list().get(code, ""))
    t.enabled = not args.disabled
    templates = [x for x in templates if x.id != t.id] + [t]
    save_templates(templates)
    sc = t.features.scalars
    print(
        f"已加入樣板 {t.id}（{t.note}）：窗口 {PM_WINDOW} 根，振幅 {sc[0] * 100:.1f}%、"
        f"距窗口高點 {sc[1] * 100:+.1f}%、MA60 20 日斜率 {sc[2] * 100:+.1f}%｜共 {len(templates)} 個樣板"
        + ("（已停用，回測有效後再 --enable）" if not t.enabled else "")
    )
    if t.end_date != end:
        print(f"注意：{end} 不是交易日，改用之前最近的交易日 {t.end_date}")
    return 0


def cmd_list() -> int:
    templates = load_templates()
    if not templates:
        print(f"沒有樣板（{PM_TEMPLATES_PATH}）")
        return 0
    for t in templates:
        sc = t.features.scalars
        status = "啟用" if t.enabled else "停用"
        print(
            f"[{status}] {t.id:18s} {t.note:8s} 振幅 {sc[0] * 100:5.1f}% 距高點 {sc[1] * 100:+6.1f}%"
            f" MA60 斜率 {sc[2] * 100:+5.1f}%"
        )
    return 0


def cmd_remove(tid: str) -> int:
    templates = _load_for_write()
    if templates is None:
        return 1
    kept = [t for t in templates if t.id != tid]
    if len(kept) == len(templates):
        print(f"找不到樣板 {tid}")
        return 1
    save_templates(kept)
    print(f"已移除 {tid}，剩 {len(kept)} 個樣板")
    return 0


def cmd_set_enabled(tid: str, enabled: bool) -> int:
    templates = _load_for_write()
    if templates is None:
        return 1
    found = False
    for t in templates:
        if t.id == tid:
            t.enabled, found = enabled, True
    if not found:
        print(f"找不到樣板 {tid}")
        return 1
    save_templates(templates)
    print(f"{tid} 已{'啟用' if enabled else '停用'}（每日推播{'會' if enabled else '不會'}用這個樣板）")
    return 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="型態相似度比對（以圖搜圖）")
    p.add_argument("--add", nargs=2, metavar=("CODE", "DATE"), help="新增樣板：股號 截止日（YYYY-MM-DD，建議用起漲前一天）")
    p.add_argument("--note", type=str, default=None, help="樣板備註（預設為股票名稱）")
    p.add_argument("--remove", type=str, default=None, metavar="ID", help="移除樣板（ID 格式：股號@日期）")
    p.add_argument("--disabled", action="store_true", help="搭配 --add：先停用，回測有效再 --enable")
    p.add_argument("--enable", type=str, default=None, metavar="ID", help="啟用樣板（進每日推播）")
    p.add_argument("--disable", type=str, default=None, metavar="ID", help="停用樣板（不進每日推播，仍可回測）")
    p.add_argument("--list", action="store_true", help="列出樣板")
    p.add_argument("--scan", action="store_true", help="掃描今日並印出推播內容（不推播）")
    p.add_argument("--backtest", action="store_true", help="全市場回測")
    p.add_argument("--template", type=str, default=None, metavar="ID", help="只回測指定樣板")
    p.add_argument("--from", dest="from_date", type=date.fromisoformat, default=None)
    p.add_argument("--to", dest="to_date", type=date.fromisoformat, default=None)
    p.add_argument("--years", type=int, default=HISTORY_YEARS)
    p.add_argument("--min-score", type=float, default=PM_MIN_SCORE, help=f"命中門檻（預設 {PM_MIN_SCORE:g}）")
    p.add_argument("--codes", type=str, default=None, help="只回測指定股號，逗號分隔")
    p.add_argument("--limit", type=int, default=None, help="限制檔數（測試用）")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--cache-only", action="store_true", help="只用本機價格快取，不連網")
    return p.parse_args()


def main() -> int:
    load_dotenv()
    args = parse_args()
    if args.add:
        return cmd_add(args)
    if args.remove:
        return cmd_remove(args.remove)
    if args.enable:
        return cmd_set_enabled(args.enable, True)
    if args.disable:
        return cmd_set_enabled(args.disable, False)
    if args.list:
        return cmd_list()
    if args.backtest:
        templates = load_templates()
        if args.template:
            templates = [t for t in templates if t.id == args.template]
        if not templates:
            print("沒有可回測的樣板")
            return 1
        summary = run_pattern_backtest(
            templates,
            start_date=args.from_date,
            end_date=args.to_date,
            history_years=args.years,
            threshold=args.min_score,
            max_workers=args.workers,
            codes=args.codes.split(",") if args.codes else None,
            stock_limit=args.limit,
            cache_only=args.cache_only,
        )
        print_backtest(summary)
        return 0
    if args.scan:
        out = scan_pattern_match(max_workers=args.workers, stock_limit=args.limit, trading_day=True, min_score=args.min_score)
        print()
        print(
            TelegramClient().format_pattern_summary(
                out.hits,
                get_stock_list(),
                out.scan_date.isoformat(),
                out.template_count,
                candidates=out.candidates,
                metadata=get_stock_metadata(),
                stale_count=out.stale_count,
                min_score=out.min_score,
            )
        )
        return 0
    print("請指定 --add / --list / --remove / --backtest / --scan，詳見 --help")
    return 1


if __name__ == "__main__":
    sys.exit(main())
