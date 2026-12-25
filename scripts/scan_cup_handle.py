#!/usr/bin/env python3
"""長期杯柄突破（前瞻觀察版）每日掃描：列出今日訊號與觀察名單。

用法：
  python scripts/scan_cup_handle.py                  # 今天（收盤後跑）
  python scripts/scan_cup_handle.py --date 2023-11-06
輸出：終端表格 + output/cup_handle/cup_handle_<日期>.csv
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from datetime import date
from pathlib import Path

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.stock_list import get_stock_list  # noqa: E402
from src.screener.cup_handle import MAX_HOLD, TAKE_PROFIT, latest_hits, scan_cup_handle  # noqa: E402

logging.basicConfig(level=logging.WARNING, format="%(asctime)s [%(levelname)s] %(message)s")


def main() -> None:
    ap = argparse.ArgumentParser(description="長期杯柄突破每日掃描")
    ap.add_argument("--date", type=date.fromisoformat, default=None, help="以該日收盤為準（預設今天）")
    ap.add_argument("--limit", type=int, default=None, help="只掃前 N 檔（測試用）")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--output-dir", default="output/cup_handle")
    a = ap.parse_args()

    run = scan_cup_handle(max_workers=a.workers, stock_limit=a.limit, end_date=a.date)
    names = get_stock_list()
    all_rows = [h for hs in run.results for h in hs]
    hits = latest_hits(run)
    as_of = (a.date or run.scan_date).isoformat()
    if not run.is_trading_day:
        print(f"注意：{as_of} 不是交易日，結果是最近一個交易日的狀態。")
    if len(all_rows) > len(hits):
        print(f"略過 {len(all_rows) - len(hits)} 檔資料不是最新交易日的股票")
    if not hits:
        print(f"{as_of}：沒有訊號，也沒有觀察名單（掃描 {run.total_codes} 檔）")
        return
    df = pd.DataFrame([h.to_dict() for h in hits])
    df.insert(1, "name", df["code"].map(names).fillna(""))
    Path(a.output_dir).mkdir(parents=True, exist_ok=True)
    out = Path(a.output_dir) / f"cup_handle_{df['as_of'].max()}.csv"
    df.sort_values(["kind", "code"]).to_csv(out, index=False)

    sig = df[df["kind"] == "signal"].sort_values("risk_pct")
    setup = df[df["kind"] == "setup"].assign(gap=lambda x: (x.trigger / x.close - 1) * 100).sort_values("gap")
    print(f"\n=== 長期杯柄突破｜{df['as_of'].max()} 收盤（掃描 {run.total_codes} 檔）===")
    print(f"\n【今日訊號】{len(sig)} 檔：明天開盤買（開盤鎖漲停或 ≤ 停損不買），停損＝杯柄低點，"
          f"+{TAKE_PROFIT:.0%} 停利，最多 {MAX_HOLD} 個交易日")
    if not sig.empty:
        print(pd.DataFrame({
            "代號": sig["code"], "名稱": sig["name"], "收盤": sig["close"], "停損": sig["handle_low"],
            "風險%(以收盤估)": sig["risk_pct"], "右杯緣": sig["rim_right"], "左杯緣日": sig["l_date"],
            "右杯緣日": sig["r_date"], "杯深%": sig["cup_depth_pct"], "杯柄深%": sig["handle_depth_pct"],
            "量(張)": sig["volume_lots"], "底部": sig["base_quiet"], "日波動%": sig["base_vol_pct"],
        }).to_string(index=False))
    print(f"\n【觀察名單】{len(setup)} 檔：收盤 > 觸發價、且 ≤ 右杯緣、量 ≥ 500 張即成訊號")
    if not setup.empty:
        print(pd.DataFrame({
            "代號": setup["code"], "名稱": setup["name"], "收盤": setup["close"], "觸發價(收盤>)": setup["trigger"],
            "距觸發%": setup["gap"].round(1), "右杯緣": setup["rim_right"], "杯柄低": setup["handle_low"],
            "今日量(張)": setup["volume_lots"], "底部": setup["base_quiet"], "日波動%": setup["base_vol_pct"],
        }).to_string(index=False))
    print("\n底部安靜程度：左杯緣以來每日漲跌幅標準差，≤ 1.65% 安靜、> 2.12% 震盪。未驗證，只做紀錄。")
    print(f"已存檔：{out}")


if __name__ == "__main__":
    main()
