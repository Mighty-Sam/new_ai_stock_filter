#!/usr/bin/env python3
"""三重底回踩（登記版）每日掃描：列出今日訊號與觀察名單，並標記打底量縮。

用法：
  python scripts/scan_base_retest.py                 # 今天（收盤後跑）
  python scripts/scan_base_retest.py --date 2026-05-04
輸出：終端表格 + output/base_retest/base_retest_<日期>.csv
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
from src.screener.base_retest import HOLD_DAYS, scan_base_retest  # noqa: E402

logging.basicConfig(level=logging.WARNING, format="%(asctime)s [%(levelname)s] %(message)s")


def _fmt_dry(x) -> str:
    return "—" if x is None or pd.isna(x) else ("量縮" if x else "")


def main() -> None:
    ap = argparse.ArgumentParser(description="三重底回踩每日掃描")
    ap.add_argument("--date", type=date.fromisoformat, default=None, help="以該日收盤為準（預設今天）")
    ap.add_argument("--limit", type=int, default=None, help="只掃前 N 檔（測試用）")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--output-dir", default="output/base_retest")
    a = ap.parse_args()

    run = scan_base_retest(max_workers=a.workers, stock_limit=a.limit, end_date=a.date)
    names = get_stock_list()
    rows = [h.to_dict() for hits in run.results for h in hits]
    as_of = (a.date or run.scan_date).isoformat()
    if not run.is_trading_day:
        print(f"注意：{as_of} 不是交易日，結果是最近一個交易日的狀態。")

    df = pd.DataFrame(rows)
    if df.empty:
        print(f"{as_of}：沒有訊號，也沒有觀察名單（掃描 {run.total_codes} 檔）")
        return
    df.insert(1, "name", df["code"].map(names).fillna(""))
    # 資料最後一天不是掃描日的（停牌、抓價失敗）不列入
    stale = df["as_of"] != df["as_of"].max()
    if stale.any():
        print(f"略過 {int(stale.sum())} 檔資料不是最新交易日的股票：{', '.join(df.loc[stale, 'code'])}")
        df = df[~stale]
    Path(a.output_dir).mkdir(parents=True, exist_ok=True)
    out = Path(a.output_dir) / f"base_retest_{df['as_of'].max()}.csv"
    df.sort_values(["kind", "code"]).to_csv(out, index=False)

    sig = df[df["kind"] == "signal"].sort_values("risk_pct")
    setup = df[df["kind"] == "setup"].sort_values("days_left")
    print(f"\n=== 三重底回踩｜{df['as_of'].max()} 收盤（掃描 {run.total_codes} 檔）===")
    print(f"\n【今日訊號】{len(sig)} 檔：明天開盤買（開盤鎖漲停不追），停損＝回踩低點，持有 {HOLD_DAYS} 個交易日收盤出")
    if not sig.empty:
        view = pd.DataFrame({
            "代號": sig["code"], "名稱": sig["name"], "收盤": sig["close"], "停損": sig["pull_low"],
            "風險%(以收盤估)": sig["risk_pct"], "突破日": sig["x_date"], "底部幅度%": sig["base_range"],
            "回踩%": sig["pullback_pct"], "量縮比": sig["base_vol_ratio"], "打底量縮": sig["vol_dry"].map(_fmt_dry),
        })
        print(view.to_string(index=False))
    print(f"\n【觀察名單】{len(setup)} 檔：回踩已 ≥ 8%，收盤站上「觸發價」即成為訊號；收盤跌破「作廢價」就取消")
    if not setup.empty:
        view = pd.DataFrame({
            "代號": setup["code"], "名稱": setup["name"], "收盤": setup["close"], "觸發價(收盤>)": setup["post_high"],
            "距觸發%": ((setup["post_high"] / setup["close"] - 1) * 100).round(1), "目前回踩低": setup["pull_low"],
            "作廢價": setup["floor"], "剩餘天數": setup["days_left"], "打底量縮": setup["vol_dry"].map(_fmt_dry),
        })
        print(view.to_string(index=False))
    print("\n打底量縮：底部 60 天均量 ≤ 再往前 120 天均量。尚未驗證，只做記錄，不影響是否進場。")
    print(f"已存檔：{out}")


if __name__ == "__main__":
    main()
