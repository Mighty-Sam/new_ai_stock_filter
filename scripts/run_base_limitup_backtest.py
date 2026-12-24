"""底部盤整 → 漲停突破 回測（全市場事件研究）。

  底部：突破日 X 前 BASE_DAYS 根的 最高/最低-1 ≤ BASE_MAX_RANGE%
  X 日：收盤 > 底部最高（前一日收盤 ≤ 底部最高）；前 20 日均量 ≥ MIN_AVG_VOL 股
  漲停：X 日 收盤/前收-1 ≥ 6.5%（2015-06-01 前，漲跌幅 7%）或 ≥ 9.5%（之後，10%），且收盤 ≥ 最高×0.999
  --triple：另要求底部三個底（同 run_base_retest_backtest.py）
  進場 --entry next：X+1 開盤買（開盤鎖漲停跳過）
       --entry half：X 後 HALF_WAIT 根內，掛單買在 X 實體一半 (開+收)/2；開盤已低於則以開盤價成交；
                     開盤 ≤ 停損則放棄；等不到不買
  停損：X 日最低（--stop low，預設）或 X 實體一半 (開+收)/2（--stop mid，只配 --entry next；開盤已 ≤ 一半則不買）；
        盤中觸及即出，跳空低開以開盤價出；進場當天觸及也算停損
  出場：持有 hold 根（含進場日）收盤出
對照組 --control nonlimit：X 日非漲停的底部突破，X+1 開盤買，停損 X 日最低。
只在 [start, end] 內進場。統計扣 0.585% 來回成本。
"""

from __future__ import annotations

import argparse
import glob
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

COST = 0.585
MIN_AVG_VOL = 500_000
BASE_DAYS = 60
BASE_MAX_RANGE = 35.0
BOTTOM_TOL = 0.05
BOTTOM_GAP = 10
HALF_WAIT = 10
LIMIT_CHANGE_DATE = pd.Timestamp("2015-06-01")


def _load(path: str) -> pd.DataFrame | None:
    try:
        df = pd.read_parquet(path)
    except Exception:
        return None
    df = df[["open", "high", "low", "close", "volume"]].dropna()
    df = df[(df["close"] > 0) & (df["volume"] > 0)]
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df if len(df) > BASE_DAYS + 40 else None


def _bottom_clusters(lows: np.ndarray, base_lo: float) -> int:
    hits = np.flatnonzero(lows <= base_lo * (1 + BOTTOM_TOL))
    if len(hits) == 0:
        return 0
    return 1 + int((np.diff(hits) >= BOTTOM_GAP).sum())


def _simulate(o, h, l, c, e, entry, stop, hold):
    n = len(c)
    if entry <= stop or e + hold - 1 > n - 1:
        return None
    last = e + hold - 1
    for k in range(e, last + 1):
        if k > e and o[k] <= stop:
            return (o[k] / entry - 1) * 100, k, "stop_gap"
        if l[k] <= stop:
            return (stop / entry - 1) * 100, k, "stop"
    return (c[last] / entry - 1) * 100, last, "time"


def scan_stock(args):
    path, start, end, holds, entry_mode, triple, control, stop_mode = args
    df = _load(path)
    if df is None:
        return [], 0
    code = Path(path).stem
    o, h, l, c, v = (df[k].to_numpy(float) for k in ["open", "high", "low", "close", "volume"])
    idx = df.index
    n = len(c)
    lim = np.where(idx < LIMIT_CHANGE_DATE, 6.5, 9.5)
    prior_av = pd.Series(v).shift(1).rolling(20).mean().to_numpy()
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)

    def is_limit(i):
        return c[i] >= c[i - 1] * (1 + lim[i] / 100) and c[i] >= h[i] * 0.999

    def locked_up(i):
        return o[i] >= c[i - 1] * (1 + lim[i] / 100) and o[i] >= h[i] * 0.999

    events = []  # (X, entry index, entry price, stop)
    signals = 0
    for X in range(BASE_DAYS + 1, n - 2):
        base_hi, base_lo = h[X - BASE_DAYS : X].max(), l[X - BASE_DAYS : X].min()
        if not (c[X] > base_hi and c[X - 1] <= base_hi):
            continue
        if not ((base_hi / base_lo - 1) * 100 <= BASE_MAX_RANGE and prior_av[X] >= MIN_AVG_VOL):
            continue
        if triple and _bottom_clusters(l[X - BASE_DAYS : X], base_lo) < 3:
            continue
        limit = is_limit(X)
        if (control == "nonlimit") == limit:
            continue
        if not (start_ts <= idx[min(X + 1, n - 1)] <= end_ts):
            continue
        signals += 1
        stop = (o[X] + c[X]) / 2 if stop_mode == "mid" else l[X]
        if entry_mode == "next" or control:
            e = X + 1
            if locked_up(e):
                continue
            events.append((X, e, o[e], stop))
        else:
            mid = (o[X] + c[X]) / 2
            for j in range(X + 1, min(X + HALF_WAIT, n - 1) + 1):
                if o[j] <= stop:
                    break
                if l[j] <= mid:
                    events.append((X, j, min(o[j], mid), stop))
                    break

    out = []
    for hold in holds:
        busy = -1
        for X, e, entry, stop in events:
            if e <= busy:
                continue
            res = _simulate(o, h, l, c, e, entry, stop, hold)
            if res is None:
                continue
            gross, x, why = res
            busy = x
            out.append({
                "code": code, "hold": hold, "x_date": idx[X].date().isoformat(),
                "entry_date": idx[e].date().isoformat(), "exit_date": idx[x].date().isoformat(),
                "wait": e - X, "entry": round(entry, 2), "stop": round(stop, 2),
                "risk_pct": round((1 - stop / entry) * 100, 2), "gross_pct": round(gross, 3),
                "net_pct": round(gross - COST, 3), "exit": why, "days": x - e + 1,
            })
    return out, signals


def summarize(t: pd.DataFrame) -> dict:
    if t.empty:
        return {"n": 0}
    r = t["net_pct"]
    losses = -r[r <= 0].sum()
    srt = r.sort_values(ascending=False)
    pf = lambda s: round(s[s > 0].sum() / -s[s <= 0].sum(), 2) if (s <= 0).any() else None
    s = {
        "n": int(len(t)), "win_rate": round((r > 0).mean() * 100, 1), "avg_net": round(r.mean(), 2),
        "median_net": round(r.median(), 2), "pf_net": round(r[r > 0].sum() / losses, 2) if losses > 0 else None,
        "pf_ex_top5": pf(srt.iloc[5:]), "avg_days": round(t["days"].mean(), 1),
        "avg_risk_pct": round(t["risk_pct"].mean(), 1),
        "stop_rate": round(t["exit"].str.startswith("stop").mean() * 100, 1),
    }
    yr = t.assign(y=t["entry_date"].str[:4]).groupby("y")["net_pct"]
    s["by_year"] = {y: {"n": int(g.size), "pf": pf(g)} for y, g in yr}
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--holds", default="5,10,20")
    ap.add_argument("--entry", choices=["next", "half"], default="next")
    ap.add_argument("--triple", action="store_true")
    ap.add_argument("--control", choices=["nonlimit"], default=None)
    ap.add_argument("--prices-dir", default="data/cache/prices")
    ap.add_argument("--stop", choices=["low", "mid"], default="low")
    a = ap.parse_args()
    holds = [int(x) for x in a.holds.split(",")]
    paths = sorted(p for p in glob.glob(f"{a.prices_dir}/*.parquet") if Path(p).stem != "0050")
    if a.stop == "mid" and (a.entry != "next" or a.control):
        ap.error("--stop mid 只配 --entry next")
    jobs = [(p, a.start, a.end, holds, a.entry, a.triple, a.control, a.stop) for p in paths]
    rows, signals = [], 0
    with ProcessPoolExecutor() as ex:
        for r, s in ex.map(scan_stock, jobs, chunksize=20):
            rows.extend(r)
            signals += s
    t = pd.DataFrame(rows)
    name = f"control_{a.control}" if a.control else f"entry_{a.entry}"
    if a.stop == "mid":
        name += "_stopmid"
    if a.triple:
        name += "_triple"
    period = f"{a.start.replace('-', '')}_{a.end.replace('-', '')}"
    if not t.empty:
        t.to_csv(f"data/base_limitup_backtest_trades_{name}_{period}.csv", index=False)
    summary = {"signals": signals}
    summary.update({f"hold{h}": summarize(t[t["hold"] == h] if not t.empty else t) for h in holds})
    Path(f"data/base_limitup_backtest_summary_{name}_{period}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
