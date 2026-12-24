"""漲停隔日跳空收黑守漲停價 → 突破黑 K 高點 回測（全市場事件研究）。

以 2408 南亞科 2025-09-05（漲停）/ 09-08（跳空收黑）/ 09-11（突破黑 K 高點）為原型。

  L 日：漲幅 ≥ LIMIT_PCT% 且收在最高（close ≥ high × 0.999）；前 20 日均量 ≥ MIN_AVG_VOL 股
  B 日（L+1）：開 > L 收（跳空）、收 < 開（黑 K）、收 ≥ L 收（守住漲停價）
  K 日：B+1..B+CONFIRM_DAYS 內第一根 最高 ≥ B 最高；B+1..K-1 最低都 ≥ B 最低
進場：
  --entry stop（預設）：K 日以 max(K 開, B 高) 買進（突破單）；K 開盤鎖漲停跳過；
                        K 日最低若 ≤ 停損，無法得知盤中先後，一律算停損（保守）
  --entry next：K 日最低也 ≥ B 最低才成立，K+1 開盤買
停損：B 最低；持有 hold 根（含進場日）收盤出。
對照組：
  --control limitup：所有 L 日，L+1 開盤買，停損 L 最低
  --control black：L+B 成立就在 B+1 開盤買（不等突破），停損 B 最低
只在 [start, end] 內進場（以進場日為準）。統計扣 0.585% 來回成本。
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
LIMIT_PCT = 9.5
MIN_AVG_VOL = 500_000
CONFIRM_DAYS = 5


def _load(path: str) -> pd.DataFrame | None:
    try:
        df = pd.read_parquet(path)
    except Exception:
        return None
    df = df[["open", "high", "low", "close", "volume"]].dropna()
    df = df[(df["close"] > 0) & (df["volume"] > 0)]
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df if len(df) > 60 else None


def _simulate(o, h, l, c, e, entry, stop, hold):
    """e 日以 entry 買進；回傳 (毛報酬%, 出場 index, 原因)。進場日最低 ≤ 停損即算停損。"""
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
    path, start, end, holds, control, entry_mode = args
    df = _load(path)
    if df is None:
        return []
    code = Path(path).stem
    o, h, l, c, v = (df[k].to_numpy(float) for k in ["open", "high", "low", "close", "volume"])
    idx = df.index
    n = len(c)
    prior_av = pd.Series(v).shift(1).rolling(20).mean().to_numpy()
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)

    def locked_up(i):
        return o[i] >= c[i - 1] * (1 + LIMIT_PCT / 100) and o[i] >= h[i] * 0.999

    events = []  # (entry_i, entry_price, stop, info)
    for L in range(21, n - 2):
        if not (c[L] >= c[L - 1] * (1 + LIMIT_PCT / 100) and c[L] >= h[L] * 0.999):
            continue
        if not prior_av[L] >= MIN_AVG_VOL:
            continue
        if control == "limitup":
            events.append((L + 1, o[L + 1], l[L], {"l_date": idx[L].date().isoformat()}))
            continue
        B = L + 1
        if not (o[B] > c[L] and c[B] < o[B] and c[B] >= c[L]):
            continue
        info = {"l_date": idx[L].date().isoformat(), "b_date": idx[B].date().isoformat(),
                "b_gap_pct": round((o[B] / c[L] - 1) * 100, 2), "b_body_pct": round((o[B] - c[B]) / c[L] * 100, 2)}
        if control == "black":
            if B + 1 < n:
                events.append((B + 1, o[B + 1], l[B], info))
            continue
        K = None
        for k in range(B + 1, min(B + CONFIRM_DAYS, n - 1) + 1):
            if h[k] >= h[B]:
                K = k
                break
            if l[k] < l[B]:
                break
        if K is None:
            continue
        info["k_days"] = K - B
        if entry_mode == "stop":
            if locked_up(K):
                continue
            events.append((K, max(o[K], h[B]), l[B], info))
        else:
            if l[K] < l[B] or K + 1 >= n:
                continue
            events.append((K + 1, o[K + 1], l[B], info))

    out = []
    for hold in holds:
        busy = -1
        for e, entry, stop, info in events:
            if e <= busy or not (start_ts <= idx[e] <= end_ts):
                continue
            if entry_mode == "next" or control:
                if e >= 1 and locked_up(e):
                    continue
            res = _simulate(o, h, l, c, e, entry, stop, hold)
            if res is None:
                continue
            gross, x, why = res
            busy = x
            out.append({
                "code": code, "hold": hold, "entry_date": idx[e].date().isoformat(),
                "exit_date": idx[x].date().isoformat(), "entry": round(entry, 2), "stop": round(stop, 2),
                "risk_pct": round((1 - stop / entry) * 100, 2), "gross_pct": round(gross, 3),
                "net_pct": round(gross - COST, 3), "exit": why, "days": x - e + 1, **info,
            })
    return out


def summarize(t: pd.DataFrame) -> dict:
    if t.empty:
        return {"n": 0}
    r = t["net_pct"]
    losses = -r[r <= 0].sum()
    top10 = r.sort_values(ascending=False).head(10).sum()
    s = {
        "n": int(len(t)), "win_rate": round((r > 0).mean() * 100, 1), "avg_net": round(r.mean(), 2),
        "median_net": round(r.median(), 2), "pf_net": round(r[r > 0].sum() / losses, 2) if losses > 0 else None,
        "avg_days": round(t["days"].mean(), 1), "avg_risk_pct": round(t["risk_pct"].mean(), 1),
        "stop_rate": round(t["exit"].str.startswith("stop").mean() * 100, 1),
        "top10_share_of_profit": round(top10 / r.sum() * 100, 0) if r.sum() > 0 else None,
    }
    yr = t.assign(y=t["entry_date"].str[:4]).groupby("y")["net_pct"]
    s["by_year"] = {y: {"n": int(g.size), "avg": round(g.mean(), 2),
                        "pf": round(g[g > 0].sum() / -g[g <= 0].sum(), 2) if (g <= 0).any() else None}
                    for y, g in yr}
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--holds", default="5,10,20")
    ap.add_argument("--entry", choices=["stop", "next"], default="stop")
    ap.add_argument("--control", choices=["limitup", "black"], default=None)
    a = ap.parse_args()
    holds = [int(x) for x in a.holds.split(",")]
    paths = sorted(p for p in glob.glob("data/cache/prices/*.parquet") if Path(p).stem != "0050")
    jobs = [(p, a.start, a.end, holds, a.control, a.entry) for p in paths]
    rows = []
    with ProcessPoolExecutor() as ex:
        for r in ex.map(scan_stock, jobs, chunksize=20):
            rows.extend(r)
    t = pd.DataFrame(rows)
    name = f"control_{a.control}" if a.control else f"entry_{a.entry}"
    period = f"{a.start.replace('-', '')}_{a.end.replace('-', '')}"
    if not t.empty:
        t.to_csv(f"data/limitup_black_backtest_trades_{name}_{period}.csv", index=False)
    summary = {f"hold{h}": summarize(t[t["hold"] == h] if not t.empty else t) for h in holds}
    Path(f"data/limitup_black_backtest_summary_{name}_{period}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
