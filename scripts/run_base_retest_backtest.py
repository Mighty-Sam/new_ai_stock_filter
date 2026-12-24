"""打底（三重底）→ 突破 → 回踩 → 再突破 回測（全市場事件研究）。

以 2327 國巨 2026/1～4 月底部、4/14 突破、4/23 回踩、5/4 再突破為原型。

  底部：突破日 X 前 BASE_DAYS 根的 最高/最低-1 ≤ BASE_MAX_RANGE%
  三個底（--no-triple 關閉）：底部窗內 最低 ≤ 底部低點×(1+BOTTOM_TOL) 的 K 棒，
        相隔 ≥ BOTTOM_GAP 根才算新的一段，段數 ≥ 3
  X 日：收盤 > 底部最高（前一日收盤 ≤ 底部最高，即第一次站上）；前 20 日均量 ≥ MIN_AVG_VOL 股
  回踩 + 再突破：X 後 MAX_WAIT 根內，K 為第一根 收盤 > 突破後高點 H（X..K-1 最高），且
        從 H 拉回的最低（H 之後到 K-1）≤ H×(1-PULLBACK_MIN)、≥ 底部最高×RETEST_FLOOR；
        途中收盤 < 底部最高×RETEST_FLOOR 則作廢
  進場：K+1 開盤（開盤鎖漲停跳過）
  停損：--stop klow（K 日最低，預設）/ pull（回踩最低）；盤中觸及即出，跳空低開以開盤價出
  出場：持有 hold 根（含進場日）收盤出；--trail ma10/ma20：收盤跌破該均線即以收盤出，hold 為最長持有
  --rev-yoy-min：K 日已公布最新月營收年增 ≥ 值%（data/cache/revenue_mops.parquet，可得日 = 次月 10 日）
對照組 --control breakout：底部（含三個底條件，除非 --no-triple）+ X 日成立，X+1 開盤買，停損 X 日最低。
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
LIMIT_PCT = 9.5
MIN_AVG_VOL = 500_000
BASE_DAYS = 60
BASE_MAX_RANGE = 35.0
BOTTOM_TOL = 0.05
BOTTOM_GAP = 10
PULLBACK_MIN = 0.08
RETEST_FLOOR = 0.90
MAX_WAIT = 30
REVENUE_PATH = Path("data/cache/revenue_mops.parquet")


def load_revenue() -> dict:
    r = pd.read_parquet(REVENUE_PATH)
    r = r[r["revenue_last_year"] > 0].copy()
    r["yoy"] = (r["revenue"] / r["revenue_last_year"] - 1) * 100
    r = r.sort_values(["code", "available_date"])
    return {c: g[["available_date", "yoy"]].reset_index(drop=True) for c, g in r.groupby("code")}


def _load(path: str) -> pd.DataFrame | None:
    try:
        df = pd.read_parquet(path)
    except Exception:
        return None
    df = df[["open", "high", "low", "close", "volume"]].dropna()
    df = df[(df["close"] > 0) & (df["volume"] > 0)]
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df if len(df) > BASE_DAYS + 40 else None


def _simulate(o, h, l, c, e, stop, hold, trail=None):
    n = len(c)
    entry = o[e]
    if entry <= stop or e + hold - 1 > n - 1:
        return None
    last = e + hold - 1
    for k in range(e, last + 1):
        if k > e and o[k] <= stop:
            return (o[k] / entry - 1) * 100, k, "stop_gap"
        if l[k] <= stop:
            return (stop / entry - 1) * 100, k, "stop"
        if trail is not None and c[k] < trail[k]:
            return (c[k] / entry - 1) * 100, k, "trail"
    return (c[last] / entry - 1) * 100, last, "time"


def _bottom_clusters(lows: np.ndarray, base_lo: float) -> int:
    hits = np.flatnonzero(lows <= base_lo * (1 + BOTTOM_TOL))
    if len(hits) == 0:
        return 0
    return 1 + int((np.diff(hits) >= BOTTOM_GAP).sum())


def scan_stock(args):
    path, start, end, holds, control, triple, stop_mode, rev_min, rev, trail_ma = args
    df = _load(path)
    if df is None:
        return []
    code = Path(path).stem
    o, h, l, c, v = (df[k].to_numpy(float) for k in ["open", "high", "low", "close", "volume"])
    idx = df.index
    n = len(c)
    prior_av = pd.Series(v).shift(1).rolling(20).mean().to_numpy()
    trail = pd.Series(c).rolling(int(trail_ma[2:])).mean().to_numpy() if trail_ma else None
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    if rev_min is not None:
        if rev is None or rev.empty:
            return []
        pos = rev["available_date"].searchsorted(idx, side="right") - 1
        yoy = np.array([rev["yoy"].iat[p] if p >= 0 else np.nan for p in pos])

    def locked_up(i):
        return o[i] >= c[i - 1] * (1 + LIMIT_PCT / 100) and o[i] >= h[i] * 0.999

    events = {}  # entry index -> (stop, info)
    for X in range(BASE_DAYS + 1, n - 2):
        lo_w, hi_w = l[X - BASE_DAYS : X], h[X - BASE_DAYS : X]
        base_hi, base_lo = hi_w.max(), lo_w.min()
        if not (c[X] > base_hi and c[X - 1] <= base_hi):
            continue
        if not ((base_hi / base_lo - 1) * 100 <= BASE_MAX_RANGE and prior_av[X] >= MIN_AVG_VOL):
            continue
        clusters = _bottom_clusters(lo_w, base_lo)
        if triple and clusters < 3:
            continue
        info = {"x_date": idx[X].date().isoformat(), "base_range": round((base_hi / base_lo - 1) * 100, 1),
                "bottoms": clusters}
        if control == "breakout":
            if X + 1 not in events:
                events[X + 1] = (l[X], info)
            continue
        floor = base_hi * RETEST_FLOOR
        H, h_idx, K = h[X], X, None
        for j in range(X + 1, min(X + MAX_WAIT, n - 2) + 1):
            if c[j] < floor:
                break
            pull_lo = l[h_idx + 1 : j].min() if j > h_idx + 1 else np.inf
            if c[j] > H and pull_lo <= H * (1 - PULLBACK_MIN) and pull_lo >= floor:
                K = j
                break
            if h[j] > H:
                H, h_idx = h[j], j
        if K is None:
            continue
        if rev_min is not None and not yoy[K] >= rev_min:
            continue
        pull_lo = l[h_idx + 1 : K].min()
        stop = l[K] if stop_mode == "klow" else pull_lo
        info.update({"k_date": idx[K].date().isoformat(), "post_high": round(H, 2), "pull_low": round(pull_lo, 2)})
        if K + 1 not in events:
            events[K + 1] = (stop, info)

    out = []
    for hold in holds:
        busy = -1
        for e in sorted(events):
            stop, info = events[e]
            if e <= busy or e >= n or not (start_ts <= idx[e] <= end_ts) or locked_up(e):
                continue
            if control == "breakout" and rev_min is not None and not yoy[e - 1] >= rev_min:
                continue
            res = _simulate(o, h, l, c, e, stop, hold, trail)
            if res is None:
                continue
            gross, x, why = res
            busy = x
            out.append({
                "code": code, "hold": hold, "entry_date": idx[e].date().isoformat(),
                "exit_date": idx[x].date().isoformat(), "entry": round(o[e], 2), "stop": round(stop, 2),
                "risk_pct": round((1 - stop / o[e]) * 100, 2), "gross_pct": round(gross, 3),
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
    ap.add_argument("--no-triple", action="store_true")
    ap.add_argument("--stop", choices=["klow", "pull"], default="klow")
    ap.add_argument("--rev-yoy-min", type=float, default=None)
    ap.add_argument("--control", choices=["breakout"], default=None)
    ap.add_argument("--trail", choices=["ma10", "ma20"], default=None)
    a = ap.parse_args()
    holds = [int(x) for x in a.holds.split(",")]
    paths = sorted(p for p in glob.glob("data/cache/prices/*.parquet") if Path(p).stem != "0050")
    revenue = load_revenue() if a.rev_yoy_min is not None else {}
    jobs = [(p, a.start, a.end, holds, a.control, not a.no_triple, a.stop, a.rev_yoy_min,
             revenue.get(Path(p).stem), a.trail) for p in paths]
    rows = []
    with ProcessPoolExecutor() as ex:
        for r in ex.map(scan_stock, jobs, chunksize=20):
            rows.extend(r)
    t = pd.DataFrame(rows)
    parts = [f"control_{a.control}" if a.control else f"retest_{a.stop}"]
    if a.no_triple:
        parts.append("notriple")
    if a.rev_yoy_min is not None:
        parts.append(f"rev{a.rev_yoy_min:g}")
    if a.trail:
        parts.append(f"trail{a.trail}")
    name = "_".join(parts)
    period = f"{a.start.replace('-', '')}_{a.end.replace('-', '')}"
    if not t.empty:
        t.to_csv(f"data/base_retest_backtest_trades_{name}_{period}.csv", index=False)
    summary = {f"hold{h}": summarize(t[t["hold"] == h] if not t.empty else t) for h in holds}
    Path(f"data/base_retest_backtest_summary_{name}_{period}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
