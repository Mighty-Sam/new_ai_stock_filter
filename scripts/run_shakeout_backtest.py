"""騙下車 K 棒（假突破吞沒黑 K）→ 收復頂部 回測（全市場事件研究）。

型態（以 6175 立敦 2026-03-31 / 2026-04-09 為原型）：
  S 日（騙線 K）：盤中最高 > 前 20 日最高；黑 K 吞沒前一根實體（開 ≥ 前實體上緣、收 ≤ 前實體下緣）；
                  量 ≥ VOL_MULT × 前 20 日均量；前 20 日均量 ≥ MIN_AVG_VOL 股
  C 日（確認）：S 後第 MIN_GAP..MAX_GAP 根內，第一根收盤 ≥ S 開盤（實體頂）；S+1..C-1 都沒收上去
  進場：C 隔天開盤（開盤即鎖漲停則跳過）
  停損：S..C 期間最低價；盤中觸及即出（開盤跳空低於停損則以開盤價出）
  出場：持有滿 hold 天收盤出
對照組（--control）：收盤 > 前 20 日最高、量 ≥ VOL_MULT × 均量；停損為前 10 日最低；其餘相同。

可選條件（兩組都套用）：
  --base：長期打底。S 日（對照組為突破日）前 BASE_DAYS 根的 最高/最低-1 ≤ BASE_MAX_RANGE%，
          且當天最高（對照組為收盤）> 這 BASE_DAYS 根的最高
  --market：確認日（對照組為突破日）0050 收盤 > MA20 且 MA20 > MA60（同 high_base 濾網）；無資料的日子不做

只在 [start, end] 內產生訊號（以 C 日 / 突破日為準）。統計扣 0.585% 來回成本。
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
LOOKBACK = 20
VOL_MULT = 2.0
MIN_AVG_VOL = 500_000
LIMIT_UP = 0.095
BASE_DAYS = 120
BASE_MAX_RANGE = 50.0


def load_market_regime():
    b = pd.read_parquet("data/cache/prices/0050.parquet").dropna(subset=["close"])
    close = b["close"].astype(float)
    ma20, ma60 = close.rolling(20).mean(), close.rolling(60).mean()
    return ((close > ma20) & (ma20 > ma60))[ma60.notna()]


def _load(path: str) -> pd.DataFrame | None:
    try:
        df = pd.read_parquet(path)
    except Exception:
        return None
    df = df[["open", "high", "low", "close", "volume"]].dropna()
    df = df[(df["close"] > 0) & (df["volume"] > 0)]
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df if len(df) > 60 else None


def _simulate(o, h, l, c, entry_i, stop, hold):
    """回傳 (毛報酬%, 出場 index, 出場原因)。"""
    n = len(c)
    if entry_i >= n:
        return None
    entry = o[entry_i]
    if entry <= stop:
        return None
    last = min(entry_i + hold - 1, n - 1)
    if entry_i + hold - 1 > n - 1:
        return None  # 資料不足持有期，不計
    for k in range(entry_i, last + 1):
        if k > entry_i and o[k] <= stop:
            return (o[k] / entry - 1) * 100, k, "stop_gap"
        if l[k] <= stop:
            return (stop / entry - 1) * 100, k, "stop"
    return (c[last] / entry - 1) * 100, last, "time"


def scan_stock(args):
    path, start, end, holds, control, min_gap, max_gap, base, regime = args
    df = _load(path)
    if df is None:
        return []
    code = Path(path).stem
    o, h, l, c, v = (df[k].to_numpy(float) for k in ["open", "high", "low", "close", "volume"])
    idx = df.index
    n = len(c)
    prior_hh = pd.Series(h).shift(1).rolling(LOOKBACK).max().to_numpy()
    prior_av = pd.Series(v).shift(1).rolling(LOOKBACK).mean().to_numpy()
    prior_ll10 = pd.Series(l).shift(1).rolling(10).min().to_numpy()
    base_hh = pd.Series(h).shift(1).rolling(BASE_DAYS).max().to_numpy()
    base_ll = pd.Series(l).shift(1).rolling(BASE_DAYS).min().to_numpy()
    base_ok = (base_hh / base_ll - 1) * 100 <= BASE_MAX_RANGE  # NaN → False
    if regime is not None:
        mkt = regime.reindex(idx).to_numpy()  # 該日無資料 → NaN → 不做

    def market_ok(i):
        return regime is None or mkt[i] is True or mkt[i] == 1.0
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)

    events = []  # (signal_i, stop, info)
    if not control:
        body_hi = np.maximum(o, c)
        body_lo = np.minimum(o, c)
        for s in range(LOOKBACK + 1, n - 2):
            if not (h[s] > prior_hh[s] and c[s] < o[s]):
                continue
            if not (o[s] >= body_hi[s - 1] and c[s] <= body_lo[s - 1]):
                continue
            if not (prior_av[s] >= MIN_AVG_VOL and v[s] >= VOL_MULT * prior_av[s]):
                continue
            if base and not (base_ok[s] and h[s] > base_hh[s]):
                continue
            conf = None
            for k in range(s + 1, min(s + max_gap, n - 1) + 1):
                if c[k] >= o[s]:
                    conf = k if k - s >= min_gap else None
                    break
            if conf is None:
                continue
            if not (start_ts <= idx[conf] <= end_ts):
                continue
            if not market_ok(conf):
                continue
            stop = l[s : conf + 1].min()
            events.append(
                (conf, stop, {"s_date": idx[s].date().isoformat(), "s_vol_mult": round(v[s] / prior_av[s], 1),
                              "gap": conf - s, "s_open": o[s], "s_low": l[s]})
            )
    else:
        for i in range(LOOKBACK + 1, n - 1):
            if not (start_ts <= idx[i] <= end_ts):
                continue
            if c[i] > prior_hh[i] and prior_av[i] >= MIN_AVG_VOL and v[i] >= VOL_MULT * prior_av[i]:
                if base and not (base_ok[i] and c[i] > base_hh[i]):
                    continue
                if not market_ok(i):
                    continue
                events.append((i, prior_ll10[i], {}))

    out = []
    for hold in holds:
        busy = -1
        for sig_i, stop, info in events:
            if sig_i <= busy:
                continue
            e = sig_i + 1
            if e >= n:
                continue
            if o[e] >= c[sig_i] * (1 + LIMIT_UP) and o[e] == h[e]:
                continue  # 開盤鎖漲停買不到
            res = _simulate(o, h, l, c, e, stop, hold)
            if res is None:
                continue
            gross, exit_i, why = res
            busy = exit_i
            out.append({
                "code": code, "hold": hold, "signal_date": idx[sig_i].date().isoformat(),
                "entry_date": idx[e].date().isoformat(), "exit_date": idx[exit_i].date().isoformat(),
                "entry": round(o[e], 2), "stop": round(stop, 2), "risk_pct": round((1 - stop / o[e]) * 100, 2),
                "gross_pct": round(gross, 3), "net_pct": round(gross - COST, 3), "exit": why,
                "days": exit_i - e + 1, **info,
            })
    return out


def summarize(t: pd.DataFrame) -> dict:
    if t.empty:
        return {"n": 0}
    r = t["net_pct"]
    wins, losses = r[r > 0].sum(), -r[r <= 0].sum()
    top10 = r.sort_values(ascending=False).head(10).sum()
    return {
        "n": int(len(t)), "win_rate": round((r > 0).mean() * 100, 1), "avg_net": round(r.mean(), 2),
        "median_net": round(r.median(), 2), "pf_net": round(wins / losses, 2) if losses > 0 else None,
        "avg_days": round(t["days"].mean(), 1), "avg_net_per_day": round(r.sum() / t["days"].sum(), 3),
        "stop_rate": round(t["exit"].str.startswith("stop").mean() * 100, 1),
        "top10_share_of_profit": round(top10 / r.sum() * 100, 0) if r.sum() > 0 else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--holds", default="5,10,20")
    ap.add_argument("--control", action="store_true")
    ap.add_argument("--min-gap", type=int, default=2)
    ap.add_argument("--max-gap", type=int, default=10)
    ap.add_argument("--base", action="store_true")
    ap.add_argument("--market", action="store_true")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    holds = [int(x) for x in a.holds.split(",")]
    paths = sorted(p for p in glob.glob("data/cache/prices/*.parquet") if Path(p).stem != "0050")
    regime = load_market_regime() if a.market else None
    jobs = [(p, a.start, a.end, holds, a.control, a.min_gap, a.max_gap, a.base, regime) for p in paths]
    rows = []
    with ProcessPoolExecutor() as ex:
        for r in ex.map(scan_stock, jobs, chunksize=20):
            rows.extend(r)
    t = pd.DataFrame(rows)
    tag = "_".join(x for x in ["base" if a.base else "", "mkt" if a.market else "", a.tag] if x)
    name = ("control" if a.control else "shakeout") + (f"_{tag}" if tag else "")
    period = f"{a.start.replace('-', '')}_{a.end.replace('-', '')}"
    Path("data").mkdir(exist_ok=True)
    if not t.empty:
        t.to_csv(f"data/shakeout_backtest_trades_{name}_{period}.csv", index=False)
    summary = {}
    for hold in holds:
        sub = t[t["hold"] == hold] if not t.empty else t
        s = summarize(sub)
        if not sub.empty:
            yr = sub.assign(y=sub["signal_date"].str[:4]).groupby("y")["net_pct"]
            s["by_year"] = {y: {"n": int(g.size), "avg": round(g.mean(), 2),
                                "pf": round(g[g > 0].sum() / -g[g <= 0].sum(), 2) if (g <= 0).any() else None}
                            for y, g in yr}
        summary[f"hold{hold}"] = s
    Path(f"data/shakeout_backtest_summary_{name}_{period}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
