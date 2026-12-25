"""長期杯柄（杯 ≥ 250 根）回測（全市場事件研究）。

原型：2467 志聖 左杯緣 2021-07、杯底 2022-07、右杯緣 2023-06-12、杯柄低 2023-10-20、
      E2 杯柄突破 2023-11-06（11-07 開盤買）、E1 突破右杯緣 2023-11-23。
注意：價格是還原權息價，長週期的杯緣高度會被配息扭曲，所以杯緣容許差 15%。

對每個訊號日 t：
  右杯緣 R = [t-120, t-5] 內最高點，HR = h[R]
  左杯緣 L = [R-500, R-200] 內最高點，HL = h[L]；0.85 ≤ HR/HL ≤ 1.15；R-L ≥ 250
  杯內 (L+20, R-20) 最高 ≤ 0.95 × min(HL, HR)
  杯底 CL = (L, R) 最低；深度 1 - CL/min(HL,HR) ∈ [0.20, 0.55]；位置 (CL日-L)/(R-L) ∈ [0.2, 0.8]
  杯柄 = (R, t-1]：HLow = 最低；深度 1 - HLow/HR ∈ [0.05, 0.25]；(HLow-CL)/(HR-CL) ≥ 0.5；長度 t-R ∈ [10, 120]
  訊號日量 ≥ 500 張
  --entry e1（經典）：c[t] > HR，且 (R, t) 期間收盤都 ≤ HR；停損 = max(HLow, 進場價×0.92)
  --entry e2（杯柄趨勢線突破）：c[t] > [t-20, t-1] 最高，且 c[t] ≤ HR，前一天沒有同樣的突破；停損 = HLow
         每個右杯緣 R 只取第一次
  進場：t+1 開盤買（鎖漲停或開盤 ≤ 停損跳過）；同一檔持倉中不重複進場
  出場：持有 5/10/20 根收盤；tp20 = +20% / 停損 / 20 根先到先出；tp20_60 = 同上但最多 60 根
        跳空越過停損或停利以開盤價成交；同日兩者都碰算停損
另外記錄訊號日量 / 前 50 日均量（vol50）供事後分組。只在 [start, end] 內進場，扣 0.585% 來回成本。
"""

from __future__ import annotations

import argparse
import glob
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

COST = 0.585
MIN_SIG_VOL = 500_000
LIMIT_CHANGE_DATE = pd.Timestamp("2015-06-01")


def _load(path):
    try:
        df = pd.read_parquet(path)
    except Exception:
        return None
    df = df[["open", "high", "low", "close", "volume"]].dropna()
    df = df[(df.close > 0) & (df.volume > 0)]
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df if len(df) > 400 else None


def sim_hold(o, l, c, e, entry, stop, hold):
    if entry <= stop or e + hold - 1 > len(c) - 1:
        return None
    last = e + hold - 1
    for k in range(e, last + 1):
        if k > e and o[k] <= stop:
            return o[k] / entry - 1, k, "stop_gap"
        if l[k] <= stop:
            return stop / entry - 1, k, "stop"
    return c[last] / entry - 1, last, "time"


def sim_tp(o, h, l, c, e, entry, stop, max_hold, tp=0.20):
    if entry <= stop or e + max_hold - 1 > len(c) - 1:
        return None
    last = e + max_hold - 1
    tgt = entry * (1 + tp)
    for k in range(e, last + 1):
        if k > e and o[k] <= stop:
            return o[k] / entry - 1, k, "stop_gap"
        if k > e and o[k] >= tgt:
            return o[k] / entry - 1, k, "tp_gap"
        if l[k] <= stop:
            return stop / entry - 1, k, "stop"
        if h[k] >= tgt:
            return tp, k, "tp"
    return c[last] / entry - 1, last, "time"


BASE_PARAMS = dict(hmin=10, hmax=120, lmax=500, lwin=200, cup_min=250, rim_tol=0.15, clear=0.95,
                   dmin=0.20, dmax=0.55, pmin=0.2, pmax=0.8, hdmin=0.05, hdmax=0.25, hpos=0.5,
                   bo=20, sig_vol=MIN_SIG_VOL)


def find_events(df, entry_mode="e1", p=None):
    p = {**BASE_PARAMS, **(p or {})}
    o, h, l, c, v = (df[k].to_numpy(float) for k in ["open", "high", "low", "close", "volume"])
    idx = df.index
    n = len(c)
    lim = np.where(idx < LIMIT_CHANGE_DATE, 6.5, 9.5)
    v50 = pd.Series(v).shift(1).rolling(50).mean().to_numpy()
    used_r = set()
    events = []
    bo, hmax = p["bo"], p["hmax"]
    for t in range(max(450, hmax + 1, bo + 1), n - 1):
        if v[t] < p["sig_vol"]:
            continue
        if entry_mode == "e2":
            if not (c[t] > h[t - bo : t].max() and not c[t - 1] > h[t - bo - 1 : t - 1].max()):
                continue
        R = t - hmax + int(np.argmax(h[t - hmax : t - 4]))
        HR = h[R]
        if not (p["hmin"] <= t - R <= hmax):
            continue
        if entry_mode == "e1":
            if not (c[t] > HR and (t - R < 2 or c[R + 1 : t].max() <= HR)):
                continue
        else:
            if c[t] > HR or R in used_r:
                continue
        a, b = R - p["lmax"], R - p["lwin"]
        if a < 0:
            continue
        L = a + int(np.argmax(h[a : b + 1]))
        HL = h[L]
        if not (1 - p["rim_tol"] <= HR / HL <= 1 + p["rim_tol"] and R - L >= p["cup_min"]):
            continue
        rim = min(HL, HR)
        if h[L + 20 : R - 19].max() > p["clear"] * rim:
            continue
        cl_i = L + 1 + int(np.argmin(l[L + 1 : R]))
        CL = l[cl_i]
        if not (p["dmin"] <= 1 - CL / rim <= p["dmax"] and p["pmin"] <= (cl_i - L) / (R - L) <= p["pmax"]):
            continue
        hlow = l[R + 1 : t].min()
        if not (p["hdmin"] <= 1 - hlow / HR <= p["hdmax"] and (hlow - CL) / (HR - CL) >= p["hpos"]):
            continue
        e = t + 1
        locked = o[e] >= c[t] * (1 + lim[e] / 100) and o[e] >= h[e] * 0.999
        stop = max(hlow, o[e] * 0.92) if entry_mode == "e1" else hlow
        if entry_mode == "e2":
            used_r.add(R)
        if locked or o[e] <= stop:
            continue
        events.append({"L": L, "CL": cl_i, "R": R, "t": t, "e": e, "entry": o[e], "stop": stop,
                       "vol50": v[t] / v50[t] if v50[t] > 0 else np.nan})
    return events


def scan_stock(args):
    path, start, end, mode = args
    df = _load(path)
    if df is None:
        return []
    code = Path(path).stem
    o, h, l, c = (df[k].to_numpy(float) for k in ["open", "high", "low", "close"])
    idx = df.index
    s, t_ = pd.Timestamp(start), pd.Timestamp(end)
    evs = [ev for ev in find_events(df, mode) if s <= idx[ev["e"]] <= t_]
    d = lambda i: idx[i].date().isoformat()
    out = []
    for hold in ["5", "10", "20", "tp20", "tp20_60"]:
        busy = -1
        for ev in evs:
            e = ev["e"]
            if e <= busy:
                continue
            if hold == "tp20":
                res = sim_tp(o, h, l, c, e, ev["entry"], ev["stop"], 20)
            elif hold == "tp20_60":
                res = sim_tp(o, h, l, c, e, ev["entry"], ev["stop"], 60)
            else:
                res = sim_hold(o, l, c, e, ev["entry"], ev["stop"], int(hold))
            if res is None:
                continue
            g, x, why = res
            busy = x
            out.append({"code": code, "hold": hold, "l_date": d(ev["L"]), "cl_date": d(ev["CL"]),
                        "r_date": d(ev["R"]), "sig_date": d(ev["t"]), "entry_date": d(e), "exit_date": d(x),
                        "entry": round(ev["entry"], 2), "stop": round(ev["stop"], 2),
                        "risk_pct": round((1 - ev["stop"] / ev["entry"]) * 100, 2), "vol50": round(ev["vol50"], 2),
                        "net_pct": round(g * 100 - COST, 3), "exit": why, "days": x - e + 1})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--entry", choices=["e1", "e2"], default="e1")
    ap.add_argument("--prices-dir", default="data/cache/prices")
    a = ap.parse_args()
    paths = sorted(p for p in glob.glob(f"{a.prices_dir}/*.parquet") if Path(p).stem != "0050")
    rows = []
    with ProcessPoolExecutor() as ex:
        for r in ex.map(scan_stock, [(p, a.start, a.end, a.entry) for p in paths], chunksize=20):
            rows.extend(r)
    t = pd.DataFrame(rows)
    period = f"{a.start.replace('-', '')}_{a.end.replace('-', '')}"
    if not t.empty:
        t.to_csv(f"data/cup_handle_trades_{a.entry}_{period}.csv", index=False)
    print(a.entry, period, "rows", len(t))


if __name__ == "__main__":
    main()
