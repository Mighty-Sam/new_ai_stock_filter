"""長期杯柄參數敏感度：一次只改一個參數，其餘維持 BASE_PARAMS，三段期間一起跑。

每檔股票只讀一次，對每個變體 × 進場方式（e1/e2）× 出場（h20 / tp20_60）各模擬一次。
輸出 data/cup_handle_sensitivity_trades.csv 與 data/cup_handle_sensitivity_summary.csv。
預先登記：data/prereg_cup_handle_sensitivity_20261225.md
"""

from __future__ import annotations

import glob
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_cup_handle_backtest import COST, _load, find_events, sim_hold, sim_tp  # noqa: E402

PERIODS = [
    ("P1", "2010-01-04", "2017-02-28", "data/cache/prices_2009_2017"),
    ("P2", "2017-03-01", "2021-12-23", "data/cache/prices"),
    ("P3", "2021-12-24", "2026-12-23", "data/cache/prices"),
]

VARIANTS = {
    "base": {},
    "cup_min200": {"cup_min": 200},
    "cup_min300": {"cup_min": 300},
    "lmax400": {"lmax": 400},
    "lmax600": {"lmax": 600},
    "rim10": {"rim_tol": 0.10},
    "rim20": {"rim_tol": 0.20},
    "clear90": {"clear": 0.90},
    "clear100": {"clear": 1.00},
    "dmin15": {"dmin": 0.15},
    "dmin30": {"dmin": 0.30},
    "dmax45": {"dmax": 0.45},
    "dmax65": {"dmax": 0.65},
    "hdmax15": {"hdmax": 0.15},
    "hdmax35": {"hdmax": 0.35},
    "hpos40": {"hpos": 0.40},
    "hpos60": {"hpos": 0.60},
    "hmax60": {"hmax": 60},
    "hmin20": {"hmin": 20},
    "bo10": {"bo": 10},
    "bo40": {"bo": 40},
    "vol300": {"sig_vol": 300_000},
    "vol1000": {"sig_vol": 1_000_000},
}
EXITS = ["h20", "tp20_60"]


def scan(args):
    path, pname, start, end = args
    df = _load(path)
    if df is None:
        return []
    code = Path(path).stem
    o, h, l, c = (df[k].to_numpy(float) for k in ["open", "high", "low", "close"])
    idx = df.index
    s, t_ = pd.Timestamp(start), pd.Timestamp(end)
    out = []
    for vname, p in VARIANTS.items():
        for mode in ["e1", "e2"]:
            evs = [ev for ev in find_events(df, mode, p) if s <= idx[ev["e"]] <= t_]
            for ex in EXITS:
                busy = -1
                for ev in evs:
                    e = ev["e"]
                    if e <= busy:
                        continue
                    if ex == "h20":
                        res = sim_hold(o, l, c, e, ev["entry"], ev["stop"], 20)
                    else:
                        res = sim_tp(o, h, l, c, e, ev["entry"], ev["stop"], 60)
                    if res is None:
                        continue
                    g, x, why = res
                    busy = x
                    out.append((vname, mode, ex, pname, code, idx[e].date().isoformat(),
                                round(g * 100 - COST, 3), why))
    return out


def pf(x):
    w, lo = x[x > 0].sum(), -x[x < 0].sum()
    return w / lo if lo > 0 else np.inf


def main():
    jobs = []
    for pname, start, end, d in PERIODS:
        for p in sorted(glob.glob(f"{d}/*.parquet")):
            if Path(p).stem != "0050":
                jobs.append((p, pname, start, end))
    rows = []
    with ProcessPoolExecutor() as ex:
        for r in ex.map(scan, jobs, chunksize=20):
            rows.extend(r)
    t = pd.DataFrame(rows, columns=["variant", "entry", "exit", "period", "code", "entry_date", "net_pct", "why"])
    t.to_csv("data/cup_handle_sensitivity_trades.csv", index=False)

    recs = []
    for (v, m, e), g in t.groupby(["variant", "entry", "exit"], sort=False):
        x = g.net_pct.to_numpy()
        srt = np.sort(x)[::-1]
        r = {"variant": v, "entry": m, "exit": e, "n": len(x), "pf": pf(x), "win": (x > 0).mean(),
             "avg": x.mean(), "ex_top5": pf(srt[5:]), "tp_hit": (g.why.isin(["tp", "tp_gap"])).mean()}
        for pn in ["P1", "P2", "P3"]:
            xp = g.loc[g.period == pn, "net_pct"].to_numpy()
            r[f"n_{pn}"] = len(xp)
            r[f"pf_{pn}"] = pf(xp) if len(xp) else np.nan
        r["all3_gt1"] = all(r[f"pf_{pn}"] > 1 for pn in ["P1", "P2", "P3"])
        recs.append(r)
    s = pd.DataFrame(recs)
    order = {k: i for i, k in enumerate(VARIANTS)}
    s = s.sort_values(["entry", "exit", "variant"], key=lambda c: c.map(order) if c.name == "variant" else c)
    s.to_csv("data/cup_handle_sensitivity_summary.csv", index=False)
    pd.set_option("display.width", 200)
    for (m, e), g in s.groupby(["entry", "exit"]):
        print(f"\n=== {m} {e} ===")
        print(g.drop(columns=["entry", "exit"]).round(2).to_string(index=False))
        nb = g[g.variant != "base"]
        print(f"變體 {len(nb)} 個：三段都>1 {nb.all3_gt1.sum()}；合併 PF>1.2 {(nb.pf > 1.2).sum()}；"
              f"PF 中位數 {nb.pf.median():.2f}，最低 {nb.pf.min():.2f}")


if __name__ == "__main__":
    main()
