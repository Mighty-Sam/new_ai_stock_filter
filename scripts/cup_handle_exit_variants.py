"""長期杯柄（BASE_PARAMS，E1/E2）出場方式比較。進場、停損與基準 tp20_60 完全相同，只換出場。

strong(k) = 當天收盤漲幅 ≥ 5%（漲停一定 ≥ 6.5%，已包含在內）。
  base        : +20% 停利 / 停損 / 60 根收盤（= run_cup_handle_backtest.py 的 tp20_60）
  A_open      : 觸及 +20% 那天（或第 60 根）若 strong → 不賣，隔天開盤賣；否則照 base
  A_close     : 同上，但隔天收盤賣
  A_chain     : 同上，但隔天起只要當天 strong 就續抱，第一根非 strong 的收盤賣
  B_ma5       : 不設停利；收盤 < MA5 當天收盤賣（進場當天起算）；停損與 60 根上限不變
  B_ma5_next  : 同上，但隔天開盤賣
  B_20ma5     : 觸及 +20% 之後才啟動：之後收盤 < MA5 當天收盤賣（觸及當天也算）；未觸及前照 base 的停損與 60 根
  B_20ma5_next: 同上，但隔天開盤賣
啟動後的延長持有最多再 60 根；資料不夠就用最後一根收盤。停損：開盤跳空低於停損以開盤價、盤中碰到以停損價。
預先登記：data/prereg_cup_handle_exit_variants_20261225.md
"""

from __future__ import annotations

import glob
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_cup_handle_backtest import COST, _load, find_events  # noqa: E402

PERIODS = [
    ("P1", "2010-01-04", "2017-02-28", "data/cache/prices_2009_2017"),
    ("P2", "2017-03-01", "2021-12-23", "data/cache/prices"),
    ("P3", "2021-12-24", "2026-12-23", "data/cache/prices"),
]
EXITS = ["base", "A_open", "A_close", "A_chain", "A_open_rc", "base_rc", "B_ma5", "B_ma5_next", "B_20ma5", "B_20ma5_next"]
MAX_HOLD, TP, EXTRA = 60, 0.20, 60


def simulate(o, h, l, c, ma5, e, entry, stop, mode):
    n = len(c)
    last = e + MAX_HOLD - 1
    if entry <= stop or last > n - 1:
        return None
    tgt = entry * (1 + TP)
    strong = lambda k: k > 0 and c[k] / c[k - 1] - 1 >= 0.05
    cap = min(last + EXTRA, n - 1)

    def stop_hit(k):
        if k > e and o[k] <= stop:
            return o[k], "stop_gap"
        if l[k] <= stop:
            return stop, "stop"
        return None

    def delayed(k, why):  # k 是原本要賣的那天，且 strong
        if k + 1 > n - 1:
            return c[k], k, why + "_end"
        if mode == "A_open":
            return o[k + 1], k + 1, why + "_d1o"
        if mode == "A_close":
            return c[k + 1], k + 1, why + "_d1c"
        j = k + 1
        while j < cap and strong(j):
            j += 1
        return c[j], j, why + "_chain"

    def trail(k0, nxt):  # 從 k0 起，收盤 < MA5 出場
        for j in range(k0, cap + 1):
            if j > k0:
                s = stop_hit(j)
                if s:
                    return s[0], j, s[1]
            if c[j] < ma5[j]:
                if nxt:
                    return (o[j + 1], j + 1, "ma5_next") if j + 1 <= n - 1 else (c[j], j, "ma5_end")
                return c[j], j, "ma5"
        return c[cap], cap, "cap"

    for k in range(e, last + 1):
        s = stop_hit(k)
        if s:
            px, why = s
            return px / entry - 1, k, why
        if mode.startswith("B_ma5"):
            if c[k] < ma5[k]:
                if mode == "B_ma5_next":
                    if k + 1 > n - 1:
                        return c[k] / entry - 1, k, "ma5_end"
                    return o[k + 1] / entry - 1, k + 1, "ma5_next"
                return c[k] / entry - 1, k, "ma5"
            continue
        hit = (k > e and o[k] >= tgt) or h[k] >= tgt
        if hit:
            px = o[k] if (k > e and o[k] >= tgt) else tgt
            why = "tp_gap" if px == o[k] and k > e and o[k] >= tgt else "tp"
            if mode == "base":
                return px / entry - 1, k, why
            if mode == "base_rc":  # 事後加的執行檢查：觸及當天一律收盤賣
                return c[k] / entry - 1, k, why + "_rc"
            if mode == "A_open_rc":  # 事後加的執行檢查：觸及當天收盤才決定，強勢隔天開盤賣，否則當天收盤賣
                if strong(k):
                    return (o[k + 1] if k + 1 <= n - 1 else c[k]) / entry - 1, min(k + 1, n - 1), why + "_d1o"
                return c[k] / entry - 1, k, why + "_rc"
            if mode.startswith("A_"):
                if strong(k):
                    p2, k2, w2 = delayed(k, why)
                    return p2 / entry - 1, k2, w2
                return px / entry - 1, k, why
            p2, k2, w2 = trail(k, mode == "B_20ma5_next")
            return p2 / entry - 1, k2, "tp>" + w2
    # 時間到
    if mode.startswith("A_") and mode != "A_open_rc" and strong(last):
        p2, k2, w2 = delayed(last, "time")
        return p2 / entry - 1, k2, w2
    return c[last] / entry - 1, last, "time"


def scan(args):
    path, pname, start, end = args
    df = _load(path)
    if df is None:
        return []
    code = Path(path).stem
    o, h, l, c = (df[k].to_numpy(float) for k in ["open", "high", "low", "close"])
    ma5 = pd.Series(c).rolling(5).mean().to_numpy()
    idx = df.index
    s, t_ = pd.Timestamp(start), pd.Timestamp(end)
    out = []
    for mode_e in ["e1", "e2"]:
        evs = [ev for ev in find_events(df, mode_e) if s <= idx[ev["e"]] <= t_]
        for ex in EXITS:
            busy = -1
            for ev in evs:
                e = ev["e"]
                if e <= busy:
                    continue
                res = simulate(o, h, l, c, ma5, e, ev["entry"], ev["stop"], ex)
                if res is None:
                    continue
                g, x, why = res
                busy = x
                out.append((mode_e, ex, pname, code, idx[e].date().isoformat(), round(g * 100 - COST, 3), why,
                            x - e + 1))
    return out


def pf(x):
    w, lo = x[x > 0].sum(), -x[x < 0].sum()
    return w / lo if lo > 0 else np.inf


def main():
    jobs = [(p, pn, s, e) for pn, s, e, d in PERIODS for p in sorted(glob.glob(f"{d}/*.parquet"))
            if Path(p).stem != "0050"]
    rows = []
    with ProcessPoolExecutor() as ex:
        for r in ex.map(scan, jobs, chunksize=20):
            rows.extend(r)
    t = pd.DataFrame(rows, columns=["entry", "exit", "period", "code", "entry_date", "net_pct", "why", "days"])
    t.to_csv("data/cup_handle_exit_variants_trades.csv", index=False)
    recs = []
    for (m, ex_), g in t.groupby(["entry", "exit"], sort=False):
        x = g.net_pct.to_numpy()
        r = {"entry": m, "exit": ex_, "n": len(x), "pf": pf(x), "win": (x > 0).mean(), "avg": x.mean(),
             "median": np.median(x), "ex_top5": pf(np.sort(x)[::-1][5:]), "ge20": (x >= 19.4).mean(),
             "days": g.days.mean(), "max": x.max()}
        for pn in ["P1", "P2", "P3"]:
            r[f"pf_{pn}"] = pf(g.loc[g.period == pn, "net_pct"].to_numpy())
        recs.append(r)
    s = pd.DataFrame(recs)
    s["exit"] = pd.Categorical(s["exit"], EXITS)
    s = s.sort_values(["entry", "exit"])
    s.to_csv("data/cup_handle_exit_variants_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(s.round(2).to_string(index=False))
    # 延後賣出被觸發的比例
    a = t[(t.exit == "A_open")]
    print("\nA 規則觸發（觸及停利或第60根當天漲≥5%）比例：",
          a.groupby("entry").why.apply(lambda w: w.str.contains("_d1o").mean()).round(3).to_dict())


if __name__ == "__main__":
    main()
