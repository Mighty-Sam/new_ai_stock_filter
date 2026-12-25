"""看圖假設檢驗：底部安靜、頸峰尖刺、突破 K 上影線、市場寬度。

setup（進場、停損、不重疊規則與原回測相同）：ihs_any、ihs_user（run_inverse_hs_backtest）、cup100（杯柄 E2 clear=1.0）
出場：tp20_60（主要，每日掃描用的）、h20（次要）

特徵（都只用訊號日 K 收盤前已知的資料）：
  f_vol     底部日報酬標準差（%）。底部 = 頭肩底 [LS, K-1]、杯柄 [L, K-1]。假設：越低越好
  f_brkvol  K 當日量 / 底部成交量中位數。假設：越高越好（平時量低、突破才放量）
  f_spike   頸峰（頭肩底取較高的頸峰、杯柄取右杯緣 R）尖刺度 = 1 - [P-2, P+2] 最高收盤 / P 最高價。假設：越低越好
  f_upsh    K 的上影線 / 全長。假設：越低越好
  f_breadth K 當日 前 20 日均量 ≥ 50 萬股的股票中，收盤 > 60 日均線的比例。假設：越高越好
分組：每個 setup 內用全樣本三分位切；比較「假設有利」與「假設不利」的那一組。
預先登記：data/prereg_base_quality_hypotheses_20261225.md
"""

from __future__ import annotations

import glob
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_cup_handle_backtest as ch  # noqa: E402
import run_inverse_hs_backtest as ihs  # noqa: E402

COST = ch.COST
PERIODS = [
    ("P1", "2010-01-04", "2017-02-28", "data/cache/prices_2009_2017"),
    ("P2", "2017-03-01", "2021-12-23", "data/cache/prices"),
    ("P3", "2021-12-24", "2026-12-23", "data/cache/prices"),
]
SETUPS = ["ihs_any", "ihs_user", "cup100"]
FEATURES = {"f_vol": "low", "f_brkvol": "high", "f_spike": "low", "f_upsh": "low", "f_breadth": "high"}


def breadth(prices_dir: str) -> pd.Series:
    closes, vols = {}, {}
    for p in glob.glob(f"{prices_dir}/*.parquet"):
        if Path(p).stem == "0050":
            continue
        try:
            df = pd.read_parquet(p, columns=["close", "volume"])
        except Exception:
            continue
        df = df[~df.index.duplicated(keep="last")]
        closes[Path(p).stem] = df["close"]
        vols[Path(p).stem] = df["volume"]
    C, V = pd.DataFrame(closes).sort_index(), pd.DataFrame(vols).sort_index()
    liquid = V.shift(1).rolling(20).mean() >= 500_000
    above = C > C.rolling(60).mean()
    return (above & liquid).sum(axis=1) / liquid.sum(axis=1).replace(0, np.nan)


def events_with_base(df, setup):
    h = df["high"].to_numpy(float)
    if setup == "cup100":
        out = []
        for ev in ch.find_events(df, "e2", {"clear": 1.0}):
            ev = dict(ev)
            ev.update(K=ev["t"], base0=ev["L"], peak=ev["R"])
            out.append(ev)
        return out
    out = []
    for ev in ihs.find_events(df, entry="user" if setup == "ihs_user" else "any"):
        ev = dict(ev)
        ev.update(base0=ev["ls"], peak=ev["p1"] if h[ev["p1"]] >= h[ev["p2"]] else ev["p2"])
        out.append(ev)
    return out


def scan(args):
    path, pname, start, end, br = args
    df = ch._load(path)
    if df is None:
        return []
    code = Path(path).stem
    o, h, l, c, v = (df[k].to_numpy(float) for k in ["open", "high", "low", "close", "volume"])
    idx = df.index
    ret = np.r_[np.nan, c[1:] / c[:-1] - 1] * 100
    s, t_ = pd.Timestamp(start), pd.Timestamp(end)
    out = []
    for setup in SETUPS:
        evs = [ev for ev in events_with_base(df, setup) if s <= idx[ev["e"]] <= t_]
        for ex in ["tp20_60", "h20"]:
            busy = -1
            for ev in evs:
                e, K, b0, P = ev["e"], ev["K"], ev["base0"], ev["peak"]
                if e <= busy:
                    continue
                res = (ch.sim_tp(o, h, l, c, e, ev["entry"], ev["stop"], 60) if ex == "tp20_60"
                       else ch.sim_hold(o, l, c, e, ev["entry"], ev["stop"], 20))
                if res is None:
                    continue
                g, x, why = res
                busy = x
                rng = h[K] - l[K]
                out.append({
                    "setup": setup, "exit": ex, "period": pname, "code": code, "k_date": idx[K].date().isoformat(),
                    "net_pct": round(g * 100 - COST, 3), "why": why,
                    "f_vol": float(np.nanstd(ret[b0 + 1 : K])),
                    "f_brkvol": float(v[K] / np.median(v[b0:K])),
                    "f_spike": float(1 - c[max(P - 2, 0) : P + 3].max() / h[P]),
                    "f_upsh": float((h[K] - c[K]) / rng) if rng > 0 else 0.0,
                    "f_breadth": float(br.get(idx[K], np.nan)),
                })
    return out


def pf(x):
    w, lo = x[x > 0].sum(), -x[x < 0].sum()
    return w / lo if lo > 0 else np.inf


def main():
    br = {d: breadth(d) for d in {p[3] for p in PERIODS}}
    jobs = [(p, pn, s, e, br[d]) for pn, s, e, d in PERIODS for p in sorted(glob.glob(f"{d}/*.parquet"))
            if Path(p).stem != "0050"]
    rows = []
    with ProcessPoolExecutor() as ex:
        for r in ex.map(scan, jobs, chunksize=20):
            rows.extend(r)
    t = pd.DataFrame(rows)
    t.to_csv("data/base_quality_hypotheses_trades.csv", index=False)
    pd.set_option("display.width", 220)
    lines = []
    for setup in SETUPS:
        for exn in ["tp20_60", "h20"]:
            g = t[(t.setup == setup) & (t.exit == exn)]
            lines.append(f"\n=== {setup} {exn}  n={len(g)}  PF={pf(g.net_pct.values):.2f} ===")
            for f, good in FEATURES.items():
                q = pd.qcut(g[f].rank(method="first"), 3, labels=["T1低", "T2中", "T3高"])
                fav, bad = ("T1低", "T3高") if good == "low" else ("T3高", "T1低")
                cells = []
                for lab in ["T1低", "T2中", "T3高"]:
                    s = g[q == lab]
                    per = [pf(s[s.period == p].net_pct.values) for p in ["P1", "P2", "P3"]]
                    cells.append((lab, len(s), pf(s.net_pct.values), (s.net_pct > 0).mean(), per,
                                  s[f].min(), s[f].max()))
                cf = {c_[0]: c_ for c_ in cells}
                ok_all3 = all(a > b for a, b in zip(cf[fav][4], cf[bad][4]))
                ok_gap = cf[fav][2] >= cf[bad][2] + 0.2
                verdict = "支持" if ok_all3 and ok_gap else ("方向相反" if cf[fav][2] < cf[bad][2] else "不明確")
                lines.append(f"  {f}（假設：{'越低越好' if good == 'low' else '越高越好'}）→ {verdict}")
                for lab, n, p_, w, per, lo, hi in cells:
                    tag = "（有利）" if lab == fav else ("（不利）" if lab == bad else "")
                    lines.append(f"    {lab}{tag} [{lo:.3g}–{hi:.3g}] n={n} PF={p_:.2f} win={w:.0%} "
                                 f"三段={per[0]:.2f}/{per[1]:.2f}/{per[2]:.2f}")
    txt = "\n".join(lines)
    Path("data/base_quality_hypotheses_result.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
