"""隨機抽長期杯柄（預設 E2、tp20_60）成功/失敗各 N 筆，畫整個杯身 K 線圖。

成功 = 扣成本報酬 > 0。輸出 output/cup_handle_cases/{win,loss}_NN_代號_進場日.png、兩張總覽圖與 cases.csv。
標記：L 左杯緣、CL 杯底、R 右杯緣、H 杯柄低點、▲ 訊號日；灰虛線 = 右杯緣高；黑線 = 停損；黃底 = 持有期間。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.chart.candlestick import _setup_cjk_font  # noqa: E402

PERIODS = {
    "20100104_20170228": "data/cache/prices_2009_2017",
    "20170301_20211223": "data/cache/prices",
    "20211224_20261223": "data/cache/prices",
}
OUT = Path("output/cup_handle_cases")


def draw(ax, axv, df, t, name, font, compact=False):
    gi = lambda d: df.index.get_loc(pd.Timestamp(d))
    L, CL, R, sig, e, ex = (gi(t[k]) for k in ["l_date", "cl_date", "r_date", "sig_date", "entry_date", "exit_date"])
    i0, i1 = max(L - 40, 0), min(ex + 20, len(df) - 1)
    full = df.copy()
    full["ma60"] = full.close.rolling(60).mean()
    p = full.iloc[i0 : i1 + 1]
    xs = np.arange(len(p))
    col = np.where(p.close >= p.open, "#d62728", "#2ca02c")
    lw = 0.4 if compact else 0.6
    ax.vlines(xs, p.low, p.high, color=col, lw=lw)
    ax.bar(xs, (p.close - p.open).abs().clip(lower=p.close * 0.001), bottom=p[["open", "close"]].min(axis=1),
           color=col, width=0.8)
    ax.plot(xs, p.ma60, color="royalblue", lw=0.7)
    axv.bar(xs, p.volume, color=col, width=0.8)
    rel = lambda i: i - i0
    hr = df.high.iloc[R]
    hl_i = R + 1 + int(np.argmin(df.low.iloc[R + 1 : sig].to_numpy()))
    ax.axhline(hr, color="gray", ls="--", lw=0.7)
    ax.axvspan(rel(e) - 0.5, rel(ex) + 0.5, color="gold", alpha=0.25)
    ax.hlines(t["stop"], rel(e), rel(ex), color="black", lw=1)
    fs = 6 if compact else 8
    for i, lab, y, off in [(L, "L", df.high.iloc[L], 6), (R, "R", hr, 6), (CL, "CL", df.low.iloc[CL], -10),
                           (hl_i, "H", df.low.iloc[hl_i], -10)]:
        ax.annotate(lab, (rel(i), y), xytext=(0, off), textcoords="offset points", ha="center", fontsize=fs,
                    color="purple", fontweight="bold")
    ax.annotate("▲", (rel(sig), df.low.iloc[sig]), xytext=(0, -12), textcoords="offset points", ha="center",
                fontsize=fs, color="red", fontproperties=font)
    ax.set_title(f"{t['code']} {name}  進場 {t['entry_date']}  {t['net_pct']:+.1f}%  ({t['exit']}, {t['days']}天)",
                 fontproperties=font, fontsize=8 if compact else 10)
    ax.tick_params(labelsize=5 if compact else 7)
    step = max(len(p) // 6, 1)
    axv.set_xticks(xs[::step])
    axv.set_xticklabels([d.strftime("%y-%m") for d in p.index[::step]], fontsize=5 if compact else 7)
    axv.tick_params(labelsize=5)
    axv.set_yticks([])
    ax.set_xticks([])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--entry", default="e2")
    ap.add_argument("--hold", default="tp20_60")
    a = ap.parse_args()
    font = _setup_cjk_font()
    names = json.load(open("data/stock_list.json"))
    T = pd.concat([pd.read_csv(f"data/cup_handle_trades_{a.entry}_{p}.csv", dtype={"code": str}).assign(prices=d)
                   for p, d in PERIODS.items()])
    T = T[T.hold.astype(str) == a.hold]
    wins = T[T.net_pct > 0].sample(a.n, random_state=a.seed).sort_values("entry_date")
    losses = T[T.net_pct <= 0].sample(a.n, random_state=a.seed).sort_values("entry_date")
    OUT.mkdir(parents=True, exist_ok=True)
    cases = pd.concat([wins.assign(group="win"), losses.assign(group="loss")])
    cases.insert(1, "name", cases.code.map(names))
    cases.drop(columns=["prices"]).to_csv(OUT / "cases.csv", index=False)
    for group, sub in [("win", wins), ("loss", losses)]:
        sheet = plt.figure(figsize=(24, 28))
        gs = sheet.add_gridspec(a.n // 4 * 2, 4, height_ratios=[3, 1] * (a.n // 4), hspace=0.35, wspace=0.12)
        for k, (_, t) in enumerate(sub.iterrows()):
            df = pd.read_parquet(f"{t['prices']}/{t['code']}.parquet")[["open", "high", "low", "close", "volume"]]
            df = df.dropna()
            df = df[(df.close > 0) & (df.volume > 0)]
            df = df[~df.index.duplicated(keep="last")].sort_index()
            nm = names.get(t["code"], "")
            f, (ax, axv) = plt.subplots(2, 1, figsize=(12, 5.5), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
            draw(ax, axv, df, t, nm, font)
            f.savefig(OUT / f"{group}_{k + 1:02d}_{t['code']}_{t['entry_date']}.png", dpi=120, bbox_inches="tight")
            plt.close(f)
            r, c = divmod(k, 4)
            draw(sheet.add_subplot(gs[2 * r, c]), sheet.add_subplot(gs[2 * r + 1, c]), df, t, nm, font, compact=True)
        sheet.suptitle(f"長期杯柄 {a.entry.upper()} {a.hold} — {'成功' if group == 'win' else '失敗'} {a.n} 筆（隨機）",
                       fontproperties=font, fontsize=16)
        sheet.savefig(OUT / f"sheet_{group}.png", dpi=80, bbox_inches="tight")
        plt.close(sheet)
    print(f"成功 {int((T.net_pct > 0).sum())} 筆 / 失敗 {int((T.net_pct <= 0).sum())} 筆中各抽 {a.n}")
    print(cases[["group", "code", "name", "l_date", "r_date", "entry_date", "risk_pct", "net_pct", "exit", "days"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
