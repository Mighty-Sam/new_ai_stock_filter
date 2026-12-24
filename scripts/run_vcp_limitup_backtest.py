"""量縮/波動縮 → 漲停 → 震盪洗盤 → 突破震盪高點 回測（全市場事件研究）。

以 2408 南亞科 2025-09-05 漲停、09-08～09-10 震盪、09-11 突破為原型。

  前提（L-1 日）：--vol-max：10 日均量 / 60 日均量 ≤ 值；--atr-max：ATR10 / ATR60 ≤ 值（未給就不檢查）
  L 日：漲幅 ≥ LIMIT_PCT% 且收在最高（close ≥ high × 0.999）；前 20 日均量 ≥ MIN_AVG_VOL 股
  震盪：L+1 起，K 為 L+2..L+MAX_SHAKE 內第一根 最高 ≥ max(最高[L..K-1]) 的 K 棒，且 K ≥ L+1+MIN_SHAKE
        （L+2 就續創高視為沒有震盪，不做）；L+1..K-1 最低都 ≥ L 最低
  進場：K 日以 max(K 開, 震盪高點) 買進（突破單）；K 開盤鎖漲停跳過
  停損：L+1..K-1 最低；K 日最低 ≤ 停損一律算停損（盤中先後未知，保守）
  出場：持有 hold 根（含進場日）收盤出
營收轉成長 --rev-turn strict：前 3 個月年增都 < 0、最新月 ≥ 10%；loose：上月 < 0、最新月 > 0（同樣以可得日判斷）。
族群共振 --peer-min N：L 日往前 PEER_DAYS 根（含 L）同產業（stock_metadata）其他股票漲停檔數 ≥ N。
營收 --rev-yoy-min：L 日已公布的最新月營收（可得日 = 次月 10 日，MOPS 彙總表）年增 ≥ 值%；無資料不做。
對照組 --control limitup：前提 + L 日成立，L+1 開盤買，停損 L 最低。
只在 [start, end] 內進場（以進場日為準）。統計扣 0.585% 來回成本。
"""

from __future__ import annotations

import argparse
import glob
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

COST = 0.585
LIMIT_PCT = 9.5
MIN_AVG_VOL = 500_000
MIN_SHAKE = 2
MAX_SHAKE = 10
REVENUE_PATH = Path("data/cache/revenue_mops.parquet")


PEER_DAYS = 5
METADATA_PATH = Path("data/stock_metadata.json")


def load_revenue() -> dict:
    """每檔：available_date、yoy、前 1～3 個月的 yoy（依年月對齊，缺月為 NaN）。"""
    r = pd.read_parquet(REVENUE_PATH)
    r = r[r["revenue_last_year"] > 0].copy()
    r["yoy"] = (r["revenue"] / r["revenue_last_year"] - 1) * 100
    r["period"] = r["year"] * 12 + r["month"]
    out = {}
    for code, g in r.groupby("code"):
        g = g.drop_duplicates("period").set_index("period").sort_index()
        full = g.reindex(range(g.index.min(), g.index.max() + 1))
        for k in (1, 2, 3):
            full[f"yoy_l{k}"] = full["yoy"].shift(k)
        full = full.dropna(subset=["available_date"]).sort_values("available_date")
        out[code] = full[["available_date", "yoy", "yoy_l1", "yoy_l2", "yoy_l3"]].reset_index(drop=True)
    return out


def _is_limit_up(df: pd.DataFrame) -> pd.Series:
    prev = df["close"].shift(1)
    return (df["close"] >= prev * (1 + LIMIT_PCT / 100)) & (df["close"] >= df["high"] * 0.999)


def load_peer_counts(paths) -> dict:
    """每檔每日：同產業其他股票在前 PEER_DAYS 根（含當日）的漲停檔次總數。"""
    meta = json.loads(METADATA_PATH.read_text(encoding="utf-8"))["stocks"]
    flags = {}
    for p in paths:
        df = _load(p)
        if df is not None:
            flags[Path(p).stem] = _is_limit_up(df).astype(float)
    lu = pd.DataFrame(flags).sort_index().fillna(0.0)
    win = lu.rolling(PEER_DAYS, min_periods=1).max()  # 窗內有漲停就算一檔
    ind = pd.Series({c: meta.get(c, {}).get("industry") for c in lu.columns})
    out = {}
    for industry, codes in ind.groupby(ind).groups.items():
        total = win[list(codes)].sum(axis=1)
        for c in codes:
            out[c] = total - win[c]
    return out


def _load(path: str) -> pd.DataFrame | None:
    try:
        df = pd.read_parquet(path)
    except Exception:
        return None
    df = df[["open", "high", "low", "close", "volume"]].dropna()
    df = df[(df["close"] > 0) & (df["volume"] > 0)]
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df if len(df) > 80 else None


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
    path, start, end, holds, control, vol_max, atr_max, rev_min, rev, rev_turn, peer_min, peers = args
    df = _load(path)
    if df is None:
        return []
    code = Path(path).stem
    o, h, l, c, v = (df[k].to_numpy(float) for k in ["open", "high", "low", "close", "volume"])
    idx = df.index
    n = len(c)
    s_v = pd.Series(v)
    prior_av20 = s_v.shift(1).rolling(20).mean().to_numpy()
    vol_ratio = (s_v.rolling(10).mean() / s_v.rolling(60).mean()).to_numpy()
    prev_c = pd.Series(c).shift(1)
    tr = pd.concat([pd.Series(h - l), (pd.Series(h) - prev_c).abs(), (pd.Series(l) - prev_c).abs()], axis=1).max(axis=1)
    atr_ratio = (tr.rolling(10).mean() / tr.rolling(60).mean()).to_numpy()
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    if rev_min is not None or rev_turn is not None:
        if rev is None or rev.empty:
            return []
        pos = rev["available_date"].searchsorted(idx, side="right") - 1
        nan_row = {k: float("nan") for k in ["yoy", "yoy_l1", "yoy_l2", "yoy_l3"]}
        rev_rows = rev.to_dict("records")
        rev_asof = [rev_rows[p] if p >= 0 else nan_row for p in pos]
        yoy_asof = [r["yoy"] for r in rev_asof]
    if peer_min is not None:
        if peers is None:
            return []
        peer_asof = peers.reindex(idx).to_numpy()

    def rev_turn_ok(i):
        r = rev_asof[i]
        if rev_turn == "strict":
            return r["yoy"] >= 10 and r["yoy_l1"] < 0 and r["yoy_l2"] < 0 and r["yoy_l3"] < 0
        return r["yoy"] > 0 and r["yoy_l1"] < 0

    def locked_up(i):
        return o[i] >= c[i - 1] * (1 + LIMIT_PCT / 100) and o[i] >= h[i] * 0.999

    events = []
    for L in range(61, n - 2):
        if not (c[L] >= c[L - 1] * (1 + LIMIT_PCT / 100) and c[L] >= h[L] * 0.999):
            continue
        if not prior_av20[L] >= MIN_AVG_VOL:
            continue
        if vol_max is not None and not vol_ratio[L - 1] <= vol_max:
            continue
        if atr_max is not None and not atr_ratio[L - 1] <= atr_max:
            continue
        if rev_min is not None and not yoy_asof[L] >= rev_min:
            continue
        if rev_turn is not None and not rev_turn_ok(L):
            continue
        if peer_min is not None and not peer_asof[L] >= peer_min:
            continue
        info = {"l_date": idx[L].date().isoformat(), "vol_ratio": round(vol_ratio[L - 1], 2),
                "atr_ratio": round(atr_ratio[L - 1], 2)}
        if control == "limitup":
            events.append((L + 1, o[L + 1], l[L], info))
            continue
        K = None
        for k in range(L + 2, min(L + MAX_SHAKE, n - 1) + 1):
            if l[k - 1] < l[L]:
                break
            if h[k] >= h[L : k].max():
                K = k
                break
        if K is None or K < L + 1 + MIN_SHAKE:
            continue
        if locked_up(K):
            continue
        rng_hi = h[L:K].max()
        stop = l[L + 1 : K].min()
        info["shake_days"] = K - L - 1
        events.append((K, max(o[K], rng_hi), stop, info))

    out = []
    for hold in holds:
        busy = -1
        for e, entry, stop, info in events:
            if e <= busy or not (start_ts <= idx[e] <= end_ts):
                continue
            if control == "limitup" and locked_up(e):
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
    ap.add_argument("--vol-max", type=float, default=None)
    ap.add_argument("--atr-max", type=float, default=None)
    ap.add_argument("--rev-yoy-min", type=float, default=None)
    ap.add_argument("--rev-turn", choices=["strict", "loose"], default=None)
    ap.add_argument("--peer-min", type=int, default=None)
    ap.add_argument("--control", choices=["limitup"], default=None)
    a = ap.parse_args()
    holds = [int(x) for x in a.holds.split(",")]
    paths = sorted(p for p in glob.glob("data/cache/prices/*.parquet") if Path(p).stem != "0050")
    revenue = load_revenue() if (a.rev_yoy_min is not None or a.rev_turn) else {}
    peers = load_peer_counts(paths) if a.peer_min is not None else {}
    jobs = [(p, a.start, a.end, holds, a.control, a.vol_max, a.atr_max, a.rev_yoy_min, revenue.get(Path(p).stem),
             a.rev_turn, a.peer_min, peers.get(Path(p).stem)) for p in paths]
    rows = []
    with ProcessPoolExecutor() as ex:
        for r in ex.map(scan_stock, jobs, chunksize=20):
            rows.extend(r)
    t = pd.DataFrame(rows)
    parts = [f"control_{a.control}" if a.control else "flag"]
    if a.vol_max is not None:
        parts.append(f"vol{a.vol_max:g}")
    if a.atr_max is not None:
        parts.append(f"atr{a.atr_max:g}")
    if a.rev_yoy_min is not None:
        parts.append(f"rev{a.rev_yoy_min:g}")
    if a.rev_turn:
        parts.append(f"turn{a.rev_turn}")
    if a.peer_min is not None:
        parts.append(f"peer{a.peer_min}")
    name = "_".join(parts)
    period = f"{a.start.replace('-', '')}_{a.end.replace('-', '')}"
    if not t.empty:
        t.to_csv(f"data/vcp_limitup_backtest_trades_{name}_{period}.csv", index=False)
    summary = {f"hold{h}": summarize(t[t["hold"] == h] if not t.empty else t) for h in holds}
    Path(f"data/vcp_limitup_backtest_summary_{name}_{period}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
