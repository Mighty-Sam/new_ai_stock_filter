"""型態相似度比對：特徵、相似度、樣板存取、回測命中規則、推播文字。"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.backtest.pattern_match_backtest import ALL_TEMPLATES, backtest_frame, detect_hits
from src.screener import pattern_match as pm
from src.screener.pattern_match import (
    PM_MIN_BARS,
    PM_MIN_SCORE,
    PM_WINDOW,
    PatternFrame,
    build_template,
    excluded_span,
    load_templates,
    match_at,
    save_templates,
    similarity,
)


def make_df(n: int = 260, seed: int = 0, price: float = 50.0, volume: float = 500_000) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = price * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    opens = np.concatenate(([close[0]], close[:-1]))
    high = np.maximum(opens, close) * (1 + rng.uniform(0, 0.01, n))
    low = np.minimum(opens, close) * (1 - rng.uniform(0, 0.01, n))
    vol = volume * np.exp(rng.normal(0, 0.5, n))
    idx = pd.bdate_range("2024-01-01", periods=n)
    return pd.DataFrame({"open": opens, "high": high, "low": low, "close": close, "volume": vol}, index=idx)


def test_self_similarity_is_100():
    f = PatternFrame(make_df())
    feats = f.features_at(len(f) - 1)
    assert similarity(feats, feats) == pytest.approx(100.0)
    assert f.scores(feats)[-1] == pytest.approx(100.0)


def test_scale_invariance_price_and_volume():
    df = make_df(seed=1)
    scaled = df.copy()
    scaled[["open", "high", "low", "close"]] *= 2
    scaled["volume"] *= 10
    a = PatternFrame(df).features_at(len(df) - 1)
    b = PatternFrame(scaled).features_at(len(df) - 1)
    assert similarity(a, b) == pytest.approx(100.0, abs=1e-6)


def test_different_patterns_score_lower():
    base = make_df(seed=2)
    a = PatternFrame(base).features_at(len(base) - 1)
    up = base.copy()
    trend = np.linspace(1.0, 2.0, len(up))  # 疊上強勢上漲，形狀與原本不同
    up[["open", "high", "low", "close"]] = up[["open", "high", "low", "close"]].mul(trend, axis=0)
    b = PatternFrame(up).features_at(len(up) - 1)
    assert similarity(a, b) < 90
    other = PatternFrame(make_df(seed=99)).features_at(len(base) - 1)
    assert similarity(a, other) < 90


def test_vectorized_scores_match_pairwise_similarity():
    f = PatternFrame(make_df(seed=3))
    tf = PatternFrame(make_df(seed=4)).features_at(200)
    scores = f.scores(tf)
    for i in (f.first, f.first + 17, len(f) - 1):
        assert scores[i] == pytest.approx(similarity(f.features_at(i), tf))
    assert np.isnan(scores[f.first - 1])


def test_not_enough_bars_returns_none():
    df = make_df(n=PM_MIN_BARS - 1)
    f = PatternFrame(df)
    assert f.features_at(len(f) - 1) is None
    assert np.isnan(f.scores(PatternFrame(make_df()).features_at(200))).all()
    assert PatternFrame(make_df(n=PM_MIN_BARS)).features_at(PM_MIN_BARS - 1) is not None
    with pytest.raises(ValueError):
        build_template("TEST", df, df.index[-1].date())


def test_constant_volume_has_no_shape_but_no_nan():
    df = make_df(seed=5)
    df["volume"] = 300_000.0
    feats = PatternFrame(df).features_at(len(df) - 1)
    assert np.all(feats.volume == 0)
    assert np.isfinite(similarity(feats, feats))


def test_features_use_only_data_up_to_end_date():
    df = make_df(seed=6)
    end = df.index[200]
    t = build_template("TEST", df, end.date())
    t_cut = build_template("TEST", df.loc[:end], end.date())
    assert similarity(t.features, t_cut.features) == pytest.approx(100.0)
    assert t.end_date == end.date()
    assert len(t.ohlcv) == pm.PM_CHART_BARS and t.ohlcv.index[-1] == end


def test_template_on_non_trading_day_uses_previous_bar():
    df = make_df(seed=7)
    friday = df.index[df.index.dayofweek == 4][-5]
    t = build_template("TEST", df, (friday + pd.Timedelta(days=1)).date())  # 週六
    assert t.end_date == friday.date()


def test_template_json_round_trip(tmp_path):
    df = make_df(seed=8)
    t = build_template("1234", df, df.index[-1].date(), note="測試")
    path = tmp_path / "tpl.json"
    save_templates([t], path)
    (back,) = load_templates(path)
    assert back.id == t.id and back.note == "測試"
    assert similarity(back.features, t.features) == pytest.approx(100.0, abs=1e-3)
    assert back.ohlcv.shape == t.ohlcv.shape
    assert back.ohlcv.index[-1] == t.ohlcv.index[-1]


def test_match_at_excludes_template_stock_own_window():
    df = make_df(seed=9)
    t = build_template("1111", df, df.index[200].date())
    f = PatternFrame(df)
    assert match_at(f, 200, "1111", [t]) is None  # 自己比自己 → 排除
    assert match_at(f, 200, "2222", [t]).score == pytest.approx(100.0)
    lo, hi = excluded_span(f, "1111", t)
    assert lo == 200 - PM_WINDOW and hi == 200 + PM_WINDOW
    assert excluded_span(f, "2222", t) is None


def test_excluded_span_ignores_far_away_template_date():
    df = make_df(seed=10)
    t = build_template("1111", df, df.index[200].date())
    later = PatternFrame(make_df(seed=10).set_axis(pd.bdate_range("2030-01-01", periods=len(df))))
    assert excluded_span(later, "1111", t) is None


def test_match_at_picks_best_template():
    df = make_df(seed=11)
    good = build_template("A", df, df.index[-1].date())
    other = build_template("B", make_df(seed=12), make_df(seed=12).index[-1].date())
    hit = match_at(PatternFrame(df), len(df) - 1, "ZZZZ", [other, good])
    assert hit.template.id == good.id
    assert set(hit.scores_by_template) == {good.id, other.id}
    assert len(hit.review_notes) == 3


def test_detect_hits_cooldown():
    scores = np.full(100, 50.0)
    scores[[10, 11, 12, 25, 31, 60]] = 90
    eligible = np.ones(100, dtype=bool)
    assert detect_hits(scores, eligible, 80, cooldown=20) == [10, 31, 60]
    eligible[10] = False
    assert detect_hits(scores, eligible, 80, cooldown=20) == [11, 31, 60]
    scores[60] = np.nan
    assert detect_hits(scores, eligible, 80, cooldown=20) == [11, 31]


def test_backtest_frame_excludes_self_and_enters_next_open():
    df = make_df(n=320, seed=13)
    end = df.index[220]
    t = build_template("1111", df, end.date())
    th_self, _, _ = backtest_frame("1111", df, [t], df.index[0].date(), df.index[-1].date(), threshold=99.9)
    assert th_self[t.id] == [] and th_self[ALL_TEMPLATES] == []
    # 另一檔同樣走勢、但日期在三年後（不在樣板期間內）
    other = df.set_axis(pd.bdate_range("2028-01-03", periods=len(df)))
    th, _, base = backtest_frame("2222", other, [t], other.index[0].date(), other.index[-1].date(), threshold=99.9)
    (hit,) = th[t.id]
    assert hit.signal_date == other.index[220].date() and hit.score == pytest.approx(100.0)
    assert hit.entry_date == other.index[221].date()
    assert hit.entry_price == pytest.approx(other["open"].iloc[221], rel=1e-4)
    assert hit.fwd20_pct == pytest.approx((other["close"].iloc[240] / other["open"].iloc[221] - 1) * 100, abs=0.01)
    assert th[ALL_TEMPLATES][0].signal_date == other.index[220].date()
    assert base["n_fwd20"] > 0


def test_backtest_excludes_template_period_for_every_stock():
    df = make_df(n=320, seed=13)
    t = build_template("1111", df, df.index[220].date())
    th, buckets, base = backtest_frame("2222", df, [t], df.index[0].date(), df.index[-1].date(), threshold=99.9)
    assert th[t.id] == [] and th[ALL_TEMPLATES] == []  # 同一段時間，即使形狀完全一樣也不算
    assert all(not (200 - PM_WINDOW <= list(df.index).index(pd.Timestamp(h.signal_date)) <= 260) for h in buckets[t.id])
    other = df.set_axis(pd.bdate_range("2028-01-03", periods=len(df)))
    _, _, base_far = backtest_frame("2222", other, [t], other.index[0].date(), other.index[-1].date(), threshold=99.9)
    assert base["n_fwd20"] < base_far["n_fwd20"]  # 基準也排除樣板期間


def test_multi_template_backtest_excludes_every_template_period():
    """多樣板回測：樣板 A 的期間對樣板 B 與「全部樣板」的命中也要排除，跟基準一致。"""
    df = make_df(n=900, seed=21)
    a = build_template("1111", df, df.index[400].date())
    b = build_template("3333", df, df.index[700].date())
    th, buckets, _ = backtest_frame("2222", df, [a, b], df.index[0].date(), df.index[-1].date(), threshold=0.0)
    idx = list(df.index)
    for tid in (a.id, b.id, ALL_TEMPLATES):
        for h in th[tid] + buckets[tid]:
            i = idx.index(pd.Timestamp(h.signal_date))
            assert not (400 - PM_WINDOW <= i <= 440) and not (700 - PM_WINDOW <= i <= 740)
    assert th[b.id]  # 其他日子仍有命中


def test_load_templates_strict_raises_instead_of_dropping(tmp_path):
    import json

    bad = tmp_path / "bad.json"
    bad.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError):
        load_templates(bad, strict=True)
    df = make_df(seed=22)
    good = build_template("1234", df, df.index[-1].date())
    path = tmp_path / "mixed.json"
    save_templates([good], path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["templates"].append({"stock_code": "9999", "end_date": "2025-01-01"})
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError):
        load_templates(path, strict=True)


def test_cli_write_commands_refuse_to_overwrite_unreadable_file(tmp_path, monkeypatch):
    import importlib.util
    import sys
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("run_pattern_match_cli", Path("scripts/run_pattern_match.py"))
    cli = importlib.util.module_from_spec(spec)
    monkeypatch.setattr(sys, "argv", ["x"])
    spec.loader.exec_module(cli)
    df = make_df(seed=23)
    good = build_template("1234", df, df.index[-1].date())
    path = tmp_path / "tpl.json"
    save_templates([good], path)
    text = path.read_text(encoding="utf-8").replace("]}", "]},", 1)  # 弄壞 JSON
    path.write_text(text, encoding="utf-8")
    monkeypatch.setattr(cli, "load_templates", lambda strict=False: load_templates(path, strict=strict))
    monkeypatch.setattr(cli, "save_templates", lambda ts: pytest.fail("不應寫入"))
    assert cli.cmd_remove(good.id) == 1
    assert cli.cmd_set_enabled(good.id, False) == 1
    assert path.read_text(encoding="utf-8") == text


def test_score_buckets_detect_each_level_independently():
    from src.backtest import pattern_match_backtest as bt

    scores = np.full(200, 40.0)
    scores[130:136] = [56, 61, 66, 72, 76, 74]  # 逐日爬升的一段
    eligible = np.ones(200, dtype=bool)
    firsts = {}
    for lo, hi in bt.PM_SCORE_BUCKETS:
        hits = detect_hits(scores, eligible & (scores < hi), lo)
        firsts[(lo, hi)] = [scores[i] for i in hits]
    assert firsts[(55, 60)] == [56] and firsts[(60, 65)] == [61] and firsts[(65, 70)] == [66]
    assert firsts[(70, 75)] == [72] and firsts[(75, 101)] == [76]


def test_backtest_frame_respects_liquidity():
    df = make_df(n=320, seed=14, volume=50_000)  # 均量約 50 張 < 200 張
    t = build_template("1111", df, df.index[220].date())
    th, _, base = backtest_frame("2222", df, [t], df.index[0].date(), df.index[-1].date(), threshold=99.9)
    assert th[t.id] == [] and base["n_fwd20"] == 0


def test_push_summary_and_line_text():
    from src.notify.telegram_client import TelegramClient

    df = make_df(seed=15)
    t = build_template("4722", df, df.index[-1].date(), note="國精化")
    hit = match_at(PatternFrame(df), len(df) - 1, "1234", [t])
    client = TelegramClient("t", "c")
    text = client.format_pattern_summary([hit], {"1234": "甲公司"}, "2026/12/23", 1, candidates=3)
    assert "🔍 型態相似度比對" in text and "觀察名單" in text
    assert "1234 甲公司｜100 分（最像 4722 " in text and "國精化" in text
    assert f"≥ {PM_MIN_SCORE:g} 分 3 檔，列出前 1 檔" in text
    custom = client.format_pattern_summary([hit], {}, "2026/12/23", 1, candidates=3, min_score=62.5)
    assert "≥ 62.5 分 3 檔" in custom
    empty = client.format_pattern_summary([], {}, "2026/12/23", 2)
    assert "今日沒有與樣板相似的個股" in empty


def test_plot_pattern_pair_writes_png(tmp_path):
    from src.chart.candlestick import plot_pattern_pair

    df = make_df(seed=16)
    t = build_template("4722", df, df.index[200].date())
    out = plot_pattern_pair(t.ohlcv, t.label, df, "1234", "甲", 88.0, tmp_path / "x.png", review_notes=["a", "b"])
    assert out.exists() and out.stat().st_size > 0


def test_load_templates_tolerates_corrupt_file(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("", encoding="utf-8")
    assert load_templates(bad) == []
    df = make_df(seed=17)
    good = build_template("1234", df, df.index[-1].date())
    path = tmp_path / "mixed.json"
    save_templates([good], path)
    import json

    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["templates"].append({"stock_code": "9999", "end_date": "2025-01-01"})  # 缺特徵
    path.write_text(json.dumps(raw), encoding="utf-8")
    assert [t.id for t in load_templates(path)] == [good.id]


def test_enabled_flag_round_trip_and_scan_filter(tmp_path, monkeypatch):
    df = make_df(seed=18)
    on = build_template("1111", df, df.index[-1].date())
    off = build_template("2222", df, df.index[-2].date())
    off.enabled = False
    path = tmp_path / "tpl.json"
    save_templates([on, off], path)
    loaded = load_templates(path)
    assert [t.enabled for t in loaded] == [True, False]

    seen = {}

    def fake_run(process_stock, **kwargs):
        seen["templates"] = process_stock.keywords["templates"]
        from src.screener.scan_runner import ScanRun

        return ScanRun(results=[], price_data={}, scan_date=date(2026, 12, 23), is_trading_day=True, total_codes=0)

    monkeypatch.setattr(pm, "load_templates", lambda: loaded)
    monkeypatch.setattr(pm, "run_market_scan", fake_run)
    out = pm.scan_pattern_match(trading_day=True)
    assert [t.id for t in seen["templates"]] == [on.id]
    assert out.template_count == 1 and out.min_score == PM_MIN_SCORE
