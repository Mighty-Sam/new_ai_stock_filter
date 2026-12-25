#!/usr/bin/env python3
"""台股均線回踩選股 — 主程式入口。"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import date
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from src.backtest.historical import get_or_run_backtest
from src.backtest.tracker import ForwardTracker
from src.chart.candlestick import plot_candlestick, plot_pattern_pair
from src.chart.cohort_charts import build_cohort_charts
from src.data.institutional import fetch_institutional_flows
from src.data.price_fetcher import PriceFetcher
from src.data.stock_list import get_stock_list
from src.data.stock_metadata import get_stock_metadata, lookup_metadata
from src.notify.telegram_client import TelegramClient
from src.screener.accumulation import scan_accumulation
from src.screener.base_retest import latest_hits, scan_base_retest
from src.screener.cup_handle import latest_hits as latest_cup_hits, scan_cup_handle
from src.screener.high_base import scan_high_base
from src.screener.limit_up_contraction import scan_limit_up_contraction
from src.screener.optimized_filter import filter_optimized
from src.screener.pattern_match import scan_pattern_match
from src.screener.scanner import scan_market
from src.screener.sector_summary import format_rotation_block, format_theme_rotation_block
from src.screener.shadow_reversal import scan_shadow_reversal
from src.screener.strong_pullback_recovery import scan_strong_pullback_recovery
from src.screener.theme_scanner import scan_theme_momentum
from src.screener.volume_surge import scan_volume_surge
from src.screener.w_bottom import scan_w_bottom

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="台股均線回踩選股")
    parser.add_argument("--dry-run", action="store_true", help="不推播 Telegram，僅輸出結果")
    parser.add_argument("--limit", type=int, default=None, help="限制掃描檔數（測試用）")
    parser.add_argument(
        "--backtest-limit",
        type=int,
        default=None,
        help="限制回測檔數（測試用；不影響今日掃描）",
    )
    parser.add_argument("--workers", type=int, default=8, help="平行執行緒數")
    parser.add_argument("--output-dir", type=str, default="output", help="圖表輸出目錄")
    parser.add_argument("--skip-trading-check", action="store_true", help="略過非交易日檢查")
    parser.add_argument("--refresh-backtest", action="store_true", help="強制重跑 3 年歷史回測（離線分析用）")
    parser.add_argument("--skip-backtest", action="store_true", help="跳過歷史回測")
    parser.add_argument(
        "--grade-a-only",
        action="store_true",
        help="僅輸出/推播 A 級（v2 嚴選）",
    )
    parser.add_argument(
        "--legacy-v1-all",
        action="store_true",
        help="使用優化前規則（全部 A+B，不套用優化篩選）",
    )
    parser.add_argument(
        "--skip-theme",
        action="store_true",
        help="略過低位題材動能選股",
    )
    parser.add_argument(
        "--enable-theme",
        action="store_true",
        help="啟用低位題材動能選股推播",
    )
    parser.add_argument(
        "--skip-volume-surge",
        action="store_true",
        help="略過爆量價穩選股（測試用）",
    )
    parser.add_argument(
        "--skip-w-bottom",
        action="store_true",
        help="略過 N漲W底假跌破選股（測試用）",
    )
    parser.add_argument(
        "--skip-limit-up",
        action="store_true",
        help="略過漲停量縮整理選股（測試用）",
    )
    parser.add_argument(
        "--skip-shadow-reversal",
        action="store_true",
        help="略過長下影線反轉選股（測試用）",
    )
    parser.add_argument(
        "--skip-spr",
        action="store_true",
        help="略過強勢股長黑收復均線選股（測試用）",
    )
    parser.add_argument(
        "--skip-high-base",
        action="store_true",
        help="略過高檔收斂洗盤（資安/PQC 優先）選股",
    )
    parser.add_argument(
        "--skip-accumulation",
        action="store_true",
        help="略過量增價平吃貨 → 放量突破選股",
    )
    parser.add_argument(
        "--skip-pattern",
        action="store_true",
        help="略過型態相似度比對（以圖搜圖，樣板見 data/pattern_templates.json）",
    )
    parser.add_argument(
        "--skip-base-retest",
        action="store_true",
        help="預設流程中略過三重底回踩（登記版）掃描與推播",
    )
    parser.add_argument(
        "--skip-cup-handle",
        action="store_true",
        help="預設流程中略過長期杯柄突破（前瞻觀察）掃描與推播",
    )
    parser.add_argument(
        "--all-strategies",
        action="store_true",
        help=(
            "跑全部策略（均線回踩、爆量價穩、W 底、漲停量縮、長下影、SPR、高檔收斂、吃貨突破、以圖搜圖）；"
            "預設只推播保留期驗證最好的高檔收斂高勝率組合，上面的 --skip-* 只在此模式有作用"
        ),
    )
    return parser.parse_args()


def run_base_retest(args: argparse.Namespace, stock_names: dict) -> None:
    """三重底回踩（登記版，保留期 2017-03～2021-12 PF 2.04）：今日訊號 + 觀察名單。"""
    if args.skip_base_retest:
        return
    try:
        output_dir = Path(args.output_dir) / "base_retest"
        output_dir.mkdir(parents=True, exist_ok=True)
        scan = scan_base_retest(max_workers=args.workers, stock_limit=args.limit, trading_day=True)
        hits = latest_hits(scan)
        scan_date = max((h.as_of for h in hits), default=scan.scan_date.isoformat())
        if hits:
            pd.DataFrame([h.to_dict() for h in hits]).to_csv(output_dir / f"base_retest_{scan_date}.csv", index=False)
        chart_paths = {}
        fetcher = PriceFetcher()
        for h in hits:
            if h.kind != "signal":
                continue
            df = fetcher.fetch(h.code, days=200)
            if df is not None:
                chart_paths[h.code] = plot_candlestick(
                    df=df,
                    stock_code=h.code,
                    stock_name=stock_names.get(h.code, ""),
                    signal_date=pd.Timestamp(h.k_date),
                    output_path=output_dir / f"{h.code}.png",
                )
        logger.info(
            "三重底回踩：訊號 %d 檔、觀察 %d 檔",
            sum(h.kind == "signal" for h in hits),
            sum(h.kind == "setup" for h in hits),
        )
        client = TelegramClient()
        date_label = scan_date.replace("-", "/")
        if args.dry_run:
            print(client.format_base_retest_summary(hits, stock_names, date_label))
            return
        client.notify_base_retest_results(hits, stock_names, date_label, chart_paths=chart_paths)
    except Exception:  # 不影響前面已完成的推播
        logger.exception("三重底回踩掃描失敗")


def run_cup_handle(args: argparse.Namespace, stock_names: dict) -> None:
    """長期杯柄突破（clear100 變體，回測 PF 1.70，前瞻觀察）：今日訊號 + 觀察名單。"""
    if args.skip_cup_handle:
        return
    try:
        output_dir = Path(args.output_dir) / "cup_handle"
        output_dir.mkdir(parents=True, exist_ok=True)
        scan = scan_cup_handle(max_workers=args.workers, stock_limit=args.limit, trading_day=True)
        hits = latest_cup_hits(scan)
        scan_date = max((h.as_of for h in hits), default=scan.scan_date.isoformat())
        if hits:
            pd.DataFrame([h.to_dict() for h in hits]).to_csv(output_dir / f"cup_handle_{scan_date}.csv", index=False)
        chart_paths = {}
        fetcher = PriceFetcher()
        for h in hits:
            if h.kind != "signal":
                continue
            df = fetcher.fetch(h.code, days=900, min_rows=1)
            if df is not None:
                bars = int((df.index >= pd.Timestamp(h.l_date)).sum()) + 30  # 畫出整個杯身
                chart_paths[h.code] = plot_candlestick(
                    df=df,
                    stock_code=h.code,
                    stock_name=stock_names.get(h.code, ""),
                    signal_date=pd.Timestamp(h.as_of),
                    output_path=output_dir / f"{h.code}.png",
                    bars=bars,
                )
        logger.info(
            "長期杯柄：訊號 %d 檔、觀察 %d 檔",
            sum(h.kind == "signal" for h in hits),
            sum(h.kind == "setup" for h in hits),
        )
        client = TelegramClient()
        date_label = scan_date.replace("-", "/")
        if args.dry_run:
            print(client.format_cup_handle_summary(hits, stock_names, date_label))
            return
        client.notify_cup_handle_results(hits, stock_names, date_label, chart_paths=chart_paths)
    except Exception:  # 不影響前面已完成的推播
        logger.exception("長期杯柄掃描失敗")


def run_high_win_only(args: argparse.Namespace) -> int:
    """預設推播：只跑高檔收斂、只推高勝率組合（保留期 2017/6–2020 扣成本 PF 1.55，目前驗證最好的策略）。"""
    output_dir = Path(args.output_dir) / "high_base"
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata = get_stock_metadata()
    scan = scan_high_base(max_workers=args.workers, stock_limit=args.limit, metadata=metadata)
    if not scan.is_trading_day and not args.skip_trading_check:
        msg = f"今日 ({scan.scan_date}) 非交易日，略過掃描。"
        logger.info(msg)
        if not args.dry_run:
            TelegramClient().send_message(f"🎯 高檔收斂｜高勝率組合\n{msg}")
        return 0

    stock_names = get_stock_list()
    picks = [s for s in scan.all_hits if s.is_high_win_setup]
    chart_paths = {}
    for s in picks:
        df = scan.price_data.get(s.stock_code)
        if df is None:
            continue
        chart_paths[s.stock_code] = plot_candlestick(
            df=df,
            stock_code=s.stock_code,
            stock_name=stock_names.get(s.stock_code, ""),
            signal_date=s.signal_date,
            output_path=output_dir / f"{s.stock_code}.png",
            grade=None,
            review_notes=s.review_notes,
        )
        logger.info(
            "高勝率組合: %s %s | %s | 收盤 %.2f | 停損 %.2f（%.1f%%）",
            s.stock_code,
            stock_names.get(s.stock_code, ""),
            s.kind_label,
            s.close,
            s.stop_loss_price,
            s.risk_pct,
        )

    chip_flows = (
        fetch_institutional_flows([s.stock_code for s in picks], end_date=scan.scan_date) if picks else {}
    )
    scan_date_str = scan.scan_date.strftime("%Y/%m/%d")
    client = TelegramClient()
    common = dict(
        theme_hits=scan.theme_hits,
        other_hits=scan.other_hits,
        excluded=scan.excluded,
        stock_names=stock_names,
        scan_date=scan_date_str,
        metadata=metadata,
        chip_flows=chip_flows,
        checks_skipped=scan.checks_skipped,
        high_win_only=True,
    )
    logger.info("高檔收斂 %d 檔，其中高勝率組合 %d 檔", len(scan.all_hits), len(picks))
    if args.dry_run:
        print(client.format_high_base_summary(**common))
    else:
        client.notify_high_base_results(chart_paths=chart_paths, **common)
    run_base_retest(args, stock_names)
    run_cup_handle(args, stock_names)
    return 0


def main() -> int:
    load_dotenv()
    args = parse_args()
    if not args.all_strategies:
        return run_high_win_only(args)
    skip_theme = args.skip_theme or not args.enable_theme

    output_dir = Path(args.output_dir)
    ma_output_dir = output_dir
    theme_output_dir = output_dir / "theme"
    volume_output_dir = output_dir / "volume_surge"
    w_bottom_output_dir = output_dir / "w_bottom"
    limit_up_output_dir = output_dir / "limit_up_contraction"
    shadow_reversal_output_dir = output_dir / "shadow_reversal"
    spr_output_dir = output_dir / "strong_pullback_recovery"
    high_base_output_dir = output_dir / "high_base"
    accumulation_output_dir = output_dir / "accumulation"
    pattern_output_dir = output_dir / "pattern_match"
    cohort_output_dir = output_dir / "cohort"
    ma_output_dir.mkdir(parents=True, exist_ok=True)
    theme_output_dir.mkdir(parents=True, exist_ok=True)
    volume_output_dir.mkdir(parents=True, exist_ok=True)
    w_bottom_output_dir.mkdir(parents=True, exist_ok=True)
    limit_up_output_dir.mkdir(parents=True, exist_ok=True)
    shadow_reversal_output_dir.mkdir(parents=True, exist_ok=True)
    spr_output_dir.mkdir(parents=True, exist_ok=True)
    high_base_output_dir.mkdir(parents=True, exist_ok=True)
    accumulation_output_dir.mkdir(parents=True, exist_ok=True)
    pattern_output_dir.mkdir(parents=True, exist_ok=True)
    cohort_output_dir.mkdir(parents=True, exist_ok=True)

    metadata = get_stock_metadata()
    scan = scan_market(max_workers=args.workers, stock_limit=args.limit)
    v1_total = len(scan.results)

    if not scan.is_trading_day and not args.skip_trading_check:
        msg = f"今日 ({scan.scan_date}) 非交易日，略過掃描。"
        logger.info(msg)
        if not args.dry_run:
            TelegramClient().send_message(f"📊 台股均線回踩選股（優化版）\n{msg}")
        return 0

    if args.grade_a_only:
        results = scan.grade_a
    elif args.legacy_v1_all:
        results = scan.results
    else:
        results = filter_optimized(scan.results)
        logger.info(
            "優化篩選：%d 檔（原 v1 共 %d 檔）",
            len(results),
            v1_total,
        )

    theme_scan = None
    if not skip_theme:
        theme_scan = scan_theme_momentum(
            max_workers=args.workers,
            stock_limit=args.limit,
            trading_day=scan.is_trading_day,
        )

    volume_scan = None
    if not args.skip_volume_surge:
        volume_scan = scan_volume_surge(
            max_workers=args.workers,
            stock_limit=args.limit,
            trading_day=scan.is_trading_day,
        )

    w_bottom_scan = None
    if not args.skip_w_bottom:
        w_bottom_scan = scan_w_bottom(
            max_workers=args.workers,
            stock_limit=args.limit,
            trading_day=scan.is_trading_day,
        )

    limit_up_scan = None
    if not args.skip_limit_up:
        limit_up_scan = scan_limit_up_contraction(
            max_workers=args.workers,
            stock_limit=args.limit,
            trading_day=scan.is_trading_day,
        )

    shadow_reversal_scan = None
    if not args.skip_shadow_reversal:
        shadow_reversal_scan = scan_shadow_reversal(
            max_workers=args.workers,
            stock_limit=args.limit,
            trading_day=scan.is_trading_day,
        )

    spr_scan = None
    if not args.skip_spr:
        spr_scan = scan_strong_pullback_recovery(
            max_workers=args.workers,
            stock_limit=args.limit,
            trading_day=scan.is_trading_day,
        )

    high_base_scan = None
    if not args.skip_high_base:
        high_base_scan = scan_high_base(
            max_workers=args.workers,
            stock_limit=args.limit,
            trading_day=scan.is_trading_day,
            metadata=metadata,
        )

    accumulation_scan = None
    if not args.skip_accumulation:
        accumulation_scan = scan_accumulation(
            max_workers=args.workers,
            stock_limit=args.limit,
            trading_day=scan.is_trading_day,
        )

    pattern_scan = None
    if not args.skip_pattern:
        try:
            pattern_scan = scan_pattern_match(
                max_workers=args.workers,
                stock_limit=args.limit,
                trading_day=scan.is_trading_day,
            )
        except Exception:  # 選用功能，失敗不能拖垮其他策略的推播
            logger.exception("型態相似度比對失敗，略過")

    stock_names = get_stock_list()
    chart_paths = {}
    theme_chart_paths = {}
    volume_chart_paths = {}
    w_bottom_chart_paths = {}
    limit_up_chart_paths = {}
    shadow_reversal_chart_paths = {}
    spr_chart_paths = {}
    high_base_chart_paths = {}
    accumulation_chart_paths = {}
    pattern_chart_paths = {}

    for graded in results:
        result = graded.result
        name = stock_names.get(result.stock_code, "")
        df = scan.price_data.get(result.stock_code)
        if df is None:
            continue
        path = plot_candlestick(
            df=df,
            stock_code=result.stock_code,
            stock_name=name,
            signal_date=result.signal_date,
            output_path=ma_output_dir / f"{result.stock_code}.png",
            grade=graded.grade,
            review_notes=graded.review_notes,
        )
        chart_paths[result.stock_code] = path
        logger.info(
            "符合 [%s]: %s %s | 漲幅 %.1f%% | 回踩 %s",
            graded.grade,
            result.stock_code,
            name,
            result.gain_pct,
            result.retest_ma,
        )

    if theme_scan is not None:
        for tr in theme_scan.results:
            name = stock_names.get(tr.stock_code, "")
            df = theme_scan.price_data.get(tr.stock_code)
            if df is None:
                continue
            path = plot_candlestick(
                df=df,
                stock_code=tr.stock_code,
                stock_name=name,
                signal_date=tr.signal_date,
                output_path=theme_output_dir / f"{tr.stock_code}.png",
                grade=None,
                review_notes=tr.review_notes,
            )
            theme_chart_paths[tr.stock_code] = path
            logger.info(
                "題材動能: %s %s | 20日漲幅 %.1f%% | 市值 %.1f億",
                tr.stock_code,
                name,
                tr.gain_20d_pct,
                tr.market_cap_billions,
            )

    if volume_scan is not None:
        for vr in volume_scan.results:
            name = stock_names.get(vr.stock_code, "")
            df = volume_scan.price_data.get(vr.stock_code)
            if df is None:
                continue
            path = plot_candlestick(
                df=df,
                stock_code=vr.stock_code,
                stock_name=name,
                signal_date=vr.signal_date,
                output_path=volume_output_dir / f"{vr.stock_code}.png",
                grade=None,
                review_notes=vr.review_notes,
            )
            volume_chart_paths[vr.stock_code] = path
            logger.info(
                "爆量價穩: %s %s | 當日漲幅 %.2f%% | 量 %.1f×/%.1f×",
                vr.stock_code,
                name,
                vr.daily_gain_pct,
                vr.vol_ratio_5d,
                vr.vol_ratio_20d,
            )

    if w_bottom_scan is not None:
        for wr in w_bottom_scan.results:
            name = stock_names.get(wr.stock_code, "")
            df = w_bottom_scan.price_data.get(wr.stock_code)
            if df is None:
                continue
            path = plot_candlestick(
                df=df,
                stock_code=wr.stock_code,
                stock_name=name,
                signal_date=wr.signal_date,
                output_path=w_bottom_output_dir / f"{wr.stock_code}.png",
                grade=None,
                review_notes=wr.review_notes,
            )
            w_bottom_chart_paths[wr.stock_code] = path
            logger.info(
                "N漲W底假跌破: %s %s | 前波漲幅 %.1f%% | 停利 %.2f | 停損 %.2f",
                wr.stock_code,
                name,
                wr.rally_pct,
                wr.take_profit_price,
                wr.stop_loss_price,
            )

    if limit_up_scan is not None:
        for lr in limit_up_scan.results:
            name = stock_names.get(lr.stock_code, "")
            df = limit_up_scan.price_data.get(lr.stock_code)
            if df is None:
                continue
            path = plot_candlestick(
                df=df,
                stock_code=lr.stock_code,
                stock_name=name,
                signal_date=lr.signal_date,
                output_path=limit_up_output_dir / f"{lr.stock_code}.png",
                grade=None,
                review_notes=lr.review_notes,
            )
            limit_up_chart_paths[lr.stock_code] = path
            logger.info(
                "漲停量縮整理: %s %s | 漲停 +%.1f%% | 量縮 %.2f× | 停損 %.2f",
                lr.stock_code,
                name,
                lr.day1_gain_pct,
                lr.contraction_ratio,
                lr.stop_loss_price,
            )

    if shadow_reversal_scan is not None:
        for sr in shadow_reversal_scan.results:
            name = stock_names.get(sr.stock_code, "")
            df = shadow_reversal_scan.price_data.get(sr.stock_code)
            if df is None:
                continue
            path = plot_candlestick(
                df=df,
                stock_code=sr.stock_code,
                stock_name=name,
                signal_date=sr.signal_date,
                output_path=shadow_reversal_output_dir / f"{sr.stock_code}.png",
                grade=None,
                review_notes=sr.review_notes,
            )
            shadow_reversal_chart_paths[sr.stock_code] = path
            logger.info(
                "長下影線反轉: %s %s | 下影線佔比 %.1f%% | 往前22K漲幅 %.1f%% | 停損 %.2f",
                sr.stock_code,
                name,
                sr.lower_shadow_ratio * 100,
                sr.lookback_gain_pct,
                sr.stop_loss_price,
            )

    if spr_scan is not None:
        for sp in spr_scan.signals:
            if not sp.main_list:
                continue
            name = stock_names.get(sp.stock_code, "")
            df = spr_scan.price_data.get(sp.stock_code)
            if df is None:
                continue
            path = plot_candlestick(
                df=df,
                stock_code=sp.stock_code,
                stock_name=name,
                signal_date=sp.signal_date,
                output_path=spr_output_dir / f"{sp.stock_code}.png",
                grade=sp.grade,
                review_notes=sp.review_notes,
            )
            spr_chart_paths[sp.stock_code] = path
            logger.info(
                "長黑收復均線: %s %s | %s %.0f 分 | T0 %s 量比 %.2f | %d 日收復",
                sp.stock_code,
                name,
                sp.grade,
                sp.score,
                sp.t0_date.date(),
                sp.volume_ratio,
                sp.recovery_days,
            )

    if high_base_scan is not None:
        # 題材股全部畫圖；其他族群只畫可進場的（不含觀察），最多 10 張
        chart_targets = high_base_scan.theme_hits + [
            s for s in high_base_scan.other_hits if s.is_trade
        ][:10]
        for hb in chart_targets:
            name = stock_names.get(hb.stock_code, "")
            df = high_base_scan.price_data.get(hb.stock_code)
            if df is None:
                continue
            path = plot_candlestick(
                df=df,
                stock_code=hb.stock_code,
                stock_name=name,
                signal_date=hb.signal_date,
                output_path=high_base_output_dir / f"{hb.stock_code}.png",
                grade=None,
                review_notes=hb.review_notes,
            )
            high_base_chart_paths[hb.stock_code] = path
            logger.info(
                "高檔收斂洗盤: %s %s | %s | 收盤 %.2f | 停損 %.2f | 題材=%s",
                hb.stock_code,
                name,
                hb.kind_label,
                hb.close,
                hb.stop_loss_price,
                hb.theme,
            )

    if accumulation_scan is not None:
        # 只畫今日突破；吃貨中只列文字
        for acc in accumulation_scan.breakouts:
            name = stock_names.get(acc.stock_code, "")
            df = accumulation_scan.price_data.get(acc.stock_code)
            if df is None:
                continue
            path = plot_candlestick(
                df=df,
                stock_code=acc.stock_code,
                stock_name=name,
                signal_date=acc.setup.signal_date,
                output_path=accumulation_output_dir / f"{acc.stock_code}.png",
                grade=None,
                review_notes=acc.review_notes,
            )
            accumulation_chart_paths[acc.stock_code] = path
            logger.info(
                "吃貨後放量突破: %s %s | 收盤 %.2f > 箱頂 %.2f | 停損 %.2f",
                acc.stock_code,
                name,
                acc.close,
                acc.setup.box_high,
                acc.stop_loss_price,
            )

    if pattern_scan is not None:
        for hit in pattern_scan.hits:
            name = stock_names.get(hit.stock_code, "")
            df = pattern_scan.price_data.get(hit.stock_code)
            if df is None:
                continue
            try:
                path = plot_pattern_pair(
                    template_df=hit.template.ohlcv,
                    template_label=f"{hit.template.label} {hit.template.note}".strip(),
                    match_df=df,
                    stock_code=hit.stock_code,
                    stock_name=name,
                    score=hit.score,
                    output_path=pattern_output_dir / f"{hit.stock_code}.png",
                    review_notes=hit.review_notes,
                )
            except Exception:
                logger.exception("型態相似度對照圖失敗：%s", hit.stock_code)
                continue
            pattern_chart_paths[hit.stock_code] = path
            logger.info("型態相似: %s %s | %.0f 分 | 最像 %s", hit.stock_code, name, hit.score, hit.template.id)

    scan_date_str = scan.scan_date.strftime("%Y/%m/%d")

    tracker = ForwardTracker()
    tracker.record_signals([g.result for g in results], scan.scan_date)
    cohort = tracker.get_maturity_cohort(scan.scan_date)
    cohort_chart_paths = build_cohort_charts(
        cohort,
        stock_names=stock_names,
        output_dir=cohort_output_dir,
    )

    push_codes = [g.stock_code for g in results]
    cohort_codes = [t.stock_code for t in cohort.trades] if cohort.has_trades else []
    volume_codes = [v.stock_code for v in volume_scan.results] if volume_scan else []
    w_bottom_codes = [w.stock_code for w in w_bottom_scan.results] if w_bottom_scan else []
    limit_up_codes = [l.stock_code for l in limit_up_scan.results] if limit_up_scan else []
    shadow_reversal_codes = (
        [s.stock_code for s in shadow_reversal_scan.results] if shadow_reversal_scan else []
    )
    spr_codes = [s.stock_code for s in spr_scan.signals if s.main_list] if spr_scan else []
    high_base_codes = (
        [s.stock_code for s in high_base_scan.all_hits] if high_base_scan else []
    )
    accumulation_codes = (
        [a.stock_code for a in accumulation_scan.breakouts] if accumulation_scan else []
    )
    pattern_codes = [h.stock_code for h in pattern_scan.hits] if pattern_scan else []
    chip_codes = sorted(
        set(
            push_codes
            + cohort_codes
            + volume_codes
            + w_bottom_codes
            + limit_up_codes
            + shadow_reversal_codes
            + spr_codes
            + high_base_codes
            + accumulation_codes
            + pattern_codes
        )
    )
    chip_flows = fetch_institutional_flows(chip_codes, end_date=scan.scan_date)
    if chip_flows:
        logger.info("法人籌碼：已取得 %d 檔", len(chip_flows))

    a_v2 = sum(1 for g in scan.results if g.a_source == "v2")
    a_cons = sum(1 for g in scan.results if g.a_source == "consolidation")
    if a_v2 or a_cons:
        logger.info("A 級分布：v2=%d / 縮幅回踩=%d", a_v2, a_cons)

    if args.refresh_backtest:
        historical_summary = get_or_run_backtest(
            refresh=True,
            skip=False,
            max_workers=args.workers,
            stock_limit=args.backtest_limit,
        )
        if historical_summary and historical_summary.period_stats:
            for ps in historical_summary.period_stats:
                title = ps.label or f"回測{ps.hold_days}日"
                logger.info("歷史回測 %s: 勝率%.1f%% n=%d", title, ps.win_rate, ps.sample_count)

    if args.dry_run:
        client = TelegramClient()
        label = "A 級" if args.grade_a_only else "優化版"
        logger.info(
            "Dry run 均線回踩（%s）：v1 %d 檔 → 推播 %d 檔",
            label,
            v1_total,
            len(results),
        )
        print(
            client.format_summary(
                results,
                stock_names,
                scan_date_str,
                metadata,
                v1_total=v1_total,
                grade_a_only=args.grade_a_only,
                chip_flows=chip_flows,
            )
        )
        print()
        print(client.format_forward_backtest(scan_date_str, cohort))
        if cohort_chart_paths:
            logger.info("Dry run 回測圖表：%s", list(cohort_chart_paths.keys()))
        for line in format_rotation_block(results, metadata):
            print(line)
        for g in results:
            r = g.result
            meta = lookup_metadata(metadata, r.stock_code)
            print(
                f"  [{g.grade}] {r.stock_code} gain={r.gain_pct}% retest={r.retest_ma} "
                f"產業={meta.industry} 族群={meta.groups_display}"
            )
            for note in g.review_notes:
                print(f"       {note}")

        if theme_scan is not None:
            print()
            logger.info(
                "Dry run 題材動能：%d 檔（第一階段 %d）",
                len(theme_scan.results),
                theme_scan.stage1_count,
            )
            if theme_scan.hot_industries:
                print(f"熱門產業：{'、'.join(theme_scan.hot_industries)}")
            for line in format_theme_rotation_block(theme_scan.results):
                print(line)
            for tr in theme_scan.results:
                print(
                    f"  {tr.stock_code} close={tr.close} gain20={tr.gain_20d_pct}% "
                    f"cap={tr.market_cap_billions}億 hold={tr.director_holding_pct}% "
                    f"產業={tr.industry}"
                )

        if volume_scan is not None:
            print()
            logger.info("Dry run 爆量價穩：%d 檔", len(volume_scan.results))
            print(
                client.format_volume_surge_summary(
                    volume_scan.results,
                    stock_names,
                    scan_date_str,
                    metadata=metadata,
                    chip_flows=chip_flows,
                )
            )
            for vr in volume_scan.results:
                print(
                    f"  {vr.stock_code} close={vr.close} gain={vr.daily_gain_pct}% "
                    f"vol5={vr.vol_ratio_5d}× vol20={vr.vol_ratio_20d}×"
                )

        if w_bottom_scan is not None:
            print()
            logger.info("Dry run N漲W底假跌破：%d 檔", len(w_bottom_scan.results))
            print(
                client.format_w_bottom_summary(
                    w_bottom_scan.results,
                    stock_names,
                    scan_date_str,
                    metadata=metadata,
                    chip_flows=chip_flows,
                )
            )
            for wr in w_bottom_scan.results:
                print(
                    f"  {wr.stock_code} close={wr.close} rally={wr.rally_pct}% "
                    f"leg1={wr.leg1_low} leg2={wr.leg2_low} "
                    f"tp={wr.take_profit_price} sl={wr.stop_loss_price}"
                )

        if limit_up_scan is not None:
            print()
            logger.info("Dry run 漲停量縮整理：%d 檔", len(limit_up_scan.results))
            print(
                client.format_limit_up_summary(
                    limit_up_scan.results,
                    stock_names,
                    scan_date_str,
                    metadata=metadata,
                    chip_flows=chip_flows,
                )
            )
            for lr in limit_up_scan.results:
                print(
                    f"  {lr.stock_code} close={lr.close} 漲停+{lr.day1_gain_pct}% "
                    f"量縮={lr.contraction_ratio}× sl={lr.stop_loss_price} tp=+{lr.take_profit_pct}%"
                )

        if shadow_reversal_scan is not None:
            print()
            logger.info("Dry run 長下影線反轉：%d 檔", len(shadow_reversal_scan.results))
            print(
                client.format_shadow_reversal_summary(
                    shadow_reversal_scan.results,
                    stock_names,
                    scan_date_str,
                    metadata=metadata,
                    chip_flows=chip_flows,
                )
            )
            for sr in shadow_reversal_scan.results:
                print(
                    f"  {sr.stock_code} close={sr.close} 下影線={sr.lower_shadow_ratio * 100:.1f}% "
                    f"往前22K漲幅={sr.lookback_gain_pct}% sl={sr.stop_loss_price} tp=+{sr.take_profit_pct}%"
                )

        if spr_scan is not None:
            print()
            logger.info(
                "Dry run 長黑收復均線：signal %d / watch %d / follow-up %d",
                len(spr_scan.signals),
                len(spr_scan.watch),
                len(spr_scan.follow_up),
            )
            print(
                client.format_spr_summary(
                    spr_scan.signals,
                    spr_scan.watch,
                    spr_scan.follow_up,
                    stock_names,
                    scan_date_str,
                    metadata=metadata,
                    chip_flows=chip_flows,
                )
            )

        if high_base_scan is not None:
            print()
            logger.info(
                "Dry run 高檔收斂洗盤：題材 %d / 其他 %d / 排除 %d",
                len(high_base_scan.theme_hits),
                len(high_base_scan.other_hits),
                len(high_base_scan.excluded),
            )
            print(
                client.format_high_base_summary(
                    high_base_scan.theme_hits,
                    high_base_scan.other_hits,
                    high_base_scan.excluded,
                    stock_names,
                    scan_date_str,
                    metadata=metadata,
                    chip_flows=chip_flows,
                    resonance_codes=high_base_scan.resonance_codes,
                    checks_skipped=high_base_scan.checks_skipped,
                )
            )

        if accumulation_scan is not None:
            print()
            logger.info(
                "Dry run 量增價平吃貨：今日突破 %d / 吃貨中 %d",
                len(accumulation_scan.breakouts),
                len(accumulation_scan.watching),
            )
            print(
                client.format_accumulation_summary(
                    accumulation_scan.breakouts,
                    accumulation_scan.watching,
                    stock_names,
                    scan_date_str,
                    metadata=metadata,
                    chip_flows=chip_flows,
                    stale_count=accumulation_scan.stale_count,
                )
            )

        if pattern_scan is not None:
            print()
            logger.info("Dry run 型態相似度比對：%d 檔", len(pattern_scan.hits))
            print(
                client.format_pattern_summary(
                    pattern_scan.hits,
                    stock_names,
                    scan_date_str,
                    pattern_scan.template_count,
                    candidates=pattern_scan.candidates,
                    metadata=metadata,
                    chip_flows=chip_flows,
                    stale_count=pattern_scan.stale_count,
                    min_score=pattern_scan.min_score,
                )
            )
        return 0

    client = TelegramClient()
    if not client.configured:
        logger.error("請設定 TELEGRAM_BOT_TOKEN 與 TELEGRAM_CHAT_ID")
        return 1

    client.notify_scan_results(
        results=results,
        stock_names=stock_names,
        chart_paths=chart_paths,
        scan_date=scan_date_str,
        metadata=metadata,
        v1_total=v1_total if not args.legacy_v1_all else 0,
        grade_a_only=args.grade_a_only,
        chip_flows=chip_flows,
    )
    logger.info("均線回踩 Telegram 推播完成")

    client.notify_forward_backtest(
        scan_date=scan_date_str,
        cohort=cohort,
        chart_paths=cohort_chart_paths,
        stock_names=stock_names,
        metadata=metadata,
        chip_flows=chip_flows,
    )
    logger.info("前瞻回測 Telegram 推播完成")

    if volume_scan is not None:
        client.notify_volume_surge_results(
            results=volume_scan.results,
            stock_names=stock_names,
            chart_paths=volume_chart_paths,
            scan_date=scan_date_str,
            metadata=metadata,
            chip_flows=chip_flows,
        )
        logger.info("爆量價穩 Telegram 推播完成")

    if w_bottom_scan is not None:
        client.notify_w_bottom_results(
            results=w_bottom_scan.results,
            stock_names=stock_names,
            chart_paths=w_bottom_chart_paths,
            scan_date=scan_date_str,
            metadata=metadata,
            chip_flows=chip_flows,
        )
        logger.info("N漲W底假跌破 Telegram 推播完成")

    if limit_up_scan is not None:
        client.notify_limit_up_results(
            results=limit_up_scan.results,
            stock_names=stock_names,
            chart_paths=limit_up_chart_paths,
            scan_date=scan_date_str,
            metadata=metadata,
            chip_flows=chip_flows,
        )
        logger.info("漲停量縮整理 Telegram 推播完成")

    if shadow_reversal_scan is not None:
        client.notify_shadow_reversal_results(
            results=shadow_reversal_scan.results,
            stock_names=stock_names,
            chart_paths=shadow_reversal_chart_paths,
            scan_date=scan_date_str,
            metadata=metadata,
            chip_flows=chip_flows,
        )
        logger.info("長下影線反轉 Telegram 推播完成")

    if spr_scan is not None:
        client.notify_spr_results(
            signals=spr_scan.signals,
            watch=spr_scan.watch,
            follow_up=spr_scan.follow_up,
            stock_names=stock_names,
            chart_paths=spr_chart_paths,
            scan_date=scan_date_str,
            metadata=metadata,
            chip_flows=chip_flows,
        )
        logger.info("長黑收復均線 Telegram 推播完成")

    if high_base_scan is not None:
        client.notify_high_base_results(
            theme_hits=high_base_scan.theme_hits,
            other_hits=high_base_scan.other_hits,
            excluded=high_base_scan.excluded,
            stock_names=stock_names,
            chart_paths=high_base_chart_paths,
            scan_date=scan_date_str,
            metadata=metadata,
            chip_flows=chip_flows,
            resonance_codes=high_base_scan.resonance_codes,
            checks_skipped=high_base_scan.checks_skipped,
        )
        logger.info("高檔收斂洗盤 Telegram 推播完成")

    if accumulation_scan is not None:
        client.notify_accumulation_results(
            breakouts=accumulation_scan.breakouts,
            watching=accumulation_scan.watching,
            stock_names=stock_names,
            chart_paths=accumulation_chart_paths,
            scan_date=scan_date_str,
            metadata=metadata,
            chip_flows=chip_flows,
            stale_count=accumulation_scan.stale_count,
        )
        logger.info("量增價平吃貨 Telegram 推播完成")

    if pattern_scan is not None and pattern_scan.template_count:
        client.notify_pattern_results(
            hits=pattern_scan.hits,
            stock_names=stock_names,
            chart_paths=pattern_chart_paths,
            scan_date=scan_date_str,
            template_count=pattern_scan.template_count,
            candidates=pattern_scan.candidates,
            metadata=metadata,
            chip_flows=chip_flows,
            stale_count=pattern_scan.stale_count,
            min_score=pattern_scan.min_score,
        )
        logger.info("型態相似度比對 Telegram 推播完成")

    if theme_scan is not None:
        client.notify_theme_results(
            results=theme_scan.results,
            stock_names=stock_names,
            chart_paths=theme_chart_paths,
            scan_date=scan_date_str,
            hot_industries=theme_scan.hot_industries,
            stage1_count=theme_scan.stage1_count,
        )
        logger.info("題材動能 Telegram 推播完成")

    return 0


if __name__ == "__main__":
    sys.exit(main())
