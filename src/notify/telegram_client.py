"""Telegram Bot API 推播。"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Dict, List, Optional

import requests

from src.backtest.stats import format_period_line
from src.backtest.tracker import EXIT_REASON_LABELS, MaturityCohortReport
from src.backtest.trade_simulator import STRATEGY_LABEL
from src.data.institutional import InstitutionalFlow, format_chip_line
from src.data.stock_metadata import StockMetadata, lookup_metadata
from src.screener.grading import GradedScreenResult
from src.screener.grading import format_a_source_badge
from src.screener.accumulation import (
    ACC_CLIMAX_VOL_X,
    ACC_EXIT_RULE_TEXT,
    ACC_HALF_TP_R,
    ACC_MAX_ENTRY_GAP_PCT,
    ACC_NOTE,
    ACC_STOP_BUFFER_PCT,
    AccumulationAlert,
)
from src.screener.base_retest import HOLD_DAYS as BR_HOLD_DAYS, BaseRetestHit
from src.screener.cup_handle import (
    MAX_HOLD as CH_MAX_HOLD,
    NOISY_MIN as CH_NOISY_MIN,
    QUIET_MAX as CH_QUIET_MAX,
    TAKE_PROFIT as CH_TAKE_PROFIT,
    CupHandleHit,
)
from src.screener.cyber_pqc_universe import THEME_LABEL
from src.screener.pattern_match import PM_MIN_SCORE, PM_NOTE, PatternHit
from src.screener.high_base import (
    EXIT_RULE_TEXT,
    HB_EARLY_BLACK_BODY_PCT,
    HB_EARLY_GAP_PCT,
    HB_HIGH_WIN_EXIT_TEXT,
    HB_HIGH_WIN_NOTE,
    HB_NOTE,
    HB_RESONANCE_MIN_COUNT,
    KIND_B,
    HighBaseExclusion,
    HighBaseSignal,
)
from src.screener.sector_summary import format_rotation_block, format_theme_rotation_block
from src.screener.limit_up_contraction import LimitUpContractionResult
from src.screener.shadow_reversal import ShadowReversalResult
from src.screener.strong_pullback_recovery import SPR_NOTE, SPRResult, format_risk_flags
from src.screener.theme_conditions import ThemeScreenResult
from src.screener.volume_surge import VolumeSurgeResult, format_touched_ma_label
from src.screener.w_bottom import WBottomResult

logger = logging.getLogger(__name__)


class TelegramClient:
    def __init__(
        self,
        bot_token: Optional[str] = None,
        chat_id: Optional[str] = None,
    ):
        self.bot_token = bot_token or os.getenv("TELEGRAM_BOT_TOKEN", "")
        self.chat_id = chat_id or os.getenv("TELEGRAM_CHAT_ID", "")

    @property
    def configured(self) -> bool:
        return bool(self.bot_token and self.chat_id)

    @property
    def _base_url(self) -> str:
        return f"https://api.telegram.org/bot{self.bot_token}"

    def send_message(self, text: str, parse_mode: Optional[str] = None) -> bool:
        if not self.configured:
            logger.warning("Telegram 未設定，略過推播")
            return False

        payload: dict = {"chat_id": self.chat_id, "text": text[:4096]}
        if parse_mode:
            payload["parse_mode"] = parse_mode

        try:
            response = requests.post(
                f"{self._base_url}/sendMessage",
                json=payload,
                timeout=30,
            )
            if response.status_code != 200:
                logger.error("Telegram sendMessage 失敗: %s", response.text)
                return False
            return response.json().get("ok", False)
        except Exception as exc:
            logger.error("Telegram sendMessage 例外: %s", exc)
            return False

    def send_photo(self, image_path: Path, caption: str = "") -> bool:
        if not self.configured:
            logger.warning("Telegram 未設定，略過推播")
            return False

        try:
            with image_path.open("rb") as photo:
                data = {"chat_id": self.chat_id}
                if caption:
                    data["caption"] = caption[:1024]
                response = requests.post(
                    f"{self._base_url}/sendPhoto",
                    data=data,
                    files={"photo": photo},
                    timeout=60,
                )
            if response.status_code != 200:
                logger.error("Telegram sendPhoto 失敗: %s", response.text)
                return False
            return response.json().get("ok", False)
        except Exception as exc:
            logger.error("Telegram sendPhoto 例外: %s", exc)
            return False

    def _format_industry_line(self, stock_code: str, metadata: Dict[str, StockMetadata]) -> str:
        meta = lookup_metadata(metadata, stock_code)
        return f"   產業：{meta.industry} | 族群：{meta.groups_display}"

    def _format_industry_caption(
        self,
        stock_code: str,
        metadata: Dict[str, StockMetadata],
    ) -> str:
        meta = lookup_metadata(metadata, stock_code)
        return f"產業：{meta.industry} | 族群：{meta.groups_display_truncated(40)}"

    def _format_graded_line(
        self,
        graded: GradedScreenResult,
        index: int,
        stock_names: Dict[str, str],
        metadata: Dict[str, StockMetadata],
        chip_flows: Optional[Dict[str, InstitutionalFlow]] = None,
    ) -> str:
        r = graded.result
        name = stock_names.get(r.stock_code, "")
        ma_label = "MA5" if r.retest_ma == "ma5" else "MA10"
        grade_icon = "⭐" if graded.grade == "A" else "○"
        strategy_tag = ""
        if graded.grade == "A" and graded.a_source:
            strategy_tag = f"[{format_a_source_badge(graded.a_source)}] "
        lines = [
            f"{index}. {grade_icon} {strategy_tag}{r.stock_code} {name}",
            f"   [{graded.grade}級] 收盤 {r.close:.2f} | 20K漲幅 {r.gain_pct}%",
            self._format_industry_line(r.stock_code, metadata),
            f"   回踩 {ma_label} | 整理 {r.oscillation_bars} 根 | 量比 {graded.volume_ratio:.2f}×",
        ]
        flow = (chip_flows or {}).get(r.stock_code)
        if flow is not None:
            lines.append(format_chip_line(flow))
        if graded.review_notes:
            lines.append(f"   {graded.review_notes[0]}")
        for note in graded.review_notes[1:4]:
            lines.append(f"   {note}")
        return "\n".join(lines)

    def format_summary(
        self,
        results: List[GradedScreenResult],
        stock_names: Dict[str, str],
        scan_date: str,
        metadata: Optional[Dict[str, StockMetadata]] = None,
        v1_total: int = 0,
        grade_a_only: bool = False,
        chip_flows: Optional[Dict[str, InstitutionalFlow]] = None,
    ) -> str:
        meta = metadata or {}
        grade_a = [r for r in results if r.grade == "A"]
        grade_b = [r for r in results if r.grade == "B"]
        if grade_a_only and v1_total > 0:
            a_v2 = sum(1 for r in grade_a if r.a_source == "v2")
            a_cons = sum(1 for r in grade_a if r.a_source == "consolidation")
            count_line = (
                f"v1 符合 {v1_total} 檔 → A 級 {len(results)} 檔"
                f"（v2嚴選 {a_v2} / 縮幅回踩 {a_cons}）"
            )
            title = "📊 台股均線回踩選股（A 級）"
        elif v1_total > 0:
            count_line = (
                f"v1 符合 {v1_total} 檔 → 優化後 {len(results)} 檔"
                f"（A 級 {len(grade_a)} / B 級 {len(grade_b)}）"
            )
            title = "📊 台股均線回踩選股（優化版）"
        else:
            count_line = f"符合：{len(results)} 檔（A 級 {len(grade_a)} / B 級 {len(grade_b)}）"
            title = "📊 台股均線回踩選股（優化版）"

        if not results:
            return f"{title}\n日期：{scan_date}\n{count_line}\n\n今日無符合條件個股。"

        lines = [
            title,
            f"日期：{scan_date}",
            count_line,
            "",
        ]
        lines.extend(format_rotation_block(results, meta))

        if grade_a:
            lines.append("【A 級 — 優先觀察】")
            for i, g in enumerate(grade_a[:10], 1):
                lines.append(
                    self._format_graded_line(g, i, stock_names, meta, chip_flows=chip_flows)
                )
            if len(grade_a) > 10:
                lines.append(f"... 其餘 A 級 {len(grade_a) - 10} 檔")
            lines.append("")

        if grade_b and not grade_a_only:
            lines.append("【B 級 — 次級參考】")
            for i, g in enumerate(grade_b[:10], 1):
                lines.append(
                    self._format_graded_line(g, i, stock_names, meta, chip_flows=chip_flows)
                )
            if len(grade_b) > 10:
                lines.append(f"... 其餘 B 級 {len(grade_b) - 10} 檔")

        return "\n".join(lines)

    def format_forward_backtest(
        self,
        scan_date: str,
        cohort: MaturityCohortReport,
    ) -> str:
        lines = [
            "📈 均線回踩 — 前瞻回測（A 級批次）",
            f"掃描日：{scan_date}",
        ]
        if cohort.is_warmup:
            lines.extend(
                [
                    f"規則：{STRATEGY_LABEL}",
                    "",
                    f"尚無可回報批次（需累積至少 {cohort.lookback_days} 個交易日）",
                ]
            )
            return "\n".join(lines)

        signal_str = cohort.signal_date.strftime("%Y/%m/%d")
        lines.extend(
            [
                f"信號日：{signal_str}（{cohort.lookback_days} 交易日前）",
                f"規則：{STRATEGY_LABEL}",
                "",
                "--- 該日 A 級回測 ---",
            ]
        )

        if not cohort.has_trades:
            lines.append("該信號日無 A 級選股")
            return "\n".join(lines)

        if cohort.summary and cohort.summary.period_stats:
            for ps in cohort.summary.period_stats:
                lines.append(format_period_line(ps))
        else:
            lines.append("尚無有效回測資料")

        for i, t in enumerate(cohort.trades, 1):
            reason = EXIT_REASON_LABELS.get(t.exit_reason, t.exit_reason)
            sign = "+" if t.return_pct >= 0 else ""
            lines.append(
                f"{i}. {t.stock_code} {reason} {sign}{t.return_pct:.1f}%"
                f"（買 {t.entry_date.month}/{t.entry_date.day} {t.entry_price:.2f}"
                f" → {t.exit_date.month}/{t.exit_date.day} {t.exit_price:.2f}，"
                f"持有 {t.hold_days} 日）"
            )

        return "\n".join(lines)

    def notify_scan_results(
        self,
        results: List[GradedScreenResult],
        stock_names: Dict[str, str],
        chart_paths: Dict[str, Path],
        scan_date: str,
        metadata: Optional[Dict[str, StockMetadata]] = None,
        batch_delay: float = 1.0,
        v1_total: int = 0,
        grade_a_only: bool = False,
        chip_flows: Optional[Dict[str, InstitutionalFlow]] = None,
    ) -> None:
        if not self.configured:
            logger.warning("Telegram 未設定")
            return

        meta = metadata or {}
        summary = self.format_summary(
            results,
            stock_names,
            scan_date,
            metadata=meta,
            v1_total=v1_total,
            grade_a_only=grade_a_only,
            chip_flows=chip_flows,
        )
        self.send_message(summary)
        time.sleep(batch_delay)

        chips = chip_flows or {}
        for g in results:
            path = chart_paths.get(g.stock_code)
            if path and path.exists():
                r = g.result
                name = stock_names.get(g.stock_code, g.stock_code)
                ma_label = "MA5" if r.retest_ma == "ma5" else "MA10"
                strategy_tag = ""
                if g.grade == "A" and g.a_source:
                    strategy_tag = f"[{format_a_source_badge(g.a_source)}] "
                caption_lines = [
                    f"📈 [{g.grade}級] {strategy_tag}{g.stock_code} {name}",
                    f"收盤 {r.close:.2f} | 漲幅 {r.gain_pct}%",
                    self._format_industry_caption(g.stock_code, meta),
                    f"回踩 {ma_label} | 量比 {g.volume_ratio:.2f}×",
                ]
                flow = chips.get(g.stock_code)
                if flow is not None:
                    caption_lines.append(format_chip_line(flow, indent=False))
                if g.review_notes:
                    caption_lines.append(g.review_notes[0])
                caption_lines.extend(g.review_notes[1:3])
                self.send_photo(path, caption="\n".join(caption_lines))
                time.sleep(batch_delay)

    def _format_cohort_trade_caption(
        self,
        trade,
        stock_names: Dict[str, str],
        metadata: Optional[Dict[str, StockMetadata]] = None,
        chip_flow: Optional[InstitutionalFlow] = None,
    ) -> str:
        meta = metadata or {}
        name = stock_names.get(trade.stock_code, trade.stock_code)
        reason = EXIT_REASON_LABELS.get(trade.exit_reason, trade.exit_reason)
        sign = "+" if trade.return_pct >= 0 else ""
        lines = [
            f"📈 回測 {trade.stock_code} {name}",
            f"信號 {trade.signal_date.strftime('%Y/%m/%d')}",
            f"買進 {trade.entry_date.strftime('%m/%d')} {trade.entry_price:.2f}",
            f"{reason} {trade.exit_date.strftime('%m/%d')} {trade.exit_price:.2f}（{sign}{trade.return_pct:.1f}%）",
            f"持有 {trade.hold_days} 日",
        ]
        if meta:
            lines.append(self._format_industry_caption(trade.stock_code, meta))
        if chip_flow is not None:
            lines.append(format_chip_line(chip_flow, indent=False))
        return "\n".join(lines)

    def notify_forward_backtest(
        self,
        scan_date: str,
        cohort: MaturityCohortReport,
        chart_paths: Optional[Dict[str, Path]] = None,
        stock_names: Optional[Dict[str, str]] = None,
        metadata: Optional[Dict[str, StockMetadata]] = None,
        chip_flows: Optional[Dict[str, InstitutionalFlow]] = None,
        batch_delay: float = 1.0,
    ) -> None:
        if not self.configured:
            logger.warning("Telegram 未設定")
            return

        summary = self.format_forward_backtest(scan_date=scan_date, cohort=cohort)
        self.send_message(summary)
        time.sleep(batch_delay)

        if not cohort.has_trades or not chart_paths:
            return

        names = stock_names or {}
        chips = chip_flows or {}
        for trade in cohort.trades:
            path = chart_paths.get(trade.stock_code)
            if path and path.exists():
                caption = self._format_cohort_trade_caption(
                    trade,
                    names,
                    metadata,
                    chip_flow=chips.get(trade.stock_code),
                )
                self.send_photo(path, caption=caption)
                time.sleep(batch_delay)

    def _format_volume_surge_line(
        self,
        result: VolumeSurgeResult,
        index: int,
        stock_names: Dict[str, str],
        metadata: Dict[str, StockMetadata],
        chip_flows: Optional[Dict[str, InstitutionalFlow]] = None,
    ) -> str:
        name = stock_names.get(result.stock_code, "")
        sign = "+" if result.daily_gain_pct >= 0 else ""
        touch_label = format_touched_ma_label(result.touched_ma)
        lines = [
            f"{index}. {result.stock_code} {name}",
            f"   收盤 {result.close:.2f} | 當日漲幅 {sign}{result.daily_gain_pct:.2f}%",
            self._format_industry_line(result.stock_code, metadata),
            f"   量能 {result.vol_ratio_5d:.1f}×（5日）/ {result.vol_ratio_20d:.1f}×（20日）"
            f" | 低點 ≤ {touch_label} | 收盤 > MA60",
        ]
        flow = (chip_flows or {}).get(result.stock_code)
        if flow is not None:
            lines.append(format_chip_line(flow))
        for note in result.review_notes:
            lines.append(f"   {note}")
        return "\n".join(lines)

    def format_volume_surge_summary(
        self,
        results: List[VolumeSurgeResult],
        stock_names: Dict[str, str],
        scan_date: str,
        metadata: Optional[Dict[str, StockMetadata]] = None,
        chip_flows: Optional[Dict[str, InstitutionalFlow]] = None,
    ) -> str:
        meta = metadata or {}
        title = "📊 爆量價穩選股"
        if not results:
            return f"{title}\n日期：{scan_date}\n\n今日無符合條件個股。"

        lines = [
            title,
            f"日期：{scan_date}",
            f"符合：{len(results)} 檔",
            "",
        ]
        for i, r in enumerate(results[:15], 1):
            lines.append(
                self._format_volume_surge_line(r, i, stock_names, meta, chip_flows=chip_flows)
            )
        if len(results) > 15:
            lines.append(f"... 其餘 {len(results) - 15} 檔")
        return "\n".join(lines)

    def notify_volume_surge_results(
        self,
        results: List[VolumeSurgeResult],
        stock_names: Dict[str, str],
        chart_paths: Dict[str, Path],
        scan_date: str,
        metadata: Optional[Dict[str, StockMetadata]] = None,
        chip_flows: Optional[Dict[str, InstitutionalFlow]] = None,
        batch_delay: float = 1.0,
    ) -> None:
        if not self.configured:
            logger.warning("Telegram 未設定")
            return

        meta = metadata or {}
        summary = self.format_volume_surge_summary(
            results,
            stock_names,
            scan_date,
            metadata=meta,
            chip_flows=chip_flows,
        )
        self.send_message(summary)
        time.sleep(batch_delay)

        chips = chip_flows or {}
        for r in results:
            path = chart_paths.get(r.stock_code)
            if path and path.exists():
                name = stock_names.get(r.stock_code, r.stock_code)
                sign = "+" if r.daily_gain_pct >= 0 else ""
                touch_label = format_touched_ma_label(r.touched_ma)
                caption_lines = [
                    f"📊 爆量價穩 {r.stock_code} {name}",
                    f"收盤 {r.close:.2f} | 當日漲幅 {sign}{r.daily_gain_pct:.2f}%",
                    self._format_industry_caption(r.stock_code, meta),
                    f"量能 {r.vol_ratio_5d:.1f}×（5日）/ {r.vol_ratio_20d:.1f}×（20日）"
                    f" | 低點 ≤ {touch_label}",
                ]
                flow = chips.get(r.stock_code)
                if flow is not None:
                    caption_lines.append(format_chip_line(flow, indent=False))
                caption_lines.extend(r.review_notes)
                self.send_photo(path, caption="\n".join(caption_lines))
                time.sleep(batch_delay)

    def _format_w_bottom_line(
        self,
        result: WBottomResult,
        index: int,
        stock_names: Dict[str, str],
        metadata: Dict[str, StockMetadata],
        chip_flows: Optional[Dict[str, InstitutionalFlow]] = None,
    ) -> str:
        name = stock_names.get(result.stock_code, "")
        lines = [
            f"{index}. {result.stock_code} {name}",
            f"   收盤 {result.close:.2f} | 前波漲幅 {result.rally_pct:.1f}%",
            self._format_industry_line(result.stock_code, metadata),
            f"   第一腳 {result.leg1_low:.2f} → 反彈 {result.rebound_high:.2f}"
            f" → 第二腳假跌破 {result.leg2_low:.2f}",
            f"   停利 {result.take_profit_price:.2f} | 停損（收盤價）{result.stop_loss_price:.2f}",
        ]
        flow = (chip_flows or {}).get(result.stock_code)
        if flow is not None:
            lines.append(format_chip_line(flow))
        return "\n".join(lines)

    def format_w_bottom_summary(
        self,
        results: List[WBottomResult],
        stock_names: Dict[str, str],
        scan_date: str,
        metadata: Optional[Dict[str, StockMetadata]] = None,
        chip_flows: Optional[Dict[str, InstitutionalFlow]] = None,
    ) -> str:
        meta = metadata or {}
        title = "📊 N漲W底假跌破選股"
        if not results:
            return f"{title}\n日期：{scan_date}\n\n今日無符合條件個股。"

        lines = [
            title,
            f"日期：{scan_date}",
            f"符合：{len(results)} 檔",
            "",
        ]
        for i, r in enumerate(results[:15], 1):
            lines.append(
                self._format_w_bottom_line(r, i, stock_names, meta, chip_flows=chip_flows)
            )
        if len(results) > 15:
            lines.append(f"... 其餘 {len(results) - 15} 檔")
        return "\n".join(lines)

    def notify_w_bottom_results(
        self,
        results: List[WBottomResult],
        stock_names: Dict[str, str],
        chart_paths: Dict[str, Path],
        scan_date: str,
        metadata: Optional[Dict[str, StockMetadata]] = None,
        chip_flows: Optional[Dict[str, InstitutionalFlow]] = None,
        batch_delay: float = 1.0,
    ) -> None:
        if not self.configured:
            logger.warning("Telegram 未設定")
            return

        meta = metadata or {}
        summary = self.format_w_bottom_summary(
            results,
            stock_names,
            scan_date,
            metadata=meta,
            chip_flows=chip_flows,
        )
        self.send_message(summary)
        time.sleep(batch_delay)

        chips = chip_flows or {}
        for r in results:
            path = chart_paths.get(r.stock_code)
            if path and path.exists():
                name = stock_names.get(r.stock_code, r.stock_code)
                caption_lines = [
                    f"📊 N漲W底假跌破 {r.stock_code} {name}",
                    f"收盤 {r.close:.2f} | 前波漲幅 {r.rally_pct:.1f}%",
                    self._format_industry_caption(r.stock_code, meta),
                    f"第一腳 {r.leg1_low:.2f} → 反彈 {r.rebound_high:.2f}"
                    f" → 第二腳假跌破 {r.leg2_low:.2f}",
                    f"停利 {r.take_profit_price:.2f} | 停損（收盤價）{r.stop_loss_price:.2f}",
                ]
                flow = chips.get(r.stock_code)
                if flow is not None:
                    caption_lines.append(format_chip_line(flow, indent=False))
                self.send_photo(path, caption="\n".join(caption_lines))
                time.sleep(batch_delay)

    def _format_limit_up_line(
        self,
        result: LimitUpContractionResult,
        index: int,
        stock_names: Dict[str, str],
        metadata: Dict[str, StockMetadata],
        chip_flows: Optional[Dict[str, InstitutionalFlow]] = None,
    ) -> str:
        name = stock_names.get(result.stock_code, "")
        lines = [
            f"{index}. {result.stock_code} {name}",
            f"   收盤 {result.close:.2f} | 漲停 {result.day1_date.date()} +{result.day1_gain_pct:.1f}%",
            self._format_industry_line(result.stock_code, metadata),
            f"   量縮 day1 {result.day1_volume:,.0f} → day4 {result.day4_volume:,.0f}"
            f"（{result.contraction_ratio:.2f}×）| 整理區間 [{result.day1_low:.2f}, {result.day1_high:.2f}]",
            f"   停損：收盤跌破 {result.stop_loss_price:.2f} | 停利：進場 +{result.take_profit_pct:.0f}%",
        ]
        flow = (chip_flows or {}).get(result.stock_code)
        if flow is not None:
            lines.append(format_chip_line(flow))
        return "\n".join(lines)

    def format_limit_up_summary(
        self,
        results: List[LimitUpContractionResult],
        stock_names: Dict[str, str],
        scan_date: str,
        metadata: Optional[Dict[str, StockMetadata]] = None,
        chip_flows: Optional[Dict[str, InstitutionalFlow]] = None,
    ) -> str:
        meta = metadata or {}
        title = "📊 漲停量縮整理選股"
        if not results:
            return f"{title}\n日期：{scan_date}\n\n今日無符合條件個股。"

        lines = [
            title,
            f"日期：{scan_date}",
            f"符合：{len(results)} 檔",
            "",
        ]
        for i, r in enumerate(results[:15], 1):
            lines.append(
                self._format_limit_up_line(r, i, stock_names, meta, chip_flows=chip_flows)
            )
        if len(results) > 15:
            lines.append(f"... 其餘 {len(results) - 15} 檔")
        return "\n".join(lines)

    def notify_limit_up_results(
        self,
        results: List[LimitUpContractionResult],
        stock_names: Dict[str, str],
        chart_paths: Dict[str, Path],
        scan_date: str,
        metadata: Optional[Dict[str, StockMetadata]] = None,
        chip_flows: Optional[Dict[str, InstitutionalFlow]] = None,
        batch_delay: float = 1.0,
    ) -> None:
        if not self.configured:
            logger.warning("Telegram 未設定")
            return

        meta = metadata or {}
        summary = self.format_limit_up_summary(
            results,
            stock_names,
            scan_date,
            metadata=meta,
            chip_flows=chip_flows,
        )
        self.send_message(summary)
        time.sleep(batch_delay)

        chips = chip_flows or {}
        for r in results:
            path = chart_paths.get(r.stock_code)
            if path and path.exists():
                name = stock_names.get(r.stock_code, r.stock_code)
                caption_lines = [
                    f"📊 漲停量縮整理 {r.stock_code} {name}",
                    f"收盤 {r.close:.2f} | 漲停 {r.day1_date.date()} +{r.day1_gain_pct:.1f}%",
                    self._format_industry_caption(r.stock_code, meta),
                    f"量縮 day1 {r.day1_volume:,.0f} → day4 {r.day4_volume:,.0f}"
                    f"（{r.contraction_ratio:.2f}×）",
                    f"停損：收盤跌破 {r.stop_loss_price:.2f} | 停利：進場 +{r.take_profit_pct:.0f}%",
                ]
                flow = chips.get(r.stock_code)
                if flow is not None:
                    caption_lines.append(format_chip_line(flow, indent=False))
                self.send_photo(path, caption="\n".join(caption_lines))
                time.sleep(batch_delay)

    def _format_shadow_reversal_line(
        self,
        result: ShadowReversalResult,
        index: int,
        stock_names: Dict[str, str],
        metadata: Dict[str, StockMetadata],
        chip_flows: Optional[Dict[str, InstitutionalFlow]] = None,
    ) -> str:
        name = stock_names.get(result.stock_code, "")
        touched = "/".join(m.upper() for m in result.touched_mas)
        lines = [
            f"{index}. {result.stock_code} {name}",
            f"   收盤 {result.close:.2f} | 下影線佔全距 {result.lower_shadow_ratio * 100:.1f}%",
            self._format_industry_line(result.stock_code, metadata),
            f"   跌破 {touched} | 往前22K漲幅 {result.lookback_gain_pct:.1f}%"
            f" | 跌破前5K低點 {result.prior_low:.2f}",
            f"   停損：收盤跌破 {result.stop_loss_price:.2f} | 停利：進場 +{result.take_profit_pct:.0f}%",
        ]
        flow = (chip_flows or {}).get(result.stock_code)
        if flow is not None:
            lines.append(format_chip_line(flow))
        return "\n".join(lines)

    def format_shadow_reversal_summary(
        self,
        results: List[ShadowReversalResult],
        stock_names: Dict[str, str],
        scan_date: str,
        metadata: Optional[Dict[str, StockMetadata]] = None,
        chip_flows: Optional[Dict[str, InstitutionalFlow]] = None,
    ) -> str:
        meta = metadata or {}
        title = "📊 長下影線反轉選股"
        if not results:
            return f"{title}\n日期：{scan_date}\n\n今日無符合條件個股。"

        lines = [
            title,
            f"日期：{scan_date}",
            f"符合：{len(results)} 檔",
            "",
        ]
        for i, r in enumerate(results[:15], 1):
            lines.append(
                self._format_shadow_reversal_line(r, i, stock_names, meta, chip_flows=chip_flows)
            )
        if len(results) > 15:
            lines.append(f"... 其餘 {len(results) - 15} 檔")
        return "\n".join(lines)

    def notify_shadow_reversal_results(
        self,
        results: List[ShadowReversalResult],
        stock_names: Dict[str, str],
        chart_paths: Dict[str, Path],
        scan_date: str,
        metadata: Optional[Dict[str, StockMetadata]] = None,
        chip_flows: Optional[Dict[str, InstitutionalFlow]] = None,
        batch_delay: float = 1.0,
    ) -> None:
        if not self.configured:
            logger.warning("Telegram 未設定")
            return

        meta = metadata or {}
        summary = self.format_shadow_reversal_summary(
            results,
            stock_names,
            scan_date,
            metadata=meta,
            chip_flows=chip_flows,
        )
        self.send_message(summary)
        time.sleep(batch_delay)

        chips = chip_flows or {}
        for r in results:
            path = chart_paths.get(r.stock_code)
            if path and path.exists():
                name = stock_names.get(r.stock_code, r.stock_code)
                touched = "/".join(m.upper() for m in r.touched_mas)
                caption_lines = [
                    f"📊 長下影線反轉 {r.stock_code} {name}",
                    f"收盤 {r.close:.2f} | 下影線佔全距 {r.lower_shadow_ratio * 100:.1f}%",
                    self._format_industry_caption(r.stock_code, meta),
                    f"跌破 {touched} | 往前22K漲幅 {r.lookback_gain_pct:.1f}%",
                    f"停損：收盤跌破 {r.stop_loss_price:.2f} | 停利：進場 +{r.take_profit_pct:.0f}%",
                ]
                flow = chips.get(r.stock_code)
                if flow is not None:
                    caption_lines.append(format_chip_line(flow, indent=False))
                self.send_photo(path, caption="\n".join(caption_lines))
                time.sleep(batch_delay)

    def _format_spr_signal_line(
        self,
        result: SPRResult,
        index: int,
        stock_names: Dict[str, str],
        metadata: Dict[str, StockMetadata],
        chip_flows: Optional[Dict[str, InstitutionalFlow]] = None,
    ) -> str:
        name = stock_names.get(result.stock_code, "")
        lines = [
            f"{index}. {result.stock_code} {name} {result.grade} {result.score:.0f}分",
            f"   T0 {result.t0_date:%m/%d} 量比 {result.volume_ratio:.2f}（{result.volume_tag}）"
            f"| {result.recovery_days}日收復 | 收盤 {result.close:.2f}",
            self._format_industry_line(result.stock_code, metadata),
            f"   回踩參考 MA5 {result.ma5:.2f}／MA10 {result.ma10:.2f} | T0 低 {result.t0_low:.2f}",
        ]
        if result.risk_flags:
            lines.append(f"   風險：{format_risk_flags(result.risk_flags)}")
        flow = (chip_flows or {}).get(result.stock_code)
        if flow is not None:
            lines.append(format_chip_line(flow))
        return "\n".join(lines)

    def format_spr_summary(
        self,
        signals: List[SPRResult],
        watch: List[SPRResult],
        follow_up: List[SPRResult],
        stock_names: Dict[str, str],
        scan_date: str,
        metadata: Optional[Dict[str, StockMetadata]] = None,
        chip_flows: Optional[Dict[str, InstitutionalFlow]] = None,
        max_signals: int = 10,
        max_watch: int = 5,
    ) -> str:
        meta = metadata or {}
        title = "📊 強勢股長黑收復均線"
        main_signals = [r for r in signals if r.main_list]
        main_watch = [r for r in watch if r.main_list]
        weakening = [r for r in follow_up if r.held_ma20 is False or r.held_t0_low is False]
        lines = [title, f"日期：{scan_date}", f"⚠️ {SPR_NOTE}", ""]
        if not main_signals and not main_watch and not weakening:
            lines.append("今日無符合條件個股。")
            return "\n".join(lines)
        lines.append(f"Signal：今日收盤站回 MA5/10/20，明日開盤起可交易（{len(main_signals)} 檔）")
        for i, r in enumerate(main_signals[:max_signals], 1):
            lines.append(self._format_spr_signal_line(r, i, stock_names, meta, chip_flows=chip_flows))
        if len(main_signals) > max_signals:
            lines.append(f"... 其餘 {len(main_signals) - max_signals} 檔")
        if main_watch:
            lines += ["", f"T0 觀察：今日長黑跌破三線，待 1～3 日收復（{len(main_watch)} 檔）"]
            for r in main_watch[:max_watch]:
                name = stock_names.get(r.stock_code, "")
                lines.append(
                    f"• {r.stock_code} {name} {r.score:.0f}/80 | 量比 {r.volume_ratio:.2f}（{r.volume_tag}）| 收盤 {r.t0_close:.2f}"
                )
        if weakening:
            lines += ["", "近期訊號轉弱："]
            for r in weakening:
                name = stock_names.get(r.stock_code, "")
                bad = [f for f in r.risk_flags if f.endswith("_after")]
                lines.append(f"• {r.stock_code} {name}（{r.bar_date:%m/%d} 訊號）{format_risk_flags(bad)}")
        lines += ["", "事件風險（新聞、處置、全額交割）未檢查"]
        return "\n".join(lines)

    def notify_spr_results(
        self,
        signals: List[SPRResult],
        watch: List[SPRResult],
        follow_up: List[SPRResult],
        stock_names: Dict[str, str],
        chart_paths: Dict[str, Path],
        scan_date: str,
        metadata: Optional[Dict[str, StockMetadata]] = None,
        chip_flows: Optional[Dict[str, InstitutionalFlow]] = None,
        batch_delay: float = 1.0,
    ) -> None:
        if not self.configured:
            logger.warning("Telegram 未設定")
            return

        meta = metadata or {}
        summary = self.format_spr_summary(
            signals, watch, follow_up, stock_names, scan_date, metadata=meta, chip_flows=chip_flows
        )
        self.send_message(summary)
        time.sleep(batch_delay)

        chips = chip_flows or {}
        for r in [x for x in signals if x.main_list]:
            path = chart_paths.get(r.stock_code)
            if path and path.exists():
                name = stock_names.get(r.stock_code, r.stock_code)
                caption_lines = [
                    f"📊 長黑收復均線 {r.stock_code} {name} {r.grade} {r.score:.0f}分",
                    f"T0 {r.t0_date:%m/%d} 長黑 實體 {r.body_multiple:.2f} 倍 | 量比 {r.volume_ratio:.2f}（{r.volume_tag}）",
                    self._format_industry_caption(r.stock_code, meta),
                    f"{r.recovery_days} 日收復 | 收盤 {r.close:.2f}",
                    f"回踩參考 MA5 {r.ma5:.2f}／MA10 {r.ma10:.2f} | T0 低 {r.t0_low:.2f}",
                ]
                flow = chips.get(r.stock_code)
                if flow is not None:
                    caption_lines.append(format_chip_line(flow, indent=False))
                self.send_photo(path, caption="\n".join(caption_lines))
                time.sleep(batch_delay)

    def _format_high_base_line(
        self,
        signal: HighBaseSignal,
        index: int,
        stock_names: Dict[str, str],
        metadata: Dict[str, StockMetadata],
        chip_flows: Optional[Dict[str, InstitutionalFlow]] = None,
    ) -> str:
        name = stock_names.get(signal.stock_code, "")
        box = signal.box
        tags = []
        if signal.above_box_top:
            tags.append("站上整理區頂")
        if signal.resonance_count is not None and signal.resonance_count >= HB_RESONANCE_MIN_COUNT:
            tags.append(f"族群共振 {signal.resonance_count} 檔")
        if signal.revenue_yoy_pct is not None:
            tags.append(f"營收{signal.revenue_label} 年增 {signal.revenue_yoy_pct:+.1f}%")
        stars = "⭐" * signal.stars
        high_win = "🎯高勝率組合 " if signal.is_high_win_setup else ""
        lines = [
            f"{index}. {high_win}{signal.stock_code} {name}｜{signal.kind_label} {stars}".rstrip(),
            f"   收盤 {signal.close:.2f}（{signal.daily_gain_pct:+.2f}%）| 量 {signal.volume_ratio_5d:.1f}× 5日均量"
            + (f" | {'、'.join(tags)}" if tags else ""),
            self._format_industry_line(signal.stock_code, metadata),
            f"   整理 {box.length} 日（{box.start_date:%m/%d} 高 {box.peak_high:.2f}，低 {box.low:.2f}）"
            f"| 前波 +{box.rally_gain_pct:.0f}% | 區頂 {box.top_close:.2f}",
            f"   參考進場：{signal.entry_rule}",
            f"   停損：收盤跌破 {signal.stop_loss_price:.2f}（{signal.risk_pct:.1f}%）"
            + (f"｜備選中線 {signal.alt_stop_price:.2f}" if signal.alt_stop_price else ""),
        ]
        if signal.is_high_win_setup:
            lines.append(f"   🎯 {self._high_win_target_text(signal)}")
        flow = (chip_flows or {}).get(signal.stock_code)
        if flow is not None:
            lines.append(format_chip_line(flow))
        return "\n".join(lines)

    @staticmethod
    def _high_win_target_text(signal: HighBaseSignal) -> str:
        text = f"1.5R 停利 ≈ {signal.half_tp_price:.2f}（先賣一半），賣半前盤中破 {signal.stop_loss_price:.2f} 全出"
        black = f"收黑 K 實體 ≥ {HB_EARLY_BLACK_BODY_PCT:g}%"
        if signal.early_gap_price is not None:
            text += f"；明日開盤 < {signal.early_gap_price:.2f} 或{black} 就停損"
        else:
            text += f"；進場B 依明日開盤價重算，買進隔天開低 ≥ {HB_EARLY_GAP_PCT:g}% 或{black} 就停損"
        return text

    def format_high_base_summary(
        self,
        theme_hits: List[HighBaseSignal],
        other_hits: List[HighBaseSignal],
        excluded: List[HighBaseExclusion],
        stock_names: Dict[str, str],
        scan_date: str,
        metadata: Optional[Dict[str, StockMetadata]] = None,
        chip_flows: Optional[Dict[str, InstitutionalFlow]] = None,
        resonance_codes: Optional[List[str]] = None,
        checks_skipped: Optional[List[str]] = None,
        max_other: int = 10,
        high_win_only: bool = False,
    ) -> str:
        meta = metadata or {}
        if high_win_only:
            return self._format_high_win_only_summary(
                theme_hits + other_hits, stock_names, scan_date, meta, chip_flows, checks_skipped
            )
        lines = [
            f"📊 高檔收斂洗盤（{THEME_LABEL} 優先）",
            f"日期：{scan_date}",
            f"⚠️ {HB_NOTE}",
        ]
        if not theme_hits and not other_hits:
            lines.append("")
            lines.append("今日無符合條件個股。")
        else:
            lines.append(f"{THEME_LABEL} {len(theme_hits)} 檔｜其他族群 {len(other_hits)} 檔")
            high_win_count = sum(s.is_high_win_setup for s in theme_hits + other_hits)
            if high_win_count:
                lines.append(f"🎯 高勝率組合 {high_win_count} 檔：{HB_HIGH_WIN_NOTE}")
        if resonance_codes:
            names = "、".join(f"{c}{stock_names.get(c, '')}" for c in resonance_codes)
            lines.append(f"{THEME_LABEL} 今日轉強：{names}")

        if theme_hits:
            lines += ["", f"【{THEME_LABEL}】"]
            for i, s in enumerate(theme_hits, 1):
                lines.append(self._format_high_base_line(s, i, stock_names, meta, chip_flows))
        if other_hits:
            lines += ["", "【其他族群同型態】"]
            for i, s in enumerate(other_hits[:max_other], 1):
                lines.append(self._format_high_base_line(s, i, stock_names, meta, chip_flows))
            if len(other_hits) > max_other:
                lines.append(f"... 其餘 {len(other_hits) - max_other} 檔")
        if excluded:
            lines += ["", "不碰（已排除）："]
            for ex in excluded:
                lines.append(f"   {ex.stock_code} {stock_names.get(ex.stock_code, '')}：{ex.reason}")
        if checks_skipped:
            lines.append(f"⚠️ 資料取得失敗，未檢查：{'、'.join(checks_skipped)}")
        lines += ["", EXIT_RULE_TEXT]
        if any(s.is_high_win_setup for s in theme_hits + other_hits):
            lines.append(HB_HIGH_WIN_EXIT_TEXT)
        return "\n".join(lines)

    def _format_high_win_only_summary(
        self,
        hits: List[HighBaseSignal],
        stock_names: Dict[str, str],
        scan_date: str,
        metadata: Dict[str, StockMetadata],
        chip_flows: Optional[Dict[str, InstitutionalFlow]] = None,
        checks_skipped: Optional[List[str]] = None,
        max_items: int = 15,
    ) -> str:
        """預設推播：只列高勝率組合（不含一般觀察名單、排除清單與族群共振）。"""
        picks = [s for s in hits if s.is_high_win_setup]
        lines = [
            "🎯 高檔收斂｜高勝率組合",
            f"日期：{scan_date}",
            f"⚠️ {HB_HIGH_WIN_NOTE}",
            f"今日 {len(picks)} 檔",
        ]
        if picks:
            lines.append("")
            for i, s in enumerate(picks[:max_items], 1):
                lines.append(self._format_high_base_line(s, i, stock_names, metadata, chip_flows))
            if len(picks) > max_items:
                lines.append(f"... 其餘 {len(picks) - max_items} 檔")
        else:
            lines += ["", "今日無符合條件個股。"]
        if checks_skipped:
            lines.append(f"⚠️ 資料取得失敗，未檢查：{'、'.join(checks_skipped)}")
        if picks:
            lines += ["", HB_HIGH_WIN_EXIT_TEXT]
        return "\n".join(lines)

    @staticmethod
    def _dry_label(hit: BaseRetestHit) -> str:
        if hit.vol_dry is None:
            return "量縮：資料不足"
        return f"量縮：{'是' if hit.vol_dry else '否'}（{hit.base_vol_ratio:.2f}）"

    def format_base_retest_summary(
        self,
        hits: List[BaseRetestHit],
        stock_names: Dict[str, str],
        scan_date: str,
        max_setups: int = 15,
    ) -> str:
        """三重底回踩（登記版）：今日訊號 + 觀察名單。"""
        signals = sorted((h for h in hits if h.kind == "signal"), key=lambda h: h.risk_pct)
        setups = sorted((h for h in hits if h.kind == "setup"), key=lambda h: h.days_left)
        lines = [
            "📐 三重底回踩｜登記版",
            f"日期：{scan_date}",
            "⚠️ 回測 2017–2026 扣成本 PF 2.0–2.6，但 2010–2017 PF 0.43（大盤不漲時失效）。"
            "每筆控制風險；最近 20 筆 PF < 1 先暫停。",
            "",
            f"【今日訊號】{len(signals)} 檔：明天開盤買（開盤鎖漲停不追），停損＝回踩低點，"
            f"持有 {BR_HOLD_DAYS} 個交易日收盤出",
        ]
        for i, h in enumerate(signals, 1):
            lines += [
                f"{i}. {h.code} {stock_names.get(h.code, '')}｜收盤 {h.close:.2f}",
                f"   停損 {h.pull_low:.2f}（以收盤估 -{h.risk_pct:.1f}%）",
                f"   突破 {h.x_date[5:].replace('-', '/')}｜底部 {h.base_range:.0f}%｜回踩 {h.pullback_pct:.0f}%"
                f"｜{self._dry_label(h)}",
            ]
        lines += ["", f"【觀察名單】{len(setups)} 檔：收盤站上觸發價即成訊號，收盤跌破作廢價取消"]
        for i, h in enumerate(setups[:max_setups], 1):
            gap = (h.post_high / h.close - 1) * 100
            lines.append(
                f"{i}. {h.code} {stock_names.get(h.code, '')}｜收盤 {h.close:.2f}｜觸發 > {h.post_high:.2f}"
                f"（{gap:+.1f}%）｜作廢 < {h.floor:.2f}｜剩 {h.days_left} 天｜{self._dry_label(h)}"
            )
        if len(setups) > max_setups:
            lines.append(f"... 其餘 {len(setups) - max_setups} 檔")
        lines += ["", "量縮＝底部 60 天均量 ≤ 再往前 120 天均量；尚未驗證，只做記錄，不影響是否進場。"]
        return "\n".join(lines)

    def notify_base_retest_results(
        self,
        hits: List[BaseRetestHit],
        stock_names: Dict[str, str],
        scan_date: str,
        chart_paths: Optional[Dict[str, Path]] = None,
        batch_delay: float = 1.0,
    ) -> None:
        if not self.configured:
            logger.warning("Telegram 未設定")
            return
        self.send_message(self.format_base_retest_summary(hits, stock_names, scan_date))
        for h in hits:
            path = (chart_paths or {}).get(h.code)
            if h.kind != "signal" or path is None or not path.exists():
                continue
            time.sleep(batch_delay)
            self.send_photo(
                path,
                caption=f"📐 {h.code} {stock_names.get(h.code, '')}｜三重底回踩訊號｜停損 {h.pull_low:.2f}",
            )

    def format_cup_handle_summary(
        self,
        hits: List[CupHandleHit],
        stock_names: Dict[str, str],
        scan_date: str,
        max_setups: int = 15,
    ) -> str:
        """長期杯柄（杯柄突破，前瞻觀察版）：今日訊號 + 觀察名單。"""
        signals = sorted((h for h in hits if h.kind == "signal"), key=lambda h: h.risk_pct)
        setups = sorted((h for h in hits if h.kind == "setup"), key=lambda h: h.trigger / h.close)
        tp = int(CH_TAKE_PROFIT * 100)
        lines = [
            "☕ 長期杯柄突破｜前瞻觀察",
            f"日期：{scan_date}",
            "⚠️ 回測 2010–2026 扣成本 PF 1.70（三段 1.63 / 1.84 / 1.67）、勝率 52%，未達 PF 2；"
            "條件取自敏感度測試變體，現在起前瞻驗證。停損約 10–15%，請控制部位。",
            "",
            f"【今日訊號】{len(signals)} 檔：明天開盤買（開盤鎖漲停或 ≤ 停損不買），停損＝杯柄低點，"
            f"+{tp}% 停利，最多 {CH_MAX_HOLD} 個交易日",
        ]
        for i, h in enumerate(signals, 1):
            lines += [
                f"{i}. {h.code} {stock_names.get(h.code, '')}｜收盤 {h.close:.2f}｜量 {h.volume_lots:.0f} 張",
                f"   停損 {h.handle_low:.2f}（以收盤估 -{h.risk_pct:.1f}%）｜右杯緣 {h.rim_right:.2f}",
                f"   杯 {h.l_date[:7]}→{h.r_date[:7]}（{h.cup_bars} 根、深 {h.cup_depth_pct:.0f}%）"
                f"｜杯柄 {h.handle_bars} 根、深 {h.handle_depth_pct:.0f}%",
                f"   底部：{h.base_quiet}（日波動 {h.base_vol_pct:.2f}%）",
            ]
        lines += ["", f"【觀察名單】{len(setups)} 檔：收盤 > 觸發價、且 ≤ 右杯緣、量 ≥ 500 張即成訊號"]
        for i, h in enumerate(setups[:max_setups], 1):
            gap = (h.trigger / h.close - 1) * 100
            lines.append(
                f"{i}. {h.code} {stock_names.get(h.code, '')}｜收盤 {h.close:.2f}｜觸發 > {h.trigger:.2f}（{gap:+.1f}%）"
                f"｜右杯緣 {h.rim_right:.2f}｜杯柄低 {h.handle_low:.2f}｜底部{h.base_quiet}"
            )
        if len(setups) > max_setups:
            lines.append(f"... 其餘 {len(setups) - max_setups} 檔")
        lines += [
            "",
            f"底部安靜程度＝左杯緣以來每日漲跌幅標準差：≤ {CH_QUIET_MAX:.2f}% 安靜、> {CH_NOISY_MIN:.2f}% 震盪。"
            "回測安靜組較好但未通過驗證，只做紀錄，不影響是否進場。",
            "價格為還原權息價；杯柄期間若有除權息，停損價與券商報價會有差距。",
        ]
        return "\n".join(lines)

    def notify_cup_handle_results(
        self,
        hits: List[CupHandleHit],
        stock_names: Dict[str, str],
        scan_date: str,
        chart_paths: Optional[Dict[str, Path]] = None,
        batch_delay: float = 1.0,
    ) -> None:
        if not self.configured:
            logger.warning("Telegram 未設定")
            return
        self.send_message(self.format_cup_handle_summary(hits, stock_names, scan_date))
        for h in hits:
            path = (chart_paths or {}).get(h.code)
            if h.kind != "signal" or path is None or not path.exists():
                continue
            time.sleep(batch_delay)
            self.send_photo(
                path,
                caption=f"☕ {h.code} {stock_names.get(h.code, '')}｜長期杯柄突破｜停損 {h.handle_low:.2f}",
            )

    def notify_high_base_results(
        self,
        theme_hits: List[HighBaseSignal],
        other_hits: List[HighBaseSignal],
        excluded: List[HighBaseExclusion],
        stock_names: Dict[str, str],
        chart_paths: Dict[str, Path],
        scan_date: str,
        metadata: Optional[Dict[str, StockMetadata]] = None,
        chip_flows: Optional[Dict[str, InstitutionalFlow]] = None,
        resonance_codes: Optional[List[str]] = None,
        checks_skipped: Optional[List[str]] = None,
        batch_delay: float = 1.0,
        high_win_only: bool = False,
    ) -> None:
        if not self.configured:
            logger.warning("Telegram 未設定")
            return

        meta = metadata or {}
        self.send_message(
            self.format_high_base_summary(
                theme_hits,
                other_hits,
                excluded,
                stock_names,
                scan_date,
                metadata=meta,
                chip_flows=chip_flows,
                resonance_codes=resonance_codes,
                checks_skipped=checks_skipped,
                high_win_only=high_win_only,
            )
        )
        if high_win_only:
            theme_hits = [s for s in theme_hits if s.is_high_win_setup]
            other_hits = [s for s in other_hits if s.is_high_win_setup]
        time.sleep(batch_delay)

        chips = chip_flows or {}
        for s in theme_hits + other_hits:
            path = chart_paths.get(s.stock_code)
            if not path or not path.exists():
                continue
            name = stock_names.get(s.stock_code, s.stock_code)
            caption_lines = [
                f"📊 高檔收斂洗盤 {s.stock_code} {name}｜{s.kind_label}",
                f"收盤 {s.close:.2f} | 區頂 {s.box.top_close:.2f} | 整理 {s.box.length} 日",
                self._format_industry_caption(s.stock_code, meta),
                f"參考進場：{s.entry_rule}",
                "⚠️ 觀察名單，非買進訊號",
                f"停損：收盤跌破 {s.stop_loss_price:.2f}（{s.risk_pct:.1f}%）",
            ]
            if s.is_high_win_setup:
                caption_lines.insert(1, "🎯 高勝率組合")
                caption_lines.append(f"🎯 {self._high_win_target_text(s)}")
            flow = chips.get(s.stock_code)
            if flow is not None:
                caption_lines.append(format_chip_line(flow, indent=False))
            self.send_photo(path, caption="\n".join(caption_lines))
            time.sleep(batch_delay)

    def _format_theme_line(
        self,
        result: ThemeScreenResult,
        index: int,
        stock_names: Dict[str, str],
    ) -> str:
        name = stock_names.get(result.stock_code, "")
        groups = "、".join(result.groups) if result.groups else "—"
        lines = [
            f"{index}. 🔥 {result.stock_code} {name}",
            f"   收盤 {result.close:.2f} | 20日漲幅 {result.gain_20d_pct}%",
            f"   市值 {result.market_cap_billions:.1f}億 | 董監 {result.director_holding_pct:.1f}%",
            f"   產業：{result.industry} | 族群：{groups}",
            f"   量比 {result.volume_ratio:.2f}× | 突破 {result.high_20d:.2f}",
        ]
        for note in result.review_notes[-2:]:
            lines.append(f"   {note}")
        return "\n".join(lines)

    def format_theme_summary(
        self,
        results: List[ThemeScreenResult],
        stock_names: Dict[str, str],
        scan_date: str,
        hot_industries: Optional[List[str]] = None,
        stage1_count: int = 0,
    ) -> str:
        if not results:
            hot_line = ""
            if hot_industries:
                hot_line = f"\n熱門產業：{'、'.join(hot_industries)}"
            stage_line = f"（第一階段候選 {stage1_count} 檔）" if stage1_count else ""
            return (
                f"🔥 低位題材動能選股\n日期：{scan_date}\n\n"
                f"今日無符合條件個股。{stage_line}{hot_line}"
            )

        lines = [
            "🔥 低位題材動能選股",
            f"日期：{scan_date}",
            f"符合：{len(results)} 檔（第一階段 {stage1_count} 檔）",
            "",
        ]
        if hot_industries:
            lines.append(f"熱門產業：{'、'.join(hot_industries)}")
            lines.append("")
        lines.extend(format_theme_rotation_block(results))

        for i, r in enumerate(results[:15], 1):
            lines.append(self._format_theme_line(r, i, stock_names))
        if len(results) > 15:
            lines.append(f"... 其餘 {len(results) - 15} 檔")

        return "\n".join(lines)

    def notify_theme_results(
        self,
        results: List[ThemeScreenResult],
        stock_names: Dict[str, str],
        chart_paths: Dict[str, Path],
        scan_date: str,
        hot_industries: Optional[List[str]] = None,
        stage1_count: int = 0,
        batch_delay: float = 1.0,
    ) -> None:
        if not self.configured:
            logger.warning("Telegram 未設定")
            return

        summary = self.format_theme_summary(
            results,
            stock_names,
            scan_date,
            hot_industries=hot_industries,
            stage1_count=stage1_count,
        )
        self.send_message(summary)
        time.sleep(batch_delay)

        for r in results:
            path = chart_paths.get(r.stock_code)
            if path and path.exists():
                name = stock_names.get(r.stock_code, r.stock_code)
                groups = "、".join(r.groups) if r.groups else "—"
                caption = "\n".join(
                    [
                        f"🔥 {r.stock_code} {name}",
                        f"收盤 {r.close:.2f} | 20日漲幅 {r.gain_20d_pct}%",
                        f"市值 {r.market_cap_billions:.1f}億 | 董監 {r.director_holding_pct:.1f}%",
                        f"產業：{r.industry} | 族群：{groups}",
                        f"量比 {r.volume_ratio:.2f}×",
                    ]
                )
                self.send_photo(path, caption=caption)
                time.sleep(batch_delay)

    # ---------------------------------------------------------------- 量增價平吃貨

    def _format_accumulation_line(
        self,
        alert: AccumulationAlert,
        index: int,
        stock_names: Dict[str, str],
        metadata: Dict[str, StockMetadata],
        chip_flows: Optional[Dict[str, InstitutionalFlow]] = None,
    ) -> str:
        s = alert.setup
        name = stock_names.get(alert.stock_code, "")
        if alert.is_breakout:
            head = (
                f"   收盤 {alert.close:.2f} 突破箱頂 {s.box_high:.2f} | 量 {alert.volume_lots:,.0f} 張"
                f"（吃貨均量 {alert.breakout_volume_x:.1f}×）"
            )
        else:
            flag = "（⚠️ 跌破箱底）" if alert.below_box else ""
            head = f"   收盤 {alert.close:.2f} | 箱型 {s.box_low:.2f}～{s.box_high:.2f}{flag}"
        lines = [
            f"{index}. {alert.stock_code} {name}",
            head,
            self._format_industry_line(alert.stock_code, metadata),
            f"   吃貨 {s.signal_date:%m/%d}（{alert.days_since_setup} 日前）：均量 {s.base_avg_lots:,.0f}→"
            f"{s.window_avg_lots:,.0f} 張（{s.vol_ratio:.0f}×）",
        ]
        if alert.is_breakout:
            lines.append(f"   停損：盤中跌破 {alert.stop_loss_price:.2f} 全出（箱底 −{ACC_STOP_BUFFER_PCT:g}%）")
            if alert.est_half_tp_price is not None:
                lines.append(
                    f"   🎯 {ACC_HALF_TP_R:g}R 停利 ≈ {alert.est_half_tp_price:.2f} 先賣一半"
                    "（以今日收盤估算，依明日開盤價重算）"
                )
            lines.append(
                f"   不追高：明日開盤 > {alert.max_chase_price:.2f}（箱頂 +{ACC_MAX_ENTRY_GAP_PCT:g}%）不追"
            )
            if alert.is_climax:
                lines.append(f"   ⚠️ 爆量突破（>{ACC_CLIMAX_VOL_X:g}× 吃貨均量），回測此類平均較弱")
        flow = (chip_flows or {}).get(alert.stock_code)
        if flow is not None and alert.is_breakout:
            lines.append(format_chip_line(flow))
        return "\n".join(lines)

    def format_accumulation_summary(
        self,
        breakouts: List[AccumulationAlert],
        watching: List[AccumulationAlert],
        stock_names: Dict[str, str],
        scan_date: str,
        metadata: Optional[Dict[str, StockMetadata]] = None,
        chip_flows: Optional[Dict[str, InstitutionalFlow]] = None,
        stale_count: int = 0,
        max_watching: int = 15,
    ) -> str:
        meta = metadata or {}
        lines = [
            "📊 量增價平吃貨 → 放量突破",
            f"日期：{scan_date}",
            f"⚠️ {ACC_NOTE}",
            f"今日突破 {len(breakouts)} 檔｜吃貨中 {len(watching)} 檔",
        ]
        if breakouts:
            lines += ["", "【🔥 今日突破（參考明日開盤進場）】"]
            for i, a in enumerate(breakouts, 1):
                lines.append(self._format_accumulation_line(a, i, stock_names, meta, chip_flows))
        else:
            lines += ["", "今日無突破個股。"]
        if watching:
            lines += ["", "【👀 吃貨中，等待收盤放量突破箱頂】"]
            for i, a in enumerate(watching[:max_watching], 1):
                lines.append(self._format_accumulation_line(a, i, stock_names, meta))
            if len(watching) > max_watching:
                lines.append(f"... 其餘 {len(watching) - max_watching} 檔")
        if stale_count:
            lines.append(f"⚠️ {stale_count} 檔資料未更新到今日，未列入")
        if breakouts:
            lines += ["", ACC_EXIT_RULE_TEXT]
        return "\n".join(lines)

    def notify_accumulation_results(
        self,
        breakouts: List[AccumulationAlert],
        watching: List[AccumulationAlert],
        stock_names: Dict[str, str],
        chart_paths: Dict[str, Path],
        scan_date: str,
        metadata: Optional[Dict[str, StockMetadata]] = None,
        chip_flows: Optional[Dict[str, InstitutionalFlow]] = None,
        stale_count: int = 0,
        batch_delay: float = 1.0,
    ) -> None:
        if not self.configured:
            logger.warning("Telegram 未設定")
            return

        meta = metadata or {}
        self.send_message(
            self.format_accumulation_summary(
                breakouts,
                watching,
                stock_names,
                scan_date,
                metadata=meta,
                chip_flows=chip_flows,
                stale_count=stale_count,
            )
        )
        time.sleep(batch_delay)

        chips = chip_flows or {}
        for a in breakouts:
            path = chart_paths.get(a.stock_code)
            if not path or not path.exists():
                continue
            name = stock_names.get(a.stock_code, a.stock_code)
            caption_lines = [
                f"🔥 吃貨後放量突破 {a.stock_code} {name}",
                self._format_industry_caption(a.stock_code, meta),
                *a.review_notes,
                "⚠️ 觀察名單，非買進訊號",
            ]
            flow = chips.get(a.stock_code)
            if flow is not None:
                caption_lines.append(format_chip_line(flow, indent=False))
            self.send_photo(path, caption="\n".join(caption_lines))
            time.sleep(batch_delay)

    # ---------------------------------------------------------------- 型態相似度比對

    def _format_pattern_line(
        self,
        hit: PatternHit,
        index: int,
        stock_names: Dict[str, str],
        metadata: Dict[str, StockMetadata],
        chip_flows: Optional[Dict[str, InstitutionalFlow]] = None,
    ) -> str:
        name = stock_names.get(hit.stock_code, "")
        c = hit.components
        lines = [
            f"{index}. {hit.stock_code} {name}｜{hit.score:.0f} 分（最像 {hit.template.label}"
            + (f" {hit.template.note}" if hit.template.note else "")
            + "）",
            f"   收盤 {hit.close:.2f} | 量 {hit.volume_lots:,.0f} 張 | 均線差距 {hit.ma_spread_pct:.1f}%"
            f" | 距 60 日高 {hit.vs_high_pct:+.1f}%",
            self._format_industry_line(hit.stock_code, metadata),
            f"   價格 {c['price'] * 100:.0f}｜量能 {c['volume'] * 100:.0f}｜均線糾結 {c['ma_spread'] * 100:.0f}"
            f"｜振幅/位置 {c['scalars'] * 100:.0f}",
        ]
        flow = (chip_flows or {}).get(hit.stock_code)
        if flow is not None:
            lines.append(format_chip_line(flow))
        return "\n".join(lines)

    def format_pattern_summary(
        self,
        hits: List[PatternHit],
        stock_names: Dict[str, str],
        scan_date: str,
        template_count: int,
        candidates: int = 0,
        metadata: Optional[Dict[str, StockMetadata]] = None,
        chip_flows: Optional[Dict[str, InstitutionalFlow]] = None,
        stale_count: int = 0,
        min_score: float = PM_MIN_SCORE,
    ) -> str:
        meta = metadata or {}
        lines = [
            "🔍 型態相似度比對（以圖搜圖）",
            f"日期：{scan_date}",
            f"⚠️ {PM_NOTE}",
            f"樣板 {template_count} 個｜≥ {min_score:g} 分 {candidates} 檔"
            + (f"，列出前 {len(hits)} 檔" if candidates > len(hits) else ""),
        ]
        if hits:
            lines.append("")
            for i, h in enumerate(hits, 1):
                lines.append(self._format_pattern_line(h, i, stock_names, meta, chip_flows))
        else:
            lines += ["", "今日沒有與樣板相似的個股。"]
        if stale_count:
            lines.append(f"⚠️ {stale_count} 檔資料未更新到今日，未列入")
        return "\n".join(lines)

    def notify_pattern_results(
        self,
        hits: List[PatternHit],
        stock_names: Dict[str, str],
        chart_paths: Dict[str, Path],
        scan_date: str,
        template_count: int,
        candidates: int = 0,
        metadata: Optional[Dict[str, StockMetadata]] = None,
        chip_flows: Optional[Dict[str, InstitutionalFlow]] = None,
        stale_count: int = 0,
        min_score: float = PM_MIN_SCORE,
        batch_delay: float = 1.0,
    ) -> None:
        if not self.configured:
            logger.warning("Telegram 未設定")
            return
        meta = metadata or {}
        self.send_message(
            self.format_pattern_summary(
                hits,
                stock_names,
                scan_date,
                template_count,
                candidates=candidates,
                metadata=meta,
                chip_flows=chip_flows,
                stale_count=stale_count,
                min_score=min_score,
            )
        )
        time.sleep(batch_delay)
        for h in hits:
            path = chart_paths.get(h.stock_code)
            if not path or not path.exists():
                continue
            name = stock_names.get(h.stock_code, h.stock_code)
            caption_lines = [
                f"🔍 型態相似 {h.stock_code} {name}（{h.score:.0f} 分）",
                self._format_industry_caption(h.stock_code, meta),
                *h.review_notes,
                "⚠️ 觀察名單，非買進訊號",
            ]
            self.send_photo(path, caption="\n".join(caption_lines))
            time.sleep(batch_delay)
