"""每日排除條件用的市場資料：處置股名單、本益比（TWSE / TPEX openapi）。

只反映「最新一天」的公告，用於每日掃描；歷史回測不套用（沒有逐日歷史）。
任何來源失敗時回傳 None，呼叫端應標示「未檢查」，而不是當作沒有處置。
"""

from __future__ import annotations

import logging
import re
import statistics
from datetime import date
from typing import Dict, Iterable, Optional, Set, Tuple

import requests

from src.data.stock_metadata import MISSING, StockMetadata
from src.data.twse_opendata import _HEADERS, _parse_float

logger = logging.getLogger(__name__)

TWSE_PUNISH_URL = "https://openapi.twse.com.tw/v1/announcement/punish"
TPEX_DISPOSAL_URL = "https://www.tpex.org.tw/openapi/v1/tpex_disposal_information"
TWSE_PE_URL = "https://openapi.twse.com.tw/v1/exchangeReport/BWIBBU_ALL"
TPEX_PE_URL = "https://www.tpex.org.tw/openapi/v1/tpex_mainboard_peratio_analysis"

MIN_INDUSTRY_PEERS = 5

_ROC_DATE = re.compile(r"(\d{2,3})\D?(\d{2})\D?(\d{2})")


def _roc_to_date(text: str) -> Optional[date]:
    match = _ROC_DATE.search(text or "")
    if not match:
        return None
    try:
        return date(int(match.group(1)) + 1911, int(match.group(2)), int(match.group(3)))
    except ValueError:
        return None


def parse_disposal_period(text: str) -> Optional[Tuple[date, date]]:
    """'1151215~1151221' 或 '115/12/21～115/12/28' → (起日, 迄日)。"""
    parts = re.split(r"[~～]", str(text or ""))
    if len(parts) != 2:
        return None
    start, end = _roc_to_date(parts[0]), _roc_to_date(parts[1])
    if start is None or end is None:
        return None
    return start, end


def _get_json(url: str, referer: str) -> Optional[list]:
    try:
        response = requests.get(url, headers={**_HEADERS, "Referer": referer}, timeout=60)
        response.raise_for_status()
        data = response.json()
        return data if isinstance(data, list) else None
    except Exception as exc:
        logger.warning("讀取 %s 失敗: %s", url, exc)
        return None


def disposal_codes_from_rows(
    rows: Iterable[dict],
    as_of: date,
    code_keys: Tuple[str, ...] = ("Code", "SecuritiesCompanyCode"),
) -> Set[str]:
    codes: Set[str] = set()
    for row in rows:
        code = next((str(row[k]).strip() for k in code_keys if row.get(k)), "")
        period = parse_disposal_period(row.get("DispositionPeriod", ""))
        if not code or period is None:
            continue
        start, end = period
        if start <= as_of <= end:
            codes.add(code)
    return codes


def fetch_disposal_codes(as_of: Optional[date] = None) -> Optional[Set[str]]:
    """as_of 當天仍在處置期間的上市＋上櫃代號；兩個來源都失敗才回傳 None。"""
    ref = as_of or date.today()
    twse = _get_json(TWSE_PUNISH_URL, "https://www.twse.com.tw/")
    tpex = _get_json(TPEX_DISPOSAL_URL, "https://www.tpex.org.tw/")
    if twse is None and tpex is None:
        return None
    codes = disposal_codes_from_rows(twse or [], ref) | disposal_codes_from_rows(tpex or [], ref)
    logger.info("處置股：%d 檔（%s）", len(codes), ref)
    return codes


def fetch_pe_ratios() -> Optional[Dict[str, float]]:
    """最新本益比（上市 BWIBBU_ALL + 上櫃 peratio_analysis）；虧損或無資料者不列入。"""
    twse = _get_json(TWSE_PE_URL, "https://www.twse.com.tw/")
    tpex = _get_json(TPEX_PE_URL, "https://www.tpex.org.tw/")
    if twse is None and tpex is None:
        return None
    result: Dict[str, float] = {}
    for row in twse or []:
        pe = _parse_float(row.get("PEratio"))
        if pe and pe > 0:
            result[str(row.get("Code", "")).strip()] = pe
    for row in tpex or []:
        pe = _parse_float(row.get("PriceEarningRatio"))
        if pe and pe > 0:
            result[str(row.get("SecuritiesCompanyCode", "")).strip()] = pe
    logger.info("本益比：%d 檔", len(result))
    return result


def industry_pe_medians(
    pe_ratios: Dict[str, float],
    metadata: Dict[str, StockMetadata],
    min_peers: int = MIN_INDUSTRY_PEERS,
) -> Dict[str, float]:
    """產業別 → 本益比中位數（同業少於 min_peers 檔的產業不計算）。"""
    by_industry: Dict[str, list] = {}
    for code, pe in pe_ratios.items():
        meta = metadata.get(code)
        if meta is None or meta.industry == MISSING:
            continue
        by_industry.setdefault(meta.industry, []).append(pe)
    return {
        industry: round(statistics.median(values), 2)
        for industry, values in by_industry.items()
        if len(values) >= min_peers
    }
