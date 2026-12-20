"""月營收年增率（FinMind TaiwanStockMonthRevenue + 本地快取）。

公布時點：法規要求次月 10 日前公布；FinMind 的 create_time 是實際寫入日。
回測時以 min(create_time, 次月10日) 作為「可得日」，只用當時已公布的月份，避免偷看未來。
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Optional

import pandas as pd
import requests

from src.data.stock_metadata import FINMIND_API_URL, _finmind_headers

logger = logging.getLogger(__name__)

CACHE_DIR = Path("data/cache/revenue")
CACHE_TTL_HOURS = 24
DEFAULT_START = date(2018, 1, 1)


@dataclass(frozen=True)
class RevenueYoY:
    year: int
    month: int
    revenue: float
    revenue_last_year: float
    yoy_pct: float

    @property
    def label(self) -> str:
        return f"{self.year}/{self.month:02d}"


def _statutory_deadline(year: int, month: int) -> date:
    """營收月份 (year, month) 的法定公布期限：次月 10 日。"""
    if month == 12:
        return date(year + 1, 1, 10)
    return date(year, month + 1, 10)


def _available_date(year: int, month: int, create_time: object) -> date:
    deadline = _statutory_deadline(year, month)
    try:
        created = pd.Timestamp(str(create_time)).date() if create_time else None
    except (ValueError, TypeError):
        created = None
    if created is None:
        return deadline
    return min(created, deadline)


def normalize_revenue_rows(rows: list) -> pd.DataFrame:
    """FinMind 原始 rows → revenue_year / revenue_month / revenue / available_date。"""
    records = []
    for item in rows or []:
        try:
            year = int(item["revenue_year"])
            month = int(item["revenue_month"])
            revenue = float(item["revenue"])
        except (KeyError, TypeError, ValueError):
            continue
        records.append(
            {
                "revenue_year": year,
                "revenue_month": month,
                "revenue": revenue,
                "available_date": _available_date(year, month, item.get("create_time")),
            }
        )
    if not records:
        return pd.DataFrame(columns=["revenue_year", "revenue_month", "revenue", "available_date"])
    df = pd.DataFrame(records)
    df = df.drop_duplicates(subset=["revenue_year", "revenue_month"], keep="last")
    return df.sort_values(["revenue_year", "revenue_month"]).reset_index(drop=True)


def _cache_path(stock_code: str) -> Path:
    return CACHE_DIR / f"{stock_code}.json"


def _cache_fresh(path: Path) -> bool:
    if not path.exists():
        return False
    age = pd.Timestamp.now() - pd.Timestamp(path.stat().st_mtime, unit="s")
    return age.total_seconds() < CACHE_TTL_HOURS * 3600


def fetch_monthly_revenue(
    stock_code: str,
    start_date: date = DEFAULT_START,
    use_cache: bool = True,
) -> Optional[pd.DataFrame]:
    """抓單檔月營收；失敗回傳 None（呼叫端視為「未檢查」）。"""
    path = _cache_path(stock_code)
    if use_cache and _cache_fresh(path):
        try:
            return normalize_revenue_rows(json.loads(path.read_text(encoding="utf-8")))
        except Exception:
            pass

    params = {
        "dataset": "TaiwanStockMonthRevenue",
        "data_id": stock_code,
        "start_date": start_date.isoformat(),
    }
    try:
        response = requests.get(
            FINMIND_API_URL, params=params, headers=_finmind_headers(), timeout=30
        )
        response.raise_for_status()
        payload = response.json()
        if payload.get("status") != 200:
            logger.debug("FinMind 月營收 %s 回應異常: %s", stock_code, payload.get("msg"))
            return None
        rows = payload.get("data") or []
    except Exception as exc:
        logger.debug("FinMind 月營收 %s 失敗: %s", stock_code, exc)
        return None

    if use_cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    return normalize_revenue_rows(rows)


def revenue_yoy_as_of(revenue_df: Optional[pd.DataFrame], as_of: date) -> Optional[RevenueYoY]:
    """as_of 當天已公布的最新月營收，相對去年同月的年增率。資料不足回傳 None。"""
    if revenue_df is None or revenue_df.empty:
        return None
    known = revenue_df[revenue_df["available_date"] <= as_of]
    if known.empty:
        return None
    latest = known.iloc[-1]
    year, month = int(latest["revenue_year"]), int(latest["revenue_month"])
    prior = revenue_df[
        (revenue_df["revenue_year"] == year - 1) & (revenue_df["revenue_month"] == month)
    ]
    if prior.empty:
        return None
    last_year = float(prior.iloc[-1]["revenue"])
    if last_year <= 0:
        return None
    current = float(latest["revenue"])
    return RevenueYoY(
        year=year,
        month=month,
        revenue=current,
        revenue_last_year=last_year,
        yoy_pct=round((current / last_year - 1) * 100, 1),
    )


def get_revenue_yoy(stock_code: str, as_of: date) -> Optional[RevenueYoY]:
    return revenue_yoy_as_of(fetch_monthly_revenue(stock_code), as_of)
