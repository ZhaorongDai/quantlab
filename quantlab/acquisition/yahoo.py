"""Download US equity daily bars from Yahoo Finance's key-free chart endpoint."""

from __future__ import annotations

import functools
from collections.abc import Sequence
from dataclasses import replace
from datetime import date, datetime, time, timedelta
from pathlib import Path
from urllib.parse import quote
from zoneinfo import ZoneInfo

import polars as pl
import requests

from quantlab.acquisition.base import Capability, SourceDescriptor, register_source
from quantlab.acquisition.config import AcquisitionConfig, stock_acquisition_config
from quantlab.acquisition.refresh import RawTierRefreshResult, RefreshedPart
from quantlab.acquisition.symbol_batch import SymbolBatchAcquisition
from quantlab.dataset.stock import StockDataset

CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart"
USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36"
EXCHANGE_TZ = ZoneInfo("America/New_York")
QUOTE_COLUMNS = ("open", "high", "low", "close", "volume")
RAW_SCHEMA = {
    "timestamp": pl.Datetime("us"),
    "symbol": pl.String,
    "vendor": pl.String,
    **{name: pl.Float64 for name in (*QUOTE_COLUMNS, "adjClose", "divCash", "splitFactor")},
}


def _session_date(epoch: int) -> date:
    return datetime.fromtimestamp(epoch, EXCHANGE_TZ).date()


def parse_chart(payload: dict, symbol: str) -> pl.DataFrame:
    """Read Yahoo's chart JSON into daily rows with naive midnight timestamps.

    Yahoo's OHLC is already split-adjusted. The separately reported adjusted
    close and corporate actions are preserved, not applied a second time.
    Bars missing any OHLC value are omitted. Volume and adjusted close can
    be null; dates without an event have zero dividends and a split factor
    of one.
    """
    chart = payload["chart"]
    if error := chart.get("error"):
        raise ValueError(f"Yahoo Finance chart error for {symbol!r}: {error}")
    results = chart["result"]
    if not results or not (epochs := results[0].get("timestamp")):
        return pl.DataFrame(schema=RAW_SCHEMA)

    result = results[0]
    indicators = result["indicators"]
    quotes = (indicators.get("quote") or [{}])[0]
    adjusted = (indicators.get("adjclose") or [{}])[0].get("adjclose")
    events = result.get("events") or {}
    dividends: dict[date, float] = {}
    splits: dict[date, float] = {}
    for event in (events.get("dividends") or {}).values():
        day = _session_date(event["date"])
        dividends[day] = dividends.get(day, 0.0) + event["amount"]
    for event in (events.get("splits") or {}).values():
        day = _session_date(event["date"])
        splits[day] = splits.get(day, 1.0) * event["numerator"] / event["denominator"]

    def value(values, index):
        return values[index] if values is not None and index < len(values) else None

    rows = []
    for index, epoch in enumerate(epochs):
        bar = [value(quotes.get(name), index) for name in QUOTE_COLUMNS]
        if epoch is None or any(item is None for item in bar[:4]):
            continue
        day = _session_date(epoch)
        rows.append((
            datetime.combine(day, time.min), symbol, "yahoo", *bar,
            value(adjusted, index), dividends.get(day, 0.0), splits.get(day, 1.0),
        ))
    return pl.DataFrame(rows, schema=RAW_SCHEMA, orient="row")


class YahooAcquisition(SymbolBatchAcquisition):
    """Fetch daily US equity bars, one ticker per chart request.

    The shared acquisition handles 429/5xx retries, Parquet shards and
    per-symbol watermarks. This endpoint needs no credential or page token.

    Parameters
    ----------
    config : AcquisitionConfig
        Daily US equities config with ``vendor="yahoo"`` and a ticker roster.
    """

    VENDOR = "yahoo"
    DEFAULT_BATCH_SIZE = 1
    RAW_SCHEMA = RAW_SCHEMA
    RAW_COLUMNS = tuple(RAW_SCHEMA)

    def __init__(self, config: AcquisitionConfig):
        super().__init__(replace(
            config, end_date=config.end_date or datetime.now(EXCHANGE_TZ).date().isoformat(),
        ))

    def _fetch_page(self, symbols, start_date, end_date, page_token=None):
        """Fetch an inclusive window; Yahoo's upper timestamp bound is exclusive."""
        start = date.fromisoformat(start_date)
        stop = date.fromisoformat(end_date) + timedelta(days=1)
        params = {
            "interval": "1d",
            "events": "div,splits",
            "period1": int(datetime.combine(start, time.min, EXCHANGE_TZ).timestamp()),
            "period2": int(datetime.combine(stop, time.min, EXCHANGE_TZ).timestamp()),
        }
        frames = []
        for symbol in symbols:
            ticker = quote(symbol.replace(".", "-"), safe="")
            response = requests.get(
                f"{CHART_URL}/{ticker}", params=params, headers={"User-Agent": USER_AGENT}, timeout=60,
            )
            response.raise_for_status()
            frames.append(parse_chart(response.json(), symbol))
        return pl.concat(frames), None


def refresh_raw_tier(
    download_dir: str | Path, *, symbols: Sequence[str], start: str, end: date | None = None,
) -> RawTierRefreshResult:
    """Refresh Yahoo bars under ``<download_dir>/yahoo`` from per-symbol watermarks.

    A first run starts at ``start`` (YYYY-MM-DD); ``end`` is inclusive and
    defaults to today. A failed ticker is reported independently of the others.
    """
    root = Path(download_dir)
    result = YahooAcquisition(AcquisitionConfig(
        market="us_equity", frequency="1d", vendor="yahoo",
        raw_data_dir_path=str(root / "yahoo"),
        watermark_path=str(root / "_watermarks" / "yahoo"),
        symbols=tuple(symbols), start_date=start,
        end_date=end.isoformat() if end is not None else None,
    )).refresh().last_result
    return RawTierRefreshResult("yahoo", tuple(
        RefreshedPart.failure(name, result.failures[name]) if name in result.failures
        else RefreshedPart(name, "downloaded")
        for name in result.requested
    ))


YAHOO_SOURCE = register_source(SourceDescriptor(
    vendor="yahoo",
    display_name="Yahoo Finance",
    symbol_batch_cls=YahooAcquisition,
    config_factory=functools.partial(stock_acquisition_config, vendor="yahoo"),
    capabilities=(Capability(
        market="us_equity", frequency="1d", data_type=None,
        symbol_batch_cls=YahooAcquisition, dataset_cls=StockDataset,
    ),),
    required_env=(),
    raw_tier_refresh=refresh_raw_tier,
))
