"""Download US equity daily OHLCV from Stooq's CSV endpoint."""

from __future__ import annotations

import functools
import io
from collections.abc import Sequence
from dataclasses import replace
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import polars as pl
import requests

from quantlab.acquisition.base import Capability, SourceDescriptor, register_source
from quantlab.acquisition.config import AcquisitionConfig, stock_acquisition_config
from quantlab.acquisition.refresh import RawTierRefreshResult, RefreshedPart
from quantlab.acquisition.symbol_batch import SymbolBatchAcquisition
from quantlab.dataset.stock import StockDataset

CSV_URL = "https://stooq.com/q/d/l/"
CSV_FIELDS = ("Open", "High", "Low", "Close", "Volume")
RAW_SCHEMA = {
    "timestamp": pl.Datetime("us"),
    "symbol": pl.String,
    "vendor": pl.String,
    **{name.lower(): pl.Float64 for name in CSV_FIELDS},
}
EXCHANGE_TZ = ZoneInfo("America/New_York")


def parse_csv(text: str, symbol: str) -> pl.DataFrame:
    """Read Stooq's daily CSV, preserving its prices and the requested symbol.

    An empty body, a ``No data`` response or a header without rows is an
    empty frame. A non-CSV response is an error, not a covered date range.
    """
    text = text.removeprefix("\ufeff").strip()
    if not text or text.casefold() == "no data":
        return pl.DataFrame(schema=RAW_SCHEMA)
    frame = pl.read_csv(io.StringIO(text), infer_schema=False)
    if not {"Date", *CSV_FIELDS}.issubset(frame.columns):
        raise ValueError(f"Stooq did not return a daily OHLCV CSV for {symbol!r}.")
    return frame.select(
        pl.col("Date").str.to_date("%Y-%m-%d").cast(pl.Datetime("us")).alias("timestamp"),
        pl.lit(symbol).alias("symbol"),
        pl.lit("stooq").alias("vendor"),
        *(pl.col(name).cast(pl.Float64).alias(name.lower()) for name in CSV_FIELDS),
    ).drop_nulls(["timestamp", "open", "high", "low", "close"])


class StooqAcquisition(SymbolBatchAcquisition):
    """Fetch daily US equity bars, one ticker per CSV request, without a key.

    The shared acquisition handles retries, Parquet shards and per-symbol
    watermarks. The endpoint has no page token.

    Parameters
    ----------
    config : AcquisitionConfig
        Daily US equities config with ``vendor="stooq"`` and a ticker roster.
    """

    VENDOR = "stooq"
    DEFAULT_BATCH_SIZE = 1
    RAW_SCHEMA = RAW_SCHEMA
    RAW_COLUMNS = tuple(RAW_SCHEMA)

    def __init__(self, config: AcquisitionConfig):
        super().__init__(replace(
            config, end_date=config.end_date or datetime.now(EXCHANGE_TZ).date().isoformat(),
        ))

    def _fetch_page(self, symbols, start_date, end_date, page_token=None):
        """Fetch an inclusive window, adding the US suffix to bare tickers."""
        window = {"i": "d", "d1": start_date.replace("-", ""), "d2": end_date.replace("-", "")}
        frames = []
        for symbol in symbols:
            ticker = symbol.lower()
            if "." not in ticker:
                ticker += ".us"
            response = requests.get(CSV_URL, params={"s": ticker, **window}, timeout=60)
            response.raise_for_status()
            frames.append(parse_csv(response.text, symbol))
        return pl.concat(frames), None


def refresh_raw_tier(
    download_dir: str | Path, *, symbols: Sequence[str], start: str, end: date | None = None,
) -> RawTierRefreshResult:
    """Refresh Stooq bars under ``<download_dir>/stooq`` from per-symbol watermarks.

    A first run starts at ``start`` (YYYY-MM-DD); ``end`` is inclusive and
    defaults to today. A failed ticker is reported independently of the others.
    """
    root = Path(download_dir)
    result = StooqAcquisition(AcquisitionConfig(
        market="us_equity", frequency="1d", vendor="stooq",
        raw_data_dir_path=str(root / "stooq"),
        watermark_path=str(root / "_watermarks" / "stooq"),
        symbols=tuple(symbols), start_date=start,
        end_date=end.isoformat() if end is not None else None,
    )).refresh().last_result
    return RawTierRefreshResult("stooq", tuple(
        RefreshedPart.failure(name, result.failures[name]) if name in result.failures
        else RefreshedPart(name, "downloaded")
        for name in result.requested
    ))


STOOQ_SOURCE = register_source(SourceDescriptor(
    vendor="stooq",
    display_name="Stooq",
    symbol_batch_cls=StooqAcquisition,
    config_factory=functools.partial(stock_acquisition_config, vendor="stooq"),
    capabilities=(Capability(
        market="us_equity", frequency="1d", data_type=None,
        symbol_batch_cls=StooqAcquisition, dataset_cls=StockDataset,
    ),),
    required_env=(),
    raw_tier_refresh=refresh_raw_tier,
))
