"""Download Binance Public Data monthly spot kline archives without credentials."""

from __future__ import annotations

import functools
import io
import zipfile
from collections.abc import Sequence
from dataclasses import replace
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

import polars as pl
import requests

from quantlab.acquisition.base import Capability, SourceDescriptor, register_source
from quantlab.acquisition.config import AcquisitionConfig, stock_acquisition_config
from quantlab.acquisition.refresh import RawTierRefreshResult, RefreshedPart
from quantlab.acquisition.symbol_batch import SymbolBatchAcquisition
from quantlab.dataset.binance import BinanceSpotDataset
from quantlab.enums.data import BinanceCSVHeaders, Frequency

MONTHLY_URL = "https://data.binance.vision/data/spot/monthly/klines"
FIRST_MONTH = "2017-07-01"
_COLUMNS = {
    "Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume",
    "Quote asset volume": "quote_volume", "Number of trades": "trades",
    "Taker buy base asset volume": "taker_buy_base_volume",
    "Taker buy quote asset volume": "taker_buy_quote_volume",
}
RAW_SCHEMA = {
    "timestamp": pl.Datetime("us"),
    "symbol": pl.String,
    "vendor": pl.String,
    **{name: pl.Int64 if name == "trades" else pl.Float64 for name in _COLUMNS.values()},
}


def parse_zip(content: bytes, symbol: str) -> pl.DataFrame:
    """Read the archive's headerless kline CSV and normalize epochs to naive UTC.

    Binance changed from millisecond to microsecond timestamps in 2025. The
    magnitude of each open timestamp determines its unit.
    """
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        csv_files = [name for name in archive.namelist() if name.endswith(".csv")]
        if len(csv_files) != 1:
            raise ValueError(f"Expected one Binance kline CSV for {symbol!r}, found {len(csv_files)}.")
        with archive.open(csv_files[0]) as csv_file:
            if not csv_file.peek(1):
                return pl.DataFrame(schema=RAW_SCHEMA)
            frame = pl.read_csv(
                csv_file, has_header=False, new_columns=BinanceCSVHeaders.SPOT,
                schema_overrides={
                    "Open time": pl.Int64,
                    **{source: RAW_SCHEMA[target] for source, target in _COLUMNS.items()},
                },
                raise_if_empty=False,
            )
    if frame.is_empty():
        return pl.DataFrame(schema=RAW_SCHEMA)
    epoch = pl.col("Open time")
    timestamp = pl.when(epoch >= 10**15).then(epoch).otherwise(epoch * 1000)
    return frame.select(
        timestamp.cast(pl.Datetime("us")).alias("timestamp"),
        pl.lit(symbol).alias("symbol"),
        pl.lit("binance").alias("vendor"),
        *(pl.col(source).alias(target) for source, target in _COLUMNS.items()),
    )


def _next_month(month: date) -> date:
    return (month.replace(day=28) + timedelta(days=4)).replace(day=1)


class BinanceAcquisition(SymbolBatchAcquisition):
    """Fetch one spot symbol per batch and one calendar month per page.

    A missing month is skipped; HTTP 429, transient server failures and
    dropped connections are retried by the shared request policy. The
    watermark stops at the latest landed bar so an unpublished tail can
    still be fetched when Binance publishes it.
    """

    VENDOR = "binance"
    DEFAULT_BATCH_SIZE = 1
    SESSION_TIME_ZONE = "UTC"
    RAW_SCHEMA = RAW_SCHEMA
    RAW_COLUMNS = tuple(RAW_SCHEMA)

    def __init__(self, config: AcquisitionConfig):
        if config.market != "crypto_spot" or config.frequency not in ("1d", "1m"):
            raise ValueError("BinanceAcquisition needs crypto_spot market and 1d or 1m frequency.")
        super().__init__(replace(
            config,
            start_date=config.start_date or FIRST_MONTH,
            end_date=config.end_date or datetime.now(timezone.utc).date().isoformat(),
        ))
        self._covered: dict[str, str] = {}

    def _batches(self, symbols):
        """A monthly archive and its page ledger belong to one symbol."""
        for symbol in symbols:
            yield [symbol]

    def _fetch_page(self, symbols, start_date, end_date, page_token=None):
        """Fetch the next monthly archive and keep bars in the inclusive UTC window."""
        (symbol,) = symbols
        start, end = date.fromisoformat(start_date), date.fromisoformat(end_date)
        month = date.fromisoformat(page_token) if page_token else start.replace(day=1)
        if month > end:
            return pl.DataFrame(schema=RAW_SCHEMA), None
        interval = self.config.frequency
        key = month.strftime("%Y-%m")
        url = f"{MONTHLY_URL}/{symbol}/{interval}/{symbol}-{interval}-{key}.zip"
        response = requests.get(url, timeout=60)
        if response.status_code == 404:
            frame = pl.DataFrame(schema=RAW_SCHEMA)
        else:
            response.raise_for_status()
            frame = parse_zip(response.content, symbol).filter(
                (pl.col("timestamp") >= datetime.combine(start, time.min))
                & (pl.col("timestamp") <= datetime.combine(end, time.max))
            )
        following = _next_month(month)
        return frame, following.isoformat() if following <= end else None

    def _fetch_batch(self, symbols, start_date, end_date, ledger=None, batch_key=None):
        """Read the last covered day from the ledger, including resumed pages."""
        if ledger is None or batch_key is None:
            ledger, batch_key = self._ledger_for(self._validate_symbols(symbols), start_date, end_date)
        outcome = super()._fetch_batch(symbols, start_date, end_date, ledger, batch_key)
        (symbol,) = symbols
        last = next((page["last_timestamp"] for page in reversed(ledger.pages) if page.get("last_timestamp")), None)
        if last is not None:
            self._covered[symbol] = last[:10]
        else:
            self._covered.pop(symbol, None)
        return outcome

    def _write_watermark(self, symbol, last_date, start_date=None, no_data=False):
        """Do not mark unpublished months as covered."""
        covered = self._covered.get(symbol)
        if covered is not None:
            super()._write_watermark(symbol, covered, start_date=start_date)


def refresh_raw_tier(
    download_dir: str | Path, *, symbols: Sequence[str], start: str,
    frequency: Frequency = "1d", end: date | None = None,
) -> RawTierRefreshResult:
    """Refresh spot kline archives from each pair's watermark under the download root."""
    root = Path(download_dir) / "crypto_spot" / frequency / "klines"
    result = BinanceAcquisition(AcquisitionConfig(
        market="crypto_spot", frequency=frequency, vendor="binance",
        raw_data_dir_path=str(root / "binance"),
        watermark_path=str(root / "_watermarks" / "binance"),
        symbols=tuple(symbols), start_date=start,
        end_date=end.isoformat() if end is not None else None,
    )).refresh().last_result
    return RawTierRefreshResult("binance", tuple(
        RefreshedPart.failure(name, result.failures[name]) if name in result.failures
        else RefreshedPart(name, "downloaded")
        for name in result.requested
    ))


_CONFIG_FACTORY = functools.partial(
    stock_acquisition_config, market="crypto_spot", subdir="klines", vendor="binance",
)

BINANCE_SOURCE = register_source(SourceDescriptor(
    vendor="binance",
    display_name="Binance Public Data",
    symbol_batch_cls=BinanceAcquisition,
    config_factory=_CONFIG_FACTORY,
    capabilities=(
        Capability(
            market="crypto_spot", frequency="1d", data_type=None,
            symbol_batch_cls=BinanceAcquisition, dataset_cls=BinanceSpotDataset,
        ),
        Capability(
            market="crypto_spot", frequency="1m", data_type=None,
            symbol_batch_cls=BinanceAcquisition, dataset_cls=BinanceSpotDataset,
            config_factory=functools.partial(_CONFIG_FACTORY, frequency="1m"),
        ),
    ),
    required_env=(),
    raw_tier_refresh=refresh_raw_tier,
))
