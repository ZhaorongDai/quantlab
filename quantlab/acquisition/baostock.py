"""Download daily China A-share bars through BaoStock's optional client."""

from __future__ import annotations

import functools
import io
import threading
from collections.abc import Sequence
from contextlib import redirect_stdout
from datetime import date, datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

import polars as pl

from quantlab.acquisition.base import Capability, SourceDescriptor, register_source
from quantlab.acquisition.config import AcquisitionConfig, stock_acquisition_config
from quantlab.acquisition.refresh import RawTierRefreshResult, RefreshedPart
from quantlab.acquisition.symbol_batch import SymbolBatchAcquisition
from quantlab.dataset.stock import StockDataset

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")
PRICE_FIELDS = (
    "date,code,open,high,low,close,preclose,volume,amount,turn,"
    "tradestatus,pctChg,isST"
)
ADJUSTED_FIELDS = "date,close"
RAW_SCHEMA = {
    "timestamp": pl.Datetime("us"),
    "symbol": pl.String,
    "vendor": pl.String,
    "open": pl.Float64,
    "high": pl.Float64,
    "low": pl.Float64,
    "close": pl.Float64,
    "preclose": pl.Float64,
    "volume": pl.Float64,
    "amount": pl.Float64,
    "turn": pl.Float64,
    "pctChg": pl.Float64,
    "adjClose": pl.Float64,
    "tradestatus": pl.Int64,
    "isST": pl.Int64,
}
_BAOSTOCK_LOCK = threading.Lock()


class _DisconnectDetectingSocket:
    def __init__(self, socket):
        self._socket = socket
        socket.settimeout(60)

    def recv(self, size):
        data = self._socket.recv(size)
        if data == b"":
            raise ConnectionError("BaoStock server closed the socket")
        return data

    def __getattr__(self, name):
        return getattr(self._socket, name)


class BaostockError(RuntimeError):
    """A per-symbol BaoStock error response."""

    def __init__(self, code: str, message: str):
        self.code = str(code)
        super().__init__(f"BaoStock error {self.code}: {message}")


class BaostockConnectionError(BaostockError, ConnectionError):
    """A BaoStock response code classified as a transient connection error."""


def _raise_for_error(result, symbol: str, operation: str) -> None:
    """Raise the BaoStock error represented by a login or query result."""
    code = str(result.error_code)
    if code == "0":
        return
    message = getattr(result, "error_msg", "") or "unknown error"
    error_type = BaostockConnectionError if code.startswith("10002") else BaostockError
    raise error_type(code, f"{operation} for {symbol!r}: {message}")


def _result_rows(
    result, symbol: str, operation: str, page_count: int,
) -> list[list[str]]:
    """Read every row from a BaoStock result and check its final status."""
    rows = []
    while result.error_code == "0" and result.next():
        rows.append(result.get_row_data())
    _raise_for_error(result, symbol, operation)
    if result.error_code == "0" and len(result.data) == page_count:
        raise BaostockConnectionError(
            "10002007",
            f"next page not received for {operation} for {symbol!r}",
        )
    return rows


def _float(value: str | None) -> float | None:
    """Convert a BaoStock numeric cell, treating an empty string as null."""
    return float(value) if value not in (None, "") else None


def _integer(value: str | None) -> int | None:
    """Convert a BaoStock integer cell, treating an empty string as null."""
    return int(value) if value not in (None, "") else None


def parse_rows(
    primary_rows: Sequence[Sequence[str]],
    adjusted_rows: Sequence[Sequence[str]],
    symbol: str,
) -> pl.DataFrame:
    """Join BaoStock's raw and 后复权 rows into the daily raw schema."""
    if not primary_rows:
        return pl.DataFrame(schema=RAW_SCHEMA)

    adjusted_close = {row[0]: row[1] for row in adjusted_rows}
    rows = []
    for row in primary_rows:
        values = dict(zip(PRICE_FIELDS.split(","), row, strict=True))
        session = values["date"]
        rows.append((
            datetime.combine(date.fromisoformat(session), time.min),
            symbol,
            "baostock",
            _float(values["open"]),
            _float(values["high"]),
            _float(values["low"]),
            _float(values["close"]),
            _float(values["preclose"]),
            _float(values["volume"]),
            _float(values["amount"]),
            _float(values["turn"]),
            _float(values["pctChg"]),
            _float(adjusted_close.get(session)),
            _integer(values["tradestatus"]),
            _integer(values["isST"]),
        ))
    return pl.DataFrame(rows, schema=RAW_SCHEMA, orient="row")


class BaostockAcquisition(SymbolBatchAcquisition):
    """Fetch China A-share daily bars, using one global BaoStock socket."""

    VENDOR = "baostock"
    DEFAULT_BATCH_SIZE = 1
    DEFAULT_MAX_WORKERS = 1
    RAW_SCHEMA = RAW_SCHEMA
    RAW_COLUMNS = tuple(RAW_SCHEMA)

    def __init__(self, config: AcquisitionConfig):
        if (config.market, config.frequency) != ("cn_equity", "1d"):
            raise ValueError("BaostockAcquisition requires cn_equity and 1d.")
        if config.end_date is None:
            config.end_date = datetime.now(SHANGHAI_TZ).date().isoformat()
        super().__init__(config)

    def _fetch_page(self, symbols, start_date, end_date, page_token=None):
        """Fetch raw and 后复权 closes for each symbol under one client session."""
        try:
            import baostock as bs
            from baostock.common import context as bs_context, contants as bs_contants
        except ImportError as exc:
            raise ImportError(
                "BaoStock support requires the optional 'baostock' extra; "
                "install it with `uv sync --extra baostock` or "
                "`pip install 'quantlab-py[baostock]'`."
            ) from exc

        frames = []
        for symbol in symbols:
            with _BAOSTOCK_LOCK, redirect_stdout(io.StringIO()):
                try:
                    login = bs.login()
                    _raise_for_error(login, symbol, "login")
                    if bs_context.default_socket is not None:
                        bs_context.default_socket = _DisconnectDetectingSocket(
                            bs_context.default_socket
                        )
                    primary_result = bs.query_history_k_data_plus(
                        symbol,
                        PRICE_FIELDS,
                        start_date,
                        end_date,
                        frequency="d",
                        adjustflag="3",
                    )
                    primary_rows = _result_rows(
                        primary_result,
                        symbol,
                        "raw query",
                        bs_contants.BAOSTOCK_PER_PAGE_COUNT,
                    )
                    adjusted_result = bs.query_history_k_data_plus(
                        symbol,
                        ADJUSTED_FIELDS,
                        start_date,
                        end_date,
                        frequency="d",
                        adjustflag="1",
                    )
                    adjusted_rows = _result_rows(
                        adjusted_result,
                        symbol,
                        "adjusted-close query",
                        bs_contants.BAOSTOCK_PER_PAGE_COUNT,
                    )
                finally:
                    bs.logout()
            frames.append(parse_rows(primary_rows, adjusted_rows, symbol))
        return (pl.concat(frames) if frames else pl.DataFrame(schema=RAW_SCHEMA)), None


def refresh_raw_tier(
    download_dir: str | Path, *, symbols: Sequence[str], start: str, end: date | None = None,
) -> RawTierRefreshResult:
    """Refresh daily bars under ``<download_dir>/baostock``."""
    root = Path(download_dir)
    result = BaostockAcquisition(AcquisitionConfig(
        market="cn_equity",
        frequency="1d",
        vendor="baostock",
        raw_data_dir_path=str(root / "baostock"),
        watermark_path=str(root / "_watermarks" / "baostock"),
        symbols=tuple(symbols),
        start_date=start,
        end_date=end.isoformat() if end is not None else None,
    )).refresh().last_result
    return RawTierRefreshResult("baostock", tuple(
        RefreshedPart.failure(name, result.failures[name]) if name in result.failures
        else RefreshedPart(name, "downloaded")
        for name in result.requested
    ))


BAOSTOCK_SOURCE = register_source(SourceDescriptor(
    vendor="baostock",
    display_name="BaoStock",
    symbol_batch_cls=BaostockAcquisition,
    config_factory=functools.partial(
        stock_acquisition_config, vendor="baostock", market="cn_equity",
    ),
    capabilities=(Capability(
        market="cn_equity",
        frequency="1d",
        data_type=None,
        symbol_batch_cls=BaostockAcquisition,
        dataset_cls=StockDataset,
        earliest_available="1990-12-19",
    ),),
    required_env=(),
    raw_tier_refresh=refresh_raw_tier,
))
