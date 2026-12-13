"""Download daily factor returns from the Kenneth French Data Library."""

import csv
import io
import re
import zipfile
from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl
import requests

from quantlab.acquisition.base import Capability, SourceDescriptor, register_source
from quantlab.acquisition.config import AcquisitionConfig, stock_acquisition_config
from quantlab.acquisition.refresh import RawTierRefreshResult, RefreshedPart
from quantlab.acquisition.symbol_batch import SymbolBatchAcquisition
from quantlab.dataset.ken_french import KenFrenchFactorDataset

BASE_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp"
DEFAULT_DATASETS = (
    "F-F_Research_Data_Factors_daily",
    "F-F_Research_Data_5_Factors_2x3_daily",
    "F-F_Momentum_Factor_daily",
)
FIRST_DATE = "1926-07-01"
DATA_TYPE = "factors"
RAW_SCHEMA = {
    "timestamp": pl.Datetime("us"),
    "symbol": pl.String,
    "vendor": pl.String,
    "factor": pl.String,
    "value": pl.Float64,
}
_DATASET_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")
_DAILY_DATE = re.compile(r"[0-9]{8}")


def parse_zip(content: bytes, dataset: str) -> pl.DataFrame:
    """Read the first daily table, keeping returns in their published percent units."""
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        (name,) = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        text = archive.read(name).decode("utf-8-sig", errors="replace")

    factors = []
    rows = []
    for fields in csv.reader(io.StringIO(text)):
        fields = [field.strip() for field in fields]
        if not fields or not _DAILY_DATE.fullmatch(fields[0]):
            if rows:
                break
            if len(fields) > 1 and not fields[0] and all(fields[1:]):
                factors = fields[1:]
            continue
        if not factors or len(fields) != len(factors) + 1:
            raise ValueError(f"{dataset}: daily row does not match the factor header.")
        timestamp = datetime.strptime(fields[0], "%Y%m%d")
        for factor, field in zip(factors, fields[1:], strict=True):
            value = float(field) if field else None
            if value in (-99.99, -999.0):
                value = None
            rows.append((timestamp, dataset, "ken_french", factor, value))
    return pl.DataFrame(rows, schema=RAW_SCHEMA, orient="row")


class KenFrenchAcquisition(SymbolBatchAcquisition):
    """Fetch one named daily factor archive per batch."""

    VENDOR = "ken_french"
    DEFAULT_BATCH_SIZE = 1
    RAW_SCHEMA = RAW_SCHEMA
    RAW_COLUMNS = tuple(RAW_SCHEMA)

    def __init__(self, config: AcquisitionConfig):
        if (config.market, config.frequency) != ("us_equity", "1d"):
            raise ValueError("KenFrenchAcquisition requires us_equity and 1d.")
        if (config.kwargs or {}).get("data_type", DATA_TYPE) != DATA_TYPE:
            raise ValueError("KenFrenchAcquisition requires data_type='factors'.")
        super().__init__(replace(
            config, start_date=config.start_date or FIRST_DATE,
            end_date=config.end_date or datetime.now(UTC).date().isoformat(),
        ))
        self._covered: dict[str, str] = {}

    def _write_watermark(
        self,
        symbol: str,
        last_date: str,
        start_date: str | None = None,
        no_data: bool = False,
    ) -> None:
        covered = min(last_date, self._covered.get(symbol, last_date))
        super()._write_watermark(symbol, covered, start_date=start_date, no_data=no_data)

    @property
    def _data_type(self) -> str:
        return DATA_TYPE

    def _validate_symbols(self, symbols: Sequence[str]) -> list[str]:
        datasets = list(map(str, symbols))
        for dataset in datasets:
            if not _DATASET_NAME.fullmatch(dataset):
                raise ValueError(f"Invalid Kenneth French dataset name: {dataset!r}")
        return datasets

    def _batches(self, symbols):
        for symbol in symbols:
            yield [symbol]

    def _fetch_page(self, symbols, start_date, end_date, page_token=None):
        (dataset,) = symbols
        response = requests.get(f"{BASE_URL}/{dataset}_CSV.zip", timeout=60)
        response.raise_for_status()
        frame = parse_zip(response.content, dataset)
        frame = frame.filter(pl.col("timestamp").is_between(
            datetime.fromisoformat(start_date), datetime.fromisoformat(end_date),
        ))
        latest = frame.get_column("timestamp").max()
        self._covered[dataset] = latest.date().isoformat() if latest is not None else start_date
        return frame, None


def _config(symbols=DEFAULT_DATASETS, start_date=None, end_date=None, kwargs=None):
    return stock_acquisition_config(
        tuple(symbols), start_date, end_date, {**(kwargs or {}), "data_type": DATA_TYPE},
        vendor="ken_french", subdir=DATA_TYPE,
    )


def refresh_raw_tier(
    download_dir: str | Path, *, symbols: Sequence[str] = DEFAULT_DATASETS,
    start: str = FIRST_DATE, end: date | None = None,
) -> RawTierRefreshResult:
    """Refresh the daily factor archives from their per-dataset watermarks."""
    root = Path(download_dir) / "us_equity" / "1d" / DATA_TYPE
    result = KenFrenchAcquisition(AcquisitionConfig(
        market="us_equity", frequency="1d", vendor="ken_french",
        raw_data_dir_path=str(root / "ken_french"),
        watermark_path=str(root / "_watermarks" / "ken_french"),
        symbols=tuple(symbols), start_date=start,
        end_date=end.isoformat() if end is not None else None,
    )).refresh().last_result
    return RawTierRefreshResult("ken_french", tuple(
        RefreshedPart.failure(name, result.failures[name]) if name in result.failures
        else RefreshedPart(name, "downloaded")
        for name in result.requested
    ))


KEN_FRENCH_SOURCE = register_source(SourceDescriptor(
    vendor="ken_french",
    display_name="Kenneth French Data Library",
    symbol_batch_cls=KenFrenchAcquisition,
    config_factory=_config,
    capabilities=(Capability(
        market="us_equity", frequency="1d", data_type=DATA_TYPE,
        symbol_batch_cls=KenFrenchAcquisition, dataset_cls=KenFrenchFactorDataset,
    ),),
    required_env=(),
    raw_tier_refresh=refresh_raw_tier,
))
