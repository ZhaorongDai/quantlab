"""Convert Binance's hive-partitioned spot kline parquet into market panels."""

from datetime import date, timedelta

import pandas as pd
import xarray as xr

from quantlab.dataset.stock import StockDataset


class BinanceSpotDataset(StockDataset):
    """Build a Binance spot OHLCV panel from the monthly archive download's shards.

    The shared parquet reader filters monthly and daily partitions, deduplicates
    bars, and builds one window at a time. Its RawMarketDataset cleaning
    validates OHLCV and adds ``anomaly_flag``. Binance partitions minutes by
    UTC date, so a date-only end includes all minutes of that UTC day.

    Parameters
    ----------
    config : DatasetConfig
        The raw Binance vendor directory, Zarr path, and UTC date range for
        ``market="crypto_spot"`` at ``"1d"`` or ``"1m"``.
    """

    SESSION_DATE_SLACK = timedelta(0)

    def _scan_raw(self, start_date=None, end_date=None):
        """Keep a date-only end inclusive and exact timestamp bounds unchanged."""
        end = self.config.end_date if end_date is None else end_date
        if (isinstance(end, str) and len(end) == 10) or type(end) is date:
            end = pd.Timestamp(end) + timedelta(days=1, microseconds=-1)
        return super()._scan_raw(start_date, end)

    def _clean(self, data: xr.Dataset) -> xr.Dataset:
        """Validate the panel and pin sub-day units even for a midnight-only window."""
        data = super()._clean(data)
        if self.config.frequency == "1m":
            data["timestamp"].encoding["units"] = "microseconds since 1970-01-01"
        return data
