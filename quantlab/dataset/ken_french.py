"""Build a daily factor-return panel from Kenneth French raw Parquet shards."""

from pathlib import Path

import pandas as pd
import polars as pl
import xarray as xr

from quantlab.dataset.raw import RawMarketDataset


class KenFrenchFactorDataset(RawMarketDataset):
    """Store published percent returns as `value(timestamp, symbol)`.

    The symbol labels in the panel are factor names, not archive names.
    When archives contain the same label on the same date, the standard
    three-factor archive takes precedence, then archive names sort alphabetically.
    """

    def _scan_raw(self, start_date=None, end_date=None):
        root = Path(self.config.raw_data_dir_path) / "factors"
        files = sorted(root.glob("month=*/*.pqt"))
        if not files:
            raise ValueError(f"No Kenneth French factor shards under {root}.")
        start = pd.Timestamp(self.config.start_date if start_date is None else start_date)
        end = pd.Timestamp(self.config.end_date if end_date is None else end_date)
        return pl.scan_parquet(files, hive_partitioning=True, hive_schema={"month": pl.String}).filter(
            pl.col("month").is_between(pl.lit(start.strftime("%Y-%m")), pl.lit(end.strftime("%Y-%m"))),
            pl.col("timestamp").is_between(start.to_pydatetime(), end.to_pydatetime()),
        )

    def _raw_axes_in_range(self):
        axes = self._scan_raw().select("timestamp", "factor").unique().collect()
        return sorted(axes["factor"].unique().to_list()), pd.DatetimeIndex(axes["timestamp"].unique()).sort_values()

    def _raw_data_to_xr_window(self, start_date, end_date, symbols=None) -> xr.Dataset:
        frame = (
            self._scan_raw(start_date, end_date)
            .sort(pl.col("symbol") != "F-F_Research_Data_Factors_daily", "symbol", maintain_order=True)
            .unique(["timestamp", "factor"], keep="first")
            .select("timestamp", pl.col("factor").alias("symbol"), "value")
            .collect()
            .to_pandas()
        )
        panel = frame.set_index(["timestamp", "symbol"]).sort_index().to_xarray()
        return panel if symbols is None else panel.reindex(symbol=symbols)

    def _raw_data_to_xr(self) -> xr.Dataset:
        return self._raw_data_to_xr_window(self.config.start_date, self.config.end_date)

    def _clean(self, data: xr.Dataset) -> xr.Dataset:
        return data

    def _to_kunquant(self, data: xr.Dataset, data_columns: tuple):
        raise NotImplementedError("Kenneth French factors are returns, not KunQuant price inputs.")
