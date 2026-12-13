"""Offline tests of Stooq daily CSV from HTTP to Zarr."""

import json
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import polars as pl
import pytest
import requests

from quantlab.acquisition import stooq
from quantlab.acquisition._support.inspector import SourceInspector
from quantlab.acquisition.base import DataSourceRegistry
from quantlab.acquisition.registry import convert, download_symbols, refresh_raw_tier
from quantlab.dataset.config import DatasetConfig
from quantlab.dataset.stock import StockDataset


HEADER = "Date,Open,High,Low,Close,Volume"


@pytest.fixture
def mock_stooq_http(monkeypatch):
    calls, statuses = [], []
    rows = {f"2024-01-0{day}": f"100,110,98,{100 + day},900" for day in (2, 3, 4)}
    request = requests.Session.request

    def fake_get(session, method, url, *, params=None, **kwargs):
        if url != stooq.CSV_URL:
            return request(session, method, url, params=params, **kwargs)
        assert method == "get"
        calls.append(params)
        response = requests.Response()
        response.status_code = statuses.pop(0) if statuses else 200
        response.headers["Retry-After"] = "3"
        selected = [
            f"{day},{values}" for day, values in rows.items()
            if params["d1"] <= day.replace("-", "") <= params["d2"]
        ]
        response._content = ("\n".join([HEADER, *selected]) if selected else "No data").encode()
        return response

    monkeypatch.setattr(requests.Session, "request", fake_get)
    return calls, statuses, rows


def test_parse_stooq_csv_preserves_reported_values():
    frame = stooq.parse_csv(
        f"{HEADER}\n2024-01-02,100,110,98,102,900\n2024-01-03,100,110,98,,900\n",
        "AAPL",
    )
    assert frame.schema == stooq.RAW_SCHEMA
    assert frame.to_dicts() == [{
        "timestamp": datetime(2024, 1, 2), "symbol": "AAPL", "vendor": "stooq",
        "open": 100.0, "high": 110.0, "low": 98.0, "close": 102.0, "volume": 900.0,
    }]


@pytest.mark.parametrize("body", ["", "No data\n", HEADER])
def test_parse_empty_stooq_csv(body):
    frame = stooq.parse_csv(body, "AAPL")
    assert frame.is_empty() and frame.schema == stooq.RAW_SCHEMA


def test_non_csv_stooq_response_is_an_error():
    with pytest.raises(ValueError, match="did not return a daily OHLCV CSV"):
        stooq.parse_csv("<!DOCTYPE html><html>Verify your browser</html>", "AAPL")


def test_registry_download_resumes_then_converts_stooq(acquisition_config, mock_stooq_http, tmp_path):
    calls, _, _ = mock_stooq_http
    source = DataSourceRegistry.get("stooq")
    config = acquisition_config(
        vendor="stooq", symbols=("AAPL.US", "MSFT"), end_date="2024-01-03",
    )
    assert source.required_env == ()
    assert download_symbols(source, config).succeeded == ("AAPL.US", "MSFT")
    assert sorted(calls, key=lambda call: call["s"]) == [
        {"s": "aapl.us", "i": "d", "d1": "20240101", "d2": "20240103"},
        {"s": "msft.us", "i": "d", "d1": "20240101", "d2": "20240103"},
    ]
    assert not download_symbols(source, config).failures
    assert len(calls) == 2

    config = acquisition_config(vendor="stooq", symbols=("AAPL.US", "MSFT"), end_date="2024-01-04")
    assert download_symbols(source, config, refresh=True).succeeded == ("AAPL.US", "MSFT")
    assert {call["d1"] for call in calls[2:]} == {"20240103"}
    shards = list(Path(config.raw_data_dir_path).rglob("*.pqt"))
    assert shards and all(pl.read_parquet(shard).schema == stooq.RAW_SCHEMA for shard in shards)

    dataset_config = DatasetConfig(
        market="us_equity", frequency="1d", vendor="stooq", raw_data_dir_path=config.raw_data_dir_path,
        zarr_file_path=str(tmp_path / "stooq.zarr"), start_date="2024-01-01", end_date="2024-01-04",
    )
    convert(source, dataset_config)
    panel = StockDataset(dataset_config).panel("2024-01-01", "2024-01-04")
    assert set(panel.data_vars) == {"open", "high", "low", "close", "volume", "anomaly_flag"}
    assert panel["close"].sel(symbol="AAPL.US").values.tolist() == [102.0, 103.0, 104.0]


def test_stooq_defaults_end_date_to_exchange_today(acquisition_config):
    config = acquisition_config(vendor="stooq", symbols=("AAPL",), start_date=None, end_date=None)

    acq = stooq.StooqAcquisition(config)

    assert config.end_date == datetime.now(ZoneInfo("America/New_York")).date().isoformat()
    assert config.start_date is not None
    assert acq.config is config


def test_inspector_coverage_after_download_with_default_dates(
    acquisition_config, mock_stooq_http,
):
    config = acquisition_config(
        vendor="stooq", symbols=("AAPL",), start_date=None, end_date=None,
    )

    result = download_symbols(DataSourceRegistry.get("stooq"), config)
    coverage = SourceInspector().coverage(config)

    assert result.succeeded == ("AAPL",)
    assert coverage["pending"] == 0
    assert coverage["covered"] == 1


def test_refresh_retries_stooq_429_and_5xx(tmp_path, mock_stooq_http, monkeypatch):
    calls, statuses, _ = mock_stooq_http
    statuses.extend([429, 503])
    waits = []
    monkeypatch.setattr(stooq.StooqAcquisition, "_sleep", lambda self, seconds: waits.append(seconds))
    source = DataSourceRegistry.get("stooq")
    options = {"symbols": ["AAPL"], "start": "2024-01-01"}

    assert not refresh_raw_tier(source, tmp_path, end=date(2024, 1, 3), **options).failed
    assert len(calls) == 3 and waits == [3.0, 3.0]
    assert not refresh_raw_tier(source, tmp_path, end=date(2024, 1, 4), **options).failed
    assert calls[-1]["d1"] == "20240103"
    assert (tmp_path / "_watermarks" / "stooq" / "AAPL.json").exists()


def test_refresh_without_end_date_does_not_write_open_ended_watermark(
    tmp_path, mock_stooq_http,
):
    assert not refresh_raw_tier(
        DataSourceRegistry.get("stooq"), tmp_path, symbols=["AAPL"], start="2024-01-01",
    ).failed

    watermark = json.loads((tmp_path / "_watermarks" / "stooq" / "AAPL.json").read_text())
    assert watermark["last_date"] != "2100-01-01"


def test_empty_stooq_window_has_no_shards_and_failed_symbol_has_no_watermark(
    acquisition_config, mock_stooq_http,
):
    _, statuses, rows = mock_stooq_http
    rows.clear()
    statuses.extend([403, 200])
    config = acquisition_config(vendor="stooq", symbols=("BAD", "EMPTY"), kwargs={"max_workers": 1})
    result = stooq.StooqAcquisition(config).download().last_result

    assert set(result.failures) == {"BAD"}
    assert result.succeeded == ("EMPTY",)
    assert not list(Path(config.raw_data_dir_path).rglob("*.pqt"))
    assert not (Path(config.watermark_path) / "BAD.json").exists()
    assert json.loads((Path(config.watermark_path) / "EMPTY.json").read_text())["no_data"]
