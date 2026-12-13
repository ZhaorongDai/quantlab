"""Offline tests of Yahoo chart bars from HTTP to Zarr."""

import json
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import polars as pl
import pytest
import requests

from quantlab.acquisition import yahoo
from quantlab.acquisition._support.inspector import SourceInspector
from quantlab.acquisition.base import DataSourceRegistry
from quantlab.acquisition.registry import convert, download_symbols, refresh_raw_tier
from quantlab.dataset.config import DatasetConfig
from quantlab.dataset.stock import StockDataset


def _epoch(day, hour=0):
    return int(datetime(2024, 1, day, hour, tzinfo=yahoo.EXCHANGE_TZ).timestamp())


def _chart(days):
    prices = [100.0 + day for day in days]
    factors = [4 if day < 4 else 1 for day in days]
    return {"chart": {"error": None, "result": [{
        "timestamp": [_epoch(day, 9) for day in days],
        "indicators": {
            "quote": [{
                **{key: [price / factor for price, factor in zip(prices, factors, strict=True)]
                   for key in yahoo.QUOTE_COLUMNS[:-1]},
                "volume": [
                    (1000.0 + day) * factor
                    for day, factor in zip(days, factors, strict=True)
                ],
            }],
            "adjclose": [{"adjclose": [price - 1 for price in prices]}],
        },
        "events": {"splits": {
            "split": {"date": _epoch(4, 12), "numerator": 4, "denominator": 1},
        }},
    }]}}


@pytest.fixture
def mock_yahoo_http(monkeypatch):
    calls, statuses = [], []
    days = [2, 3, 4]
    request = requests.Session.request

    def fake_get(session, method, url, *, params=None, headers=None, **kwargs):
        if not url.startswith(yahoo.CHART_URL + "/"):
            return request(session, method, url, params=params, headers=headers, **kwargs)
        assert method == "get"
        assert headers["User-Agent"].startswith("Mozilla/")
        calls.append((url, params))
        response = requests.Response()
        response.status_code = statuses.pop(0) if statuses else 200
        response.headers["Retry-After"] = "3"
        selected = [day for day in days if params["period1"] <= _epoch(day, 9) < params["period2"]]
        payload = _chart(selected)
        if params["period2"] <= _epoch(4, 12):
            payload["chart"]["result"][0]["events"] = {}
        response._content = json.dumps(payload).encode()
        return response

    monkeypatch.setattr(requests.Session, "request", fake_get)
    return calls, statuses, days


def test_parse_chart_joins_actions_and_omits_a_missing_bar():
    payload = _chart([2, 3, 4])
    result = payload["chart"]["result"][0]
    result["indicators"]["quote"][0]["close"][1] = None
    result["indicators"]["adjclose"][0]["adjclose"] = [101.0]
    result["events"] = {
        "dividends": {"a": {"date": _epoch(2, 12), "amount": 0.25}},
        "splits": {"b": {"date": _epoch(4, 12), "numerator": 4, "denominator": 1}},
    }

    frame = yahoo.parse_chart(payload, "AAPL")

    assert frame.schema == yahoo.RAW_SCHEMA
    assert frame.to_dicts() == [
        {"timestamp": datetime(2024, 1, 2), "symbol": "AAPL", "vendor": "yahoo",
         "open": 102.0, "high": 102.0, "low": 102.0, "close": 102.0, "volume": 1002.0,
         "adjClose": 101.0, "divCash": 1.0, "splitFactor": 1.0},
        {"timestamp": datetime(2024, 1, 4), "symbol": "AAPL", "vendor": "yahoo",
         "open": 104.0, "high": 104.0, "low": 104.0, "close": 104.0, "volume": 1004.0,
         "adjClose": None, "divCash": 0.0, "splitFactor": 4.0},
    ]
    with pytest.raises(ValueError, match="chart error"):
        yahoo.parse_chart({"chart": {"error": {"description": "bad symbol"}, "result": None}}, "AAPL")


def test_dividends_use_the_unadjusted_split_scale():
    payload = _chart([2, 4, 5])
    payload["chart"]["result"][0]["events"]["dividends"] = {
        "before": {"date": _epoch(2, 12), "amount": 0.25},
        "after": {"date": _epoch(5, 12), "amount": 0.5},
    }

    frame = yahoo.parse_chart(payload, "AAPL")

    assert frame["divCash"].to_list() == [1.0, 0.0, 0.5]


def test_registry_download_resumes_then_converts_yahoo(acquisition_config, mock_yahoo_http, tmp_path):
    calls, _, _ = mock_yahoo_http
    source = DataSourceRegistry.get("yahoo")
    config = acquisition_config(vendor="yahoo", symbols=("BRK.B",), end_date="2024-01-03")
    assert source.required_env == ()
    assert download_symbols(source, config).succeeded == ("BRK.B",)
    assert calls[0][0] == f"{yahoo.CHART_URL}/BRK-B"
    assert calls[0][1]["interval"] == "1d" and calls[0][1]["events"] == "div,splits"
    assert calls[0][1]["period1"] == _epoch(1)
    assert calls[0][1]["period2"] >= int(datetime.now(yahoo.EXCHANGE_TZ).timestamp()) - 2
    assert not download_symbols(source, config).failures
    assert len(calls) == 1

    config = acquisition_config(vendor="yahoo", symbols=("BRK.B",), end_date="2024-01-04")
    assert download_symbols(source, config, refresh=True).succeeded == ("BRK.B",)
    assert calls[-1][1]["period1"] == _epoch(3)
    assert calls[-1][1]["period2"] >= int(datetime.now(yahoo.EXCHANGE_TZ).timestamp()) - 2
    shards = list(Path(config.raw_data_dir_path).rglob("*.pqt"))
    assert shards and all(pl.read_parquet(shard).schema == yahoo.RAW_SCHEMA for shard in shards)

    dataset_config = DatasetConfig(
        market="us_equity", frequency="1d", vendor="yahoo", raw_data_dir_path=config.raw_data_dir_path,
        zarr_file_path=str(tmp_path / "yahoo.zarr"), start_date="2024-01-01", end_date="2024-01-04",
    )
    convert(source, dataset_config)
    panel = StockDataset(dataset_config).panel("2024-01-01", "2024-01-04")
    assert panel["adjClose"].sel(symbol="BRK.B").values.tolist() == [101.0, 102.0, 103.0]


def test_download_before_split_uses_future_event_to_store_unadjusted_bars(
    acquisition_config, mock_yahoo_http,
):
    calls, _, _ = mock_yahoo_http
    config = acquisition_config(vendor="yahoo", symbols=("AAPL",), end_date="2024-01-03")

    result = download_symbols(DataSourceRegistry.get("yahoo"), config)

    assert result.succeeded == ("AAPL",)
    assert calls[0][1]["period2"] > _epoch(4, 12)
    frame = pl.concat([pl.read_parquet(path) for path in Path(config.raw_data_dir_path).rglob("*.pqt")])
    assert frame["timestamp"].to_list() == [datetime(2024, 1, 2), datetime(2024, 1, 3)]
    assert frame["close"].to_list() == [102.0, 103.0]
    assert frame["volume"].to_list() == [1002.0, 1003.0]


def test_refresh_across_split_keeps_one_raw_close_scale(
    acquisition_config, mock_yahoo_http,
):
    config = acquisition_config(
        vendor="yahoo", symbols=("AAPL",), end_date="2024-01-03",
    )
    source = DataSourceRegistry.get("yahoo")
    assert download_symbols(source, config).succeeded == ("AAPL",)

    config.end_date = "2024-01-04"
    assert download_symbols(source, config, refresh=True).succeeded == ("AAPL",)

    frame = pl.concat([pl.read_parquet(path) for path in Path(config.raw_data_dir_path).rglob("*.pqt")])
    for day, close in ((2, 102.0), (3, 103.0), (4, 104.0)):
        values = frame.filter(pl.col("timestamp") == datetime(2024, 1, day))["close"].to_list()
        assert values and set(values) == {close}


def test_yahoo_defaults_end_date_to_exchange_today(acquisition_config):
    config = acquisition_config(vendor="yahoo", symbols=("AAPL",), start_date=None, end_date=None)

    acq = yahoo.YahooAcquisition(config)

    assert config.end_date == datetime.now(ZoneInfo("America/New_York")).date().isoformat()
    assert config.start_date is not None
    assert acq.config is config


def test_inspector_coverage_after_download_with_default_dates(
    acquisition_config, mock_yahoo_http,
):
    config = acquisition_config(
        vendor="yahoo", symbols=("AAPL",), start_date=None, end_date=None,
    )

    result = download_symbols(DataSourceRegistry.get("yahoo"), config)
    coverage = SourceInspector().coverage(config)

    assert result.succeeded == ("AAPL",)
    assert coverage["pending"] == 0
    assert coverage["covered"] == 1


def test_refresh_retries_yahoo_429_and_5xx(tmp_path, mock_yahoo_http, monkeypatch):
    calls, statuses, _ = mock_yahoo_http
    statuses.extend([429, 503])
    waits = []
    monkeypatch.setattr(yahoo.YahooAcquisition, "_sleep", lambda self, seconds: waits.append(seconds))
    source = DataSourceRegistry.get("yahoo")
    options = {"symbols": ["AAPL"], "start": "2024-01-01"}

    assert not refresh_raw_tier(source, tmp_path, end=date(2024, 1, 3), **options).failed
    assert len(calls) == 3 and waits == [3.0, 3.0]
    assert not refresh_raw_tier(source, tmp_path, end=date(2024, 1, 4), **options).failed
    assert calls[-1][1]["period1"] == _epoch(3)
    assert (tmp_path / "_watermarks" / "yahoo" / "AAPL.json").exists()


def test_refresh_without_end_date_does_not_write_open_ended_watermark(
    tmp_path, mock_yahoo_http,
):
    assert not refresh_raw_tier(
        DataSourceRegistry.get("yahoo"), tmp_path, symbols=["AAPL"], start="2024-01-01",
    ).failed

    watermark = json.loads((tmp_path / "_watermarks" / "yahoo" / "AAPL.json").read_text())
    assert watermark["last_date"] != "2100-01-01"


def test_empty_yahoo_window_has_no_shards_and_failed_symbol_has_no_watermark(
    acquisition_config, mock_yahoo_http,
):
    _, statuses, days = mock_yahoo_http
    days.clear()
    statuses.extend([404, 200])
    config = acquisition_config(vendor="yahoo", symbols=("BAD", "EMPTY"), kwargs={"max_workers": 1})
    result = yahoo.YahooAcquisition(config).download().last_result

    assert set(result.failures) == {"BAD"}
    assert result.succeeded == ("EMPTY",)
    assert not list(Path(config.raw_data_dir_path).rglob("*.pqt"))
    assert not (Path(config.watermark_path) / "BAD.json").exists()
    assert json.loads((Path(config.watermark_path) / "EMPTY.json").read_text())["no_data"]
