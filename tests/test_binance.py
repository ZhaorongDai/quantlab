"""Binance monthly archives, re-fetchable watermarks, and UTC panel conversion."""

import io
import json
import zipfile
from datetime import date, datetime, timezone
from pathlib import Path

import polars as pl
import pytest
import requests

from quantlab.acquisition import binance
from quantlab.acquisition._support.inspector import SourceInspector
from quantlab.acquisition.base import DataSourceRegistry
from quantlab.acquisition.registry import convert, download_symbols, refresh_raw_tier
from quantlab.config import set_data_root
from quantlab.dataset.binance import BinanceSpotDataset
from quantlab.dataset.config import DatasetConfig


def _archive(*timestamps):
    target = io.BytesIO()
    with zipfile.ZipFile(target, "w") as archive:
        rows = []
        for stamp in timestamps:
            instant = datetime.fromisoformat(stamp).replace(tzinfo=timezone.utc)
            scale = 1_000 if instant.year < 2025 else 1_000_000
            epoch = int(instant.timestamp() * scale)
            rows.append(f"{epoch},100,105,95,101,1.5,{epoch},150.5,10,0.75,75.5,0")
        archive.writestr("klines.csv", "\n".join(rows))
    return target.getvalue()


@pytest.fixture
def mock_binance_http(monkeypatch):
    calls = []
    archives = {
        "2024-01": _archive("2024-01-02T00:00:00"),
        "2024-12": _archive("2024-12-30T00:00:00", "2024-12-31T00:00:00"),
        "2025-01": _archive("2025-01-01T00:00:00", "2025-01-01T23:59:00", "2025-01-02T00:00:00"),
    }
    outcomes = {}
    request = requests.Session.request

    def fake_get(session, method, url, **kwargs):
        if not url.startswith(binance.MONTHLY_URL + "/"):
            return request(session, method, url, **kwargs)
        assert method == "get"
        calls.append(url)
        month = url[-11:-4]
        statuses = outcomes.get(month)
        status = statuses.pop(0) if statuses else (200 if month in archives else 404)
        if isinstance(status, Exception):
            raise status
        response = requests.Response()
        response.status_code = status
        if status == 429:
            response.headers["Retry-After"] = "3"
        response._content = archives.get(month, b"")
        return response

    monkeypatch.setattr(requests.Session, "request", fake_get)
    return calls, archives, outcomes


def test_parse_zip_normalizes_millisecond_and_microsecond_timestamps():
    frame = binance.parse_zip(_archive("2024-12-31T23:59:00", "2025-01-01T00:00:00"), "BTCUSDT")
    assert frame.schema == binance.RAW_SCHEMA
    assert frame["timestamp"].to_list() == [datetime(2024, 12, 31, 23, 59), datetime(2025, 1, 1)]
    assert frame.drop("timestamp").row(0, named=True) == {
        "symbol": "BTCUSDT", "vendor": "binance", "open": 100.0, "high": 105.0, "low": 95.0,
        "close": 101.0, "volume": 1.5, "quote_volume": 150.5, "trades": 10,
        "taker_buy_base_volume": 0.75, "taker_buy_quote_volume": 75.5,
    }
    assert binance.parse_zip(_archive(), "BTCUSDT").is_empty()
    with pytest.raises(zipfile.BadZipFile):
        binance.parse_zip(b"not a zip archive", "BTCUSDT")


@pytest.mark.parametrize("frequency", ["1d", "1m"])
def test_registry_downloads_and_converts_binance_frequency(tmp_path, mock_binance_http, frequency):
    calls, archives, _ = mock_binance_http
    if frequency == "1d":
        archives["2025-01"] = _archive("2025-01-01T00:00:00", "2025-01-02T00:00:00")
    set_data_root(tmp_path)
    source = DataSourceRegistry.get("binance")
    assert source.required_env == ()
    factory = source.config_factory_for("crypto_spot", frequency)
    config = factory(
        symbols=("1000SATSUSDT",), start_date="2024-12-31", end_date="2025-01-01",
    )
    assert config.market == "crypto_spot" and config.frequency == frequency
    assert download_symbols(source, config).succeeded == ("1000SATSUSDT",)
    assert calls == [
        f"{binance.MONTHLY_URL}/1000SATSUSDT/{frequency}/1000SATSUSDT-{frequency}-{month}.zip"
        for month in ("2024-12", "2025-01")
    ]
    assert download_symbols(source, config).coverage["skipped"] == 1
    shards = sorted(Path(config.raw_data_dir_path).rglob("*.pqt"))
    assert [shard.parent.name for shard in shards] == (
        ["month=2024-12", "month=2025-01"] if frequency == "1d" else ["date=2024-12-31", "date=2025-01-01"]
    )
    assert all(pl.read_parquet(shard).schema == binance.RAW_SCHEMA for shard in shards)

    dataset_config = DatasetConfig(
        market="crypto_spot", frequency=frequency, vendor="binance",
        raw_data_dir_path=config.raw_data_dir_path, zarr_file_path=str(tmp_path / "binance.zarr"),
        start_date=config.start_date, end_date=config.end_date,
    )
    convert(source, dataset_config)
    panel = BinanceSpotDataset(dataset_config).panel(config.start_date, config.end_date)
    expected_timestamps = [datetime(2024, 12, 31), datetime(2025, 1, 1)]
    if frequency == "1m":
        expected_timestamps.append(datetime(2025, 1, 1, 23, 59))
    assert panel.indexes["timestamp"].to_pydatetime().tolist() == expected_timestamps
    assert panel.indexes["symbol"].tolist() == ["1000SATSUSDT"]
    assert panel["quote_volume"].values.ravel().tolist() == [150.5] * len(expected_timestamps)
    assert not panel["anomaly_flag"].any()
    browse = SourceInspector().browse_raw(dataset_config, ["1000SATSUSDT"], "2025-01-01", "2025-01-01")
    assert browse.collect()["timestamp"].to_list() == expected_timestamps[1:]


def test_refresh_recovers_an_unpublished_month_after_a_404(tmp_path, mock_binance_http):
    calls, archives, _ = mock_binance_http
    january = archives.pop("2025-01")
    source = DataSourceRegistry.get("binance")
    options = {"symbols": ("BTCUSDT",), "start": "2024-11-30", "end": date(2025, 1, 2)}

    assert not refresh_raw_tier(source, tmp_path, **options).failed
    assert [url[-11:-4] for url in calls] == ["2024-11", "2024-12", "2025-01"]
    root = tmp_path / "crypto_spot" / "1d" / "klines"
    watermark = root / "_watermarks" / "binance" / "BTCUSDT.json"
    assert json.loads(watermark.read_text())["last_date"] == "2024-12-31"

    archives["2025-01"] = january
    assert not refresh_raw_tier(source, tmp_path, **options).failed
    assert [url[-11:-4] for url in calls[3:]] == ["2024-12", "2025-01"]
    assert json.loads(watermark.read_text())["last_date"] == "2025-01-02"
    assert list((root / "binance" / "month=2025-01").glob("*.pqt"))


def test_all_404s_create_no_watermark_and_are_not_errors(tmp_path, mock_binance_http):
    calls, _, _ = mock_binance_http
    source = DataSourceRegistry.get("binance")
    result = refresh_raw_tier(
        source, tmp_path, symbols=("BTCUSDT",), frequency="1m",
        start="2024-11-01", end=date(2024, 11, 1),
    )
    assert not result.failed and len(calls) == 1
    assert not list(tmp_path.rglob("*.pqt"))
    assert not list(tmp_path.rglob("BTCUSDT.json"))


def test_retries_and_resumes_at_the_failed_month(acquisition_config, mock_binance_http, monkeypatch):
    calls, _, outcomes = mock_binance_http
    outcomes["2025-01"] = [429, 503, requests.ConnectionError("dropped"), 503]
    waits = []
    monkeypatch.setattr(binance.BinanceAcquisition, "_sleep", lambda self, seconds: waits.append(seconds))
    config = acquisition_config(
        market="crypto_spot", vendor="binance", symbols=("BTCUSDT",),
        start_date="2024-12-01", end_date="2025-01-02", kwargs={"request_retries": 3},
    )
    source = DataSourceRegistry.get("binance")
    first = download_symbols(source, config)
    assert "503" in first.failures["BTCUSDT"]
    assert [url[-11:-4] for url in calls] == ["2024-12", *(["2025-01"] * 4)]
    assert waits == [3.0, 4.0, 8.0]
    assert not (Path(config.watermark_path) / "BTCUSDT.json").exists()

    assert download_symbols(source, config).succeeded == ("BTCUSDT",)
    assert len(calls) == 6 and calls[-1].endswith("2025-01.zip")
    with pytest.raises(ValueError, match="uppercase alphanumeric spot pair"):
        binance.BinanceAcquisition(config).download(["../BTCUSDT"])
