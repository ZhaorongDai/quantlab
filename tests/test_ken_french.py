"""Offline daily archive parsing and factor panel round trips."""

import io
import json
import zipfile
from datetime import date, datetime
from pathlib import Path

import polars as pl
import pytest
import requests

from quantlab.acquisition import ken_french
from quantlab.acquisition.base import DataSourceRegistry
from quantlab.acquisition.registry import convert, download_symbols, refresh_raw_tier
from quantlab.config import set_data_root
from quantlab.dataset.config import DatasetConfig
from quantlab.dataset.ken_french import KenFrenchFactorDataset


def _archive(csv):
    target = io.BytesIO()
    with zipfile.ZipFile(target, "w") as archive:
        archive.writestr("factors.CSV", csv)
    return target.getvalue()


@pytest.fixture
def mock_ken_french_http(monkeypatch):
    calls = []
    factors = dict(zip(ken_french.DEFAULT_DATASETS, [
        ",Mkt-RF,SMB,HML,RF\n20231229,1,2,3,0.1\n20240102,4,5,-99.99,0.1",
        ",Mkt-RF,SMB,RMW,CMA\n20240102,40,50,6,7",
        ",Mom\n20240102,8",
    ], strict=True))
    request = requests.Session.request

    def fake_get(session, method, url, **kwargs):
        if not url.startswith(ken_french.BASE_URL + "/"):
            return request(session, method, url, **kwargs)
        assert method == "get"
        dataset = url.rsplit("/", 1)[1].removesuffix("_CSV.zip")
        calls.append(dataset)
        response = requests.Response()
        response.status_code = 200 if dataset in factors else 404
        response._content = _archive(factors[dataset]) if dataset in factors else b""
        return response

    monkeypatch.setattr(requests.Session, "request", fake_get)
    return calls, factors


@pytest.mark.parametrize("footer", [
    "\n\n20240103,3,2,1",
    "\nAnnual Factors:,\n2023,3,2,1",
    "\nCopyright 2024, all rights reserved",
])
def test_parse_daily_table_ignores_prose_and_footer_and_normalizes_sentinels(footer):
    name = ken_french.DEFAULT_DATASETS[0]
    frame = ken_french.parse_zip(_archive(
        "Created for research\nMissing data: -99.99 or -999\n\n,Mkt-RF, SMB ,RF\n"
        "20240102,0.8,-99.99,-999\n20240103,-999.0,,0.04" + footer,
    ), name)
    assert frame.schema == ken_french.RAW_SCHEMA
    assert frame["timestamp"].to_list() == [datetime(2024, 1, 2)] * 3 + [datetime(2024, 1, 3)] * 3
    assert frame["factor"].to_list() == ["Mkt-RF", "SMB", "RF"] * 2
    assert frame["value"].to_list() == [0.8, None, None, None, None, 0.04]
    assert frame["symbol"].unique().to_list() == [name]


def test_empty_table_and_malformed_archive():
    frame = ken_french.parse_zip(_archive(",RF\n\nCopyright"), "example")
    assert frame.is_empty() and frame.schema == ken_french.RAW_SCHEMA
    with pytest.raises(ValueError, match="does not match the factor header"):
        ken_french.parse_zip(_archive(",RF,SMB\n20240102,0.04"), "example")
    with pytest.raises(zipfile.BadZipFile):
        ken_french.parse_zip(b"not a zip", "example")


def test_refresh_defaults_and_registry_conversion(tmp_path, mock_ken_french_http):
    calls, _ = mock_ken_french_http
    set_data_root(tmp_path)
    source = DataSourceRegistry.get("ken_french")
    assert source.required_env == ()
    cfg = source.config_factory_for("us_equity", "1d", "factors")(
        start_date="2023-12-29", end_date="2024-01-02",
    )
    result = refresh_raw_tier(source, tmp_path / "downloads", start=cfg.start_date, end=date(2024, 1, 2))
    assert not result.failed
    assert sorted(calls) == sorted(ken_french.DEFAULT_DATASETS)
    assert download_symbols(source, cfg).coverage["skipped"] == 3
    shards = sorted((Path(cfg.raw_data_dir_path) / "factors").glob("month=*/*.pqt"))
    assert len(shards) == 4 and all(pl.read_parquet(shard).schema == ken_french.RAW_SCHEMA for shard in shards)

    dataset_config = DatasetConfig(
        market="us_equity", frequency="1d", vendor="ken_french",
        raw_data_dir_path=cfg.raw_data_dir_path, zarr_file_path=str(tmp_path / "factors.zarr"),
        start_date=cfg.start_date, end_date=cfg.end_date,
    )
    convert(source, dataset_config, data_type="factors")
    panel = KenFrenchFactorDataset(dataset_config).panel(cfg.start_date, cfg.end_date)
    assert list(panel.data_vars) == ["value"]
    assert panel["value"].dims == ("timestamp", "symbol")
    assert panel.indexes["symbol"].tolist() == ["CMA", "HML", "Mkt-RF", "Mom", "RF", "RMW", "SMB"]
    assert panel["value"].sel(symbol="Mkt-RF").values.tolist() == [1.0, 4.0]
    assert panel["value"].sel(symbol="HML").isnull().values.tolist() == [False, True]
    assert panel["value"].sel(symbol="Mom", timestamp="2024-01-02").values.item() == 8.0


def test_refresh_watermark_tracks_archive_and_fetches_later_rows(
    tmp_path, mock_ken_french_http,
):
    _, factors = mock_ken_french_http
    dataset = ken_french.DEFAULT_DATASETS[0]
    factors[dataset] = ",Mkt-RF,SMB,HML,RF\n20231229,1,2,3,0.1\n20240102,4,5,6,0.1"
    download_dir = tmp_path / "downloads"
    watermark = (
        download_dir / "us_equity" / "1d" / "factors" / "_watermarks"
        / "ken_french" / "factors" / f"{dataset}.json"
    )

    result = ken_french.refresh_raw_tier(
        download_dir, symbols=[dataset], start="2023-12-29", end=date(2024, 1, 4),
    )

    assert not result.failed
    assert json.loads(watermark.read_text())["last_date"] == "2024-01-02"

    factors[dataset] += "\n20240104,7,8,9,0.1"
    result = ken_french.refresh_raw_tier(
        download_dir, symbols=[dataset], start="2023-12-29", end=date(2024, 1, 4),
    )

    assert not result.failed
    assert json.loads(watermark.read_text())["last_date"] == "2024-01-04"
    raw_dir = download_dir / "us_equity" / "1d" / "factors" / "ken_french" / "factors"
    frames = [pl.read_parquet(path) for path in raw_dir.glob("month=*/*.pqt")]
    assert sum(frame.filter(pl.col("timestamp") == datetime(2024, 1, 4)).height for frame in frames) > 0


def test_download_reports_http_error_and_rejects_unsafe_archive_names(tmp_path, mock_ken_french_http):
    set_data_root(tmp_path)
    source = DataSourceRegistry.get("ken_french")
    config = source.config_factory_for("us_equity", "1d", "factors")(symbols=("Missing_daily",))
    result = download_symbols(source, config)
    assert "404" in result.failures["Missing_daily"]
    with pytest.raises(ValueError, match="valid Kenneth French dataset name"):
        ken_french.KenFrenchAcquisition(config).download(["../x"])


def test_inspector_coverage_accepts_downloaded_ken_french_dataset(tmp_path, mock_ken_french_http):
    from quantlab.acquisition._support.inspector import SourceInspector

    set_data_root(tmp_path)
    source = DataSourceRegistry.get("ken_french")
    dataset = "F-F_Research_Data_Factors_daily"
    config = source.config_factory_for("us_equity", "1d", "factors")(
        symbols=(dataset,), start_date="2023-12-29", end_date="2024-01-02",
    )
    assert config.kwargs["data_type"] == "factors"
    assert ken_french.KenFrenchAcquisition(config)._coverage.data_type == "factors"
    assert download_symbols(source, config).succeeded == (dataset,)

    report = SourceInspector().coverage(config)

    assert report["pending"] == 0
    assert report["covered"] == 1

    dataset_config = DatasetConfig(
        market="us_equity",
        frequency="1d",
        vendor="ken_french",
        raw_data_dir_path=config.raw_data_dir_path,
        zarr_file_path=str(tmp_path / "factors.zarr"),
        start_date="2023-12-29",
        end_date="2024-01-02",
        kwargs={"data_type": "factors"},
    )
    raw = SourceInspector().browse_raw(
        dataset_config, [dataset], "2023-12-29", "2024-01-02",
    ).collect()
    assert raw["symbol"].unique().to_list() == [dataset]
