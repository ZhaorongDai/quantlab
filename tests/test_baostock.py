"""Offline tests for the optional BaoStock daily A-share adapter."""

from __future__ import annotations

import json
import sys
from datetime import datetime
from math import isnan
from pathlib import Path
from types import ModuleType
from zoneinfo import ZoneInfo

import polars as pl
import pytest

from quantlab.acquisition import baostock

PAGE_COUNT = 2000


def _primary_row(day: str, code: str = "sh.600000") -> list[str]:
    if day == "2024-01-02":
        return [day, code, "10.0", "11.0", "9.0", "10.5", "10.0",
                "1000", "", "0.1", "0", "5.0", "1"]
    return [day, code, "", "11.5", "9.5", "10.7", "10.5",
            "", "12", "", "1", "", ""]


class _Result:
    def __init__(self, rows, error_code="0", error_msg=""):
        self.data = rows
        self.error_code = str(error_code)
        self.error_msg = error_msg
        self.index = 0

    def next(self):
        if self.index >= len(self.data):
            return False
        self.index += 1
        return True

    def get_row_data(self):
        return self.data[self.index - 1]


class _PagedResult(_Result):
    def __init__(self, rows, next_pages=()):
        super().__init__(rows)
        self.next_pages = list(next_pages)

    def next(self):
        if self.index < len(self.data):
            self.index += 1
            return True
        if len(self.data) != PAGE_COUNT or not self.next_pages:
            return False
        self.data = self.next_pages.pop(0)
        self.index = 0
        return bool(self.data)


class _FakeSocket:
    def __init__(self, responses=()):
        self.responses = list(responses)
        self.timeout = None
        self.sent = []
        self.closed = False

    def settimeout(self, timeout):
        self.timeout = timeout

    def recv(self, size):
        return self.responses.pop(0)

    def send(self, data):
        self.sent.append(data)
        return len(data)

    def close(self):
        self.closed = True


@pytest.fixture
def fake_baostock(monkeypatch):
    calls = {
        "logins": 0,
        "logouts": 0,
        "queries": [],
        "logout_error_code": None,
        "sockets": [],
    }
    failures = {}
    module = ModuleType("baostock")
    common = ModuleType("baostock.common")
    context = ModuleType("baostock.common.context")
    contants = ModuleType("baostock.common.contants")
    context.default_socket = None
    contants.BAOSTOCK_PER_PAGE_COUNT = PAGE_COUNT
    common.context = context
    common.contants = contants
    module.common = common

    def login():
        calls["logins"] += 1
        print("synthetic login")
        socket = _FakeSocket()
        calls["sockets"].append(socket)
        context.default_socket = socket
        return _Result([])

    def logout():
        calls["logouts"] += 1
        print("synthetic logout")
        error_code = calls["logout_error_code"]
        return _Result(
            [],
            error_code if error_code is not None else "0",
            "synthetic logout failure",
        )

    def query_history_k_data_plus(
        code, fields, start_date, end_date, *, frequency, adjustflag,
    ):
        calls["queries"].append({
            "code": code,
            "fields": fields,
            "start_date": start_date,
            "end_date": end_date,
            "frequency": frequency,
            "adjustflag": adjustflag,
        })
        print("synthetic query")
        if code in failures:
            return _Result([], failures[code], f"synthetic failure for {code}")
        if fields == baostock.PRICE_FIELDS:
            rows = [_primary_row(day, code) for day in ("2024-01-02", "2024-01-03")]
        else:
            rows = [["2024-01-02", "10.2"], ["2024-01-03", ""]]
        return _Result(rows)

    module.login = login
    module.logout = logout
    module.query_history_k_data_plus = query_history_k_data_plus
    monkeypatch.setitem(sys.modules, "baostock", module)
    monkeypatch.setitem(sys.modules, "baostock.common", common)
    monkeypatch.setitem(sys.modules, "baostock.common.context", context)
    monkeypatch.setitem(sys.modules, "baostock.common.contants", contants)
    return calls, failures


def test_disconnect_detecting_socket_delegates_and_raises_on_eof():
    socket = _FakeSocket([b"response", b""])

    proxy = baostock._DisconnectDetectingSocket(socket)

    assert socket.timeout == 60
    assert proxy.recv(8192) == b"response"
    proxy.send(b"request")
    assert socket.sent == [b"request"]
    with pytest.raises(ConnectionError, match="closed the socket"):
        proxy.recv(8192)
    proxy.close()
    assert socket.closed


def _config(acquisition_config, *, symbols=("sh.600000",), end_date="2024-01-03"):
    return acquisition_config(
        vendor="baostock",
        market="cn_equity",
        symbols=symbols,
        start_date="2024-01-02",
        end_date=end_date,
    )


@pytest.mark.parametrize(
    ("market", "frequency"),
    (("us_equity", "1d"), ("cn_equity", "1m")),
)
def test_constructor_requires_cn_equity_daily(acquisition_config, market, frequency):
    config = acquisition_config(
        vendor="baostock", market=market, frequency=frequency,
        symbols=("sh.600000",),
    )

    with pytest.raises(ValueError, match="requires cn_equity and 1d"):
        baostock.BaostockAcquisition(config)


def test_parse_rows_types_nulls_suspensions_and_empty_schema():
    frame = baostock.parse_rows(
        [_primary_row("2024-01-02"), _primary_row("2024-01-03")],
        [["2024-01-02", "10.2"], ["2024-01-03", ""]],
        "sh.600000",
    )

    assert frame.schema == baostock.RAW_SCHEMA
    assert frame["timestamp"].to_list() == [datetime(2024, 1, 2), datetime(2024, 1, 3)]
    assert frame["open"].to_list() == [10.0, None]
    assert frame["amount"].to_list() == [None, 12.0]
    assert frame["volume"].to_list() == [1000.0, None]
    assert frame["adjClose"].to_list() == [10.2, None]
    assert frame["tradestatus"].to_list() == [0, 1]
    assert frame["isST"].to_list() == [1, None]
    assert frame["symbol"].to_list() == ["sh.600000", "sh.600000"]

    empty = baostock.parse_rows([], [], "sh.600000")
    assert empty.is_empty()
    assert empty.schema == baostock.RAW_SCHEMA


def test_download_writes_raw_shards_watermark_and_exact_query_parameters(
    acquisition_config, fake_baostock,
):
    calls, _ = fake_baostock
    config = _config(acquisition_config)

    result = baostock.BaostockAcquisition(config).download().last_result

    assert result.succeeded == ("sh.600000",)
    assert calls["logins"] == calls["logouts"] == 1
    assert calls["sockets"][0].timeout == 60
    assert calls["queries"] == [
        {
            "code": "sh.600000",
            "fields": baostock.PRICE_FIELDS,
            "start_date": "2024-01-02",
            "end_date": "2024-01-03",
            "frequency": "d",
            "adjustflag": "3",
        },
        {
            "code": "sh.600000",
            "fields": "date,close",
            "start_date": "2024-01-02",
            "end_date": "2024-01-03",
            "frequency": "d",
            "adjustflag": "1",
        },
    ]
    shards = list(Path(config.raw_data_dir_path).rglob("*.pqt"))
    assert len(shards) == 1
    raw = pl.read_parquet(shards[0])
    assert raw.schema == baostock.RAW_SCHEMA
    assert raw["tradestatus"].to_list() == [0, 1]
    watermark = Path(config.watermark_path) / "sh.600000.json"
    assert json.loads(watermark.read_text())["last_date"] == "2024-01-03"


def test_failed_logout_does_not_discard_successful_rows(
    acquisition_config, fake_baostock,
):
    calls, _ = fake_baostock
    calls["logout_error_code"] = "10001011"
    config = _config(acquisition_config)

    result = baostock.BaostockAcquisition(config).download().last_result

    assert result.succeeded == ("sh.600000",)
    assert calls["logins"] == calls["logouts"] == 1
    shards = list(Path(config.raw_data_dir_path).rglob("*.pqt"))
    assert len(shards) == 1
    assert pl.read_parquet(shards[0])["close"].to_list() == [10.5, 10.7]
    assert (Path(config.watermark_path) / "sh.600000.json").exists()


def test_query_error_is_not_masked_by_failed_logout(
    acquisition_config, fake_baostock,
):
    calls, failures = fake_baostock
    failures["sh.600000"] = "92001"
    calls["logout_error_code"] = "10001011"
    acquisition = baostock.BaostockAcquisition(_config(acquisition_config))

    with pytest.raises(baostock.BaostockError) as excinfo:
        acquisition._fetch_page(("sh.600000",), "2024-01-02", "2024-01-03")

    assert excinfo.value.code == "92001"
    assert "raw query" in str(excinfo.value)
    assert "logout" not in str(excinfo.value)
    assert calls["logins"] == calls["logouts"] == 1


def test_client_stdout_is_silenced(acquisition_config, fake_baostock, capsys):
    baostock.BaostockAcquisition(_config(acquisition_config)).download()

    assert capsys.readouterr().out == ""


def test_each_symbol_failure_isolated_to_its_own_login_query_logout(
    acquisition_config, fake_baostock,
):
    calls, failures = fake_baostock
    failures["sz.000001"] = "10001011"
    config = _config(acquisition_config, symbols=("sh.600000", "sz.000001"))

    result = baostock.BaostockAcquisition(config).download().last_result

    assert result.succeeded == ("sh.600000",)
    assert "sz.000001" in result.failures
    assert calls["logins"] == calls["logouts"] == 2
    assert (Path(config.watermark_path) / "sh.600000.json").exists()
    assert not (Path(config.watermark_path) / "sz.000001.json").exists()


def test_network_error_codes_are_transient(acquisition_config, fake_baostock):
    calls, failures = fake_baostock
    failures["sh.600000"] = "10002007"
    config = _config(acquisition_config)
    acquisition = baostock.BaostockAcquisition(config)
    with pytest.raises(baostock.BaostockConnectionError) as excinfo:
        acquisition._fetch_page(("sh.600000",), "2024-01-02", "2024-01-03")
    error = excinfo.value

    assert error.code == "10002007"
    assert isinstance(error, ConnectionError)
    assert acquisition._classify_error(error) == "transient"
    assert calls["queries"][0]["adjustflag"] == "3"


def test_full_result_page_with_unreceived_next_page_raises_transient_error():
    result = _PagedResult([["row"]] * PAGE_COUNT)

    with pytest.raises(baostock.BaostockConnectionError) as excinfo:
        baostock._result_rows(result, "sh.600000", "raw query", PAGE_COUNT)

    assert excinfo.value.code == "10002007"


def test_full_result_page_followed_by_empty_page_returns_all_rows():
    first_page = [["row"]] * PAGE_COUNT
    result = _PagedResult(first_page, next_pages=[[]])

    rows = baostock._result_rows(result, "sh.600000", "raw query", PAGE_COUNT)

    assert rows == first_page


def test_short_result_page_returns_normally():
    page = [["row"], ["another row"]]
    result = _PagedResult(page)

    assert baostock._result_rows(result, "sh.600000", "raw query", PAGE_COUNT) == page


def test_source_aware_symbol_validation_in_acquisition_and_inspector(acquisition_config):
    from quantlab.acquisition._support.inspector import SourceInspector

    config = _config(acquisition_config, symbols=("sh.600000", "sz.000001"))
    acquisition = baostock.BaostockAcquisition(config)
    assert acquisition._validate_symbols(config.symbols) == ["sh.600000", "sz.000001"]
    assert SourceInspector().coverage(config)["pending"] == 2

    for invalid in ("SH600000", "sh.60000", "../x"):
        bad = _config(acquisition_config, symbols=(invalid,))
        with pytest.raises(ValueError, match="China equity code"):
            baostock.BaostockAcquisition(bad).download()
        with pytest.raises(ValueError, match="China equity code"):
            SourceInspector().coverage(bad)


def test_default_end_date_mutates_caller_config_and_watermark(
    acquisition_config, fake_baostock,
):
    config = _config(acquisition_config, end_date=None)
    acquisition = baostock.BaostockAcquisition(config)
    today = datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat()

    assert acquisition.config is config
    assert config.end_date == today
    acquisition.download()

    watermark = json.loads(
        (Path(config.watermark_path) / "sh.600000.json").read_text()
    )
    assert watermark["last_date"] == today
    assert watermark["last_date"] != "2100-01-01"


def test_refresh_raw_tier_uses_download_dir_baostock_root(
    fake_baostock, tmp_path,
):
    from datetime import date

    result = baostock.refresh_raw_tier(
        tmp_path,
        symbols=("sh.600000",),
        start="2024-01-02",
        end=date(2024, 1, 3),
    )

    assert result.vendor == "baostock"
    assert list((tmp_path / "baostock").rglob("*.pqt"))
    assert (tmp_path / "_watermarks" / "baostock" / "sh.600000.json").exists()


def test_missing_optional_package_error_names_install_extra(
    acquisition_config, monkeypatch,
):
    monkeypatch.setitem(sys.modules, "baostock", None)
    acquisition = baostock.BaostockAcquisition(_config(acquisition_config))

    with pytest.raises(ImportError) as excinfo:
        acquisition._fetch_page(["sh.600000"], "2024-01-02", "2024-01-03")

    assert "baostock" in str(excinfo.value)
    assert "uv sync --extra baostock" in str(excinfo.value)
    assert "pip install 'quantlab-py[baostock]'" in str(excinfo.value)


def test_registry_capability_and_zarr_conversion(
    acquisition_config, fake_baostock, tmp_path,
):
    from quantlab.acquisition.base import DataSourceRegistry
    from quantlab.acquisition.registry import convert, download_symbols
    from quantlab.dataset.config import DatasetConfig
    from quantlab.dataset.stock import StockDataset

    source = DataSourceRegistry.get("baostock")
    (capability,) = source.capabilities_for("cn_equity", "1d")
    assert source.required_env == ()
    assert capability.data_type is None
    assert capability.dataset_cls is StockDataset
    assert capability.earliest_available == "1990-12-19"
    assert baostock.BaostockAcquisition.DEFAULT_BATCH_SIZE == 1
    assert baostock.BaostockAcquisition.DEFAULT_MAX_WORKERS == 1
    factory = source.config_factory_for("cn_equity", "1d")
    source_config = factory(symbols=("sh.600000",))
    assert source_config.vendor == "baostock"
    assert source_config.market == "cn_equity"
    config = _config(acquisition_config)
    assert download_symbols(source, config).succeeded == ("sh.600000",)

    dataset_config = DatasetConfig(
        market="cn_equity",
        frequency="1d",
        vendor="baostock",
        raw_data_dir_path=config.raw_data_dir_path,
        zarr_file_path=str(tmp_path / "baostock.zarr"),
        start_date="2024-01-02",
        end_date="2024-01-03",
        symbols=("sh.600000",),
    )
    convert(source, dataset_config)
    panel = StockDataset(dataset_config).panel(
        "2024-01-02", "2024-01-03", symbols=["sh.600000"],
    )
    assert panel["close"].sel(symbol="sh.600000").values.tolist() == pytest.approx([10.5, 10.7])
    adj_close = panel["adjClose"].sel(symbol="sh.600000").values
    assert adj_close[0] == pytest.approx(10.2) and isnan(adj_close[1])
