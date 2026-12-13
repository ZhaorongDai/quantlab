"""SEC EDGAR's quarterly filing indexes: the raw-tier refresh and the readers of what it wrote.

Seam 1, ``quantlab.acquisition.sec_edgar.refresh_raw_tier`` with HTTP replaced
by ``FakeSec``; what it wrote is read back through ``quantlab.dataset.sec_edgar``.
Index lines are SYNTHETIC; the header and the line layout are VERBATIM EDGAR.
"""

from __future__ import annotations

import gzip
import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from quantlab.acquisition import sec_edgar
from quantlab.acquisition._support.http import HttpResponse

USER_AGENT = "Synthetic research synthetic@example.invalid"  # SYNTHETIC

#: The description EDGAR writes above the header (VERBATIM layout, shortened).
PREAMBLE = (
    "Description:           Master Index of EDGAR Dissemination Feed\n"
    "Last Data Received:    March 31, 2024\n"
    "Comments:              webmaster@sec.gov\n"
    "Anonymous FTP:         ftp://ftp.sec.gov/edgar/\n"
    "\n\n\n"
    "CIK|Company Name|Form Type|Date Filed|Filename\n"
    "--------------------------------------------------------------------------------\n"
)


def index(*lines: tuple[int, str, str, str, str]) -> bytes:
    """Return a master index of ``(cik, company, form, date filed, accession)`` lines."""
    return (PREAMBLE + "".join(
        f"{cik}|{company}|{form}|{filed}|edgar/data/{cik}/{accession}.txt\n"
        for cik, company, form, filed, accession in lines
    )).encode("latin-1")


class FakeClock:
    """A UTC clock that only moves when slept on or advanced."""

    def __init__(self, start: datetime = datetime(2024, 5, 10, 14, tzinfo=UTC)):
        self.at = start
        self.sleeps: list[float] = []

    def now(self) -> datetime:
        return self.at

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.at += timedelta(seconds=seconds)

    def advance(self, **delta) -> None:
        self.at += timedelta(**delta)


class FakeSec:
    """EDGAR's full-index directory: ``indexes[(year, quarter)]`` is served, 404 otherwise; ``replies`` first."""

    def __init__(self, clock: FakeClock):
        self.clock = clock
        self.indexes: dict[tuple[int, int], bytes] = {}
        self.fallback: bytes | None = None  # served for a quarter not in ``indexes``; None is a 404
        self.replies: list[HttpResponse] = []
        self.calls: list[tuple[str, dict]] = []

    def __call__(self, url, *, params, headers):
        self.calls.append((url, dict(headers)))
        if headers.get("User-Agent") != USER_AGENT:
            return HttpResponse(403, b"Undeclared Automated Tool")
        if self.replies:
            return self.replies.pop(0)
        year, quarter = url.split("/full-index/")[1].split("/")[:2]
        body = self.indexes.get((int(year), int(quarter.removeprefix("QTR"))), self.fallback)
        return HttpResponse(404, b"Not Found") if body is None else HttpResponse(200, body)

    def client(self, **options):
        from quantlab.acquisition.sec_edgar import SecEdgarClient

        return SecEdgarClient(
            user_agent=USER_AGENT, http_get=self, sleep=self.clock.sleep, monotonic=lambda: self.clock.now().timestamp(),
            now=self.clock.now, **options,
        )

    def requested(self) -> list[str]:
        return [url.split("/full-index/")[1] for url, _ in self.calls]


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def sec(clock):
    return FakeSec(clock)


def _refresh(tmp_path, sec, *, start=date(2024, 1, 1), end=None):
    from quantlab.acquisition.sec_edgar import refresh_raw_tier

    return refresh_raw_tier(tmp_path, client=sec.client(), start=start, end=end)


A1, A2, B1 = "0000009001-24-000001", "0000009001-24-000002", "0000009002-24-000001"


def test_a_backfill_lands_every_quarter_and_the_reader_gives_each_13f_filings_date(tmp_path, sec):
    from quantlab.dataset.sec_edgar import complete_through, filing_dates

    sec.indexes[(2024, 1)] = index(
        (9001, "MANAGER A", "13F-HR", "2024-02-14", A1),
        (9001, "MANAGER A", "10-K", "2024-02-20", "0000009001-24-000009"),
    )
    sec.indexes[(2024, 2)] = index(
        (9001, "MANAGER A", "13F-HR/A", "2024-05-09", A2),
        (9002, "MANAGER B | CO", "13F-HR", "20240508", B1),  # a '|' in the name, a date without dashes
        (9003, "CO-FILER", "13F-HR", "2024-05-08", B1),  # one filing listed under two filers
    )
    result = _refresh(tmp_path, sec)

    assert result.summary() == "2024QTR1: published; 2024QTR2: published"
    assert sec.requested() == ["2024/QTR1/master.idx", "2024/QTR2/master.idx"]
    root = tmp_path / "sec_edgar"
    # The whole index is kept as served, compressed.
    assert gzip.decompress((root / "full_index" / "2024QTR1" / "master.idx.gz").read_bytes()) == sec.indexes[(2024, 1)]
    assert filing_dates(root).rows() == [
        (A1, date(2024, 2, 14)), (A2, date(2024, 5, 9)), (B1, date(2024, 5, 8)),
    ]
    # Pulled on 2024-05-10 (UTC): every filing through 2024-05-08 is in the indexes.
    assert complete_through(root) == date(2024, 5, 8)


def test_a_later_run_pulls_only_the_current_quarter_and_drops_an_unchanged_index(tmp_path, sec, clock):
    sec.indexes[(2024, 1)] = index((9001, "MANAGER A", "13F-HR", "2024-02-14", A1))
    sec.indexes[(2024, 2)] = index((9001, "MANAGER A", "13F-HR/A", "2024-05-09", A2))
    _refresh(tmp_path, sec)
    clock.advance(days=40)  # 2024-06-19: 2024 Q1 ended 80 days ago
    before = len(sec.calls)
    stamp = (tmp_path / "sec_edgar" / "full_index" / "2024QTR2" / "master.idx.gz").stat().st_mtime_ns

    result = _refresh(tmp_path, sec)

    assert result.summary() == "2024QTR2: unchanged"
    assert sec.requested()[before:] == ["2024/QTR2/master.idx"]
    assert (tmp_path / "sec_edgar" / "full_index" / "2024QTR2" / "master.idx.gz").stat().st_mtime_ns == stamp
    from quantlab.dataset.sec_edgar import complete_through, read_watermark

    assert read_watermark(tmp_path / "sec_edgar", 2024, 2) == date(2024, 6, 19)
    assert complete_through(tmp_path / "sec_edgar") == date(2024, 6, 17)


def test_the_quarter_just_ended_is_pulled_again_for_its_first_weeks(tmp_path, sec, clock):
    from quantlab.dataset.sec_edgar import complete_through, filing_dates

    clock.at = datetime(2024, 3, 31, 12, tzinfo=UTC)
    sec.indexes[(2024, 1)] = index((9001, "MANAGER A", "13F-HR", "2024-02-14", A1))
    _refresh(tmp_path, sec)
    assert complete_through(tmp_path / "sec_edgar") == date(2024, 3, 29)

    clock.at = datetime(2024, 4, 2, 12, tzinfo=UTC)
    sec.indexes[(2024, 2)] = index()
    _refresh(tmp_path, sec)
    assert complete_through(tmp_path / "sec_edgar") == date(2024, 3, 31)

    clock.at = datetime(2024, 4, 20, 12, tzinfo=UTC)  # Q1's index looks whole, and is pulled again all the same
    sec.indexes[(2024, 1)] = index(
        (9001, "MANAGER A", "13F-HR", "2024-02-14", A1),
        (9002, "MANAGER B", "13F-HR", "2024-03-29", B1),  # SYNTHETIC: indexed late
    )
    result = _refresh(tmp_path, sec)

    assert result.summary() == "2024QTR1: published; 2024QTR2: unchanged"
    assert B1 in filing_dates(tmp_path / "sec_edgar").get_column("accession").to_list()
    assert complete_through(tmp_path / "sec_edgar") == date(2024, 4, 18)

    clock.at = datetime(2024, 5, 1, 12, tzinfo=UTC)  # 31 days after Q1's end
    before = len(sec.calls)
    _refresh(tmp_path, sec)
    assert sec.requested()[before:] == ["2024/QTR2/master.idx"]


def test_a_quarter_missing_stops_what_the_indexes_are_complete_through(tmp_path, sec):
    from quantlab.dataset.sec_edgar import complete_through

    sec.indexes[(2023, 4)] = index()
    sec.indexes[(2024, 2)] = index()
    result = _refresh(tmp_path, sec, start=date(2023, 10, 1))

    assert result.summary() == "2023QTR4: published; 2024QTR1: not on EDGAR yet; 2024QTR2: published"
    assert complete_through(tmp_path / "sec_edgar") == date(2023, 12, 31)


def test_a_403_or_5xx_is_retried_after_a_back_off_and_requests_are_spaced(tmp_path, sec, clock):
    sec.indexes[(2024, 1)] = index()
    sec.indexes[(2024, 2)] = index()
    sec.replies = [HttpResponse(403, b"Request Rate Threshold Exceeded"), HttpResponse(503, b"busy")]
    result = _refresh(tmp_path, sec)

    assert not result.failed, result.summary()
    assert sec.requested() == ["2024/QTR1/master.idx"] * 3 + ["2024/QTR2/master.idx"]
    assert clock.sleeps[:2] == [2.0, 4.0]
    assert all(wait <= 0.1 for wait in clock.sleeps[2:])


def test_a_quarter_that_keeps_failing_fails_its_part_and_the_others_still_run(tmp_path, sec):
    from quantlab.acquisition.sec_edgar import refresh_raw_tier

    sec.indexes[(2024, 2)] = index()
    sec.replies = [HttpResponse(500, b"down")] * 3
    result = refresh_raw_tier(tmp_path, client=sec.client(retries=2), start=date(2024, 1, 1))

    assert result.failed == ("2024QTR1",)
    assert result.summary().endswith("2024QTR2: published")


def test_a_body_that_is_not_a_master_index_is_not_published(tmp_path, sec):
    sec.indexes[(2024, 1)] = b"<html>maintenance</html>"
    sec.indexes[(2024, 2)] = index()
    result = _refresh(tmp_path, sec)

    assert result.failed == ("2024QTR1",)
    assert not (tmp_path / "sec_edgar" / "full_index" / "2024QTR1").exists()


def test_without_a_user_agent_nothing_is_sent(tmp_path, monkeypatch, sec):
    from quantlab.acquisition.sec_edgar import SecEdgarCredentialError, refresh_raw_tier

    monkeypatch.delenv("SEC_EDGAR_USER_AGENT", raising=False)
    with pytest.raises(SecEdgarCredentialError, match="SEC_EDGAR_USER_AGENT not set"):
        refresh_raw_tier(tmp_path, start=date(2024, 1, 1))
    assert sec.calls == []


def test_the_user_agent_is_sent_and_kept_out_of_every_message(tmp_path, sec):
    from quantlab.acquisition.sec_edgar import SecEdgarResponseError

    sec.replies = [HttpResponse(418, USER_AGENT.encode())]
    with pytest.raises(SecEdgarResponseError) as raised:
        sec.client().get_index(2024, 1)
    assert sec.calls[0][1]["User-Agent"] == USER_AGENT
    assert USER_AGENT not in str(raised.value)
    assert USER_AGENT not in repr(sec.client())


def test_the_registry_refreshes_sec_edgar_through_its_descriptor(tmp_path, monkeypatch, sec):
    import quantlab.acquisition.registry  # noqa: F401
    from quantlab.acquisition.base import DataSourceRegistry
    from quantlab.acquisition.registry import refresh_raw_tier

    source = DataSourceRegistry.get("sec_edgar")
    assert source.required_env == ("SEC_EDGAR_USER_AGENT",)
    sec.indexes[(2024, 2)] = index()
    result = refresh_raw_tier(source, tmp_path, client=sec.client(), start=date(2024, 4, 1))
    assert result.summary() == "2024QTR2: published"


@pytest.fixture
def mock_sec_xbrl_http(monkeypatch):
    calls = []
    responses = {}
    facts = {"facts": {
        "us-gaap": {"Assets": {"units": {
            "USD": [
                {"end": "2023-12-31", "filed": "2024-01-15", "val": 7},
                {"end": "2024-01-02", "filed": "2024-02-01", "val": 1234, "fy": 2024,
                 "fp": "Q1", "form": "10-Q", "accn": "0000000123-24-000001",
                 "start": "2023-10-01"},
            ],
            "EUR": [{"filed": "2024-01-03", "val": 12.5}],
        }}},
        "dei": {"EntityPublicFloat": {"units": {"USD": [{"end": "2024-01-04", "val": 25}]}}},
    }}

    def get(url, *, params, headers):
        assert headers["User-Agent"] == USER_AGENT
        calls.append(url)
        if responses.get(url):
            return responses[url].pop(0)
        if url == sec_edgar.TICKERS_URL:
            payload = {"0": {"ticker": "AAPL", "cik_str": 123},
                       "1": {"ticker": "BRK-B", "cik_str": 456},
                       "2": {"ticker": "MSFT", "cik_str": 789}}
        elif url == f"{sec_edgar.COMPANY_FACTS_URL}/CIK0000000999.json":
            return HttpResponse(404, b"Not Found")
        else:
            assert url in {
                f"{sec_edgar.COMPANY_FACTS_URL}/CIK{cik:010}.json"
                for cik in (123, 456, 789, 320193)
            }
            payload = facts
        return HttpResponse(200, json.dumps(payload).encode())

    monkeypatch.setenv(sec_edgar.USER_AGENT_ENV, USER_AGENT)
    monkeypatch.setattr(sec_edgar, "http_transport", get)
    return calls, responses


def test_xbrl_registry_resolves_ciks_and_caches_ticker_directory(tmp_path, mock_sec_xbrl_http):
    from quantlab.acquisition.base import DataSourceRegistry
    from quantlab.acquisition.registry import download_symbols
    from quantlab.config import set_data_root

    calls, _ = mock_sec_xbrl_http
    set_data_root(tmp_path)
    source = DataSourceRegistry.get("sec_edgar")
    factory = source.config_factory_for("us_equity", "1d", "xbrl_facts")
    config = factory(
        symbols=("123", "0000000123", "AAPL", "BRK.B"), start_date="2024-01-02",
        end_date="2024-01-31", kwargs={"max_workers": 4},
    )
    assert set(download_symbols(source, config).succeeded) == set(config.symbols)
    assert calls.count(sec_edgar.TICKERS_URL) == 1
    assert sum(url.endswith("/CIK0000000123.json") for url in calls) == 3
    assert sum(url.endswith("/CIK0000000456.json") for url in calls) == 1
    files = sorted((Path(config.raw_data_dir_path) / "xbrl_facts").glob("month=2024-01/*.pqt"))
    assert len(files) == 4
    data = pl.read_parquet(files)
    assert data.schema == sec_edgar.RAW_SCHEMA
    aapl = data.filter(pl.col("symbol") == "AAPL").sort("timestamp")
    assert aapl.row(0, named=True) == {
        "timestamp": datetime(2024, 1, 2), "symbol": "AAPL", "vendor": "sec_edgar", "cik": "0000000123",
        "taxonomy": "us-gaap", "tag": "Assets", "unit": "USD", "value": 1234.0, "start": "2023-10-01",
        "filed": "2024-02-01", "form": "10-Q", "fy": 2024, "fp": "Q1", "accn": "0000000123-24-000001",
    }
    assert aapl["timestamp"].to_list() == [datetime(2024, 1, day) for day in (2, 3, 4)]
    assert aapl["unit"].to_list() == ["USD", "EUR", "USD"]
    assert aapl["taxonomy"].to_list() == ["us-gaap", "us-gaap", "dei"]
    assert aapl["start"].to_list() == ["2023-10-01", None, None]
    assert aapl["fy"].to_list() == [2024, None, None]


def test_inspector_coverage_accepts_downloaded_company_facts_cik(
    tmp_path, mock_sec_xbrl_http,
):
    from quantlab.acquisition._support.inspector import SourceInspector
    from quantlab.acquisition.base import DataSourceRegistry
    from quantlab.acquisition.registry import download_symbols
    from quantlab.config import set_data_root

    set_data_root(tmp_path)
    source = DataSourceRegistry.get("sec_edgar")
    config = source.config_factory_for("us_equity", "1d", "xbrl_facts")(
        symbols=("0000320193",), start_date="2024-01-01", end_date="2024-01-31",
    )
    assert config.kwargs["data_type"] == "xbrl_facts"
    assert sec_edgar.SecEdgarXbrlAcquisition(config)._coverage.data_type == "xbrl_facts"
    assert download_symbols(source, config).succeeded == ("0000320193",)

    report = SourceInspector().coverage(config)

    assert report["pending"] == 0
    assert report["covered"] == 1


@pytest.mark.parametrize("symbol", ("00000000000", "0"))
def test_xbrl_validation_rejects_invalid_numeric_ciks(
    acquisition_config, mock_sec_xbrl_http, symbol,
):
    from quantlab.acquisition._support.inspector import SourceInspector

    config = acquisition_config(
        vendor="sec_edgar", symbols=(symbol,), kwargs={"data_type": "xbrl_facts"},
    )
    with pytest.raises(ValueError, match="nonzero SEC CIK"):
        sec_edgar.SecEdgarXbrlAcquisition(config).download()
    with pytest.raises(ValueError, match="nonzero SEC CIK"):
        SourceInspector().coverage(config)


def test_xbrl_retry_empty_company_and_unknown_ticker(acquisition_config, mock_sec_xbrl_http):
    calls, responses = mock_sec_xbrl_http
    url = f"{sec_edgar.COMPANY_FACTS_URL}/CIK0000000123.json"
    responses[url] = [HttpResponse(429, b"slow down", {"Retry-After": "0"})]
    cfg = acquisition_config(
        vendor="sec_edgar", symbols=("123", "999", "UNKNOWN"), kwargs={
            "data_type": "xbrl_facts", "retry_backoff_seconds": 0,
        },
    )
    result = sec_edgar.SecEdgarXbrlAcquisition(cfg).download().last_result
    assert set(result.succeeded) == {"123", "999"}
    assert calls.count(url) == 2
    assert "Unknown SEC ticker" in result.failures["UNKNOWN"]
    assert {symbol for file in Path(cfg.raw_data_dir_path).rglob("*.pqt")
            for symbol in pl.read_parquet(file)["symbol"]} == {"123"}


def test_xbrl_requires_user_agent_and_refuses_zarr_conversion(tmp_path, acquisition_config, monkeypatch):
    from quantlab.acquisition.base import DataSourceRegistry
    from quantlab.acquisition.registry import convert, download_symbols
    from quantlab.dataset.config import DatasetConfig

    monkeypatch.delenv(sec_edgar.USER_AGENT_ENV, raising=False)
    source = DataSourceRegistry.get("sec_edgar")
    cfg = acquisition_config(vendor="sec_edgar", symbols=("123",), kwargs={"data_type": "xbrl_facts"})
    with pytest.raises(sec_edgar.SecEdgarCredentialError, match=sec_edgar.USER_AGENT_ENV):
        download_symbols(source, cfg)
    ds_cfg = DatasetConfig(
        market="us_equity", frequency="1d", vendor="sec_edgar",
        raw_data_dir_path=cfg.raw_data_dir_path, zarr_file_path=str(tmp_path / "facts.zarr"),
    )
    with pytest.raises(ValueError, match="no raw-to-Zarr conversion exists"):
        convert(source, ds_cfg, data_type="xbrl_facts")
    assert not Path(ds_cfg.zarr_file_path).exists()
