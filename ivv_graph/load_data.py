"""Read the frozen IVV archive and retain the source location of each record."""

import csv
from collections.abc import Mapping
from dataclasses import dataclass
from io import TextIOWrapper
from pathlib import Path
from types import MappingProxyType
from xml.etree import ElementTree
from zipfile import ZipFile


DEFAULT_ARCHIVE = Path(__file__).resolve().parents[1] / "data" / "IVV-2025.zip"
SourceRow = tuple[str, int]  # Member path and 1-based data row (0 for a header).
CsvRows = list[tuple[SourceRow, dict[str, str]]]


@dataclass(frozen=True)
class IVVData:
    holdings: CsvRows
    selected: CsvRows
    prices: CsvRows
    panel: CsvRows
    factors: CsvRows
    yields: CsvRows
    filing: ElementTree.Element
    filing_member: str
    treasury_series: str
    treasury_header: SourceRow
    manifest: Mapping[str, Mapping[str, str]]


def _csv_rows(archive: ZipFile, member: str) -> CsvRows:
    with archive.open(member) as stream, TextIOWrapper(stream, encoding="utf-8-sig", newline="") as text:
        return [((member, n), row) for n, row in enumerate(csv.DictReader(text), 1)]


def load_data(archive_path=DEFAULT_ARCHIVE) -> IVVData:
    """Read the input records into memory. CSV field values remain strings."""
    filing_member = "raw/ivv_nport_2025-12-31.xml"
    treasury_member = "raw/fred_dgs10_2025_original.csv"
    with ZipFile(archive_path) as archive:
        with archive.open(filing_member) as stream:
            filing = ElementTree.parse(stream).getroot()
        with archive.open(treasury_member) as stream, TextIOWrapper(stream, encoding="utf-8-sig") as text:
            _, treasury_series = next(csv.reader(text))
        manifest = {
            row["file"]: MappingProxyType(row)
            for _, row in _csv_rows(archive, "source_manifest.csv")
        }
        return IVVData(
            holdings=_csv_rows(archive, "data/ivv_all_positions.csv"),
            selected=_csv_rows(archive, "data/ivv_selected_positions.csv"),
            prices=_csv_rows(archive, "data/stock_prices.csv"),
            panel=_csv_rows(archive, "data/daily_analysis.csv"),
            factors=_csv_rows(archive, "data/us_daily_factors.csv"),
            yields=_csv_rows(archive, "data/treasury_10y.csv"),
            filing=filing,
            filing_member=filing_member,
            treasury_series=treasury_series,
            treasury_header=(treasury_member, 0),
            manifest=MappingProxyType(manifest),
        )
