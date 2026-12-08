"""The finite IVV data functor. Dates are dates, numeric values are Decimals."""

from collections import defaultdict
from collections.abc import Hashable, Mapping
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from types import MappingProxyType

from ..load_data import DEFAULT_ARCHIVE, IVVData, SourceRow, load_data
from .ontology import GENERATORS, OBJECTS, PATH_EQUATIONS, Morphism
from .taxonomies import TAXONOMIES


@dataclass(frozen=True)
class DataFunctor:
    objects: Mapping[str, frozenset[Hashable]]
    generators: Mapping[tuple[str, str], Mapping[Hashable, Hashable]]
    sources: Mapping[tuple[str, Hashable], frozenset[SourceRow]]
    manifest: Mapping[str, Mapping[str, str]]

    def _walk(self, source, steps, value):
        if value not in self.objects[source]:
            raise KeyError(f"{value!r} is outside D({source})")
        for step in steps:
            value = self.generators[source, step][value]
            source = GENERATORS[source, step]
        return source, value

    def apply(self, arrow: Morphism, value: Hashable) -> Hashable:
        """Evaluate D(arrow)(value). An empty path returns value unchanged."""
        target, result = self._walk(arrow.source, arrow.steps, value)
        if target != arrow.target:
            raise ValueError(f"Path ends at {target}, expected {arrow.target}")
        return result

    def validate(self):
        """Check totality, codomains and the two equations on actual elements."""
        if self.objects.keys() != OBJECTS or self.generators.keys() != GENERATORS.keys():
            raise ValueError("The instance does not cover the ontology")
        for obj, members in self.objects.items():
            if not members:
                raise ValueError(f"The IVV instance has an empty D({obj})")
        for (source, name), target in GENERATORS.items():
            table = self.generators[source, name]
            if table.keys() != self.objects[source] or not self.objects[target].issuperset(table.values()):
                raise ValueError(f"{source}.{name} must be a total function to {target}")
        for (source, left), right in PATH_EQUATIONS.items():
            for value in self.objects[source]:
                # Evaluate the original paths independently, before normalization.
                if self._walk(source, left, value) != self._walk(source, right, value):
                    raise ValueError(f"Path equation failed on {source} element {value!r}")


def _bind(table, key, value):
    """Repeated evidence for a key must agree on its value."""
    if key in table and table[key] != value:
        raise ValueError(f"Conflicting values for {key!r}: {table[key]!r} and {value!r}")
    table[key] = value


def load_data_functor(archive_path=DEFAULT_ARCHIVE) -> DataFunctor:
    """Load the archive, then build and validate its data functor."""
    return build_data_functor(load_data(archive_path))


def build_data_functor(data: IVVData) -> DataFunctor:
    """Interpret already-loaded records as ontology objects and morphisms."""
    members = {obj: set() for obj in OBJECTS}
    tables = {key: {} for key in GENERATORS}
    sources = defaultdict(set)

    def record(obj, key, ref, **attributes):
        members[obj].add(key)
        sources[obj, key].add(ref)
        for name, value in attributes.items():
            target = GENERATORS[obj, name]
            if value is None or value == "":
                raise ValueError(f"Missing {obj}.{name} at {ref}")
            _bind(tables[obj, name], key, value)
            if target in {"Date", "Number", "Text"}:
                members[target].add(value)
                sources[target, value].add(ref)

    snapshots, selected_by_isin, stock_by_ticker = {}, {}, {}
    for ref, r in data.selected:
        fund, day = r["series_id"], date.fromisoformat(r["as_of"])
        snapshot = (fund, day)
        _bind(snapshots, (r["fund_ticker"], day), snapshot)
        _bind(stock_by_ticker, r["ticker"], r["isin"])
        _bind(selected_by_isin, (snapshot, r["isin"]), (ref, r))
        record("Fund", fund, ref, seriesID=fund, ticker=r["fund_ticker"])
        record("HoldingsSnapshot", snapshot, ref, fund=fund, asOf=day,
               filedOn=date.fromisoformat(r["filing_date"]), netAssetsUSD=Decimal(r["fund_net_assets_usd"]))

    xml_rows = data.filing.findall(".//{*}invstOrSec")
    asset_types = {"EC": "CommonEquity", "STIV": "ShortTermFundShare", "DE": "EquityIndexFuture"}
    matched_positions = {}
    for ref, r in data.holdings:
        n = int(r["filing_row"])
        snapshot = snapshots[r["fund_ticker"], date.fromisoformat(r["as_of"])]
        position = (snapshot, n)
        kind = asset_types[r["asset_category"]]
        instrument = r["isin"]
        id_ref = ref
        if not instrument:
            if kind != "EquityIndexFuture" or not 1 <= n <= len(xml_rows):
                raise ValueError(f"Missing security identifier at {ref}")
            xml_row = xml_rows[n - 1]
            ticker = xml_row.find("{*}identifiers/{*}other[@otherDesc='Future Ticker']")
            if ticker is None or xml_row.findtext("{*}title") != r["title"]:
                raise ValueError(f"Cannot identify the future at filing row {n}")
            instrument = ticker.attrib["value"]
            id_ref = (data.filing_member, n)
        record(kind, instrument, id_ref)
        record("FinancialInstrument", instrument, id_ref, instrumentKey=instrument)
        record("Position", position, ref, snapshot=snapshot, instrument=instrument,
               filingRow=Decimal(n), balance=Decimal(r["balance"]), balanceUnit=r["units"],
               marketValueUSD=Decimal(r["market_value_usd"]),
               weightFraction=Decimal(r["net_asset_weight_percent"]) / 100)
        if kind == "CommonEquity":
            record(kind, instrument, ref, issuer=r["issuer"])
            record("Company", r["issuer"], ref, reportedName=r["issuer"])
        selection = selected_by_isin.get((snapshot, instrument))
        if selection is not None:
            selected_ref, selected_row = selection
            if kind != "CommonEquity":
                raise ValueError(f"Selected holding is not a common equity at {ref}")
            _bind(matched_positions, (snapshot, instrument), position)
            record("CoveredEquity", instrument, selected_ref, ticker=selected_row["ticker"])
            record("CoveredPosition", position, ref, include=position)
            record("CoveredPosition", position, selected_ref, stock=selected_row["isin"],
                   referencePriceUSD=Decimal(selected_row["reference_price_usd"]))
    if matched_positions.keys() != selected_by_isin.keys():
        raise ValueError("Selected holdings missing from the full filing")

    factor_columns = (
        ("MarketExcessFactor", "Mkt-RF", "mkt_rf_decimal"),
        ("SizeFactor", "SMB", "smb_decimal"),
        ("ValueFactor", "HML", "hml_decimal"),
    )
    for ref, r in data.factors:
        day = date.fromisoformat(r["date"])
        record("RiskFreeObservation", day, ref, date=day, dailyReturn=Decimal(r["rf_decimal"]))
        for kind, factor, column in factor_columns:
            record(kind, factor, ref)
            record("FactorObservation", (factor, day), ref, factor=factor, date=day,
                   dailyReturn=Decimal(r[column]))

    panel_by_quote = {}
    for ref, r in data.panel:
        _bind(panel_by_quote, (r["ticker"], date.fromisoformat(r["date"])), (ref, r))
    for ref, r in data.prices:
        ticker, day = r["ticker"], date.fromisoformat(r["date"])
        quote = (ticker, day)
        record("PriceObservation", quote, ref, stock=stock_by_ticker[ticker], date=day,
               openUSD=Decimal(r["open_usd"]), highUSD=Decimal(r["high_usd"]),
               lowUSD=Decimal(r["low_usd"]), closeUSD=Decimal(r["close"]),
               adjustedCloseUSD=Decimal(r["adj_close"]), volumeShares=Decimal(r["volume_shares"]),
               dividendUSDPerShare=Decimal(r["cash_dividend_usd"]))
        if r["total_return"]:
            panel_ref, analysis = panel_by_quote.pop(quote)
            total = Decimal(r["total_return"])
            excess = Decimal(analysis["stock_excess_return_decimal"])
            rf = tables["RiskFreeObservation", "dailyReturn"][day]
            if total != Decimal(analysis["total_return_decimal"]) or total - rf != excess:
                raise ValueError(f"Return sources disagree for {quote!r}")
            record("StockReturnObservation", quote, ref, price=quote, totalReturn=total)
            record("StockReturnObservation", quote, panel_ref, riskFree=day, excessReturn=excess)
    if panel_by_quote:
        raise ValueError("Analysis rows without a matching stock return")

    series = data.treasury_series
    if series != "DGS10":
        raise ValueError(f"Unexpected Treasury series: {series}")
    record("US10YearTreasuryYield", series, data.treasury_header)
    for ref, r in data.yields:
        if r["dgs10_pct_per_annum"]:
            day = date.fromisoformat(r["date"])
            record("YieldObservation", (series, day), ref, indicator=series, date=day,
                   annualYieldPercent=Decimal(r["dgs10_pct_per_annum"]))

    for taxonomy in TAXONOMIES.values():
        for child, parent in taxonomy.morphisms:
            if child != parent:
                for key in members[child]:
                    members[parent].add(key)
                    sources[parent, key].update(sources[child, key])
        for child, parent in taxonomy.inclusions:
            tables[child, parent] = {key: key for key in members[child]}

    result = DataFunctor(
        MappingProxyType({obj: frozenset(values) for obj, values in members.items()}),
        MappingProxyType({edge: MappingProxyType(table) for edge, table in tables.items()}),
        MappingProxyType({key: frozenset(refs) for key, refs in sources.items()}),
        data.manifest,
    )
    result.validate()
    return result
