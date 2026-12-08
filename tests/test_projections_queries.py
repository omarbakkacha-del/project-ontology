import csv
import unittest
from dataclasses import replace
from datetime import date
from decimal import Decimal
from io import TextIOWrapper
from zipfile import ZipFile

from ivv_graph.graph import build_graph
from ivv_graph.load_data import DEFAULT_ARCHIVE
from ivv_graph.projections import RISK, TRADING, project
from ivv_graph.queries import risk_history, risk_holdings, trading_basket
from ivv_graph.schema.data_functor import load_data_functor


class ProjectionQueryTests(unittest.TestCase):
    as_of = date(2025, 12, 31)
    filed_on = date(2026, 2, 25)
    start = date(2025, 1, 2)

    @classmethod
    def setUpClass(cls):
        cls.graph = build_graph(load_data_functor())
        cls.risk = project(cls.graph, RISK)
        cls.trading = project(cls.graph, TRADING)

    def test_views_are_closed_and_expose_only_their_fields(self):
        covered = ("CoveredPosition", (("S000004310", self.as_of), 36))
        for view in (self.risk, self.trading):
            self.assertEqual(sum(kind == "Position" for kind, _ in view.nodes), 3)
            for source, _, target in view.edges():
                self.assertIn(source, view.nodes)
                self.assertIn(target, view.nodes)
        self.assertNotIn("referencePriceUSD", self.risk.nodes[covered].properties)
        self.assertIn("referencePriceUSD", self.trading.nodes[covered].properties)
        self.assertFalse(any(kind == "StockReturnObservation" for kind, _ in self.trading.nodes))
        self.assertTrue(any(kind == "StockReturnObservation" for kind, _ in self.risk.nodes))
        with self.assertRaises(TypeError):
            self.trading.nodes[covered].properties["referencePriceUSD"] = Decimal("1")
        self.assertEqual(self.graph.nodes[covered].properties["referencePriceUSD"], Decimal("271.86"))

    def test_whole_fund_and_basket_weights(self):
        holdings = risk_holdings(self.risk, "IVV", self.as_of)
        basket = trading_basket(self.trading, "IVV", self.as_of)
        self.assertIsInstance(holdings, tuple)
        self.assertEqual([r.ticker for r in holdings], ["AAPL", "MSFT", "NVDA"])
        self.assertEqual([r.ticker for r in basket], ["AAPL", "MSFT", "NVDA"])
        self.assertEqual(holdings[0].isin, "US0378331005")
        self.assertEqual(holdings[0].issuer, "Apple, Inc.")
        self.assertEqual(holdings[0].fund_weight, Decimal("0.06860945286837"))
        self.assertEqual(holdings[0].filed_on, self.filed_on)
        self.assertIn(("data/ivv_all_positions.csv", 36), holdings[0].sources)
        total = sum(r.fund_weight for r in holdings)
        self.assertEqual(total, Decimal("0.20740306295025"))
        for holding, allocation in zip(holdings, basket):
            self.assertEqual(holding.fund_weight, allocation.fund_weight)
            self.assertEqual(allocation.basket_weight, holding.fund_weight / total)
        self.assertEqual(basket[0].reference_price_usd, Decimal("271.86"))
        self.assertLess(abs(sum(r.basket_weight for r in basket) - 1), Decimal("1e-25"))

    def test_snapshot_and_disclosure_dates(self):
        for query, view in [(risk_holdings, self.risk), (trading_basket, self.trading)]:
            self.assertEqual(query(view, "IVV", date(2025, 12, 30)), ())
            self.assertEqual(query(view, "OTHER", self.as_of), ())
            self.assertEqual(query(view, "IVV", self.as_of, known_on=date(2026, 2, 24)), ())
            self.assertEqual(len(query(view, "IVV", self.as_of, known_on=self.filed_on)), 3)

    def test_daily_results_match_all_750_archived_rows(self):
        fields = {
            "total_return": "total_return_decimal", "excess_return": "stock_excess_return_decimal",
            "risk_free_return": "rf_decimal", "market_excess_return": "mkt_rf_decimal",
            "size_return": "smb_decimal", "value_return": "hml_decimal",
            "treasury_yield_pct": "dgs10_pct_per_annum",
        }
        with ZipFile(DEFAULT_ARCHIVE) as archive:
            with archive.open("data/daily_analysis.csv") as raw, TextIOWrapper(raw, encoding="utf-8-sig") as text:
                expected = {(r["ticker"], date.fromisoformat(r["date"])): r for r in csv.DictReader(text)}
        actual_keys = set()
        for ticker in ("AAPL", "MSFT", "NVDA"):
            rows = risk_history(self.risk, ticker, self.start, self.as_of)
            self.assertEqual(len(rows), 250)
            self.assertEqual([r.date for r in rows], sorted(r.date for r in rows))
            for r in rows:
                key = (r.ticker, r.date)
                actual_keys.add(key)
                for field, column in fields.items():
                    value = expected[key][column]
                    self.assertEqual(getattr(r, field), Decimal(value) if value else None, (key, field))
            self.assertEqual({r.date for r in rows if r.treasury_yield_pct is None},
                             {date(2025, 10, 13), date(2025, 11, 11)})
        self.assertEqual(actual_keys, expected.keys())
        first, = risk_history(self.risk, "AAPL", self.start, self.start)
        self.assertIn(("data/us_daily_factors.csv", 1), first.sources)
        self.assertIn(("data/treasury_10y.csv", 1), first.sources)

    def test_queries_require_their_view_and_valid_interval(self):
        for query, view in [(risk_holdings, self.trading), (trading_basket, self.risk)]:
            with self.assertRaises(ValueError):
                query(view, "IVV", self.as_of)
        with self.assertRaises(ValueError):
            risk_history(self.trading, "AAPL", self.start, self.as_of)
        with self.assertRaises(ValueError):
            risk_history(self.risk, "AAPL", self.as_of, self.start)
        self.assertEqual(risk_history(self.risk, "UNKNOWN", self.start, self.as_of), ())
        self.assertEqual(risk_history(self.risk, "AAPL", date(2025, 1, 4), date(2025, 1, 5)), ())

    def test_missing_required_factor_is_detected(self):
        nodes = dict(self.graph.nodes)
        del nodes["FactorObservation", ("HML", self.start)]
        with self.assertRaises((KeyError, ValueError)):
            incomplete = project(replace(self.graph, nodes=nodes), RISK)
            risk_history(incomplete, "AAPL", self.start, self.start)
