import unittest
from dataclasses import replace
from datetime import date
from decimal import Decimal
from fractions import Fraction
from math import fsum

from ivv_graph.agents.risk import run_risk
from ivv_graph.agents.trading import run_trading
from ivv_graph.graph import build_graph
from ivv_graph.projections import RISK, TRADING, project
from ivv_graph.queries import risk_history
from ivv_graph.schema.data_functor import load_data_functor


class AgentTests(unittest.TestCase):
    start = date(2025, 1, 2)
    as_of = date(2025, 12, 31)
    filed_on = date(2026, 2, 25)

    @classmethod
    def setUpClass(cls):
        graph = build_graph(load_data_functor())
        cls.risk = project(graph, RISK)
        cls.trading = project(graph, TRADING)

    def test_factor_fit_and_contribution_on_frozen_data(self):
        report = run_risk(self.risk, "IVV", self.as_of, self.start, self.as_of,
                          known_on=self.filed_on)
        self.assertEqual(report.filed_on, self.filed_on)
        self.assertEqual(report.known_on, self.filed_on)
        self.assertEqual(len(report.observation_dates), 250)
        self.assertEqual((report.treasury_date, report.treasury_yield_pct),
                         (self.as_of, Decimal("4.18")))
        self.assertEqual(report.covered_fund_weight, Decimal("0.20740306295025"))
        self.assertEqual([p.holding.ticker for p in report.positions], ["AAPL", "MSFT", "NVDA"])

        for position in report.positions:
            history = risk_history(self.risk, position.holding.ticker, self.start, self.as_of)
            self.assertEqual(tuple(day.date for day in history), report.observation_dates)
            self.assertIn(("data/us_daily_factors.csv", 1), position.sources)
            self.assertTrue(position.holding.sources <= position.sources)
            # At the OLS solution the residual is orthogonal to the intercept
            # and each factor. This checks all coefficients without refitting.
            rows = [(1., float(day.market_excess_return), float(day.size_return),
                     float(day.value_return)) for day in history]
            betas = position.betas
            coefficients = (position.alpha_daily, betas.market, betas.size, betas.value)
            residuals = [float(day.excess_return) - fsum(x * b for x, b in zip(row, coefficients))
                         for day, row in zip(history, rows)]
            for column in zip(*rows):
                self.assertAlmostEqual(fsum(x * e for x, e in zip(column, residuals)), 0., places=10)

        for factor in ("market", "size", "value"):
            for position in report.positions:
                self.assertAlmostEqual(getattr(position.contribution, factor),
                                       float(position.holding.fund_weight) * getattr(position.betas, factor))
            self.assertAlmostEqual(getattr(report.covered_contribution, factor),
                                   fsum(getattr(p.contribution, factor) for p in report.positions))

    def test_risk_uses_the_same_dates_for_all_stocks(self):
        nodes = dict(self.risk.nodes)
        for key, node in self.risk.records("StockReturnObservation"):
            price = self.risk.nodes[node.links["price"]]
            equity = self.risk.nodes[price.links["stock"]]
            if price.properties["date"] == self.start and equity.properties["ticker"] == "AAPL":
                del nodes[key]
                break
        report = run_risk(replace(self.risk, nodes=nodes), "IVV", self.as_of,
                          self.start, self.as_of)
        self.assertEqual(len(report.observation_dates), 249)
        self.assertNotIn(self.start, report.observation_dates)

    def test_risk_rejects_an_unidentifiable_model(self):
        with self.assertRaises(ValueError):
            run_risk(self.risk, "IVV", self.as_of, self.start, self.start)
        # A zero SMB column prevents distinguishing the size exposure at any sample size.
        nodes = dict(self.risk.nodes)
        for key, node in self.risk.records("FactorObservation"):
            if node.links["factor"][1] == "SMB":
                nodes[key] = replace(node, properties={**node.properties, "dailyReturn": Decimal(0)})
        with self.assertRaises(ValueError):
            run_risk(replace(self.risk, nodes=nodes), "IVV", self.as_of, self.start, self.as_of)

    def test_trading_allocations_at_filing_prices(self):
        report = run_trading(self.trading, "IVV", self.as_of, Decimal("10000"), known_on=self.filed_on)
        self.assertEqual(report.filed_on, self.filed_on)
        self.assertEqual(report.known_on, self.filed_on)
        self.assertEqual([(a.ticker, a.shares) for a in report.allocations],
                         [("AAPL", 12), ("MSFT", 6), ("NVDA", 20)])
        self.assertEqual((report.invested_usd, report.cash_usd), (Decimal("9894.04"), Decimal("105.96")))
        self.assertEqual(report.invested_usd + report.cash_usd, report.budget_usd)
        self.assertIn(("data/ivv_all_positions.csv", 36), report.allocations[0].sources)
        for allocation in report.allocations:
            self.assertEqual(allocation.cost_usd, allocation.shares * allocation.reference_price_usd)
            self.assertLessEqual(allocation.cost_usd, allocation.target_usd)
            self.assertLess(allocation.target_usd, allocation.cost_usd + allocation.reference_price_usd)

    def test_exact_share_boundary_and_cash_precision(self):
        nodes = dict(self.trading.nodes)
        for kind, field in [("Position", "weightFraction"), ("CoveredPosition", "referencePriceUSD")]:
            for key, node in self.trading.records(kind):
                nodes[key] = replace(node, properties={**node.properties, field: Decimal(1)})
        equal_basket = replace(self.trading, nodes=nodes)
        report = run_trading(equal_basket, "IVV", self.as_of, 3)
        self.assertEqual([a.shares for a in report.allocations], [1, 1, 1])
        self.assertEqual(report.cash_usd, 0)

        budget = Decimal("1e30")
        report = run_trading(self.trading, "IVV", self.as_of, budget)
        exact_cost = sum(a.shares * Fraction(a.reference_price_usd) for a in report.allocations)
        self.assertEqual(Fraction(report.invested_usd), exact_cost)
        self.assertEqual(Fraction(report.cash_usd), Fraction(budget) - exact_cost)

    def test_agents_require_their_projection_and_a_visible_snapshot(self):
        for risk_view, trading_view, known_on in [
                (self.trading, self.risk, self.filed_on),
                (self.risk, self.trading, date(2026, 2, 24))]:
            with self.assertRaises(ValueError):
                run_risk(risk_view, "IVV", self.as_of, self.start, self.as_of, known_on=known_on)
            with self.assertRaises(ValueError):
                run_trading(trading_view, "IVV", self.as_of, Decimal(1000), known_on=known_on)

    def test_trading_uninvested_and_invalid_budgets(self):
        for budget in (Decimal(0), Decimal("0.01")):
            with self.subTest(budget=budget):
                report = run_trading(self.trading, "IVV", self.as_of, budget)
                self.assertEqual(report.cash_usd, budget)
                self.assertEqual(report.invested_usd, 0)
                self.assertTrue(all(a.shares == 0 for a in report.allocations))
        for budget in (Decimal("-1"), Decimal("Infinity"), Decimal("NaN")):
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                run_trading(self.trading, "IVV", self.as_of, budget)
