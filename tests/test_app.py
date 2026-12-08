import json
import unittest
from collections import Counter
from datetime import date
from pathlib import Path
from unittest.mock import Mock, patch

from streamlit.testing.v1 import AppTest

from ivv_graph.agents.risk import run_risk
from ivv_graph.agents.trading import run_trading
from ivv_graph.explain import ExplanationUnavailable, PROVIDERS, explain
from ivv_graph.explorer import arrows, evidence, inspection, key
from ivv_graph.graph import build_graph
from ivv_graph.projections import RISK, TRADING, project
from ivv_graph.schema.data_functor import load_data_functor
from ivv_graph.schema.ontology import morphism


RISK_CHOICES = {"NVDA": "weight", "AAPL": "sensitivity", "MSFT": "weight"}
TRADING_CHOICES = {"NVDA": "price", "AAPL": "allocation", "MSFT": "price"}


def model_reply(selections):
    response = Mock(status_code=200)
    response.json.return_value = {"choices": [{"message": {"content": json.dumps(selections)}}]}
    return response


class AppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_data_functor()
        graph = build_graph(cls.data)
        as_of = date(2025, 12, 31)
        cls.report = run_trading(project(graph, TRADING), "IVV", as_of, 10_000)
        cls.risk = run_risk(project(graph, RISK), "IVV", as_of, date(2025, 1, 2), as_of)

    def test_graph_catalog_uses_the_category_quotient(self):
        paths = arrows()
        self.assertEqual(Counter(min(2, len(a.steps)) for a in paths), {0: 29, 1: 54, 2: 79})
        self.assertEqual(len({key(a) for a in paths}), len(paths))
        stock = morphism("CoveredEquity", "ticker")
        self.assertEqual(inspection(self.data, stock, "AAPL"),
                         [("US0378331005", {"Input": "US0378331005", "Output": "AAPL"})])
        identifier, row = inspection(self.data, morphism("CoveredEquity"), "US0378331005")[0]
        self.assertEqual(row["Input"], row["Output"])
        self.assertEqual(len(inspection(self.data, "Position")), 507)
        composite = morphism("CoveredEquity", "CommonEquity", "issuer")
        self.assertEqual(inspection(self.data, composite, identifier)[0][1]["Output"], "Apple, Inc.")
        self.assertIn(("data/ivv_all_positions.csv", 36), evidence(self.data, composite, identifier))

    @patch("ivv_graph.explain.requests.post")
    def test_personal_model_uses_selected_endpoint_and_report_facts(self, post):
        post.return_value = model_reply(TRADING_CHOICES)
        text = explain(self.report, base_url="https://example.org/v1", model="my-model", api_key="fixture")
        self.assertIn("$9,894.04", text)
        self.assertIn("$105.96", text)
        for allocation in self.report.allocations:
            line, = [line for line in text.splitlines() if line.startswith(allocation.ticker)]
            self.assertIn(f"{allocation.basket_weight:.2%}", line)
            self.assertRegex(line, rf"\b{allocation.shares}\b")
            self.assertIn(f"${allocation.cost_usd:,.2f}", line)
        args, kwargs = post.call_args
        context = json.loads(kwargs["json"]["messages"][-1]["content"])
        self.assertEqual(set(context["findings"]), set(TRADING_CHOICES))
        for ticker, choice in TRADING_CHOICES.items():
            self.assertIn(choice, context["findings"][ticker])
        self.assertEqual(args, ("https://example.org/v1/chat/completions",))
        self.assertEqual(kwargs["json"]["model"], "my-model")
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer fixture")
        self.assertFalse(kwargs["allow_redirects"])
        self.assertNotIn("fixture", str(kwargs["json"]))

    @patch("ivv_graph.explain.requests.post")
    def test_model_cannot_overwrite_a_number_and_quota_errors_are_actionable(self, post):
        post.return_value = model_reply({**TRADING_CHOICES, "AAPL": "$100000"})
        base, model = PROVIDERS["Groq"]
        with self.assertRaises(ExplanationUnavailable):
            explain(self.report, base_url=base, model=model)
        post.return_value.status_code = 429
        with self.assertRaisesRegex(ExplanationUnavailable, "usage limit"):
            explain(self.report, base_url=base, model=model)
        with self.assertRaisesRegex(ExplanationUnavailable, "HTTPS"):
            explain(self.report, base_url="http://example.org", model=model)
        self.assertEqual(post.call_count, 2)

    @patch("ivv_graph.explain.requests.post")
    def test_partial_or_extra_tickers_cannot_change_report_coverage(self, post):
        for reply in ({"NVDA": "price"}, {**TRADING_CHOICES, "OTHER": "price"}):
            with self.subTest(reply=reply), self.assertRaises(ExplanationUnavailable):
                post.return_value = model_reply(reply)
                explain(self.report, base_url="https://example.org/v1", model="my-model")

    @patch("ivv_graph.explain.requests.post")
    def test_selected_factor_in_every_stock_finding(self, post):
        post.return_value = model_reply(RISK_CHOICES)
        for factor in ("market", "size", "value"):
            with self.subTest(factor=factor):
                text = explain(self.risk, factor=factor, base_url="https://example.org/v1", model="my-model")
                self.assertIn(f"{getattr(self.risk.covered_contribution, factor):+.4f}", text)
                context = json.loads(post.call_args.kwargs["json"]["messages"][-1]["content"])
                self.assertEqual(context["selected_factor"], factor)
                self.assertEqual(set(context["findings"]), set(RISK_CHOICES))
                self.assertEqual({row["ticker"] for row in context["evidence"]["holdings"]}, set(RISK_CHOICES))
                for position in self.risk.positions:
                    ticker = position.holding.ticker
                    line, = [line for line in text.splitlines() if line.startswith(ticker)]
                    self.assertIn(factor, line.lower())
                    self.assertIn(f"{position.holding.fund_weight:.2%}", line)
                    self.assertIn(f"{getattr(position.betas, factor):.4f}", line)
                    self.assertIn(f"{getattr(position.contribution, factor):+.4f}", line)

    def test_first_render_and_keyboard_inspection(self):
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        app = AppTest.from_file(str(app_path), default_timeout=45).run()
        self.assertFalse(app.exception)
        self.assertEqual([tab.label for tab in app.tabs], ["Ontology", "Risk", "Trading"])
        app.selectbox(key="schema_picker").select("CoveredEquity.ticker").run()
        self.assertFalse(app.exception)
        self.assertEqual(set(app.dataframe[0].value["Output"]), {"AAPL", "MSFT", "NVDA"})

    @patch("app.local_server", return_value=(None, "http://127.0.0.1:8191/v1"))
    @patch("ivv_graph.explain.requests.post")
    def test_generate_button_for_both_local_reports(self, post, local_server):
        for report, selections, figure in ((self.risk, RISK_CHOICES, "+0.2655"),
                                           (self.report, TRADING_CHOICES, "$105.96")):
            with self.subTest(report=type(report).__name__):
                post.return_value = model_reply(selections)
                ui = AppTest.from_string(
                    "import streamlit as st\n"
                    "from app import explanation\n"
                    "explanation(st.session_state.report, ('Local Qwen', '', 'local-model', ''), 'snapshot')"
                )
                ui.session_state["report"] = report
                ui.run().button[0].click().run()
                self.assertFalse(ui.exception)
                self.assertIn(figure, ui.text[0].value)
                for ticker in selections:
                    self.assertIn(ticker, ui.text[0].value)
                self.assertIn("grammar", post.call_args.kwargs["json"])
        self.assertEqual(local_server.call_count, 2)
