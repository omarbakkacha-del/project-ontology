import unittest
from datetime import date
from decimal import Decimal

from ivv_graph.graph import build_graph
from ivv_graph.schema.data_functor import load_data_functor
from ivv_graph.schema.ontology import GENERATORS, PATH_EQUATIONS, morphism


class KnowledgeGraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_data_functor()
        cls.graph = build_graph(cls.data)
        cls.snapshot = ("S000004310", date(2025, 12, 31))

    def test_all_typed_nodes_and_generator_edges(self):
        expected_nodes = {
            (obj, x) for obj, members in self.data.objects.items() for x in members
        }
        self.assertEqual(self.graph.nodes.keys(), expected_nodes)
        expected_edges = {
            ((source, x), name, (GENERATORS[source, name], y))
            for (source, name), table in self.data.generators.items()
            for x, y in table.items()
        }
        self.assertCountEqual(self.graph.edges(), expected_edges)
        for start, name, end in expected_edges:
            self.assertEqual(self.graph.follow(start, morphism(start[0], name)), end)

    def test_apple_position_and_provenance(self):
        position = ("Position", (self.snapshot, 36))
        node = self.graph.nodes[position]
        self.assertEqual(node.links["instrument"], ("FinancialInstrument", "US0378331005"))
        self.assertEqual(node.properties["balance"], Decimal("191959090"))
        self.assertEqual(node.properties["weightFraction"], Decimal("0.06860945286837"))
        self.assertIn(("data/ivv_all_positions.csv", 36), node.sources)
        fund = morphism("Position", "snapshot", "fund")
        ticker = morphism("Fund", "ticker")
        self.assertEqual(self.graph.follow(position, fund), ("Fund", "S000004310"))
        self.assertEqual(self.graph.follow(position, fund.then(ticker)), ("Text", "IVV"))
        self.assertEqual(self.graph.manifest, self.data.manifest)

    def test_position_identity_is_distinct_from_instrument_identity(self):
        holdings = [node for (obj, _), node in self.graph.nodes.items() if obj == "Position"]
        self.assertEqual(len(holdings), 507)
        self.assertEqual(len({n.links["instrument"] for n in holdings}), 506)
        for row in (55, 388):
            node = self.graph.nodes["Position", (self.snapshot, row)]
            self.assertEqual(node.links["instrument"], ("FinancialInstrument", "US0669225197"))
        future = self.graph.nodes["FinancialInstrument", "ESH6 Index"]
        self.assertIn(("raw/ivv_nport_2025-12-31.xml", 480), future.sources)

    def test_equations_on_independent_graph_paths(self):
        def walk(start, steps):
            for name in steps:
                start = self.graph.follow(start, morphism(start[0], name))
            return start

        for (source, left), right in PATH_EQUATIONS.items():
            for x in self.data.objects[source]:
                start = (source, x)
                self.assertEqual(walk(start, left), walk(start, right))

    def test_identities_and_invalid_starts(self):
        for start in self.graph.nodes:
            self.assertEqual(self.graph.follow(start, morphism(start[0])), start)
        with self.assertRaises(ValueError):
            self.graph.follow(("Fund", "S000004310"), morphism("Company"))
        with self.assertRaises(KeyError):
            self.graph.follow(("Fund", "unknown"), morphism("Fund"))
