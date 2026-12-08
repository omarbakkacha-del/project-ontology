"""Purpose-specific subgraphs of the shared IVV graph."""

from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from types import MappingProxyType

from .graph import KnowledgeGraph, Node, NodeKey, SCALAR_TYPES
from .schema.ontology import GENERATORS, OBJECTS


@dataclass(frozen=True)
class ViewSchema:
    name: str
    roots: tuple[str, ...]
    generators: tuple[tuple[str, str], ...]


_HOLDINGS = (
    ("CoveredPosition", "include"), ("CoveredPosition", "stock"),
    ("Position", "snapshot"), ("Position", "weightFraction"),
    ("HoldingsSnapshot", "fund"), ("HoldingsSnapshot", "asOf"),
    ("HoldingsSnapshot", "filedOn"), ("Fund", "ticker"),
    ("CoveredEquity", "ticker"), ("CoveredEquity", "CommonEquity"),
    ("CommonEquity", "issuer"), ("Company", "reportedName"),
)

RISK = ViewSchema(
    "risk", ("CoveredPosition", "StockReturnObservation", "FactorObservation", "YieldObservation"),
    _HOLDINGS + (
        ("StockReturnObservation", "price"), ("StockReturnObservation", "riskFree"),
        ("StockReturnObservation", "totalReturn"), ("StockReturnObservation", "excessReturn"),
        ("PriceObservation", "stock"), ("PriceObservation", "date"),
        ("RiskFreeObservation", "date"), ("RiskFreeObservation", "dailyReturn"),
        ("FactorObservation", "factor"), ("FactorObservation", "date"),
        ("FactorObservation", "dailyReturn"), ("YieldObservation", "indicator"),
        ("YieldObservation", "date"), ("YieldObservation", "annualYieldPercent"),
    ),
)

TRADING = ViewSchema(
    "trading", ("CoveredPosition",),
    _HOLDINGS + (("CoveredPosition", "referencePriceUSD"),),
)


@dataclass(frozen=True)
class Projection(KnowledgeGraph):
    schema: ViewSchema

    def records(self, object_name: str) -> Iterator[tuple[NodeKey, Node]]:
        """Iterate over the retained elements of a single ontology object."""
        for key, node in self.nodes.items():
            if key[0] == object_name:
                yield key, node


def project(graph: KnowledgeGraph, schema: ViewSchema) -> Projection:
    """Keep the roots and close them under exactly the allowed generators."""
    if not set(schema.roots) <= OBJECTS:
        raise ValueError(f"Unknown root object in {schema.name}")
    outgoing = defaultdict(list)
    for source, name in schema.generators:
        outgoing[source].append((name, GENERATORS[source, name]))

    pending = [key for key in graph.nodes if key[0] in schema.roots]
    nodes = {}
    while pending:
        key = pending.pop()
        if key in nodes:
            continue
        original = graph.nodes[key]
        links, properties = {}, {}
        for name, target in outgoing[key[0]]:
            if target in SCALAR_TYPES:
                value = original.properties[name]
                properties[name] = value
                pending.append((target, value))
            else:
                links[name] = original.links[name]
                pending.append(links[name])
        nodes[key] = Node(MappingProxyType(links), MappingProxyType(properties), original.sources)
    return Projection(MappingProxyType(nodes), graph.manifest, schema)
