"""The labeled property graph of the IVV data functor."""

from collections import defaultdict
from collections.abc import Hashable, Iterator, Mapping
from dataclasses import dataclass
from types import MappingProxyType

from .load_data import SourceRow
from .schema.data_functor import DataFunctor
from .schema.ontology import GENERATORS, Morphism


NodeKey = tuple[str, Hashable]  # (ontology object X, element x of D(X))
SCALAR_TYPES = frozenset({"Date", "Number", "Text"})


@dataclass(frozen=True)
class Node:
    links: Mapping[str, NodeKey]
    properties: Mapping[str, Hashable]
    sources: frozenset[SourceRow]


@dataclass(frozen=True)
class KnowledgeGraph:
    nodes: Mapping[NodeKey, Node]
    manifest: Mapping[str, Mapping[str, str]]

    def edges(self) -> Iterator[tuple[NodeKey, str, NodeKey]]:
        """Yield every generator edge, including properties as typed endpoints."""
        for source, node in self.nodes.items():
            for name, target in node.links.items():
                yield source, name, target
            for name, value in node.properties.items():
                yield source, name, (GENERATORS[source[0], name], value)

    def follow(self, start: NodeKey, arrow: Morphism) -> NodeKey:
        """Follow an ontology path from a typed element and return its endpoint."""
        if start[0] != arrow.source:
            raise ValueError(f"{arrow.source} morphism cannot start at {start[0]}")
        current = start
        node = self.nodes[current]
        for name in arrow.steps:
            if name in node.links:
                current = node.links[name]
            else:
                current = (GENERATORS[current[0], name], node.properties[name])
            node = self.nodes[current]
        if current[0] != arrow.target:
            raise ValueError(f"Path ends at {current[0]}, expected {arrow.target}")
        return current


def build_graph(data: DataFunctor) -> KnowledgeGraph:
    """Materialize typed nodes, labeled links, scalar properties and provenance."""
    data.validate()
    outgoing = defaultdict(list)
    for (source, name), target in GENERATORS.items():
        outgoing[source].append((name, target))

    nodes = {}
    for source, elements in data.objects.items():
        for element in elements:
            key = (source, element)
            links, properties = {}, {}
            for name, target in outgoing[source]:
                value = data.generators[source, name][element]
                if target in SCALAR_TYPES:
                    properties[name] = value
                else:
                    links[name] = (target, value)
            nodes[key] = Node(
                MappingProxyType(links), MappingProxyType(properties), data.sources[key]
            )
    return KnowledgeGraph(MappingProxyType(nodes), data.manifest)
