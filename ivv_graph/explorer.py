"""Explore the presented category and evaluate its arrows on the frozen instance."""

import math
import re
from collections import defaultdict, deque
from decimal import Decimal
from functools import lru_cache

import numpy as np
import pydeck as pdk

from .graph import SCALAR_TYPES
from .schema.ontology import GENERATORS, OBJECTS, Morphism, morphism
from .schema.taxonomies import TAXONOMIES


@lru_cache(maxsize=4)
def arrows(generators=None):
    """Canonical morphisms reachable using the supplied generators, including identities."""
    allowed = tuple(GENERATORS) if generators is None else generators
    outgoing = defaultdict(list)
    ends = set()
    for source, step in allowed:
        outgoing[source].append(step)
        ends.update((source, GENERATORS[source, step]))
    pending = deque(morphism(obj) for obj in (OBJECTS if generators is None else ends))
    seen = set(pending)
    while pending:
        path = pending.popleft()
        for step in outgoing[path.target]:
            extended = path.then(morphism(path.target, step))
            if extended not in seen:
                pending.append(extended)
                seen.add(extended)
    return tuple(sorted(seen, key=lambda a: (len(a.steps), a.source, a.steps)))


def key(item):
    if isinstance(item, str):
        return item
    return item.source + "." + (".".join(item.steps) or "identity")


def label(item):
    if isinstance(item, str):
        return item
    if not item.steps:
        return f"Identity on {item.source}"
    return f"{item.source}  →  {item.target}  ·  {' › '.join(item.steps)}"


def display(value):
    if isinstance(value, tuple):
        return " / ".join(display(part) for part in value)
    if isinstance(value, Decimal):
        return format(value, "f")
    return str(value)


def inspection(data, item, search=""):
    """Return pairs of original domain elements and human-readable table rows."""
    source = item if isinstance(item, str) else item.source
    outgoing = [step for obj, step in GENERATORS if obj == source]
    query = search.strip().casefold()
    rows = []
    for value in sorted(data.objects[source]):
        if isinstance(item, Morphism):
            row = {"Input": display(value), "Output": display(data.apply(item, value))}
        else:
            row = {"Element": display(value)}
            row.update({s: display(data.generators[source, s][value]) for s in outgoing})
        if not query or any(query in cell.casefold() for cell in row.values()):
            rows.append((value, row))
    return rows


def evidence(data, item, value):
    """Record-level lineage along the selected path, before each arrow is applied."""
    source = item if isinstance(item, str) else item.source
    refs = set(data.sources[source, value])
    if isinstance(item, Morphism):
        for step in item.steps:
            refs.update(data.sources[source, value])
            value = data.generators[source, step][value]
            source = GENERATORS[source, step]
    return frozenset(refs)


PALETTE = {
    "Securities and instruments": [23, 137, 113],
    "Risk factors": [176, 105, 35],
    "Macro indicators": [151, 92, 161],
    "Portfolio": [44, 104, 173],
    "Observations": [105, 89, 175],
    "Values": [92, 106, 122],
}


def group(obj):
    for name, taxonomy in TAXONOMIES.items():
        if obj in taxonomy.objects:
            return name
    if obj in SCALAR_TYPES:
        return "Values"
    return "Observations" if obj.endswith("Observation") else "Portfolio"


@lru_cache(maxsize=1)
def layout():
    # These are display coordinates. Membership and connections come from the schema.
    lanes = {
        "Securities and instruments": (-244, 173, 47, -38),
        "Portfolio": (-84, 175, 48, 42),
        "Values": (-84, -89, 48, -22),
        "Observations": (73, 142, 65, 26),
        "Risk factors": (234, 176, 42, -24),
        "Macro indicators": (234, -76, 52, 48),
    }
    positions = {}
    for name, (x, y, gap, z) in lanes.items():
        for i, obj in enumerate(sorted(o for o in OBJECTS if group(o) == name)):
            positions[obj] = np.array([x + (-1)**i * 13, y - gap*i, z + 15*math.sin(2*i)])
    return positions


def curve(start, end, offset):
    """Separate parallel arrows and draw an arrowhead tangent to the curve."""
    if np.array_equal(start, end):
        angles = np.linspace(math.pi, 3 * math.pi - 0.3, 25)
        points = [start + [15 + 15*math.cos(a), 13*math.sin(a), 4*math.sin(a)] for a in angles]
    else:
        delta = end - start
        normal = np.cross(delta, [0, 0, 1])
        normal /= np.linalg.norm(normal)
        middle = (start + end)/2 + offset*normal + np.array([0, 0, abs(offset)/3])
        points = [(1-t)**2*start + 2*t*(1-t)*middle + t*t*end for t in np.linspace(.035,.955,23)]
    tip, previous = points[-3], points[-4]
    direction = (tip - previous) / np.linalg.norm(tip - previous)
    side = np.cross(direction, [0, 0, 1])
    side /= np.linalg.norm(side)
    head = [tip - 7*direction + 3*side, tip, tip - 7*direction - 3*side]
    return [p.tolist() for p in points], [p.tolist() for p in head]


def scene(visible, selected, schema=None):
    """Build pickable node, path and arrowhead layers in Cartesian 3D space."""
    pos = layout()
    active = set(arrows(schema.generators)) if schema else None
    active_nodes = {a.source for a in active} if active else set(OBJECTS)
    path_nodes, path_edges = set(), set()
    if isinstance(selected, Morphism):
        current = selected.source
        for step in selected.steps:
            part = morphism(current, step)
            path_edges.add(part)
            path_nodes.update((current, part.target))
            current = part.target
    nodes = []
    for obj in sorted(OBJECTS):
        emphasized = obj == selected or obj in path_nodes
        name = " ".join(re.findall(r"[A-Z]+(?=[A-Z][a-z]|\d|$)|[A-Z]?[a-z]+|\d+", obj))
        nodes.append(dict(token=obj, label=obj, title=name, position=pos[obj].tolist(),
                          color=PALETTE[group(obj)] + [255 if obj in active_nodes else 60],
                          ink=[25, 45, 59, 255 if obj in active_nodes or emphasized else 95],
                          radius=8 if emphasized else 6,
                          ring=[13, 61, 68, 255] if emphasized else [255, 255, 255, 235]))
    bundles = defaultdict(list)
    for a in visible:
        bundles[a.source, a.target].append(a)
    edges = []
    for (source, target), bundle in bundles.items():
        for i, a in enumerate(bundle):
            strong = a == selected or a in path_edges
            relevant = active is None or a in active
            color = [0, 111, 101, 255] if strong else [86, 124, 141, 150 if relevant else 28]
            path, head = curve(pos[source], pos[target], 17*(i - (len(bundle)-1)/2))
            for vertices in (path, head):
                edges.append(dict(token=key(a), label=label(a), path=vertices,
                                  color=color, width=3.5 if strong else (2.1 if relevant else 1)))

    pick = dict(pickable=True, auto_highlight=True,
                highlight_color=[252, 157, 56, 240])
    layers = [
        pdk.Layer("PathLayer", edges, id="arrows", get_path="path", get_color="color",
                  get_width="width", width_units="'pixels'", **pick),
        pdk.Layer("ScatterplotLayer", nodes, id="objects", get_position="position",
                  get_radius="radius", radius_units="'pixels'", get_fill_color="color",
                  get_line_color="ring", line_width_units="'pixels'", get_line_width=2,
                  stroked=True, billboard=True, **pick),
        pdk.Layer("TextLayer", nodes, id="labels", get_position="position", get_text="title",
                  get_color="ink", get_size=12, get_pixel_offset=[0, 15], billboard=True,
                  background=True, get_background_color=[248, 251, 252, 220],
                  background_padding=[2, 1], font_family="'Arial'", **pick),
    ]
    return pdk.Deck(layers=layers, map_provider=None, map_style=None,
                    views=[pdk.View(type="OrbitView", controller=True, orbit_axis="Y",
                                    clear=True, clear_color=[.972, .984, .988, 1])],
                    initial_view_state=pdk.ViewState(target=[0, 0, 0], rotation_x=4,
                                                     rotation_orbit=4, zoom=0, min_zoom=-2, max_zoom=4),
                    tooltip={"text": "{label}"})
