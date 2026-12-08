"""Local and hosted Streamlit entry point for the IVV investment graph."""

import csv
import os
from collections import defaultdict
from decimal import Decimal
from io import TextIOWrapper
from itertools import islice
from math import ceil
from xml.etree import ElementTree
from zipfile import ZipFile

import altair as alt
import pandas as pd
import streamlit as st

from ivv_graph import explorer, local_model
from ivv_graph.agents.risk import run_risk
from ivv_graph.agents.trading import run_trading
from ivv_graph.explain import PROVIDERS, ExplanationUnavailable, explain
from ivv_graph.graph import build_graph
from ivv_graph.load_data import DEFAULT_ARCHIVE
from ivv_graph.projections import RISK, TRADING, ViewSchema, project
from ivv_graph.queries import risk_holdings
from ivv_graph.schema.data_functor import load_data_functor
from ivv_graph.schema.ontology import OBJECTS, Morphism


@st.cache_resource(max_entries=1, hash_funcs={ViewSchema: id})
def resources(risk_schema, trading_schema):
    """Rebuild views if Streamlit reloads the Python schema definitions."""
    data = load_data_functor()
    graph = build_graph(data)
    return data, project(graph, risk_schema), project(graph, trading_schema)


@st.cache_resource(validate=lambda server: server[0].poll() is None)
def local_server():
    return local_model.start()


def setting(name):
    value = os.getenv(name)
    if value:
        return value
    try:
        return st.secrets.get(name, "")
    except FileNotFoundError:
        return ""


def model_settings():
    installed = local_model.ENGINE.is_file() and local_model.WEIGHTS.is_file()
    providers = (["Local Qwen"] if installed else []) + list(PROVIDERS)
    configured_base = setting("IVV_LLM_BASE_URL")
    local_review = st.get_option("server.address") in ("localhost", "127.0.0.1", "::1")
    if local_review or configured_base:
        providers.append("Custom endpoint")
    with st.popover("Model settings", icon=":material/tune:"):
        provider = st.selectbox("Explanation provider", providers, key="provider")
        if provider == "Local Qwen":
            st.caption("Qwen2.5 0.5B Instruct runs on this computer. No API key is needed.")
            return provider, "", local_model.MODEL, ""
        if provider == "Custom endpoint":
            base = configured_base
            if local_review:
                base = st.text_input("Chat Completions base URL", value=base or "http://127.0.0.1:11434/v1")
            else:
                st.caption(f"API base URL · {base}")
            default_model = ""
        else:
            base, default_model = PROVIDERS[provider]
        model = st.text_input("Model ID", value=default_model, key=f"model_{provider}")
        secret = st.text_input("Your API key", type="password", key=f"api_{provider}_{base}",
                               help="Held in this browser session on the app server. Clear the field to remove it.")
        if not secret and provider == "Groq" and model == default_model:
            secret = setting("GROQ_API_KEY")
        st.caption("Generating an explanation sends this report to the selected endpoint. Your provider’s plan applies.")
        return provider, base, model, secret


def explanation(report, config, signature, *, factor="market"):
    provider, base, model, secret = config
    st.subheader("Explain this result")
    st.caption(f"Selected model · {model or 'Choose a model in Model settings'}")
    cache_key = type(report).__name__ + "_explanation"
    identity = (signature, provider, base, model, factor)
    if st.button("Generate explanation", key="generate_" + cache_key, icon=":material/auto_awesome:"):
        st.session_state.pop(cache_key, None)
        try:
            if provider in PROVIDERS and not secret:
                raise ExplanationUnavailable(f"Enter your {provider} key in Model settings.")
            with st.spinner("Generating a report explanation…"):
                if provider == "Local Qwen":
                    _, base = local_server()
                answer = explain(report, base_url=base, model=model, api_key=secret,
                                 local_grammar=provider == "Local Qwen", factor=factor)
            st.session_state[cache_key] = (identity, answer)
        except (ExplanationUnavailable, RuntimeError, OSError) as exc:
            st.warning(str(exc))
    cached = st.session_state.get(cache_key)
    if cached and cached[0] == identity:
        st.caption(f"Findings selected by {model} · figures supplied by the agent")
        st.text(cached[1])


@st.cache_data(max_entries=128)
def source_row(member, number):
    with ZipFile(DEFAULT_ARCHIVE) as archive, archive.open(member) as stream:
        if member.endswith(".xml"):
            record = ElementTree.parse(stream).findall(".//{*}invstOrSec")[number - 1]
            return ElementTree.tostring(record, encoding="unicode")
        with TextIOWrapper(stream, encoding="utf-8-sig", newline="") as text:
            reader = csv.reader(text)
            header = next(reader)
            if number == 0:
                return {"Header": ", ".join(header)}
            return dict(zip(header, next(islice(reader, number - 1, None))))


def source_panel(refs, data, prefix):
    by_file = defaultdict(list)
    for path, number in sorted(refs):
        by_file[path].append(number)
    with st.expander(f"Source records · {len(refs):,}", icon=":material/source:"):
        if not by_file:
            st.caption("No source records for this selection.")
            return
        member = st.selectbox("Archive file", list(by_file), key=prefix + "_file")
        number = st.selectbox("Source row", by_file[member], key=prefix + "_row",
                              format_func=lambda n: "Header" if n == 0 else str(n))
        st.caption("CSV row numbers start at the first data row after the header.")
        record = source_row(member, number)
        if isinstance(record, str):
            st.code(record, language="xml")
        else:
            st.dataframe([{"Field": k, "Value": v} for k, v in record.items()],
                         hide_index=True, width="stretch")
        metadata = data.manifest.get(member)
        if metadata:
            st.link_button("Open original source", metadata["source_url"])
            st.caption(f"Retrieved · {metadata['retrieved_utc']}")


def pick_graph():
    layers = st.session_state["ontology_scene"]["selection"]["objects"]
    for picks in layers.values():
        if picks:
            st.session_state["focus"] = picks[0]["token"]
            return


def pick_list():
    st.session_state["focus"] = st.session_state["schema_picker"]


def ontology_screen(data):
    chart, panel = st.columns([1.85, 1], gap="medium")
    with chart:
        st.subheader("Ontology explorer")
        st.caption("Drag to rotate, scroll to zoom, and click an object or arrow to inspect its data.")
        a, b = st.columns([1.25, 1])
        highlight = a.segmented_control("Highlight projection", ["All", "Risk", "Trading"], default="All")
        extra = b.multiselect("Additional arrows", ["Identities", "Composites"], placeholder="Generators only")
        visible = [arrow for arrow in explorer.arrows() if len(arrow.steps) == 1
                   or (not arrow.steps and "Identities" in extra)
                   or (len(arrow.steps) > 1 and "Composites" in extra)]
        items = {obj: obj for obj in sorted(OBJECTS)}
        items.update({explorer.key(arrow): arrow for arrow in visible})
        token = st.session_state.get("focus", "CoveredEquity")
        if token not in items:
            token = token.split(".")[0]
        selected = items[token]
        schema = {"Risk": RISK, "Trading": TRADING}.get(highlight)
        st.pydeck_chart(explorer.scene(visible, selected, schema), key="ontology_scene",
                        height=485, on_select=pick_graph, selection_mode="single-object")
        st.caption(f"{len(OBJECTS)} objects · {len(visible)} visible arrows. "
                   "The projection highlight marks the schema used by that agent.")
        st.caption("🟢 Instruments　 🔵 Portfolio　 🟣 Observations　 🟠 Risk factors　 🟪 Macro indicators　 ⚪ Values")
    with panel:
        with st.container(border=True):
            st.subheader("Data inspector")
            if st.session_state.get("schema_picker") != token:
                st.session_state["schema_picker"] = token
            st.selectbox("Object or arrow", list(items), format_func=lambda k: explorer.label(items[k]),
                         key="schema_picker", on_change=pick_list)
            if isinstance(selected, Morphism):
                path = " › ".join(selected.steps) or "identity"
                st.write(f"**{selected.source} → {selected.target}**")
                st.caption(f"D({path}) maps every input below to its output.")
            else:
                st.write(f"**D({selected})**")
                st.caption(explorer.group(selected))
            search = st.text_input("Filter data", key=f"filter_{token}", placeholder="Find a value…")
            rows = explorer.inspection(data, selected, search)
            if not rows:
                st.info("No matching records.")
                return
            page_size = 25
            pages = ceil(len(rows)/page_size)
            page = 1
            if pages > 1:
                page = st.number_input("Page", min_value=1, max_value=pages,
                                       step=1, key=f"page_{token}_{search}")
            offset = (page - 1) * page_size
            batch = rows[offset:offset+page_size]
            st.caption(f"{offset+1:,}–{offset+len(batch):,} of {len(rows):,} · select a row for its source")
            event = st.dataframe([r for _, r in batch], hide_index=True, width="stretch",
                                 height=min(325, len(batch)*35+38), on_select="rerun",
                                 selection_mode="single-row", key=f"data_{token}_{search}_{page}")
            index = event.selection.rows[0] if event.selection.rows else 0
            value = batch[index][0]
            st.caption(f"Evidence for {explorer.display(value)}")
            source_panel(explorer.evidence(data, selected, value), data, "inspect_" + token)


def risk_screen(data, view, fund, snapshot, filed, config):
    st.subheader("Risk exposure")
    st.caption("Estimate market, size and value sensitivities on shared trading days using the year-end holdings.")
    observed = [value[1] for value in data.objects["StockReturnObservation"]]
    first, last = min(observed), max(observed)
    window = st.session_state.get("risk_window", (first, last))
    with st.form("risk_request", border=False):
        a, b, submit = st.columns([1, 1, 1], vertical_alignment="bottom")
        start = a.date_input("Start date", window[0], min_value=first, max_value=last)
        end = b.date_input("End date", window[1], min_value=first, max_value=last)
        if submit.form_submit_button("Analyze risk", type="primary"):
            window = st.session_state["risk_window"] = (start, end)
    try:
        report = run_risk(view, fund, snapshot, *window, known_on=filed)
    except ValueError as exc:
        st.warning(str(exc))
        return
    factor = st.segmented_control("Factor", ["Market", "Size", "Value"], default="Market", key="factor") or "Market"
    field = factor.lower()
    metrics = st.columns(3)
    metrics[0].metric(f"Covered {field} contribution", f"{getattr(report.covered_contribution, field):+.4f}")
    metrics[1].metric("Shared trading days", len(report.observation_dates))
    metrics[2].metric("US 10-year Treasury yield", f"{report.treasury_yield_pct:.2f}%" if report.treasury_date else "Unavailable")
    if report.treasury_date:
        metrics[2].caption(f"Last observed · {report.treasury_date:%d %b %Y}")
    rows = [{"Ticker": p.holding.ticker, "IVV weight (%)": float(p.holding.fund_weight*100),
             "Factor beta": getattr(p.betas, field), "Contribution": getattr(p.contribution, field)}
            for p in report.positions]
    frame = pd.DataFrame(rows)
    bars = alt.Chart(frame).mark_bar(cornerRadiusEnd=3, height=20, color="#187769").encode(
        x=alt.X("Contribution:Q", title=f"Contribution to IVV’s {field} beta"),
        y=alt.Y("Ticker:N", title=None, sort="-x"), tooltip=["Ticker", alt.Tooltip("Contribution:Q", format=".5f")])
    st.altair_chart(bars.properties(height=130), width="stretch")
    st.dataframe(frame, hide_index=True, width="stretch")
    st.caption(f"Each contribution equals the stock’s full-fund weight × its estimated beta. "
               f"The three holdings represent {report.covered_fund_weight:.2%} of IVV.")
    explanation(report, config, (fund, snapshot, *window), factor=field)
    source_panel(frozenset().union(*(p.sources for p in report.positions)), data, "risk")


def trading_screen(data, view, fund, snapshot, filed, config):
    st.subheader("Trading simulation")
    st.caption("Split a hypothetical budget among the covered holdings at the snapshot’s USD reference prices.")
    budget = st.session_state.get("budget", Decimal("10000"))
    with st.form("trade_request", border=False):
        a, b = st.columns([1, 2], vertical_alignment="bottom")
        amount = a.number_input("Budget (USD)", min_value=0., value=float(budget), step=100., format="%.2f")
        if b.form_submit_button("Simulate allocation", type="primary"):
            budget = st.session_state["budget"] = Decimal(str(amount))
    report = run_trading(view, fund, snapshot, budget, known_on=filed)
    for col, (name, value) in zip(st.columns(3), (
            ("Budget", report.budget_usd), ("Invested", report.invested_usd), ("Remaining cash", report.cash_usd))):
        col.metric(name, f"${value:,.2f}")
    st.dataframe([{"Ticker": a.ticker, "IVV weight (%)": float(a.fund_weight*100),
                   "Basket weight (%)": float(a.basket_weight*100), "Target (USD)": f"{a.target_usd:,.2f}",
                   "Price (USD)": f"{a.reference_price_usd:,.2f}", "Whole shares": a.shares,
                   "Cost (USD)": f"{a.cost_usd:,.2f}"} for a in report.allocations],
                 hide_index=True, width="stretch")
    st.caption("Basket weights sum to 100%. Each allocation buys whole shares with zero fees and retains the balance in cash.")
    explanation(report, config, (fund, snapshot, budget))
    source_panel(report.sources, data, "trading")


def main():
    st.set_page_config(page_title="IVV Investment Graph", page_icon=":material/hub:", layout="wide")
    data, risk, trading = resources(RISK, TRADING)
    snapshot_id, = data.objects["HoldingsSnapshot"]
    snapshot = data.generators["HoldingsSnapshot", "asOf"][snapshot_id]
    filed = data.generators["HoldingsSnapshot", "filedOn"][snapshot_id]
    fund_id = data.generators["HoldingsSnapshot", "fund"][snapshot_id]
    fund = data.generators["Fund", "ticker"][fund_id]
    holdings = risk_holdings(risk, fund, snapshot)
    title, settings = st.columns([4, 1], vertical_alignment="center")
    with title:
        st.title(f"{fund} investment graph")
        st.caption(f"Holdings at {snapshot:%d %b %Y} · filed {filed:%d %b %Y} · "
                   f"{len(data.objects['Position'])} positions · "
                   f"{len(holdings)} covered stocks ({sum(h.fund_weight for h in holdings):.2%} of IVV)")
    with settings:
        config = model_settings()
    ontology, risk_tab, trading_tab = st.tabs(["Ontology", "Risk", "Trading"], key="workspace", on_change="rerun")
    if ontology.open:
        with ontology:
            ontology_screen(data)
    if risk_tab.open:
        with risk_tab:
            risk_screen(data, risk, fund, snapshot, filed, config)
    if trading_tab.open:
        with trading_tab:
            trading_screen(data, trading, fund, snapshot, filed, config)


if __name__ == "__main__":
    main()
