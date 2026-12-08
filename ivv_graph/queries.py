"""Named, read-only queries over the IVV risk and trading projections."""

from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from .load_data import SourceRow
from .projections import RISK, TRADING, Projection


@dataclass(frozen=True)
class Holding:
    fund_ticker: str
    as_of: date
    filed_on: date
    ticker: str
    isin: str
    issuer: str
    fund_weight: Decimal
    sources: frozenset[SourceRow]


@dataclass(frozen=True)
class BasketHolding(Holding):
    reference_price_usd: Decimal
    basket_weight: Decimal


@dataclass(frozen=True)
class RiskDay:
    ticker: str
    date: date
    total_return: Decimal
    excess_return: Decimal
    risk_free_return: Decimal
    market_excess_return: Decimal
    size_return: Decimal
    value_return: Decimal
    treasury_yield_pct: Decimal | None
    sources: frozenset[SourceRow]


def _holdings(view, fund_ticker, as_of, known_on):
    """Select covered positions by exact fund and reporting date."""
    for _, covered in view.records("CoveredPosition"):
        position = view.nodes[covered.links["include"]]
        snapshot = view.nodes[position.links["snapshot"]]
        fund = view.nodes[snapshot.links["fund"]]
        filed_on = snapshot.properties["filedOn"]
        if fund.properties["ticker"] != fund_ticker or snapshot.properties["asOf"] != as_of:
            continue
        if known_on is not None and filed_on > known_on:
            continue
        equity_key = covered.links["stock"]
        equity = view.nodes[equity_key]
        common_equity = view.nodes[equity.links["CommonEquity"]]
        issuer = view.nodes[common_equity.links["issuer"]]
        holding = Holding(
            fund_ticker=fund_ticker, as_of=as_of, filed_on=filed_on,
            ticker=equity.properties["ticker"], isin=equity_key[1],
            issuer=issuer.properties["reportedName"], fund_weight=position.properties["weightFraction"],
            sources=(covered.sources | position.sources | snapshot.sources | fund.sources
                     | equity.sources | common_equity.sources | issuer.sources),
        )
        yield holding, covered


def risk_holdings(view: Projection, fund_ticker: str, as_of: date, *,
                  known_on: date | None = None) -> tuple[Holding, ...]:
    """Whole-fund weight fractions. Optionally require publication by known_on."""
    if view.schema != RISK:
        raise ValueError("risk_holdings requires the risk projection")
    rows = (holding for holding, _ in _holdings(view, fund_ticker, as_of, known_on))
    return tuple(sorted(rows, key=lambda row: row.ticker))


def trading_basket(view: Projection, fund_ticker: str, as_of: date, *,
                   known_on: date | None = None) -> tuple[BasketHolding, ...]:
    """Reference prices and weights normalized within the covered basket."""
    if view.schema != TRADING:
        raise ValueError("trading_basket requires the trading projection")
    selected = list(_holdings(view, fund_ticker, as_of, known_on))
    if not selected:
        return ()
    total = sum(holding.fund_weight for holding, _ in selected)
    if total <= 0:
        raise ValueError("The covered basket must have positive total weight")
    rows = (
        BasketHolding(**vars(holding), reference_price_usd=covered.properties["referencePriceUSD"],
                      basket_weight=holding.fund_weight / total)
        for holding, covered in selected
    )
    return tuple(sorted(rows, key=lambda row: row.ticker))


def risk_history(view: Projection, ticker: str, start: date, end: date) -> tuple[RiskDay, ...]:
    """Join stock, RF and three factor returns by date; DGS10 is optional (annual %)."""
    if view.schema != RISK:
        raise ValueError("risk_history requires the risk projection")
    if start > end:
        raise ValueError("Start date must be on or before end date")

    returns = {}
    for _, observation in view.records("StockReturnObservation"):
        price = view.nodes[observation.links["price"]]
        day = price.properties["date"]
        equity = view.nodes[price.links["stock"]]
        if start <= day <= end and equity.properties["ticker"] == ticker:
            rf = view.nodes[observation.links["riskFree"]]
            returns[day] = observation, price, equity, rf

    factors = {}
    for _, factor in view.records("FactorObservation"):
        day = factor.properties["date"]
        if day in returns:
            factors[day, factor.links["factor"][1]] = factor
    yields = {
        node.properties["date"]: node for _, node in view.records("YieldObservation")
        if node.properties["date"] in returns and node.links["indicator"][1] == "DGS10"
    }

    rows = []
    for day in sorted(returns):
        observation, price, equity, rf = returns[day]
        try:
            market, size, value = (factors[day, name] for name in ("Mkt-RF", "SMB", "HML"))
        except KeyError as exc:
            raise ValueError(f"Missing required factor for {ticker}: {exc.args[0]}") from exc
        treasury = yields.get(day)
        sources = (observation.sources | price.sources | equity.sources | rf.sources
                   | market.sources | size.sources | value.sources)
        rows.append(RiskDay(
            ticker=ticker, date=day, total_return=observation.properties["totalReturn"],
            excess_return=observation.properties["excessReturn"], risk_free_return=rf.properties["dailyReturn"],
            market_excess_return=market.properties["dailyReturn"], size_return=size.properties["dailyReturn"],
            value_return=value.properties["dailyReturn"],
            treasury_yield_pct=treasury.properties["annualYieldPercent"] if treasury else None,
            sources=sources | treasury.sources if treasury else sources,
        ))
    return tuple(rows)
