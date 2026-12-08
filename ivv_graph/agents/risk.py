"""Estimate historical three-factor exposures for the covered IVV holdings."""

from dataclasses import dataclass
from datetime import date
from decimal import Decimal

import numpy as np

from ..load_data import SourceRow
from ..projections import Projection
from ..queries import Holding, risk_history, risk_holdings


@dataclass(frozen=True)
class FactorBetas:
    """Coefficients of the market excess return, size (SMB) and value (HML)."""

    market: float
    size: float
    value: float


@dataclass(frozen=True)
class StockRisk:
    holding: Holding
    alpha_daily: float
    betas: FactorBetas
    contribution: FactorBetas
    sources: frozenset[SourceRow]


@dataclass(frozen=True)
class RiskReport:
    fund_ticker: str
    as_of: date
    filed_on: date
    known_on: date | None
    start: date
    end: date
    observation_dates: tuple[date, ...]
    positions: tuple[StockRisk, ...]
    covered_fund_weight: Decimal
    covered_contribution: FactorBetas
    treasury_date: date | None
    treasury_yield_pct: Decimal | None


def run_risk(view: Projection, fund_ticker: str, as_of: date, start: date, end: date,
             *, known_on: date | None = None) -> RiskReport:
    """Fit stock excess returns on the three daily factors with an intercept.

    Estimates use dates shared by all covered stocks. Contributions use the
    whole-fund weights at the snapshot date. The last observed Treasury yield
    supplies dated context. The optional known_on checks holdings disclosure;
    the archive supplies a single historical vintage of returns and factors.
    """
    if not start <= end <= as_of:
        raise ValueError("The risk window must satisfy start <= end <= as_of")
    holdings = risk_holdings(view, fund_ticker, as_of, known_on=known_on)
    if not holdings:
        raise ValueError("No covered holdings available for the requested fund and dates")

    histories = [
        {row.date: row for row in risk_history(view, holding.ticker, start, end)}
        for holding in holdings
    ]
    common_dates = set(histories[0])
    for history in histories[1:]:
        common_dates.intersection_update(history)
    dates = tuple(sorted(common_dates))
    if len(dates) < 4:
        raise ValueError("At least four common dates are required for an intercept and three factors")

    # risk_history joins every stock to the same dated factor and Treasury records.
    common_rows = [histories[0][day] for day in dates]
    design = np.array([
        [1.0, row.market_excess_return, row.size_return, row.value_return]
        for row in common_rows
    ], dtype=float)
    excess_returns = np.array([
        [history[day].excess_return for history in histories] for day in dates
    ], dtype=float)
    if not np.isfinite(design).all() or not np.isfinite(excess_returns).all():
        raise ValueError("Risk observations must contain finite returns")
    coefficients, _, rank, _ = np.linalg.lstsq(design, excess_returns, rcond=None)
    if rank != 4:
        raise ValueError("The intercept and three factor columns must have full rank")

    positions = []
    for holding, history, column in zip(holdings, histories, coefficients.T):
        alpha, market, size, value = map(float, column)
        weight = float(holding.fund_weight)
        positions.append(StockRisk(
            holding=holding,
            alpha_daily=alpha,
            betas=FactorBetas(market, size, value),
            contribution=FactorBetas(weight * market, weight * size, weight * value),
            sources=holding.sources.union(*(history[day].sources for day in dates)),
        ))

    treasury = next((row for row in reversed(common_rows) if row.treasury_yield_pct is not None), None)
    return RiskReport(
        fund_ticker=fund_ticker, as_of=as_of, filed_on=holdings[0].filed_on, known_on=known_on,
        start=start, end=end, observation_dates=dates, positions=tuple(positions),
        covered_fund_weight=sum((holding.fund_weight for holding in holdings), Decimal(0)),
        covered_contribution=FactorBetas(
            sum(position.contribution.market for position in positions),
            sum(position.contribution.size for position in positions),
            sum(position.contribution.value for position in positions),
        ),
        treasury_date=treasury.date if treasury else None,
        treasury_yield_pct=treasury.treasury_yield_pct if treasury else None,
    )
