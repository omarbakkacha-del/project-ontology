"""Simulate whole-share purchases of a covered basket at snapshot prices."""

from dataclasses import dataclass
from datetime import date
from decimal import Decimal, localcontext
from fractions import Fraction

from ..load_data import SourceRow
from ..projections import Projection
from ..queries import BasketHolding, trading_basket


@dataclass(frozen=True)
class Allocation(BasketHolding):
    target_usd: Decimal
    shares: int
    cost_usd: Decimal


@dataclass(frozen=True)
class TradingReport:
    fund_ticker: str
    as_of: date
    filed_on: date
    known_on: date | None
    budget_usd: Decimal
    allocations: tuple[Allocation, ...]
    invested_usd: Decimal
    cash_usd: Decimal

    @property
    def sources(self) -> frozenset[SourceRow]:
        return frozenset(source for row in self.allocations for source in row.sources)


def run_trading(view: Projection, fund_ticker: str, as_of: date,
                budget_usd: Decimal | int, *, known_on: date | None = None) -> TradingReport:
    """Allocate a hypothetical USD budget with zero fees and retain leftover cash.

    The budget is split in proportion to the covered fund weights. Each sleeve
    buys the maximum whole shares its own target permits at the reference price.
    The optional known_on date filters the publication date of the holdings.
    """
    if isinstance(budget_usd, bool) or not isinstance(budget_usd, (Decimal, int)):
        raise TypeError("Pass a USD budget as a Decimal or an integer")
    budget = Decimal(budget_usd)
    if not budget.is_finite() or budget < 0:
        raise ValueError("The USD budget must be finite and nonnegative")

    basket = trading_basket(view, fund_ticker, as_of, known_on=known_on)
    if not basket:
        raise ValueError("No available covered holdings for this fund and snapshot")
    if any(not row.fund_weight.is_finite() or row.fund_weight < 0 for row in basket):
        raise ValueError("The simulation requires finite, nonnegative holding weights")

    # Keep the ratio exact until the whole-share count has been determined.
    # For instance, three equal holdings split USD 3 into exactly USD 1 each.
    total_weight = sum(Fraction(row.fund_weight) for row in basket)
    for row in basket:
        price = row.reference_price_usd
        if not price.is_finite() or price <= 0:
            raise ValueError(f"{row.ticker} must have a finite, positive reference price")

    # Preserve the smallest monetary unit in both the budget and the prices.
    price_unit = min(row.reference_price_usd.as_tuple().exponent for row in basket)
    unit = min(budget.as_tuple().exponent, price_unit)
    with localcontext() as money:
        money.prec = max(money.prec, budget.adjusted() - unit + 1)
        allocations = []
        for row in basket:
            target = Fraction(budget) * Fraction(row.fund_weight) / total_weight
            shares = target // Fraction(row.reference_price_usd)
            allocations.append(Allocation(
                **vars(row), target_usd=Decimal(target.numerator) / Decimal(target.denominator),
                shares=shares, cost_usd=shares * row.reference_price_usd,
            ))
        invested = sum((row.cost_usd for row in allocations), Decimal(0))
        cash = budget - invested

    return TradingReport(
        fund_ticker=fund_ticker, as_of=as_of, filed_on=basket[0].filed_on, known_on=known_on,
        budget_usd=budget, allocations=tuple(allocations),
        invested_usd=invested, cash_usd=cash,
    )
