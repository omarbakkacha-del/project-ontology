"""The three IVV taxonomies, with inclusions directed from subtype to supertype."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Taxonomy:
    inclusions: tuple[tuple[str, str], ...]

    @property
    def objects(self) -> frozenset[str]:
        """Every class appearing in this hierarchy."""
        return frozenset(name for edge in self.inclusions for name in edge)

    @property
    def morphisms(self) -> frozenset[tuple[str, str]]:
        """All inclusions, including identities and composites."""
        arrows = {(name, name) for name in self.objects}
        frontier = set(self.inclusions)
        while frontier:
            arrows.update(frontier)
            frontier = {
                (source, target)
                for source, middle in frontier
                for subtype, target in self.inclusions
                if middle == subtype
            } - arrows
        return frozenset(arrows)


TAXONOMIES = {
    "Securities and instruments": Taxonomy((
        ("CoveredEquity", "CommonEquity"),
        ("CommonEquity", "EquitySecurity"),
        ("EquitySecurity", "Security"),
        ("ShortTermFundShare", "Security"),
        ("Security", "FinancialInstrument"),
        ("EquityIndexFuture", "Derivative"),
        ("Derivative", "FinancialInstrument"),
    )),
    "Risk factors": Taxonomy((
        ("MarketExcessFactor", "EquityRiskFactor"),
        ("SizeFactor", "EquityRiskFactor"),
        ("ValueFactor", "EquityRiskFactor"),
        ("EquityRiskFactor", "RiskFactor"),
    )),
    "Macro indicators": Taxonomy((
        ("US10YearTreasuryYield", "InterestRateIndicator"),
        ("InterestRateIndicator", "MacroIndicatorKind"),
    )),
}
