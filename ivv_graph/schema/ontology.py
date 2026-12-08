"""The IVV ontology as a category presented by generators and path equations."""

from dataclasses import dataclass

from .taxonomies import TAXONOMIES


OBJECTS = frozenset(
    obj for taxonomy in TAXONOMIES.values() for obj in taxonomy.objects
).union({
    "Fund", "Company", "HoldingsSnapshot", "Position", "CoveredPosition",
    "PriceObservation", "StockReturnObservation", "FactorObservation",
    "RiskFreeObservation", "YieldObservation", "Date", "Number", "Text",
})

# (source, arrow name) -> target. Each taxonomy inclusion is named by its target.
GENERATORS = {
    (subtype, supertype): supertype
    for taxonomy in TAXONOMIES.values()
    for subtype, supertype in taxonomy.inclusions
}
GENERATORS.update({
    ("Fund", "seriesID"): "Text",
    ("Fund", "ticker"): "Text",
    ("Company", "reportedName"): "Text",
    ("FinancialInstrument", "instrumentKey"): "Text",
    ("CommonEquity", "issuer"): "Company",
    ("CoveredEquity", "ticker"): "Text",
    ("HoldingsSnapshot", "fund"): "Fund",
    ("HoldingsSnapshot", "asOf"): "Date",
    ("HoldingsSnapshot", "filedOn"): "Date",
    ("HoldingsSnapshot", "netAssetsUSD"): "Number",
    ("Position", "snapshot"): "HoldingsSnapshot",
    ("Position", "instrument"): "FinancialInstrument",
    ("Position", "filingRow"): "Number",
    ("Position", "balance"): "Number",
    ("Position", "balanceUnit"): "Text",
    ("Position", "marketValueUSD"): "Number",
    ("Position", "weightFraction"): "Number",
    ("CoveredPosition", "include"): "Position",
    ("CoveredPosition", "stock"): "CoveredEquity",
    ("CoveredPosition", "referencePriceUSD"): "Number",
    ("PriceObservation", "stock"): "CoveredEquity",
    ("PriceObservation", "date"): "Date",
    ("PriceObservation", "openUSD"): "Number",
    ("PriceObservation", "highUSD"): "Number",
    ("PriceObservation", "lowUSD"): "Number",
    ("PriceObservation", "closeUSD"): "Number",
    ("PriceObservation", "adjustedCloseUSD"): "Number",
    ("PriceObservation", "volumeShares"): "Number",
    ("PriceObservation", "dividendUSDPerShare"): "Number",
    ("StockReturnObservation", "price"): "PriceObservation",
    ("StockReturnObservation", "riskFree"): "RiskFreeObservation",
    ("StockReturnObservation", "totalReturn"): "Number",
    ("StockReturnObservation", "excessReturn"): "Number",
    ("FactorObservation", "factor"): "RiskFactor",
    ("FactorObservation", "date"): "Date",
    ("FactorObservation", "dailyReturn"): "Number",
    ("RiskFreeObservation", "date"): "Date",
    ("RiskFreeObservation", "dailyReturn"): "Number",
    ("YieldObservation", "indicator"): "US10YearTreasuryYield",
    ("YieldObservation", "date"): "Date",
    ("YieldObservation", "annualYieldPercent"): "Number",
})

# Steps run left to right. The right side is the chosen representative.
PATH_EQUATIONS = {
    ("CoveredPosition", (
        "stock", "CommonEquity", "EquitySecurity", "Security", "FinancialInstrument",
    )): ("include", "instrument"),
    ("StockReturnObservation", ("riskFree", "date")): ("price", "date"),
}


@dataclass(frozen=True)
class Morphism:
    source: str
    steps: tuple[str, ...]
    target: str

    def then(self, other: "Morphism") -> "Morphism":
        """Compose this morphism with the one that follows it."""
        if self.target != other.source:
            raise ValueError(f"Cannot compose at {self.target} and {other.source}")
        return morphism(self.source, *self.steps, *other.steps)


def morphism(source: str, *steps: str) -> Morphism:
    """Resolve a path. With zero steps, return the identity on the source."""
    if source not in OBJECTS:
        raise ValueError(f"Unknown ontology object: {source}")
    target = source
    path = ()
    for step in steps:
        target = GENERATORS[target, step]
        path += (step,)
        # Neither equation's source has incoming arrows, so rewrites are prefixes.
        path = PATH_EQUATIONS.get((source, path), path)
    return Morphism(source, path, target)
