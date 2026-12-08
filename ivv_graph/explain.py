"""Ground an optional open-model explanation in a single completed agent report."""

import json
from collections import defaultdict
from urllib.parse import urlsplit

import requests

from .agents.risk import RiskReport
from .agents.trading import TradingReport


MODEL = "openai/gpt-oss-20b"
PROVIDERS = {"Groq": ("https://api.groq.com/openai/v1", MODEL),
             "OpenRouter": ("https://openrouter.ai/api/v1", "openrouter/free")}


class ExplanationUnavailable(Exception):
    """A provider failure the interface can present alongside the original report."""


def report_facts(report):
    facts = {"fund": report.fund_ticker, "snapshot": report.as_of.isoformat(),
             "filing_date": report.filed_on.isoformat()}
    if isinstance(report, RiskReport):
        refs = {ref for position in report.positions for ref in position.sources}
        facts.update(
            analysis="Retrospective three-factor regression of daily stock excess returns",
            first_observation=str(report.observation_dates[0]),
            last_observation=str(report.observation_dates[-1]),
            shared_trading_days=len(report.observation_dates),
            covered_fund_percent=f"{report.covered_fund_weight * 100:.2f}",
            covered_factor_contribution=vars(report.covered_contribution),
            treasury_yield_percent=report.treasury_yield_pct, treasury_date=report.treasury_date,
            holdings=[dict(ticker=p.holding.ticker, fund_weight_percent=f"{p.holding.fund_weight*100:.2f}",
                           betas=vars(p.betas), weighted_contributions=vars(p.contribution))
                      for p in report.positions],
        )
    elif isinstance(report, TradingReport):
        refs = report.sources
        facts.update(
            analysis="Hypothetical whole-share allocation at snapshot prices, with zero fees",
            budget_usd=report.budget_usd, invested_usd=report.invested_usd, cash_usd=report.cash_usd,
            holdings=[dict(ticker=a.ticker, fund_weight_percent=f"{a.fund_weight*100:.2f}",
                           basket_weight_percent=f"{a.basket_weight*100:.2f}",
                           shares=a.shares, price_usd=a.reference_price_usd, cost_usd=a.cost_usd)
                      for a in report.allocations],
        )
    else:
        raise TypeError("Expected a risk or trading report")
    by_file = defaultdict(list)
    for path, number in sorted(refs):
        by_file[path].append(number)
    facts["source_files"] = {path: {"row_count": len(rows), "example_row": rows[0]}
                             for path, rows in by_file.items()}
    return facts


def endpoint(base_url):
    base = base_url.strip().rstrip("/")
    try:
        parts = urlsplit(base)
        parts.port  # Reject a malformed port before making a request.
    except ValueError as exc:
        raise ExplanationUnavailable("Enter a valid API base URL and port.") from exc
    loopback = parts.hostname in ("127.0.0.1", "localhost", "::1")
    if not parts.hostname or parts.username or parts.password or parts.query or parts.fragment:
        raise ExplanationUnavailable("Enter an API base URL without credentials, a query or a fragment.")
    if parts.scheme != "https" and not (parts.scheme == "http" and loopback):
        raise ExplanationUnavailable("Use HTTPS for a remote provider or HTTP on localhost.")
    return base + "/chat/completions"


def findings(report, factor="market"):
    """Provide verified alternatives for each holding, in report order."""
    stocks = {}
    if isinstance(report, TradingReport):
        lead = (f"At the {report.as_of:%d %b %Y} reference prices, a ${report.budget_usd:,.2f} budget "
                f"invests ${report.invested_usd:,.2f} and leaves ${report.cash_usd:,.2f} in cash.")
        for allocation in report.allocations:
            name = f"{allocation.ticker} ({allocation.issuer})"
            quantity = f"{allocation.shares:,} {'share' if allocation.shares == 1 else 'shares'}"
            stocks[allocation.ticker] = {
                "price": (f"{name} has a {allocation.basket_weight:.2%} basket target. At "
                          f"${allocation.reference_price_usd:,.2f} per share, buying {quantity} "
                          f"costs ${allocation.cost_usd:,.2f}."),
                "allocation": (f"{name} accounts for {allocation.fund_weight:.2%} of IVV and "
                               f"{allocation.basket_weight:.2%} of the covered basket. Its allocation buys "
                               f"{quantity} for ${allocation.cost_usd:,.2f}."),
            }
        return lead, stocks
    if isinstance(report, RiskReport):
        if factor not in ("market", "size", "value"):
            raise ExplanationUnavailable("Choose the market, size or value factor.")
        total = getattr(report.covered_contribution, factor)
        lead = (f"The covered stocks represent {report.covered_fund_weight:.2%} of {report.fund_ticker} at "
                f"{report.as_of:%d %b %Y}. Their combined contribution to its {factor} beta is "
                f"{total:+.4f} over {len(report.observation_dates)} shared trading days.")
        for position in report.positions:
            holding = position.holding
            name = f"{holding.ticker} ({holding.issuer})"
            beta = getattr(position.betas, factor)
            contribution = getattr(position.contribution, factor)
            stocks[holding.ticker] = {
                "sensitivity": (f"{name} has a {factor} beta of {beta:+.4f}. At its "
                                f"{holding.fund_weight:.2%} fund weight, it contributes {contribution:+.4f} "
                                f"to IVV’s {factor} beta."),
                "weight": (f"{name} represents {holding.fund_weight:.2%} of IVV. Multiplying that weight "
                           f"by its {factor} beta of {beta:+.4f} gives a contribution of {contribution:+.4f}."),
            }
        return lead, stocks
    raise TypeError("Expected a risk or trading report")


def explain(report, *, base_url, model, api_key="", local_grammar=False, factor="market"):
    """Make one Chat Completions request, with no redirects or automatic paid fallback."""
    url = endpoint(base_url)
    if not model.strip():
        raise ExplanationUnavailable("Enter the model ID from your provider.")
    lead, choices = findings(report, factor)
    instructions = ("Choose one finding for every stock to explain this report to a first-time reader. "
                    "Reply only with a JSON object mapping every ticker in 'findings' to one of the "
                    "finding IDs listed for that ticker. Include each ticker exactly once.")
    context = {"main_result": lead, "findings": choices, "evidence": report_facts(report)}
    if isinstance(report, RiskReport):
        context["selected_factor"] = factor
    payload = {"model": model.strip(), "messages": [
        {"role": "system", "content": instructions},
        {"role": "user", "content": json.dumps(context, default=str, allow_nan=False)},
    ], "temperature": 0.1, "max_tokens": 120}
    if local_grammar:
        # Grammar literals must match JSON strings, including their quotation marks.
        fields = []
        for ticker, options in choices.items():
            literal = json.dumps(json.dumps(ticker))
            alternatives = " | ".join(json.dumps(json.dumps(k)) for k in options)
            fields.append(f'{literal} ws ":" ws ({alternatives})')
        body = ' ws "," ws '.join(fields)
        payload["grammar"] = f'root ::= "{{" ws {body} ws "}}"\nws ::= [ ]*'
    if model == MODEL and base_url == PROVIDERS["Groq"][0]:
        payload.update(reasoning_effort="low", max_tokens=900)
    headers = {"Authorization": f"Bearer {api_key.strip()}"} if api_key.strip() else {}
    try:
        response = requests.post(url, json=payload, headers=headers, timeout=(5, 90), allow_redirects=False)
    except requests.RequestException as exc:
        raise ExplanationUnavailable("The model could not be reached. Check the connection and try again.") from exc
    status = response.status_code
    if status == 429:
        raise ExplanationUnavailable("The provider’s usage limit was reached. Try again later.")
    if status in (401, 403):
        raise ExplanationUnavailable("The provider declined the key. Check its permissions in Model settings.")
    if not 200 <= status < 300:
        raise ExplanationUnavailable(f"The provider could not complete the request (HTTP {status}). Check the model ID and endpoint.")
    try:
        answer = response.json()["choices"][0]["message"]["content"]
    except (ValueError, KeyError, TypeError, IndexError) as exc:
        raise ExplanationUnavailable("The provider returned an unreadable answer. You can try again.") from exc
    if not isinstance(answer, str) or not answer.strip():
        raise ExplanationUnavailable("The model returned an empty explanation. You can try again.")
    try:
        # Some compatible models wrap JSON in a Markdown fence.
        clean = answer.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        picked = json.loads(clean)
        if not isinstance(picked, dict) or picked.keys() != choices.keys():
            raise ValueError("Expected one finding per stock")
        if any(finding not in choices[ticker] for ticker, finding in picked.items()):
            raise ValueError("Invalid finding IDs")
    except (ValueError, TypeError) as exc:
        raise ExplanationUnavailable("The model did not select valid report findings. Try again or choose another model.") from exc
    paragraphs = [lead] + [options[picked[ticker]] for ticker, options in choices.items()]
    return "\n\n".join(paragraphs)
