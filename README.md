# IVV investment graph

We study the iShares Core S&P 500 ETF (IVV) https://www.ishares.com/us/products/239726/ishares-core-s-p-500-etf using its holdings snapshot as of **31 December 2025**, filed on 25 February 2026. The snapshot records all 507 positions. Our analysis focuses on **Apple (AAPL), Microsoft (MSFT), and NVIDIA (NVDA)**. For these three positions we also have daily market data for 250 trading days in 2025.

We use one ontology and three taxonomies to describe the holdings and observations. A data functor populates the knowledge graph from the source files. Each agent queries its own view of the graph. The risk agent estimates factor exposures, and the trading agent simulates purchases for a given budget.

## Ontology and taxonomies

The ontology has 29 objects and 54 generating arrows. The three taxonomies encode subtype inclusions.

- **Securities and instruments** — CoveredEquity, CommonEquity, EquitySecurity, ShortTermFundShare, Security, EquityIndexFuture, Derivative, FinancialInstrument.
- **Risk factors** — MarketExcessFactor, SizeFactor, ValueFactor, EquityRiskFactor, RiskFactor.
- **Macro indicators** — US10YearTreasuryYield, InterestRateIndicator, MacroIndicatorKind.
- **Portfolio, observations, and values** — Fund, Company, HoldingsSnapshot, Position, CoveredPosition, PriceObservation, StockReturnObservation, FactorObservation, RiskFreeObservation, YieldObservation, Date, Number, Text.

## From files to graph

`load_data_functor()` constructs $D\colon\mathcal O\to\mathbf{FinSet}$ from the frozen archive. It maps each object to a finite set and each arrow to a function. For example, $D(\mathrm{instrument})$ maps each of the 507 positions to its instrument. The graph retains the source rows. [Data archive](data/IVV-2025.zip) · [Data functor](ivv_graph/schema/data_functor.py)

| Source | Files in the archive | Data |
|---|---|---|
| SEC Form N-PORT | `ivv_all_positions.csv`, `ivv_selected_positions.csv`, original XML | Holdings, weights, reference prices derived from filed values, futures identifier |
| Yahoo Finance | `stock_prices.csv` | Daily prices, dividends, volume, and returns derived from adjusted closes |
| Kenneth French Data Library | `us_daily_factors.csv` | Daily market, size, value, and risk-free returns in decimal units |
| FRED | `treasury_10y.csv` | DGS10, the US 10-year Treasury yield in annual percent |

`daily_analysis.csv` joins the daily series by stock and date. `source_manifest.csv` records each raw file’s URL, retrieval time, and checksum.

## Agents and calculations

**Risk.** Its view combines year-end IVV weights with stock returns, risk-free returns, factor returns, and Treasury observations. On shared dates in the selected window, it fits one regression per stock by ordinary least squares.

$$
r_{i,t}-RF_t=\alpha_i+\beta_{i,M}(Mkt-RF)_t+\beta_{i,S}SMB_t+\beta_{i,V}HML_t+\varepsilon_{i,t}.
$$

- Daily total return $r_{i,t}$ is the ratio of consecutive adjusted closes minus one. Subtract the daily risk-free return $RF_t$ to get excess return.
- $\alpha_i$ is the fitted daily excess return when all factors are zero. The betas measure sensitivity to market excess return, small minus big (size), and high minus low book-to-market (value), holding the other factors fixed.
- $w_i$ is the filed percentage of IVV net assets divided by 100. Summing these weights gives the three stocks’ share of IVV. Each $w_i\beta_{i,k}$ contributes to IVV’s exposure to factor $k$. Their sum is the covered stocks’ combined contribution. The latest observed 10-year yield provides context.

**Trading.** Its view contains the three holdings, their IVV weights, and snapshot prices. For budget $B$, the basket weight $u_i=w_i/\sum_j w_j$ gives each stock a target of $Bu_i$ dollars. Reference price $p_i$ is filed USD position value divided by shares held. The simulation buys $q_i=\lfloor Bu_i/p_i\rfloor$ whole shares at zero fees. Each allocation costs $q_i p_i$, total invested is $\sum_i q_i p_i$, and the remaining budget stays in cash.

In the app, **Ontology → Highlight projection → Risk or Trading** shows each agent’s view. Click an object for records or an arrow for input/output pairs. [Full ontology PDF](docs/IVV-2025-ontology.pdf)

## Optional LLM explanations

**Generate explanation** sends the completed report’s figures and candidate findings to the selected model. It picks one finding per stock. Python validates the choices and displays all three using the agent’s figures. Risk findings follow the selected factor. Choose  a provider API key in **Model settings**. Codex assisted with implementation and testing.

## Run locally

On Windows with Python 3.13, run these commands from the project directory.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m streamlit run app.py --server.address=127.0.0.1
```

Open [the local app](http://127.0.0.1:8501). For optional local Qwen on Windows x64, run `.\.venv\Scripts\python -m ivv_graph.local_model` once.

