# Preservation portfolio – interactive backtest

Streamlit app for the 2270 Financial Modeling group assignment (Nova SBE, Moodle group **BL**: Anna Paola Bellifemine,
Alfredo Cioffi, Lorenzo Distefano, Anna Mauri, Alice Patel, Chiara Rinaldi).

**Live app:** https://fm-preservation-bl.streamlit.app  
**Source code:** https://github.com/LoDi04/FM-APP

The app backtests the portfolio described in our prospectus: six US-listed ETFs for a US client aged 50–55 who wants
to preserve USD 5 million for the next generation over 10–15 years.

| ETF | Role | Chhabra bucket | Weight |
|---|---|---|---|
| USMV | Core equity (minimum volatility) | Market | 20% |
| SCHD | Core equity (dividend quality) | Market | 15% |
| VIG | Core equity (dividend growth) | Market | 15% |
| QQQ | Speculative equity (Nasdaq-100) | Aspirational | 10% |
| STIP | Short-term TIPS | Protective | 35% |
| IAU | Gold | Protective | 5% |

Benchmarks: 60/40 IVV/AGG (rebalanced every January) and the S&P 500 (IVV).

## What the user can change

- the weights of QQQ, STIP and IAU (core equity takes the rest, split 40/30/30 between USMV, SCHD and VIG);
- the rebalancing frequency: annual (as in the prospectus), quarterly, monthly or never;
- the transaction cost per trade (0–50 bp);
- the first year of the backtest (2012–2022; the end is always 30 Oct 2026).

Four ready-made scenarios (the prospectus portfolio, no speculative part, more defensive, more growth) can be applied
from the sidebar, and one button resets everything to the prospectus settings.

For each choice the app shows:

- a plain-language summary of the result against the 60/40 and the S&P 500;
- the cumulative performance against both benchmarks (all series start at 1), with returns after inflation (CPI);
- drawdowns and stress tests: the COVID crash (19 Feb – 23 Mar 2020), the year 2022 and the worst 12 months;
- calendar-year returns;
- the performance measures of the prospectus: annualized average return, CAGR, volatility, Sharpe ratio, maximum
  drawdown, beta (not annualized), alpha with t-statistic and p-values, tracking error, information ratio and appraisal
  ratio, with a short explanation of each;
- whether the chosen mix stays within Chhabra's (2005) conservative ranges.

With the default settings the numbers match the prospectus and the notebook.

## Consistency with the notebook

`engine.py` contains the functions of our notebook (`backtest`, `perf_metrics`, `cagr`, `growth`, `max_drawdown`) with
the same parameters, plus the notebook's calculations of calendar-year returns, stress periods and real returns. The only changes are that the returns are passed as an argument instead of a global variable and
that `backtest` accepts a rebalancing frequency. A test on synthetic prices confirmed that, with annual rebalancing,
`engine.backtest` gives exactly the same returns, weights and turnover as the notebook's code.

## Data

- ETF prices: Yahoo Finance via `yfinance`, daily, split- and distribution-adjusted (total returns, distributions reinvested).
- Risk-free rate: 3-month Treasury bill, FRED series TB3MS; inflation: CPI, FRED series CPIAUCSL (public CSV download, no API key).

Data are downloaded when the app starts and cached for 24 hours. No data files are stored in the repository.

## Run locally

```bash
git clone https://github.com/LoDi04/FM-APP.git
cd FM-APP
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501. Python 3.10 or later.

## Files

- `app.py` – the Streamlit interface
- `engine.py` – data download, backtest engine and performance measures (from the notebook)
- `requirements.txt` – Python packages

## Use of AI

The app was built with AI coding assistance (Claude, Anthropic). We checked it against the notebook: same functions,
a test that the backtest engine reproduces the notebook's results, and a comparison of the default output with Tables 2
and 3 of the prospectus.
