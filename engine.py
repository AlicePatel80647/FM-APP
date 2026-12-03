"""Backtest engine and performance measures for the Preservation portfolio app.

The functions are taken from the group's notebook (backtest_section_v4.ipynb) so that the app
and the prospectus use the same calculations. Two changes only, neither of which alters the
results with the notebook's settings:
  * the returns and the first day are passed as arguments instead of being global variables;
  * `backtest` accepts a rebalancing frequency (the notebook rebalances once a year, in January).
"""
import time

import numpy as np
import pandas as pd
import statsmodels.api as sm
import yfinance as yf

# ---- Parameters (as in section 1 of the notebook) -------------------------------------------
START, END = '2012-01-01', '2026-11-01'   # END is exclusive: last trading day = Fri 30 Oct 2026
STRATEGY = {'USMV': 0.20, 'SCHD': 0.15, 'VIG': 0.15,   # market bucket: core equity (50%)
            'QQQ': 0.10,                                # aspirational bucket: speculative equity (10%)
            'STIP': 0.35, 'IAU': 0.05}                  # protective bucket: short-term TIPS and gold (40%)
BENCHMARK = {'IVV': 0.60, 'AGG': 0.40}                  # primary benchmark: 60/40
SP500 = {'IVV': 1.00}                                   # secondary benchmark: US equity market
COST = 0.0005                                           # 5 bp one-way on traded value
CORE_SPLIT = {'USMV': 0.40, 'SCHD': 0.30, 'VIG': 0.30}  # 20/15/15 of a 50% core
EQUITY = ['USMV', 'SCHD', 'VIG', 'QQQ']
TICKERS = list(STRATEGY) + ['IVV', 'AGG']
FREQUENCIES = {'Annual (first trading day of January)': 'annual', 'Quarterly': 'quarterly',
               'Monthly': 'monthly', 'Never (buy and hold)': 'none'}

# Chhabra (2005), conservative profile
CONSERVATIVE = {'Protective': (0.40, 0.70), 'Market': (0.30, 0.50), 'Aspirational': (0.00, 0.10)}


# ---- Data ------------------------------------------------------------------------------------
def yf_download(tickers, start, end, tries=3):
    '''Daily split- and distribution-adjusted closes from Yahoo Finance (retries if Yahoo does not answer).'''
    for i in range(tries):
        try:
            px = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)['Close'][tickers]
            if len(px) and px.notna().any().all():
                return px
        except Exception as e:  # noqa: BLE001 - any download error triggers a retry
            print(f'Attempt {i + 1} failed: {e}')
        time.sleep(5 * (i + 1))
    raise RuntimeError('Yahoo Finance did not answer: wait a minute and reload the page.')


def fred(series, tries=3):
    '''Monthly FRED series via the public CSV endpoint, dated at the end of each month.'''
    for i in range(tries):
        try:
            s = pd.read_csv(f'https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}',
                            index_col=0, parse_dates=True).iloc[:, 0]
            s = pd.to_numeric(s, errors='coerce').dropna()
            s.index = s.index + pd.offsets.MonthEnd(0)
            return s
        except Exception as e:  # noqa: BLE001
            print(f'Attempt {i + 1} failed: {e}')
            time.sleep(5 * (i + 1))
    raise RuntimeError(f'FRED did not answer for {series}: wait a minute and reload the page.')


def load_prices():
    '''Prices of all ETFs over the notebook's sample, cleaned as in section 3 of the notebook.'''
    prices = yf_download(TICKERS, START, END)
    prices = prices.ffill(limit=2)
    if not prices.notna().all().all():
        raise RuntimeError('Missing prices that cannot be filled - check the data.')
    return prices


def load_rf():
    '''Monthly risk-free rate: 3-month Treasury bill (FRED TB3MS, % a year) / 100 / 12.'''
    return fred('TB3MS') / 100 / 12


# ---- Portfolio construction -----------------------------------------------------------------
def build_weights(speculative, tips, gold):
    '''Target weights from the three slider values; core equity takes the rest, split 40/30/30.'''
    core = 1 - speculative - tips - gold
    w = {t: core * s for t, s in CORE_SPLIT.items()}
    w.update({'QQQ': speculative, 'STIP': tips, 'IAU': gold})
    return {t: w[t] for t in STRATEGY}, core


def buckets(w):
    '''Weights of Chhabra's three risk buckets.'''
    return {'Protective': w['STIP'] + w['IAU'],
            'Market': w['USMV'] + w['SCHD'] + w['VIG'],
            'Aspirational': w['QQQ']}


# ---- Functions from the notebook (section 2) -------------------------------------------------
def cagr(r):
    '''Compound annual growth rate from daily returns (252 trading days a year).'''
    return (1 + r).prod() ** (252 / len(r)) - 1


def growth(r, day0):
    '''Value of 1 USD invested at the close of day0, from daily returns.'''
    return pd.concat([pd.Series([1.0], index=[day0]), (1 + r).cumprod()])


def max_drawdown(r, day0):
    '''Largest fall from a previous peak, on daily values.'''
    v = growth(r, day0)
    return (v / v.cummax() - 1).min()


def rebalance_days(index, frequency='annual'):
    '''True on the first trading day of each new year / quarter / month (never on the first day).'''
    if frequency == 'none':
        return np.zeros(len(index), dtype=bool)
    key = {'annual': index.year,
           'quarterly': index.year * 4 + index.quarter,
           'monthly': index.year * 12 + index.month}[frequency]
    key = np.asarray(key)
    return np.r_[False, key[1:] != key[:-1]]


def backtest(target, rets, cost=COST, frequency='annual'):
    '''Daily gross and net returns, daily weights and turnover of a portfolio with drifting weights,
    rebalanced at the close of the first trading day of each period (notebook: each year).'''
    target = {t: wt for t, wt in target.items()}
    w_tgt = np.array([target[t] for t in target])
    r = rets[list(target)].values
    reb = rebalance_days(rets.index, frequency)
    pos = w_tgt.copy()                                  # value of each position, 1 USD in total at the start
    gross, net, weights, turnover = [], [], [], {}
    for t in range(len(r)):
        rp = pos @ r[t] / pos.sum()                     # return of day t with the weights held at the close of t-1
        pos = pos * (1 + r[t])
        tc = cost if t == 0 else 0.0                    # initial purchase (100% of the portfolio traded once)
        if reb[t]:
            turnover[rets.index[t]] = np.abs(w_tgt - pos / pos.sum()).sum()
            tc += cost * turnover[rets.index[t]]
            pos = pos.sum() * w_tgt                     # back to target weights at the close
        gross.append(rp)
        net.append((1 + rp) * (1 - tc) - 1)
        weights.append(pos / pos.sum())
    return (pd.DataFrame({'gross': gross, 'net': net}, index=rets.index),
            pd.DataFrame(weights, index=rets.index, columns=list(target)),
            pd.Series(turnover, dtype=float))


def perf_metrics(rp, rb, rf, r_daily, day0):
    '''Performance of monthly returns rp against benchmark rb and risk-free rate rf (same dates);
    r_daily = daily returns of the same portfolio, for CAGR and maximum drawdown.'''
    ex_p, ex_b, active = rp - rf, rb - rf, rp - rb
    X = sm.add_constant(ex_b)
    ols = sm.OLS(ex_p, X).fit()                                          # (rp - rf) = alpha + beta (rb - rf) + e
    hac = sm.OLS(ex_p, X).fit(cov_type='HAC', cov_kwds={'maxlags': 3})   # robust standard errors
    return pd.Series({
        'Annualized average return': rp.mean() * 12,
        'CAGR':                      cagr(r_daily),
        'Volatility':                rp.std() * np.sqrt(12),
        'Sharpe ratio':              ex_p.mean() / ex_p.std() * np.sqrt(12),
        'Max drawdown (daily)':      max_drawdown(r_daily, day0),
        'Beta':                      ols.params.iloc[1],                 # not annualized
        'Alpha (annualized)':        ols.params.iloc[0] * 12,
        'Alpha t-stat':              ols.tvalues.iloc[0],
        'Alpha p-value':             ols.pvalues.iloc[0],
        'Alpha p-value (HAC)':       hac.pvalues.iloc[0],
        'Tracking error':            active.std() * np.sqrt(12),
        'Information ratio':         active.mean() * 12 / (active.std() * np.sqrt(12)),
        'Appraisal ratio':           ols.params.iloc[0] * 12 / (np.sqrt(ols.mse_resid) * np.sqrt(12)),
    })


ROWS = ['Annualized average return', 'CAGR', 'Volatility', 'Sharpe ratio', 'Max drawdown (daily)']
REL = ['Beta', 'Alpha (annualized)', 'Alpha t-stat', 'Alpha p-value', 'Alpha p-value (HAC)',
       'Tracking error', 'Information ratio', 'Appraisal ratio']
PCT = ['Annualized average return', 'CAGR', 'Volatility', 'Max drawdown (daily)', 'Alpha (annualized)',
       'Tracking error']


def run(prices, rf_monthly, target, cost=COST, frequency='annual', start_year=2012):
    '''Full analysis for one set of assumptions: the strategy against the 60/40 and the S&P 500.
    The benchmarks always use the notebook's rule (rebalanced every January) and the same costs.'''
    px = prices.loc[str(start_year):]
    rets = px.pct_change().dropna()
    day0 = px.index[0]
    res = {'Strategy': backtest(target, rets, cost, frequency),
           '60/40': backtest(BENCHMARK, rets, cost, 'annual'),
           'S&P 500': backtest(SP500, rets, cost, 'annual')}
    net = {k: v[0]['net'] for k, v in res.items()}
    cum = pd.DataFrame({k: growth(r, day0) for k, r in net.items()})
    monthly = pd.DataFrame(net).add(1).resample('ME').prod().sub(1)
    rf = rf_monthly.reindex(monthly.index).ffill()
    if rf.isna().any():
        raise RuntimeError('Risk-free rate missing for some months.')
    m = {b: perf_metrics(monthly['Strategy'], monthly[b], rf, net['Strategy'], day0) for b in ['60/40', 'S&P 500']}
    perf = pd.DataFrame({'Strategy': m['60/40'][ROWS],
                         '60/40': perf_metrics(monthly['60/40'], monthly['S&P 500'], rf, net['60/40'], day0)[ROWS],
                         'S&P 500': perf_metrics(monthly['S&P 500'], monthly['60/40'], rf, net['S&P 500'], day0)[ROWS]})
    rel = pd.DataFrame({f'vs {b}': m[b][REL] for b in m})
    turnover = res['Strategy'][2]
    return {'cum': cum, 'perf': perf, 'rel': rel, 'day0': day0, 'last': px.index[-1],
            'turnover': turnover, 'weights': res['Strategy'][1], 'months': len(monthly)}
