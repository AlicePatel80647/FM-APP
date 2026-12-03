"""Streamlit app: Preservation portfolio for a US high-net-worth client (2270 Financial Modeling, group BL).

The user changes the portfolio's assumptions and sees the backtest against the 60/40 and the S&P 500.
All calculations come from engine.py, which uses the functions of the group's notebook.
"""
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import pandas as pd
import streamlit as st

import engine as E

st.set_page_config(page_title='Preservation portfolio - backtest', layout='wide')
COLORS = {'Strategy': '#1f4e79', '60/40': '#c55a11', 'S&P 500': '#8c8c8c'}
PORTS = list(COLORS)


@st.cache_data(ttl=24 * 3600, show_spinner='Downloading prices from Yahoo Finance and the T-bill rate from FRED...')
def get_data():
    return E.load_prices(), E.load_rf()


def fmt_table(df, pct_rows=(), pct_cols=()):
    '''Percent for the listed rows or columns, 2 decimals otherwise.'''
    out = df.copy().astype(object)
    for r in df.index:
        for c in df.columns:
            v = df.loc[r, c]
            if pd.isna(v):
                out.loc[r, c] = ''
            else:
                out.loc[r, c] = f'{v:.2%}' if (r in pct_rows or c in pct_cols) else f'{v:.2f}'
    return out


# ---- Sidebar: assumptions ---------------------------------------------------------------------
st.sidebar.header('Assumptions')
st.sidebar.caption('Defaults = the prospectus portfolio. Core equity takes whatever is left, '
                   'split 40/30/30 between USMV, SCHD and VIG.')
spec = st.sidebar.slider('Speculative equity: QQQ (%)', 0, 30, 10, 1) / 100
tips = st.sidebar.slider('Short-term TIPS: STIP (%)', 0, 70, 35, 1) / 100
gold = st.sidebar.slider('Gold: IAU (%)', 0, 20, 5, 1) / 100
freq_label = st.sidebar.selectbox('Rebalancing', list(E.FREQUENCIES), index=0)
cost_bp = st.sidebar.select_slider('Transaction cost (bp, one-way)', [0, 5, 10, 25, 50], value=5)
start_year = st.sidebar.selectbox('Start of the backtest', list(range(2012, 2023)), index=0,
                                  help='The backtest starts at the first trading day of the chosen year and '
                                       'ends on 30 Oct 2026, as in the notebook.')

target, core = E.build_weights(spec, tips, gold)
is_default = (spec, tips, gold, E.FREQUENCIES[freq_label], cost_bp, start_year) == (0.10, 0.35, 0.05, 'annual', 5, 2012)

# ---- Header -------------------------------------------------------------------------------------
st.title('Preservation portfolio: backtest against the 60/40 and the S&P 500')
st.write('A low-beta portfolio of six US-listed ETFs for a US client aged 50-55 who wants to preserve '
         'USD 5 million for the next generation over 10-15 years. Change the assumptions on the left '
         'to see how the performance and the comparison with the benchmarks change.')

if core < 0:
    st.error(f'The three sliders add up to {spec + tips + gold:.0%}: reduce them so that core equity is not negative.')
    st.stop()

try:
    prices, rf = get_data()
except Exception as e:  # noqa: BLE001
    st.error(f'The data could not be downloaded ({e}). Yahoo Finance sometimes limits requests: '
             'wait a minute and reload the page.')
    st.stop()

R = E.run(prices, rf, target, cost=cost_bp / 10_000, frequency=E.FREQUENCIES[freq_label], start_year=start_year)

# ---- Weights and Chhabra's buckets -----------------------------------------------------------
left, right = st.columns([3, 2])
with left:
    st.subheader('Portfolio weights')
    wt = pd.DataFrame({'Weight': pd.Series(target), 'Prospectus': pd.Series(E.STRATEGY)})
    st.dataframe(fmt_table(wt, pct_cols=wt.columns), width='stretch')
with right:
    st.subheader("Chhabra's risk buckets")
    b = E.buckets(target)
    rows = {k: {'Weight': f'{v:.0%}',
                'Conservative range': f'{E.CONSERVATIVE[k][0]:.0%}-{E.CONSERVATIVE[k][1]:.0%}',
                'Inside?': 'yes' if E.CONSERVATIVE[k][0] - 1e-9 <= v <= E.CONSERVATIVE[k][1] + 1e-9 else 'no'}
            for k, v in b.items()}
    st.dataframe(pd.DataFrame(rows).T, width='stretch')
    eq = sum(target[t] for t in E.EQUITY)
    st.caption(f'Total equity: {eq:.0%} (60/40 benchmark: 60%). '
               + ('Inside the conservative profile.' if all(r['Inside?'] == 'yes' for r in rows.values())
                  else 'Outside the conservative profile that the prospectus targets.'))

if is_default:
    st.success('These are the prospectus settings: the numbers below should match Tables 2 and 3 of the prospectus.')

# ---- Headline numbers ------------------------------------------------------------------------
perf, rel, cum = R['perf'], R['rel'], R['cum']
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric('Final value of 1 USD', f'{cum["Strategy"].iloc[-1]:.2f}',
          f'{cum["Strategy"].iloc[-1] - cum["60/40"].iloc[-1]:+.2f} vs 60/40')
c2.metric('CAGR', f'{perf.loc["CAGR", "Strategy"]:.2%}',
          f'{perf.loc["CAGR", "Strategy"] - perf.loc["CAGR", "60/40"]:+.2%} vs 60/40')
c3.metric('Volatility', f'{perf.loc["Volatility", "Strategy"]:.2%}',
          f'{perf.loc["Volatility", "Strategy"] - perf.loc["Volatility", "60/40"]:+.2%} vs 60/40',
          delta_color='inverse')
c4.metric('Sharpe ratio', f'{perf.loc["Sharpe ratio", "Strategy"]:.2f}',
          f'{perf.loc["Sharpe ratio", "Strategy"] - perf.loc["Sharpe ratio", "60/40"]:+.2f} vs 60/40')
c5.metric('Beta vs S&P 500', f'{rel.loc["Beta", "vs S&P 500"]:.2f}',
          'objective met (< 1)' if rel.loc['Beta', 'vs S&P 500'] < 1 else 'objective missed (>= 1)',
          delta_color='off')

# ---- Charts --------------------------------------------------------------------------------------
st.subheader('Cumulative performance (all series start at 1, net of costs)')
fig, ax = plt.subplots(figsize=(11, 4.2))
for c in PORTS:
    ax.plot(cum.index, cum[c], color=COLORS[c], lw=2 if c == 'Strategy' else 1.3, label=c)
ax.axhline(1, color='black', lw=.6); ax.grid(alpha=.3); ax.legend()
ax.set(ylabel='Value of 1 USD',
       title=f'{R["day0"]:%d %b %Y} - {R["last"]:%d %b %Y}, rebalancing: {freq_label.lower()}, '
             f'costs {cost_bp} bp')
st.pyplot(fig, width='stretch')

st.subheader('Drawdown (loss from the previous peak, daily values)')
dd = cum / cum.cummax() - 1
fig, ax = plt.subplots(figsize=(11, 3))
for c in PORTS:
    ax.plot(dd.index, dd[c], color=COLORS[c], lw=1.5 if c == 'Strategy' else 1, label=c)
ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0)); ax.grid(alpha=.3); ax.legend(loc='lower left')
st.pyplot(fig, width='stretch')

# ---- Tables 2 and 3 --------------------------------------------------------------------------
t2, t3 = st.columns(2)
with t2:
    st.subheader('Performance (monthly returns, net of costs)')
    st.dataframe(fmt_table(perf, pct_rows=E.PCT), width='stretch')
with t3:
    st.subheader('Strategy relative to each benchmark')
    st.dataframe(fmt_table(rel, pct_rows=E.PCT), width='stretch')
    st.caption('Beta is not annualized. Alpha from an OLS regression of monthly excess returns; '
               'HAC p-value with Newey-West, 3 lags.')

turn = R['turnover']
st.caption(f'{R["months"]} monthly returns. Strategy rebalanced {len(turn)} times, average turnover '
           f'{turn.mean():.1%} of the portfolio per rebalancing.' if len(turn) else
           f'{R["months"]} monthly returns. Strategy never rebalanced (buy and hold).')

# ---- Assumptions and sources ------------------------------------------------------------------
with st.expander('Data, assumptions and formulas'):
    st.markdown(
        '- **Data:** daily split- and distribution-adjusted closes from Yahoo Finance (`yfinance`), so returns '
        'are total returns with distributions reinvested; 3-month T-bill rate from FRED (TB3MS). Sample: first '
        'trading day of the chosen year to 30 Oct 2026.\n'
        '- **Rule:** fixed target weights, drifting with prices and reset to target at the close of the first trading '
        'day of each period. The benchmarks (60/40 IVV/AGG and the S&P 500, IVV) are always rebalanced every '
        'January, as in the prospectus, with the same transaction costs.\n'
        '- **Costs:** cost x turnover at each rebalancing, plus the initial purchase. Expense ratios are already in '
        'ETF prices.\n'
        '- **Measures:** annualized average return = mean monthly return x 12; volatility = monthly standard '
        'deviation x sqrt(12); Sharpe ratio on monthly excess returns x sqrt(12); beta and alpha from '
        '(rp - rf) = alpha + beta (rb - rf) + e; tracking error = std(rp - rb) x sqrt(12); information ratio = '
        'mean(rp - rb) x 12 / tracking error; appraisal ratio = alpha / residual volatility; maximum drawdown on '
        'daily values; CAGR with 252 trading days a year.\n'
        '- **Code:** the same functions as the group notebook; source code and run instructions on GitHub.')
st.caption('2270 Financial Modeling, Nova SBE - group BL. Built with AI coding assistance (Claude); '
           'calculations checked against the notebook. Past performance does not guarantee future results.')
