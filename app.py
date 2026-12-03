"""Streamlit app: Preservation portfolio for a US high-net-worth client (2270 Financial Modeling, group BL).

The user changes the portfolio's assumptions and sees the backtest against the 60/40 and the S&P 500.
All calculations come from engine.py, which uses the functions of the group's notebook.
"""
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import streamlit as st

import engine as E

st.set_page_config(page_title='Preservation portfolio - backtest', page_icon=':shield:', layout='wide')
COLORS = {'Strategy': '#1f4e79', '60/40': '#c55a11', 'S&P 500': '#8c8c8c'}
PORTS = list(COLORS)
REPO = 'https://github.com/LoDi04/FM-APP'

DEFAULTS = {'spec': 10, 'tips': 35, 'gold': 5, 'freq': list(E.FREQUENCIES)[0], 'cost': 5, 'start': 2012}
PRESETS = {  # name: (QQQ, STIP, IAU) in %
    'Prospectus portfolio': (10, 35, 5),
    'No speculative part (QQQ 0%)': (0, 35, 5),
    'More defensive (60% protective)': (5, 50, 10),
    'More growth (QQQ 20%)': (20, 30, 5),
}
CUSTOM = 'Custom (set with the sliders)'

# Prospectus results with the default settings (notebook run of 1 Dec 2026), used to check that the app reproduces them
PROSPECTUS = {'CAGR': (0.0960, 4), 'Volatility': (0.0789, 4), 'Sharpe ratio': (0.99, 2),
              'Max drawdown (daily)': (-0.2019, 4)}
PROSPECTUS_BETA_SP500 = 0.53
PROSPECTUS_BETA_6040 = 0.83


# ---- Data and cached calculations ---------------------------------------------------------------
@st.cache_data(ttl=24 * 3600, show_spinner='Downloading prices from Yahoo Finance and rates from FRED...')
def get_data():
    return E.load_prices(), E.load_rf(), E.load_cpi()


@st.cache_data(show_spinner='Running the backtest...')
def compute(spec, tips, gold, frequency, cost_bp, start_year):
    prices, rf, cpi = get_data()
    target, _ = E.build_weights(spec / 100, tips / 100, gold / 100)
    R = E.run(prices, rf, target, cost=cost_bp / 10_000, frequency=frequency, start_year=start_year)
    R['real'], R['cpi_months'] = E.real_returns(R['cum'], cpi)
    return R


def fmt_table(df, pct_rows=(), pct_cols=(), dec=2):
    '''Percent for the listed rows or columns, 2 decimals otherwise.'''
    out = df.copy().astype(object)
    for r in df.index:
        for c in df.columns:
            v = df.loc[r, c]
            if pd.isna(v):
                out.loc[r, c] = ''
            else:
                out.loc[r, c] = f'{v:.{dec}%}' if (r in pct_rows or c in pct_cols) else f'{v:.2f}'
    return out


# ---- Sidebar: assumptions ---------------------------------------------------------------------
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)


def apply_preset():
    if st.session_state.preset_choice in PRESETS:
        st.session_state.spec, st.session_state.tips, st.session_state.gold = PRESETS[st.session_state.preset_choice]


def sync_preset():
    '''After a slider moves, show the scenario that matches the sliders, or "Custom".'''
    now = (st.session_state.spec, st.session_state.tips, st.session_state.gold)
    st.session_state.preset_choice = next((n for n, v in PRESETS.items() if v == now), CUSTOM)


def reset_all():
    for k, v in DEFAULTS.items():
        st.session_state[k] = v
    st.session_state.preset_choice = list(PRESETS)[0]


st.sidebar.header('Assumptions')
st.sidebar.caption('Start from a scenario, then fine-tune with the sliders. Core equity takes whatever is left, '
                   'split 40/30/30 between USMV, SCHD and VIG.')
st.sidebar.selectbox('Scenario', list(PRESETS) + [CUSTOM], key='preset_choice', on_change=apply_preset)
st.sidebar.button('Reset to the prospectus settings', on_click=reset_all)

spec = st.sidebar.slider('Speculative equity: QQQ (%)', 0, 30, step=1, key='spec', on_change=sync_preset)
tips = st.sidebar.slider('Short-term TIPS: STIP (%)', 0, 70, step=1, key='tips', on_change=sync_preset)
gold = st.sidebar.slider('Gold: IAU (%)', 0, 20, step=1, key='gold', on_change=sync_preset)
freq_label = st.sidebar.selectbox('Rebalancing', list(E.FREQUENCIES), key='freq')
cost_bp = st.sidebar.select_slider('Transaction cost (bp, one-way)', [0, 5, 10, 25, 50], key='cost')
start_year = st.sidebar.selectbox('Start of the backtest', list(range(2012, 2023)), key='start',
                                  help='The backtest starts on the first trading day of the chosen year and '
                                       'ends on 30 Oct 2026, as in the notebook.')
st.sidebar.markdown(f'[Source code on GitHub]({REPO})')

target, core = E.build_weights(spec / 100, tips / 100, gold / 100)
is_default = all(st.session_state[k] == v for k, v in DEFAULTS.items())

# ---- Header -------------------------------------------------------------------------------------
st.title('Preservation portfolio: backtest against the 60/40 and the S&P 500')
st.write('A low-beta portfolio of six US-listed ETFs for a US client aged 50-55 who wants to preserve '
         'USD 5 million for the next generation over 10-15 years. Change the assumptions on the left '
         'to see how the performance and the comparison with the benchmarks change.')

if core < -1e-9:
    st.error(f'QQQ, STIP and IAU add up to {(spec + tips + gold) / 100:.0%}: reduce them so that core equity '
             'is not negative.')
    st.stop()

try:
    get_data()
except Exception as e:  # noqa: BLE001 - only download problems are caught here
    st.error(f'The data could not be downloaded. {e} (Yahoo Finance sometimes limits requests.)')
    st.stop()

R = compute(spec, tips, gold, E.FREQUENCIES[freq_label], cost_bp, start_year)

perf, rel, cum, real, stress = R['perf'], R['rel'], R['cum'], R['real'], R['stress']
period = f'{R["day0"]:%d %b %Y} - {R["last"]:%d %b %Y}'

matches = (all(abs(round(perf.loc[k, 'Strategy'], d) - v) < 1e-9 for k, (v, d) in PROSPECTUS.items())
           and abs(round(rel.loc['Beta', 'vs S&P 500'], 2) - PROSPECTUS_BETA_SP500) < 1e-9
           and abs(round(rel.loc['Beta', 'vs 60/40'], 2) - PROSPECTUS_BETA_6040) < 1e-9)

if is_default and matches:
    st.success('These are the prospectus settings: the numbers below match the prospectus and the notebook '
               '(CAGR, volatility, Sharpe ratio, maximum drawdown and both betas checked).')
elif is_default:
    st.warning('These are the prospectus settings, but the data downloaded today differ slightly from those used '
               'for the prospectus (run of 1 Dec 2026), so some numbers may differ in the last decimal.')
else:
    st.info('You changed the assumptions, so the numbers below differ from the prospectus portfolio. '
            'Use "Reset to the prospectus settings" in the sidebar to go back.')

# ---- Headline numbers ------------------------------------------------------------------------
beta_sp = rel.loc['Beta', 'vs S&P 500']
beta_6040 = rel.loc['Beta', 'vs 60/40']


def headline(b):
    '''Headline numbers of the strategy, with the difference from benchmark b and the beta against it.'''
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric('Final value of 1 USD', f'{cum["Strategy"].iloc[-1]:.2f}',
              f'{cum["Strategy"].iloc[-1] - cum[b].iloc[-1]:+.2f} vs {b} ({cum[b].iloc[-1]:.2f})')
    c2.metric('CAGR', f'{perf.loc["CAGR", "Strategy"]:.2%}',
              f'{perf.loc["CAGR", "Strategy"] - perf.loc["CAGR", b]:+.2%} vs {b}')
    c3.metric('Volatility', f'{perf.loc["Volatility", "Strategy"]:.2%}',
              f'{perf.loc["Volatility", "Strategy"] - perf.loc["Volatility", b]:+.2%} vs {b}', delta_color='inverse')
    c4.metric('Sharpe ratio', f'{perf.loc["Sharpe ratio", "Strategy"]:.2f}',
              f'{perf.loc["Sharpe ratio", "Strategy"] - perf.loc["Sharpe ratio", b]:+.2f} vs {b}')
    beta = rel.loc['Beta', f'vs {b}']
    if b == 'S&P 500':
        c5.metric('Beta vs S&P 500', f'{beta:.2f}', 'target < 1: met' if beta < 1 else 'target < 1: missed',
                  delta_color='normal' if beta < 1 else 'inverse')
    else:
        c5.metric(f'Beta vs {b}', f'{beta:.2f}',
                  'below 1: less market risk' if beta < 1 else 'above 1: more market risk', delta_color='off')


tab_vs6040, tab_vssp = st.tabs(['Comparison with the 60/40', 'Comparison with the S&P 500'])
with tab_vs6040:
    headline('60/40')
with tab_vssp:
    headline('S&P 500')

# ---- Plain-language summary --------------------------------------------------------------------
w12 = stress.loc['Worst 12 months (rolling)']
mdd = perf.loc['Max drawdown (daily)']
st.markdown(
    f"**In short.** Over {period}, 1 USD grew to **{cum['Strategy'].iloc[-1]:.2f} USD** "
    f"(60/40: {cum['60/40'].iloc[-1]:.2f}; S&P 500: {cum['S&P 500'].iloc[-1]:.2f}), or "
    f"**{perf.loc['CAGR', 'Strategy']:.2%} a year** against {perf.loc['CAGR', '60/40']:.2%} for the 60/40 "
    f"({real.loc['Strategy', 'Real CAGR']:.2%} a year after inflation). Volatility was "
    f"**{perf.loc['Volatility', 'Strategy']:.2%}** against {perf.loc['Volatility', '60/40']:.2%}, "
    f"the worst 12 months **{w12['Strategy']:.1%}** against {w12['60/40']:.1%}, and the largest fall "
    f"**{mdd['Strategy']:.1%}** against {mdd['60/40']:.1%}. Beta against the S&P 500 is {beta_sp:.2f}, "
    f"{'below' if beta_sp < 1 else 'above'} the objective of 1, and against the 60/40 it is {beta_6040:.2f}: "
    f"when the 60/40 moves by 1%, the portfolio moves on average by about {beta_6040:.2f}%.")

# ---- Weights and Chhabra's buckets -----------------------------------------------------------
left, right = st.columns([3, 2])
with left:
    st.subheader('Portfolio weights')
    wt = pd.DataFrame({'Weight': pd.Series(target), 'Prospectus': pd.Series(E.STRATEGY)})
    st.dataframe(fmt_table(wt, pct_cols=wt.columns, dec=1), width='stretch')
with right:
    st.subheader("Chhabra's risk buckets")
    b = E.buckets(target)
    rows = {k: {'Weight': f'{v:.0%}',
                'Conservative range': f'{E.CONSERVATIVE[k][0]:.0%}-{E.CONSERVATIVE[k][1]:.0%}',
                'Inside?': 'yes' if E.CONSERVATIVE[k][0] - 1e-9 <= v <= E.CONSERVATIVE[k][1] + 1e-9 else 'no'}
            for k, v in b.items()}
    st.dataframe(pd.DataFrame(rows).T, width='stretch')
    eq = sum(target[t] for t in E.EQUITY)
    inside = all(r['Inside?'] == 'yes' for r in rows.values())
    st.caption(f'Total equity: {eq:.0%} (60/40 benchmark: 60%). '
               + ('Inside the conservative profile (Chhabra, 2005).' if inside
                  else 'Outside the conservative profile that the prospectus targets.'))

# ---- Tabs with the results ------------------------------------------------------------------
tab_perf, tab_risk, tab_years, tab_tables = st.tabs(
    ['Performance over time', 'Risk and stress tests', 'Calendar years', 'Performance measures'])

with tab_perf:
    fig, ax = plt.subplots(figsize=(11, 4.2))
    for c in PORTS:
        ax.plot(cum.index, cum[c], color=COLORS[c], lw=2 if c == 'Strategy' else 1.3,
                label='Strategy (your settings)' if c == 'Strategy' and not is_default else c)
    if not is_default:   # show the prospectus portfolio over the same period for comparison
        base = compute(DEFAULTS['spec'], DEFAULTS['tips'], DEFAULTS['gold'],
                       E.FREQUENCIES[DEFAULTS['freq']], cost_bp, start_year)['cum']['Strategy']
        ax.plot(base.index, base, color=COLORS['Strategy'], lw=1.3, ls='--', alpha=.8, label='Prospectus portfolio')
    ax.axhline(1, color='black', lw=.6); ax.grid(alpha=.3); ax.legend()
    ax.set(ylabel='Value of 1 USD', title=f'Cumulative performance, {period} (all series start at 1, net of costs)')
    st.pyplot(fig, width='stretch')
    st.caption(f'Strategy rebalancing: {freq_label.lower()}; transaction costs {cost_bp} bp one-way. '
               'The benchmarks are always rebalanced every January, with the same costs.'
               + ('' if is_default else ' Dashed line: the prospectus portfolio (10/35/5, annual rebalancing) over the '
                  'same period and with the same costs, to show the effect of your changes.'))
    st.markdown(f'**Returns after inflation** (CPI, {R["cpi_months"][0]:%b %Y} - {R["cpi_months"][1]:%b %Y})')
    st.dataframe(fmt_table(real, pct_cols=real.columns), width='stretch')
    st.download_button('Download the daily values (CSV)', cum.to_csv().encode(), 'cumulative_values.csv', 'text/csv')

with tab_risk:
    dd = cum / cum.cummax() - 1
    fig, ax = plt.subplots(figsize=(11, 3.4))
    for c in PORTS:
        ax.plot(dd.index, dd[c], color=COLORS[c], lw=1.5 if c == 'Strategy' else 1, label=c)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0)); ax.grid(alpha=.3); ax.legend(loc='lower left')
    ax.set(title='Drawdown: loss from the previous peak (daily values)')
    st.pyplot(fig, width='stretch')
    st.markdown('**Stress tests:** returns in the most difficult periods of the sample')
    st.dataframe(fmt_table(stress, pct_cols=stress.columns, dec=1), width='stretch')
    we = R['worst_end']
    st.caption('Worst 12 months = lowest return over any 252 trading days, ending on '
               + ', '.join(f'{we[c]:%d %b %Y} ({c})' for c in PORTS) + '. '
               'This is the risk that matters most for this client: a large loss shortly before the wealth transfer.')

with tab_years:
    yearly = R['yearly']
    labels = [str(y) for y in yearly.index]
    labels[0] += f'\n(from {R["day0"]:%d %b})'
    if R['last'].month < 12:
        labels[-1] += f'\n(to {R["last"]:%d %b})'
    fig, ax = plt.subplots(figsize=(11, 4))
    x = np.arange(len(yearly))
    for i, c in enumerate(PORTS):
        ax.bar(x + (i - 1) * .27, yearly[c], .27, color=COLORS[c], label=c)
    ax.set_xticks(x, labels, fontsize=8); ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    ax.axhline(0, color='black', lw=.6); ax.grid(axis='y', alpha=.3); ax.legend(ncol=3)
    ax.set(title='Calendar-year returns (net of costs)')
    st.pyplot(fig, width='stretch')
    full = list(yearly.index[:-1] if R['last'].month < 12 else yearly.index)
    if full:
        wins = [y for y in full if yearly.loc[y, 'Strategy'] > yearly.loc[y, '60/40']]
        st.caption(f'In full calendar years {full[0]}-{full[-1]} the strategy beat the 60/40 in {len(wins)} of '
                   f'{len(full)}' + (f': {", ".join(map(str, wins))}.' if wins else '.'))

with tab_tables:
    t2, t3 = st.columns(2)
    with t2:
        st.markdown('**Performance** (monthly returns, net of costs)')
        st.dataframe(fmt_table(perf, pct_rows=E.PCT), width='stretch')
    with t3:
        st.markdown('**The strategy relative to each benchmark**')
        st.dataframe(fmt_table(rel, pct_rows=E.PCT), width='stretch')
    turn = R['turnover']
    st.caption(f'{R["months"]} monthly returns. Beta is not annualized. '
               + (f'Strategy rebalanced {len(turn)} times, average turnover {turn.mean():.1%} of the portfolio.'
                  if len(turn) else 'Strategy never rebalanced (buy and hold).'))
    with st.expander('How to read these measures'):
        st.markdown(
            '- **Annualized average return / CAGR:** how much the portfolio earned per year; CAGR compounds, so it '
            'is the growth rate the investor actually experienced.\n'
            '- **Volatility:** how much returns swing around their average; lower means a smoother ride.\n'
            '- **Sharpe ratio:** return above the T-bill rate per unit of volatility; higher means more reward '
            'for the risk taken.\n'
            '- **Maximum drawdown:** the largest fall from a previous peak.\n'
            '- **Beta:** how much the portfolio moves when the benchmark moves by 1%; below 1 means less market risk.\n'
            '- **Alpha:** return earned beyond what beta explains; the p-value shows how likely such an alpha is '
            'by chance.\n'
            "- **Tracking error:** how far, in a typical year, the return differs from the benchmark's.\n"
            '- **Information ratio:** average return above the benchmark per unit of tracking error.\n'
            '- **Appraisal ratio:** alpha per unit of the risk that the benchmark does not explain.')

# ---- Assumptions and sources ------------------------------------------------------------------
with st.expander('Data, assumptions and formulas'):
    st.markdown(
        '- **Data:** daily split- and distribution-adjusted closes from Yahoo Finance (`yfinance`), so returns '
        'are total returns with distributions reinvested; 3-month T-bill rate (TB3MS) and consumer prices '
        '(CPIAUCSL) from FRED. Sample: first trading day of the chosen year to 30 Oct 2026.\n'
        '- **Rule:** fixed target weights, drifting with prices and reset to target at the close of the first trading '
        'day of each period. The benchmarks (60/40 IVV/AGG and the S&P 500, IVV) are always rebalanced every '
        'January, as in the prospectus, with the same transaction costs.\n'
        '- **Costs:** cost x turnover at each rebalancing, plus the initial purchase. Expense ratios are already in '
        'ETF prices.\n'
        '- **Formulas:** annualized average return = mean monthly return x 12; volatility = monthly standard '
        'deviation x sqrt(12); Sharpe ratio on monthly excess returns x sqrt(12); beta and alpha from '
        '(rp - rf) = alpha + beta (rb - rf) + e, with HAC (Newey-West, 3 lags) p-values; tracking error = '
        'std(rp - rb) x sqrt(12); information ratio = mean(rp - rb) x 12 / tracking error; appraisal ratio = '
        'alpha / residual volatility; maximum drawdown on daily values; CAGR with 252 trading days a year; '
        'real CAGR = (1 + CAGR) / (1 + annual CPI inflation) - 1.\n'
        f'- **Code:** the same functions as the group notebook; source code and run instructions on [GitHub]({REPO}).')
st.caption('2270 Financial Modeling, Nova SBE - group BL. Built with AI coding assistance (Claude); '
           'calculations checked against the notebook. Past performance does not guarantee future results; '
           'this is a student project, not investment advice.')
