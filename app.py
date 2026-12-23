import math
from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

# ------------------------------------------------------------
# CONFIG + THEME
# ------------------------------------------------------------
st.set_page_config(
    page_title="Finora | Investment Desk",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# <-- Paste the CSS block right here (before any sidebar/body elements)
st.markdown(
    """
    <style>
    [data-testid="stExpandSidebarButton"],
    [data-testid="collapsedControl"] {
        background-color: #0B2545 !important;
        color: #FFFFFF !important;
        border-radius: 6px !important;
        padding: 4px !important;
        opacity: 1 !important;
        visibility: visible !important;
    }
    [data-testid="stExpandSidebarButton"] svg,
    [data-testid="collapsedControl"] svg {
        color: #FFFFFF !important;
        fill: #FFFFFF !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)
st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap');
      html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
      .stApp {
        background:
          radial-gradient(circle at 8% 0%, rgba(46,112,190,.13), transparent 32%),
          radial-gradient(circle at 92% 8%, rgba(32,184,220,.10), transparent 28%),
          #eef2f7;
        color: #142746;
      }
      [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #071b43, #0b2b5c);
        border-right: 1px solid #234879;
      }
      [data-testid="stSidebar"] * { color: #f3f7ff !important; }
      [data-testid="stHeader"] { background: rgba(238,242,247,.92); }
      h1, h2, h3 { color: #102a55 !important; }
      p, label, .stMarkdown { color: #354b69; }
      div[data-testid="stMetric"] {
        background: linear-gradient(145deg, #ffffff, #e7eef8);
        border: 1px solid #c9d7e9; border-radius: 16px; padding: 14px;
        box-shadow: 0 5px 18px rgba(13,39,78,.06);
      }
      div[data-testid="stMetricLabel"] { color: #60738f; }
      div[data-testid="stMetricValue"] { color: #102a55; }
      /* Fix for ALL metric delta bars (10, 15 min, ₹100,000.00, etc.) */
      div[data-testid="stMetricDelta"] {
        background-color: #0b4f6c !important;
        border-radius: 999px !important;
        padding: 4px 10px !important;
      }
      div[data-testid="stMetricDelta"] > div,
      div[data-testid="stMetricDelta"] svg,
      div[data-testid="stMetricDelta"] p {
        color: #ffffff !important;
        fill: #ffffff !important;
      }
      .hero {
        padding: 22px 24px; border-radius: 18px; margin-bottom: 18px;
        background: linear-gradient(112deg, #071b43, #123d78 62%, #087da4);
        border: 1px solid #2e659c;
        box-shadow: 0 10px 28px rgba(8,34,76,.14);
      }
      .hero h2 { color: #ffffff !important; }
      .hero p { margin-bottom: 0; color: #d7e8fb; }
      .small-note { color: #71829a; font-size: 12px; }
      div.stButton > button, div[data-testid="stFormSubmitButton"] > button {
        background: linear-gradient(90deg, #087da4, #20b8dc);
        color: #ffffff; border: 0; border-radius: 10px; font-weight: 700;
        box-shadow: 0 4px 12px rgba(8,125,164,.18);
      }
      div.stButton > button:hover, div[data-testid="stFormSubmitButton"] > button:hover {
        background: linear-gradient(90deg, #075d86, #159fc4);
        color: #ffffff; border: 1px solid #72d9ed;
      }
      .stTabs [data-baseweb="tab"] { color: #354b69; }
      .stTabs [aria-selected="true"] { color: #087da4 !important; }
      div[data-baseweb="select"] > div, input, textarea {
        background-color: #ffffff !important; color: #142746 !important;
        border-color: #c7d5e7 !important;
      }
      [data-testid="stDataFrame"] { border: 1px solid #c9d7e9; border-radius: 12px; }
      hr { border-color: #cbd7e6; }
      /* Fix for st.info / alert box readability */
      [data-testid="stAlert"] {
        border-radius: 12px;
        background-color: #123d78 !important;
      }
      [data-testid="stAlert"] p,
      [data-testid="stAlert"] div {
        color: #ffffff !important;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

NAVY = "#0b2b5c"
BLUE = "#1769aa"
CYAN = "#20b8dc"
GREEN = "#20a889"
ORANGE = "#4b86c6"
RED = "#d95768"
PLOT_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(255,255,255,0)",
    font_color="#203b60",
    colorway=[CYAN, BLUE, GREEN, "#7796c5", "#59c5d9", "#d95768"],
    margin=dict(l=15, r=15, t=35, b=15),
    xaxis=dict(gridcolor="#d8e2ef", zerolinecolor="#c4d2e3"),
    yaxis=dict(gridcolor="#d8e2ef", zerolinecolor="#c4d2e3"),
)

def money(value):
    return f"₹{value:,.2f}"

def safe_float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default

@st.cache_data(ttl=900, show_spinner=False)
def get_history(ticker, start, end):
    """Cached market data. Returns an empty DataFrame if the ticker/data is unavailable."""
    try:
        data = yf.download(
            ticker.strip().upper(),
            start=str(start),
            end=str(end + timedelta(days=1)),
            auto_adjust=True,
            progress=False,
            threads=False,
        )
        if data is None or data.empty:
            return pd.DataFrame()
        # Recent yfinance versions can return MultiIndex columns even for one ticker.
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)
        data = data.loc[:, ~data.columns.duplicated()]
        if "Close" not in data.columns:
            return pd.DataFrame()
        return data.dropna(subset=["Close"])
    except Exception:
        return pd.DataFrame()

def latest_price(ticker):
    end = date.today() + timedelta(days=1)
    start = date.today() - timedelta(days=14)
    data = get_history(ticker, start, end)
    if data.empty:
        return None
    return float(data["Close"].iloc[-1])

def refresh_button():
    if st.button("↻ Refresh cached data", key=f"refresh_{st.session_state.page}"):
        get_history.clear()
        st.cache_data.clear()
        st.rerun()

def chart_style(fig, height=320):
    fig.update_layout(**PLOT_LAYOUT, height=height)
    return fig

def hero(title, subtitle):
    st.markdown(
        f'<div class="hero"><h2 style="margin:0">{title}</h2><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )

# ------------------------------------------------------------
# SIDEBAR NAVIGATION
# ------------------------------------------------------------
pages = [
    "Overview",
    "SIP calculator",
    "Compound interest / FD",
    "Stock P&L",
    "Brokerage & tax",
    "Position size",
    "Stock price viewer",
    "Compare stocks",
    "Moving average explorer",
    "Watchlist",
    "Paper-trading portfolio",
]
if "page" not in st.session_state:
    st.session_state.page = "Overview"

with st.sidebar:
    st.markdown("## ◈ FINORA")
    st.caption("Your personal investment desk")
    page = st.radio("Workspace", pages, index=pages.index(st.session_state.page))
    st.session_state.page = page
    st.divider()
    st.caption("MARKET DATA")
    st.caption("Yahoo Finance · Cached for 15 minutes")
    st.caption("Calculators use illustrative assumptions.")

st.title(st.session_state.page)
refresh_button()

# ------------------------------------------------------------
# 1. OVERVIEW
# ------------------------------------------------------------
if page == "Overview":
    hero("Make your money work smarter.", "A calm, simple workspace for calculations, market tracking and paper trading.")
    a, b, c = st.columns(3)
    a.metric("Tools in your desk", "10", "Calculators + market tools")
    b.metric("Market data cache", "15 min", "Refresh anytime")
    c.metric("Paper money", money(st.session_state.get("cash", 100000)), "Practice portfolio")
    st.subheader("Explore your workspace")
    left, right = st.columns(2)
    with left:
        st.markdown("**Plan & calculate**")
        st.write("SIP · Compound interest / FD · Stock P&L · Brokerage & tax · Position sizing")
    with right:
        st.markdown("**Track & practise**")
        st.write("Stock price viewer · Compare stocks · Moving averages · Watchlist · Paper trading")
    st.info("Choose a tool from the sidebar. Market-data tools require an internet connection and valid Yahoo Finance ticker symbols.")
    st.caption("Educational tool only. Market prices may be delayed or unavailable; calculations are estimates, not investment advice.")

# ------------------------------------------------------------
# 2. SIP CALCULATOR
# ------------------------------------------------------------
elif page == "SIP calculator":
    hero("SIP calculator", "Estimate how regular monthly investing may grow over time.")
    c1, c2, c3 = st.columns(3)
    with c1:
        monthly = st.number_input("Monthly investment (₹)", min_value=0, value=5000, step=500)
    with c2:
        years = st.slider("Investment period (years)", 1, 40, 10)
    with c3:
        annual_rate = st.slider("Expected annual return (%)", 0.0, 30.0, 12.0, 0.5)
    months = years * 12
    r = annual_rate / 1200
    invested = monthly * months
    future = monthly * (((1 + r) ** months - 1) / r) * (1 + r) if r else invested
    gain = future - invested
    m1, m2, m3 = st.columns(3)
    m1.metric("Estimated final value", money(future))
    m2.metric("Amount invested", money(invested))
    m3.metric("Estimated gains", money(gain), delta=f"{(gain / invested * 100):.1f}% on invested amount" if invested else None)
    if invested:
        fig = px.pie(
            names=["Invested amount", "Estimated gains"],
            values=[invested, gain],
            hole=.62,
            color_discrete_sequence=[BLUE, CYAN],
        )
        st.plotly_chart(chart_style(fig, 300), use_container_width=True)
    st.caption("Assumes the monthly contribution is made at the beginning of each month and a constant monthly return.")

# ------------------------------------------------------------
# 3. COMPOUND INTEREST / FD
# ------------------------------------------------------------
elif page == "Compound interest / FD":
    hero("Compound interest / FD calculator", "See how compounding frequency changes the maturity value.")
    principal = st.number_input("Initial deposit / principal (₹)", min_value=0.0, value=100000.0, step=5000.0)
    rate = st.number_input("Annual interest rate (%)", min_value=0.0, max_value=50.0, value=7.0, step=.25)
    tenure = st.number_input("Tenure (years)", min_value=.25, max_value=50.0, value=5.0, step=.25)
    frequency_name = st.selectbox("Compounding frequency", ["Yearly", "Half-yearly", "Quarterly", "Monthly", "Daily"])
    frequency = {"Yearly": 1, "Half-yearly": 2, "Quarterly": 4, "Monthly": 12, "Daily": 365}[frequency_name]
    mode = st.radio("Calculation type", ["Compound interest", "Simple interest"], horizontal=True)
    if mode == "Compound interest":
        maturity = principal * (1 + rate / (100 * frequency)) ** (frequency * tenure)
    else:
        maturity = principal * (1 + rate * tenure / 100)
    interest = maturity - principal
    x, y = st.columns(2)
    x.metric("Maturity value", money(maturity))
    y.metric("Interest earned", money(interest))

    num_steps = max(1, math.ceil(tenure))
    rows = []
    for step in range(1, num_steps + 1):
        t = min(float(step), float(tenure))
        if mode == "Compound interest":
            total = principal * (1 + rate / (100 * frequency)) ** (frequency * t)
        else:
            total = principal * (1 + rate * t / 100)
        step_interest = max(0.0, total - principal)
        rows.append({
            "Period": f"{t:g} yr" if t % 1 else f"Year {int(t)}",
            "Principal": principal,
            "Interest": step_interest,
            "Total": total,
        })
    schedule_df = pd.DataFrame(rows)

    fig_growth = go.Figure()
    fig_growth.add_trace(go.Bar(
        name="Principal",
        x=schedule_df["Period"],
        y=schedule_df["Principal"],
        marker_color=BLUE,
        hovertemplate="Principal: ₹%{y:,.2f}<extra></extra>",
    ))
    fig_growth.add_trace(go.Bar(
        name="Interest earned",
        x=schedule_df["Period"],
        y=schedule_df["Interest"],
        marker_color=GREEN,
        text=[f"₹{v:,.0f}" for v in schedule_df["Total"]],
        textposition="outside",
        hovertemplate="Interest: ₹%{y:,.2f}<extra></extra>",
    ))
    fig_growth.update_layout(
        barmode="stack",
        title="Year-by-year growth",
        yaxis_tickprefix="₹",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )

    fig_donut = go.Figure(data=[go.Pie(
        labels=["Principal", "Interest earned"],
        values=[principal, max(0.0, interest)],
        hole=0.62,
        marker_colors=[BLUE, GREEN],
        textinfo="percent",
        hovertemplate="%{label}: ₹%{value:,.2f} (%{percent})<extra></extra>",
    )])
    fig_donut.update_layout(
        title="Final split",
        annotations=[dict(text=f"₹{maturity:,.0f}", x=0.5, y=0.5, font_size=16, showarrow=False)],
        legend=dict(orientation="h", yanchor="bottom", y=-0.18, xanchor="center", x=0.5),
    )

    col_chart, col_donut = st.columns([2, 1])
    with col_chart:
        st.plotly_chart(chart_style(fig_growth, height=340), use_container_width=True)
    with col_donut:
        st.plotly_chart(chart_style(fig_donut, height=340), use_container_width=True)

    with st.expander("View schedule breakdown"):
        st.dataframe(
            schedule_df.style.format({
                "Principal": "₹{:,.2f}",
                "Interest": "₹{:,.2f}",
                "Total": "₹{:,.2f}",
            }),
            use_container_width=True,
            hide_index=True,
        )

    st.caption("Before-tax estimate. Actual bank FD terms, payout options and tax treatment may differ.")

# ------------------------------------------------------------
# 4. STOCK P&L
# ------------------------------------------------------------
elif page == "Stock P&L":
    hero("Stock profit & loss", "Calculate the gross result of a buy-and-sell trade.")
    x, y, z = st.columns(3)
    with x:
        buy = st.number_input("Buy price (₹)", min_value=0.0, value=100.0, step=1.0)
    with y:
        sell = st.number_input("Sell price (₹)", min_value=0.0, value=115.0, step=1.0)
    with z:
        qty = st.number_input("Quantity", min_value=0, value=10, step=1)
    pnl = (sell - buy) * qty
    invested = buy * qty
    c1, c2, c3 = st.columns(3)
    c1.metric("Profit / loss", money(pnl), delta=f"{pnl:+,.2f}", delta_color="normal")
    c2.metric("Buy value", money(invested))
    c3.metric("Return", f"{((pnl / invested) * 100):.2f}%" if invested else "—")
    st.caption("This is gross P&L and excludes brokerage, taxes and other transaction charges.")

# ------------------------------------------------------------
# 5. BROKERAGE & TAX
# ------------------------------------------------------------
elif page == "Brokerage & tax":
    hero("Brokerage & tax estimator", "A simplified estimate of common equity-trade charges.")
    trade_type = st.toggle("Intraday trade (off = delivery)", value=False)
    buy_price = st.number_input("Buy price (₹)", min_value=0.0, value=100.0, step=1.0)
    sell_price = st.number_input("Sell price (₹)", min_value=0.0, value=110.0, step=1.0)
    quantity = st.number_input("Quantity", min_value=0, value=10, step=1)
    brokerage_rate = st.number_input("Brokerage per executed order (%)", min_value=0.0, max_value=2.0, value=0.03, step=.01)
    buy_value, sell_value = buy_price * quantity, sell_price * quantity
    turnover = buy_value + sell_value
    brokerage = turnover * brokerage_rate / 100
    # Illustrative Indian equity rates; actual broker/exchange charges vary.
    stt_rate = .025 if trade_type else .1
    stt = (sell_value if trade_type else turnover) * stt_rate / 100
    gst = brokerage * .18
    stamp = buy_value * .003 / 100 if not trade_type else 0
    exchange = turnover * .00345 / 100
    charges = brokerage + stt + gst + stamp + exchange
    gross = sell_value - buy_value
    net = gross - charges
    st.metric("Estimated net P&L", money(net), delta=f"{net:+,.2f}", delta_color="normal")
    with st.expander("View charge breakdown"):
        st.write(f"Trade type: **{'Intraday' if trade_type else 'Delivery'}**")
        st.write(f"Gross P&L: {money(gross)}")
        st.write(f"Brokerage: {money(brokerage)}")
        st.write(f"Illustrative STT: {money(stt)}")
        st.write(f"GST on brokerage: {money(gst)}")
        st.write(f"Illustrative stamp duty: {money(stamp)}")
        st.write(f"Illustrative exchange charge: {money(exchange)}")
        st.write(f"**Total estimated charges: {money(charges)}**")
    st.warning("Simplified educational estimate, not a contract note. Rates and applicable charges vary by segment, exchange, broker and date. It excludes some possible levies/charges.")

# ------------------------------------------------------------
# 6. POSITION SIZE
# ------------------------------------------------------------
elif page == "Position size":
    hero("Position size calculator", "Estimate quantity using a fixed capital-risk limit.")
    capital = st.number_input("Trading capital (₹)", min_value=0.0, value=100000.0, step=5000.0)
    risk_pct = st.slider("Risk per trade (%)", .1, 10.0, 1.0, .1)
    entry = st.number_input("Entry price (₹)", min_value=0.01, value=500.0, step=1.0)
    stop = st.number_input("Stop-loss price (₹)", min_value=0.0, value=480.0, step=1.0)
    risk_amount = capital * risk_pct / 100
    per_share = entry - stop
    if per_share <= 0:
        st.error("Stop-loss must be below the entry price for a long position.")
    else:
        shares = math.floor(risk_amount / per_share)
        st.metric("Maximum shares (risk-based)", f"{shares:,}")
        c1, c2, c3 = st.columns(3)
        c1.metric("Maximum risk budget", money(risk_amount))
        c2.metric("Risk per share", money(per_share))
        c3.metric("Approx. position value", money(shares * entry))
        st.caption("Excludes slippage, brokerage, taxes and gaps in price.")

# ------------------------------------------------------------
# 7. STOCK PRICE VIEWER
# ------------------------------------------------------------
elif page == "Stock price viewer":
    hero("Stock price viewer", "Load historical adjusted prices using Yahoo Finance.")
    ticker = st.text_input("Ticker", "RELIANCE.NS").strip().upper()
    c1, c2 = st.columns(2)
    with c1:
        start = st.date_input("Start date", date.today() - timedelta(days=365))
    with c2:
        end = st.date_input("End date", date.today())
    if st.button("Load price history"):
        if start >= end:
            st.error("Start date must be earlier than end date.")
        else:
            data = get_history(ticker, start, end)
            if data.empty:
                st.error("No price data found. Check the ticker and date range, then try again.")
            else:
                st.metric("Latest available close", money(float(data["Close"].iloc[-1])))
                st.plotly_chart(chart_style(px.line(data.reset_index(), x="Date", y="Close", title=f"{ticker} adjusted close")), use_container_width=True)
                st.dataframe(data.tail(10), use_container_width=True)
    st.caption("Examples: RELIANCE.NS, TCS.NS, INFY.NS, ^NSEI. Data availability depends on Yahoo Finance.")

# ------------------------------------------------------------
# 8. COMPARE STOCKS
# ------------------------------------------------------------
elif page == "Compare stocks":
    hero("Compare stocks", "Compare price performance from a common starting point.")
    default_tickers = ["RELIANCE.NS", "TCS.NS", "INFY.NS"]
    tickers = st.multiselect("Choose tickers", options=default_tickers + ["HDFCBANK.NS", "ICICIBANK.NS", "ITC.NS", "SBIN.NS"], default=default_tickers)
    period = st.selectbox("Period", ["6 months", "1 year", "2 years", "5 years"])
    days = {"6 months": 183, "1 year": 365, "2 years": 730, "5 years": 1825}[period]
    if st.button("Compare selected stocks"):
        if not tickers:
            st.warning("Select at least one ticker.")
        else:
            start, end = date.today() - timedelta(days=days), date.today() + timedelta(days=1)
            series = {}
            for symbol in tickers:
                d = get_history(symbol, start, end)
                if not d.empty:
                    close = d["Close"].dropna()
                    if len(close) > 1:
                        series[symbol] = close / close.iloc[0] * 100
            if not series:
                st.error("No usable data was returned for the selected tickers.")
            else:
                compare = pd.concat(series, axis=1).dropna(how="all")
                st.plotly_chart(chart_style(px.line(compare, title="Normalized performance (start = 100)")), use_container_width=True)
                st.caption("A value of 110 means the price is 10% above its first available observation in the selected period.")

# ------------------------------------------------------------
# 9. MOVING AVERAGE EXPLORER
# ------------------------------------------------------------
elif page == "Moving average explorer":
    hero("Moving average explorer", "Explore trend direction and moving-average crossovers.")
    ticker = st.text_input("Ticker for moving averages", "RELIANCE.NS").strip().upper()
    fast_window = st.slider("Short moving average (days)", 5, 100, 20)
    slow_window = st.slider("Long moving average (days)", 20, 250, 50)
    if st.button("Explore moving averages"):
        if fast_window >= slow_window:
            st.error("The short moving-average window should be smaller than the long window.")
        else:
            start, end = date.today() - timedelta(days=slow_window * 3), date.today() + timedelta(days=1)
            data = get_history(ticker, start, end)
            if data.empty or len(data) < slow_window:
                st.error("Not enough price history. Check the ticker or choose a shorter long moving-average window.")
            else:
                result = data[["Close"]].copy()
                result["Short MA"] = result["Close"].rolling(fast_window).mean()
                result["Long MA"] = result["Close"].rolling(slow_window).mean()
                result["Signal"] = np.where(result["Short MA"] > result["Long MA"], "Short MA above Long MA", "Short MA below Long MA")
                st.plotly_chart(chart_style(px.line(result.reset_index(), x="Date", y=["Close", "Short MA", "Long MA"], title=f"{ticker}: moving averages")), use_container_width=True)
                prev = result.iloc[-2] if len(result) > 1 else result.iloc[-1]
                last = result.iloc[-1]
                if prev["Short MA"] <= prev["Long MA"] and last["Short MA"] > last["Long MA"]:
                    st.success("Latest observation shows a bullish crossover.")
                elif prev["Short MA"] >= prev["Long MA"] and last["Short MA"] < last["Long MA"]:
                    st.warning("Latest observation shows a bearish crossover.")
                else:
                    st.info(f"Latest relationship: {last['Signal']}. No new crossover on the latest observation.")
    st.caption("Moving-average crossovers are historical signals, not guaranteed predictions.")

# ------------------------------------------------------------
# 10. WATCHLIST
# ------------------------------------------------------------
elif page == "Watchlist":
    hero("Your watchlist", "Keep an eye on selected tickers and their latest available prices.")
    if "watchlist" not in st.session_state:
        st.session_state.watchlist = ["RELIANCE.NS", "TCS.NS"]
    with st.form("add_watchlist_form"):
        new_ticker = st.text_input("Add ticker (e.g. INFY.NS)").strip().upper()
        add = st.form_submit_button("Add to watchlist")
    if add and new_ticker:
        if new_ticker not in st.session_state.watchlist:
            st.session_state.watchlist.append(new_ticker)
        else:
            st.info("That ticker is already in your watchlist.")
    if st.session_state.watchlist:
        for symbol in list(st.session_state.watchlist):
            row = st.columns([3, 2, 1])
            row[0].write(f"**{symbol}**")
            price = latest_price(symbol)
            row[1].write(money(price) if price is not None else "Price unavailable")
            if row[2].button("Remove", key=f"remove_{symbol}"):
                st.session_state.watchlist.remove(symbol)
                st.rerun()
    else:
        st.info("Your watchlist is empty. Add a ticker above.")

# ------------------------------------------------------------
# 11. PAPER-TRADING PORTFOLIO
# ------------------------------------------------------------
elif page == "Paper-trading portfolio":
    hero("Paper-trading portfolio", "Practise buying and selling with virtual money. No real orders are placed.")
    if "cash" not in st.session_state:
        st.session_state.cash = 100000.0
    if "holdings" not in st.session_state:
        st.session_state.holdings = {}  # ticker -> quantity and average cost
    st.metric("Available virtual cash", money(st.session_state.cash))
    with st.form("paper_trade_form"):
        t1, t2, t3 = st.columns(3)
        with t1:
            symbol = st.text_input("Ticker", "RELIANCE.NS").strip().upper()
        with t2:
            side = st.selectbox("Action", ["Buy", "Sell"])
        with t3:
            units = st.number_input("Quantity", min_value=1, value=1, step=1)
        price = st.number_input("Execution price (₹)", min_value=.01, value=1000.0, step=1.0)
        submitted = st.form_submit_button("Place paper trade")
    if submitted and symbol:
        value = units * price
        current = st.session_state.holdings.get(symbol, {"qty": 0, "avg": 0.0})
        if side == "Buy":
            if value > st.session_state.cash:
                st.error("Not enough virtual cash for this purchase.")
            else:
                new_qty = current["qty"] + units
                new_avg = ((current["qty"] * current["avg"]) + value) / new_qty
                st.session_state.holdings[symbol] = {"qty": new_qty, "avg": new_avg}
                st.session_state.cash -= value
                st.success(f"Paper buy recorded: {units} {symbol}.")
        elif units > current["qty"]:
            st.error("You cannot sell more shares than you hold.")
        else:
            remaining = current["qty"] - units
            st.session_state.cash += value
            if remaining == 0:
                del st.session_state.holdings[symbol]
            else:
                st.session_state.holdings[symbol] = {"qty": remaining, "avg": current["avg"]}
            st.success(f"Paper sell recorded: {units} {symbol}.")
    if st.button("Reset paper portfolio"):
        st.session_state.cash = 100000.0
        st.session_state.holdings = {}
        st.rerun()
    if st.session_state.holdings:
        rows = []
        for symbol, holding in st.session_state.holdings.items():
            live = latest_price(symbol)
            market = live if live is not None else holding["avg"]
            qty_held = holding["qty"]
            cost = holding["avg"] * qty_held
            value = market * qty_held
            rows.append({
                "Ticker": symbol,
                "Quantity": qty_held,
                "Average cost": holding["avg"],
                "Latest price": market,
                "Market value": value,
                "Unrealized P&L": value - cost,
            })
        portfolio = pd.DataFrame(rows)
        total_value = float(portfolio["Market value"].sum())
        total_cost = float((portfolio["Average cost"] * portfolio["Quantity"]).sum())
        a, b, c = st.columns(3)
        a.metric("Holdings market value", money(total_value))
        b.metric("Unrealized P&L", money(total_value - total_cost), delta=f"{total_value-total_cost:+,.2f}")
        c.metric("Total portfolio value", money(st.session_state.cash + total_value))
        st.dataframe(portfolio, use_container_width=True, hide_index=True)
        if total_value > 0:
            fig = px.pie(portfolio, names="Ticker", values="Market value", hole=.55, title="Holdings allocation")
            st.plotly_chart(chart_style(fig, 320), use_container_width=True)
    else:
        st.info("No holdings yet. Place a paper buy to start your practice portfolio.")

st.divider()
st.markdown(
    '<p class="small-note">FINORA · Educational use only · Market data is supplied by Yahoo Finance and may be delayed, incomplete or unavailable.</p>',
    unsafe_allow_html=True,
)