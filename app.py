import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np

st.set_page_config(page_title="Nifty 50 Technical & RS22 Screener", layout="wide")

NIFTY_50_TICKERS = [
    "ADANIENT.NS", "ADANIPORTS.NS", "APOLLOHOSP.NS", "ASIANPAINT.NS", "AXISBANK.NS",
    "BAJAJ-AUTO.NS", "BAJFINANCE.NS", "BAJAJFINSV.NS", "BEL.NS", "BHARTIARTL.NS",
    "INDIGO.NS", "BRITANNIA.NS", "CIPLA.NS", "COALINDIA.NS", "DRREDDY.NS",
    "EICHERMOT.NS", "GRASIM.NS", "HCLTECH.NS", "HDFCBANK.NS", "HDFCLIFE.NS",
    "HEROMOTOCO.NS", "HINDALCO.NS", "HINDUNILVR.NS", "ICICIBANK.NS", "INDUSINDBK.NS",
    "INFY.NS", "ITC.NS", "JSWSTEEL.NS", "KOTAKBANK.NS", "LT.NS",
    "M&M.NS", "MARUTI.NS", "NESTLEIND.NS", "NTPC.NS", "ONGC.NS",
    "POWERGRID.NS", "RELIANCE.NS", "SBILIFE.NS", "SHRIRAMFIN.NS", "SBIN.NS",
    "SUNPHARMA.NS", "TCS.NS", "TATACONSUM.NS", "TATAMOTORS.NS", "TATASTEEL.NS",
    "TECHM.NS", "TITAN.NS", "TRENT.NS", "ULTRACEMCO.NS", "ETERNAL.NS", "BSE.NS"
]

# Top 10 Nifty 50 constituents & approximate NSE weights (as decimals)
TOP_10_WEIGHTS = {
    "HDFCBANK.NS": 0.1109,
    "ICICIBANK.NS": 0.0999,
    "RELIANCE.NS": 0.0765,
    "BHARTIARTL.NS": 0.0540,
    "LT.NS": 0.0407,
    "SBIN.NS": 0.0398,
    "INFY.NS": 0.0346,
    "AXISBANK.NS": 0.0331,
    "KOTAKBANK.NS": 0.0312,
    "M&M.NS": 0.0259,
}

BENCHMARK = "^NSEI"

def calculate_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))

@st.cache_data(ttl=900)
def scan_nifty50():
    all_tickers = list(set(NIFTY_50_TICKERS + list(TOP_10_WEIGHTS.keys()) + [BENCHMARK]))
    data = yf.download(all_tickers, period="18mo", interval="1d", group_by="ticker", progress=False)

    benchmark_close = data[BENCHMARK]["Close"].dropna()
    nifty_prev_close = float(benchmark_close.iloc[-2])
    nifty_live = float(benchmark_close.iloc[-1])
    nifty_total_change = nifty_live - nifty_prev_close
    benchmark_ret_22 = (nifty_live / float(benchmark_close.iloc[-23])) - 1

    # 1. Full Screener Calculations
    results = []
    for ticker in NIFTY_50_TICKERS:
        try:
            df = data[ticker].dropna(subset=["Close"]).copy()
            if len(df) < 200:
                continue

            close = df["Close"]
            latest_close = float(close.iloc[-1])
            prev_close = float(close.iloc[-2])
            daily_chg_pct = ((latest_close - prev_close) / prev_close) * 100

            sma20 = close.rolling(20).mean().iloc[-1]
            sma50 = close.rolling(50).mean().iloc[-1]
            sma100 = close.rolling(100).mean().iloc[-1]
            sma200 = close.rolling(200).mean().iloc[-1]

            rsi = calculate_rsi(close, period=14).iloc[-1]

            stock_ret_22 = (latest_close / float(close.iloc[-23])) - 1
            rs22_pct = (((1 + stock_ret_22) / (1 + benchmark_ret_22)) - 1) * 100

            results.append({
                "Symbol": ticker.replace(".NS", ""),
                "Close": round(latest_close, 2),
                "Day_Chg_%": round(daily_chg_pct, 2),
                "vs_SMA20": "Above" if latest_close > sma20 else "Below",
                "vs_SMA50": "Above" if latest_close > sma50 else "Below",
                "vs_SMA100": "Above" if latest_close > sma100 else "Below",
                "vs_SMA200": "Above" if latest_close > sma200 else "Below",
                "RSI_14": round(float(rsi), 2),
                "RSI_40": "Above" if rsi > 40 else "Below",
                "RSI_50": "Above" if rsi > 50 else "Below",
                "RSI_60": "Above" if rsi > 60 else "Below",
                "RS22_%": round(float(rs22_pct), 2),
                "RS22_Status": "Outperforming" if rs22_pct > 0 else "Underperforming"
            })
        except Exception:
            continue

    df_results = pd.DataFrame(results)
    if not df_results.empty:
        df_results.sort_values(by="RS22_%", ascending=False, inplace=True)

    # 2. Top 10 Point Contribution Calculations
    top10_rows = []
    for ticker, weight in TOP_10_WEIGHTS.items():
        try:
            close = data[ticker]["Close"].dropna()
            prev_close = float(close.iloc[-2])
            curr_price = float(close.iloc[-1])
            pct_change = (curr_price - prev_close) / prev_close
            pts_contribution = weight * pct_change * nifty_prev_close

            top10_rows.append({
                "Stock": ticker.replace(".NS", ""),
                "Weight (%)": round(weight * 100, 2),
                "Close": round(curr_price, 2),
                "Chg (%)": round(pct_change * 100, 2),
                "Nifty Pts": round(pts_contribution, 2)
            })
        except Exception:
            continue

    df_top10 = pd.DataFrame(top10_rows)
    if not df_top10.empty:
        df_top10.sort_values(by="Nifty Pts", ascending=False, inplace=True)

    nifty_summary = {
        "live": round(nifty_live, 2),
        "prev_close": round(nifty_prev_close, 2),
        "total_pts": round(nifty_total_change, 2),
        "total_pct": round((nifty_total_change / nifty_prev_close) * 100, 2)
    }

    return df_results, df_top10, nifty_summary

# --- STREAMLIT UI ---
st.title("Nifty 50 Technical, RS22 & Heavyweight Screener")

if st.button("Refresh Live Data"):
    st.cache_data.clear()

with st.spinner("Fetching Nifty 50 market data..."):
    screener_df, top10_df, nifty_summary = scan_nifty50()

if screener_df.empty:
    st.error("Unable to fetch market data right now. Try refreshing in a moment.")
else:
    # --- SECTION 1: TECHNICAL BREADTH SUMMARY ---
    st.subheader("Market Breadth Summary")
    cols = st.columns(7)
    breadth_cols = ["vs_SMA20", "vs_SMA50", "vs_SMA100", "vs_SMA200", "RSI_40", "RSI_50", "RSI_60"]
    for idx, col_name in enumerate(breadth_cols):
        above_count = int((screener_df[col_name] == "Above").sum())
        cols[idx].metric(label=col_name, value=f"{above_count} / {len(screener_df)} Above")

    st.divider()

    # --- SECTION 2: TOP 10 HEAVYWEIGHT POINT CONTRIBUTION ---
    st.subheader("Nifty 50 Point Contribution (Top 10 vs. Rest 40)")

    top10_pts = round(float(top10_df["Nifty Pts"].sum()), 2)
    rest40_pts = round(nifty_summary["total_pts"] - top10_pts, 2)

    m_col1, m_col2, m_col3, m_col4 = st.columns(4)
    m_col1.metric(
        label="Nifty 50 Spot",
        value=f"{nifty_summary['live']:,.2f}",
        delta=f"{nifty_summary['total_pts']:+.2f} pts ({nifty_summary['total_pct']:+.2f}%)"
    )
    m_col2.metric(
        label="Top 10 Heavyweights",
        value=f"{top10_pts:+.2f} pts",
        delta="54.66% Index Weight",
        delta_color="off"
    )
    m_col3.metric(
        label="Remaining 40 Stocks",
        value=f"{rest40_pts:+.2f} pts",
        delta="45.34% Index Weight",
        delta_color="off"
    )

    # Share of move calculation
    if abs(nifty_summary["total_pts"]) >= 10:
        top10_share = (top10_pts / nifty_summary["total_pts"]) * 100
        m_col4.metric(
            label="Top 10 Share of Move",
            value=f"{top10_share:.1f}%"
        )
        if top10_share > 75 and (top10_pts * rest40_pts <= 0 or abs(rest40_pts) < abs(top10_pts) * 0.25):
            st.warning(
                f"Narrow Breadth Alert: Top 10 heavyweights are driving {top10_share:.1f}% "
                f"({top10_pts:+.2f} pts) of Nifty's move while the remaining 40 stocks contribute only {rest40_pts:+.2f} pts."
            )
    else:
        m_col4.metric(label="Top 10 Share of Move", value="Flat Index")

    with st.expander("View Top 10 Heavyweight Breakdown", expanded=True):
        st.dataframe(top10_df, use_container_width=True, hide_index=True)

    st.divider()

    # --- SECTION 3: FULL SCREENER TABLE ---
    st.subheader("Stock Screener Table")
    st.dataframe(screener_df, use_container_width=True, hide_index=True)

    csv = screener_df.to_csv(index=False).encode("utf-8")
    st.download_button("Download Screener CSV", data=csv, file_name="nifty50_screener.csv", mime="text/csv")
