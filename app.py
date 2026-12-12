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
    all_tickers = NIFTY_50_TICKERS + [BENCHMARK]
    data = yf.download(all_tickers, period="18mo", interval="1d", group_by="ticker", progress=False)

    benchmark_close = data[BENCHMARK]["Close"].dropna()
    benchmark_ret_22 = (benchmark_close.iloc[-1] / benchmark_close.iloc[-23]) - 1

    results = []
    for ticker in NIFTY_50_TICKERS:
        try:
            df = data[ticker].dropna(subset=["Close"]).copy()
            if len(df) < 200:
                continue

            close = df["Close"]
            latest_close = close.iloc[-1]

            sma20 = close.rolling(20).mean().iloc[-1]
            sma50 = close.rolling(50).mean().iloc[-1]
            sma100 = close.rolling(100).mean().iloc[-1]
            sma200 = close.rolling(200).mean().iloc[-1]

            rsi = calculate_rsi(close, period=14).iloc[-1]

            stock_ret_22 = (close.iloc[-1] / close.iloc[-23]) - 1
            rs22_pct = (((1 + stock_ret_22) / (1 + benchmark_ret_22)) - 1) * 100

            results.append({
                "Symbol": ticker.replace(".NS", ""),
                "Close": round(float(latest_close), 2),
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
    return df_results

# --- STREAMLIT UI ---
st.title("Nifty 50 Technical & RS22 Screener")

if st.button("Refresh Live Data"):
    st.cache_data.clear()

with st.spinner("Fetching Nifty 50 market data..."):
    screener_df = scan_nifty50()

if screener_df.empty:
    st.error("Unable to fetch market data right now. Try refreshing in a moment.")
else:
    st.subheader("Market Breadth Summary")
    cols = st.columns(7)
    breadth_cols = ["vs_SMA20", "vs_SMA50", "vs_SMA100", "vs_SMA200", "RSI_40", "RSI_50", "RSI_60"]
    for idx, col_name in enumerate(breadth_cols):
        above_count = int((screener_df[col_name] == "Above").sum())
        cols[idx].metric(label=col_name, value=f"{above_count} / {len(screener_df)} Above")

    st.subheader("Stock Screener Table")
    st.dataframe(screener_df, use_container_width=True, hide_index=True)

    csv = screener_df.to_csv(index=False).encode("utf-8")
    st.download_button("Download CSV", data=csv, file_name="nifty50_screener.csv", mime="text/csv")
import yfinance as yf
import pandas as pd

# Top 10 Nifty 50 constituents & approximate NSE weights (as decimals)
weights = {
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

# Fetch Nifty 50 previous close and current level
nifty = yf.Ticker("^NSEI").history(period="2d")
nifty_prev_close = nifty["Close"].iloc[-2]
nifty_live = nifty["Close"].iloc[-1]
nifty_total_change = nifty_live - nifty_prev_close

# Fetch top 10 stock prices
tickers = list(weights.keys())
data = yf.download(tickers, period="2d", progress=False)["Close"]

rows = []
for ticker, weight in weights.items():
    prev_close = data[ticker].iloc[-2]
    curr_price = data[ticker].iloc[-1]
    pct_change = (curr_price - prev_close) / prev_close
    pts_contribution = weight * pct_change * nifty_prev_close

    rows.append({
        "Stock": ticker.replace(".NS", ""),
        "Weight (%)": round(weight * 100, 2),
        "Chg (%)": round(pct_change * 100, 2),
        "Nifty Pts": round(pts_contribution, 2)
    })

df = pd.DataFrame(rows).sort_values(by="Nifty Pts", ascending=False)
top10_pts = df["Nifty Pts"].sum()
rest40_pts = nifty_total_change - top10_pts

print(df.to_string(index=False))
print("-" * 42)
print(f"Nifty Total Change   : {nifty_total_change:+.2f} pts")
print(f"Top 10 Contribution  : {top10_pts:+.2f} pts")
print(f"Remaining 40 Stocks  : {rest40_pts:+.2f} pts")

