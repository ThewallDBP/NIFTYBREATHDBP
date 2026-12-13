import datetime
import math
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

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


# ==============================================================================
# TECHNICAL & SCREENER FUNCTIONS
# ==============================================================================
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


# ==============================================================================
# ASTRONOMICAL & 54-DAY CYCLE FUNCTIONS (ZERO-DEPENDENCY)
# ==============================================================================
def julian_day(dt: datetime.datetime) -> float:
    """Convert UTC datetime to Julian Day."""
    a = (14 - dt.month) // 12
    y = dt.year + 4800 - a
    m = dt.month + 12 * a - 3
    jdn = (
        dt.day
        + (153 * m + 2) // 5
        + 365 * y
        + y // 4
        - y // 100
        + y // 400
        - 32045
    )
    day_fraction = (dt.hour - 12) / 24.0 + dt.minute / 1440.0 + dt.second / 86400.0
    return jdn + day_fraction


def moon_illumination(dt: datetime.datetime) -> float:
    """Return lunar illuminated fraction (0.0 = New Moon, 1.0 = Full Moon)."""
    jd = julian_day(dt)
    T = (jd - 2451545.0) / 36525.0

    D = (
        297.8501921
        + 445267.1114034 * T
        - 0.0018819 * T**2
        + T**3 / 545868.0
        - T**4 / 113065000.0
    )
    M = 357.5291092 + 35999.0502909 * T - 0.0001536 * T**2 + T**3 / 24490000.0
    M_prime = (
        134.9633964
        + 477198.8675055 * T
        + 0.0087414 * T**2
        + T**3 / 69699.0
        - T**4 / 14712000.0
    )

    D_rad, M_rad, Mp_rad = map(math.radians, (D, M, M_prime))

    i = (
        180.0
        - (D % 360.0)
        - 6.289 * math.sin(Mp_rad)
        + 2.100 * math.sin(M_rad)
        - 1.274 * math.sin(2 * D_rad - Mp_rad)
        - 0.658 * math.sin(2 * D_rad)
        - 0.214 * math.sin(2 * Mp_rad)
        - 0.110 * math.sin(D_rad)
    )
    return (1.0 + math.cos(math.radians(i))) / 2.0


def solar_ecliptic_longitude(dt: datetime.datetime) -> float:
    """Return apparent solar ecliptic longitude in degrees [0, 360)."""
    jd = julian_day(dt)
    n = jd - 2451545.0
    L = (280.460 + 0.9856474 * n) % 360.0
    g = math.radians((357.528 + 0.9856003 * n) % 360.0)
    lam = L + 1.915 * math.sin(g) + 0.020 * math.sin(2 * g)
    return lam % 360.0


def find_seasonal_events(
    start_dt: datetime.datetime, end_dt: datetime.datetime
) -> list[tuple[datetime.datetime, str]]:
    """Detect Equinoxes and Solstices by tracking solar ecliptic longitude crossings."""
    targets = [
        (0.0, "Vernal Equinox"),
        (90.0, "Longest Day (Summer Solstice)"),
        (180.0, "Autumnal Equinox"),
        (270.0, "Longest Night (Winter Solstice)"),
    ]
    events = []
    step = datetime.timedelta(hours=6)
    curr = start_dt
    prev_lon = solar_ecliptic_longitude(curr)

    while curr <= end_dt:
        nxt = curr + step
        curr_lon = solar_ecliptic_longitude(nxt)
        for deg, label in targets:
            if deg == 0.0:
                crossed = prev_lon > 350.0 and curr_lon < 10.0
            else:
                crossed = prev_lon <= deg < curr_lon
            if crossed:
                events.append((nxt, label))
        prev_lon = curr_lon
        curr = nxt
    return events


def build_lunar_cycle_figure(start_date: datetime.datetime, num_54_day_cycles: int):
    """Build Matplotlib figure for Moon cycles, Equinoxes/Solstices, and 54-day multiples."""
    total_days = num_54_day_cycles * 54
    end_date = start_date + datetime.timedelta(days=total_days)

    dates = [start_date + datetime.timedelta(days=i) for i in range(total_days + 1)]
    illumination = np.array([moon_illumination(d) for d in dates])

    full_moons = [
        dates[i]
        for i in range(1, len(illumination) - 1)
        if illumination[i] > illumination[i - 1]
        and illumination[i] >= illumination[i + 1]
        and illumination[i] > 0.95
    ]
    new_moons = [
        dates[i]
        for i in range(1, len(illumination) - 1)
        if illumination[i] < illumination[i - 1]
        and illumination[i] <= illumination[i + 1]
        and illumination[i] < 0.05
    ]

    events = find_seasonal_events(start_date, end_date)
    intervals_54 = [
        start_date + datetime.timedelta(days=54 * i)
        for i in range(num_54_day_cycles + 1)
    ]

    fig, ax = plt.subplots(figsize=(16, 6))

    ax.plot(
        dates,
        illumination,
        color="#2b5c8f",
        linewidth=2,
        label="Moon Illumination (1 = Full, 0 = New)",
    )
    ax.fill_between(dates, illumination, color="#2b5c8f", alpha=0.12)

    ax.scatter(
        full_moons,
        [1.0] * len(full_moons),
        color="#f5b041",
        edgecolors="black",
        zorder=5,
        s=50,
        label="Full Moon",
    )
    ax.scatter(
        new_moons,
        [0.0] * len(new_moons),
        color="#1c2833",
        zorder=5,
        s=50,
        label="No Moon (New Moon)",
    )

    for idx, dt in enumerate(intervals_54):
        ax.axvline(dt, color="purple", linestyle="--", alpha=0.6, linewidth=1.2)
        ax.text(
            dt,
            1.04,
            f"+{idx * 54}d",
            rotation=90,
            verticalalignment="bottom",
            horizontalalignment="center",
            fontsize=8,
            color="purple",
        )

    event_colors = {
        "Vernal Equinox": "#27ae60",
        "Autumnal Equinox": "#d35400",
        "Longest Day (Summer Solstice)": "#e74c3c",
        "Longest Night (Winter Solstice)": "#2980b9",
    }

    plotted_labels = set()
    for dt, label in events:
        lbl = label if label not in plotted_labels else None
        plotted_labels.add(label)
        ax.axvline(
            dt, color=event_colors[label], linestyle="-", linewidth=1.8, alpha=0.85, label=lbl
        )
        ax.text(
            dt,
            -0.06,
            label.split(" (")[0],
            rotation=90,
            verticalalignment="top",
            horizontalalignment="center",
            fontsize=8,
            color=event_colors[label],
            fontweight="bold",
        )

    ax.set_ylim(-0.22, 1.18)
    ax.set_xlim(start_date, end_date)
    ax.set_ylabel("Lunar Illumination Fraction")
    ax.set_title(
        f"Lunar Cycle, Equinoxes/Solstices & 54-Day Intervals (from {start_date.strftime('%d.%m.%Y')})",
        pad=25,
        fontsize=13,
        fontweight="bold",
    )

    ax.set_xticks(intervals_54)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m.%Y"))
    plt.xticks(rotation=45, ha="right", fontsize=9)
    ax.plot([], [], color="purple", linestyle="--", label="54-Day Multiple (Half of 108)")

    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 1.0), ncol=2, fontsize=8.5, framealpha=0.9)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    plt.tight_layout()
    return fig


# ==============================================================================
# STREAMLIT UI
# ==============================================================================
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

st.divider()

# --- SECTION 4: LUNAR CYCLE, EQUINOX/SOLSTICE & 54-DAY INTERVALS ---
st.subheader("Lunar Cycle, Equinox/Solstice & 54-Day Time Cycles")

ctrl_col1, ctrl_col2 = st.columns([1, 2])
with ctrl_col1:
    anchor_date = st.date_input(
        "Anchor Date (DD.MM.YYYY)",
        value=datetime.date(1986, 2, 1),
        min_value=datetime.date(1900, 1, 1),
        max_value=datetime.date(2100, 12, 31),
    )
with ctrl_col2:
    cycles_count = st.slider(
        "Number of 54-Day Cycles (Half of 108)",
        min_value=4,
        max_value=30,
        value=14,
    )

anchor_dt = datetime.datetime.combine(anchor_date, datetime.time.min)
lunar_fig = build_lunar_cycle_figure(anchor_dt, cycles_count)
st.pyplot(lunar_fig)
plt.close(lunar_fig)
