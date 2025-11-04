# streamlit_kospi_recommender.py
# KOSPI200-like Stock Recommendation System (Streamlit, English UI)
# Data via Alpha Vantage (requires API Key). Works with Korean stocks (".KS" suffix).
#
# How to run:
#   1) Get a free key: https://www.alphavantage.co/support/#api-key
#   2) Put it in Streamlit Secrets as ALPHAVANTAGE_API_KEY, or set env var, or paste in the sidebar.
#   3) pip install -r requirements.txt
#   4) streamlit run streamlit_kospi_recommender.py
#
# Notes:
# - Alpha Vantage free tier = 5 requests/minute, 100/day. So don't scan too many tickers at once.
# - Default demo list includes several well-known KOSPI names to avoid hitting rate limits.

import os
import time
import math
import requests
import pandas as pd
import numpy as np
import streamlit as st

AV_ENDPOINT = "https://www.alphavantage.co/query"

# ---------- Utilities ----------
def get_api_key():
    """Fetch API key from Streamlit secrets, environment, or sidebar input."""
    key = st.secrets.get("ALPHAVANTAGE_API_KEY", None) if hasattr(st, "secrets") else None
    key = key or os.getenv("ALPHAVANTAGE_API_KEY")
    if not key:
        key = st.sidebar.text_input("Alpha Vantage API Key", type="password")
    return key

@st.cache_data(show_spinner=False, ttl=60*30)  # cache for 30 min
def fetch_daily(symbol: str, api_key: str) -> pd.DataFrame:
    """Fetch daily adjusted time series for a symbol. Returns DataFrame indexed by date (newest first)."""
    params = {
        "function": "TIME_SERIES_DAILY_ADJUSTED",
        "symbol": symbol,
        "outputsize": "compact",  # last ~100 data points
        "datatype": "json",
        "apikey": api_key,
    }
    r = requests.get(AV_ENDPOINT, params=params, timeout=25)
    r.raise_for_status()
    js = r.json()
    if "Time Series (Daily)" not in js:
        # Could be rate limited or invalid symbol
        note = js.get("Note") or js.get("Error Message") or "Unknown API response"
        raise RuntimeError(f"API returned no data for {symbol}: {note}")
    ts = pd.DataFrame(js["Time Series (Daily)"]).T
    ts.index = pd.to_datetime(ts.index)
    ts = ts.sort_index(ascending=True)  # oldest→newest
    # keep needed columns
    ts = ts.rename(columns={
        "1. open":"open", "2. high":"high", "3. low":"low",
        "4. close":"close", "5. adjusted close":"adj_close",
        "6. volume":"volume"
    })
    ts[["open","high","low","close","adj_close","volume"]] = ts[["open","high","low","close","adj_close","volume"]].apply(pd.to_numeric, errors="coerce")
    return ts

def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ret_1d"] = df["adj_close"].pct_change()
    df["ma20"] = df["adj_close"].rolling(20).mean()
    df["ma60"] = df["adj_close"].rolling(60).mean()
    # Simple trend slope (percent over window)
    def slope_pct(s, win=20):
        if len(s) < win: 
            return np.nan
        x = np.arange(win)
        y = s[-win:]
        # linear regression slope normalized by last price
        A = np.vstack([x, np.ones_like(x)]).T
        m, c = np.linalg.lstsq(A, y, rcond=None)[0]
        return m / y[-1]
    df["trend20"] = df["adj_close"].rolling(20).apply(lambda s: slope_pct(s, 20), raw=False)
    df["trend60"] = df["adj_close"].rolling(60).apply(lambda s: slope_pct(s, 60), raw=False)
    # Volatility (lower is better)
    df["vol20"] = df["ret_1d"].rolling(20).std()
    # 5‑day return
    df["ret_5d"] = df["adj_close"].pct_change(5)
    return df

def score_stock(df: pd.DataFrame, w_trend: float, w_momentum: float, w_vol: float, w_pricepos: float) -> float:
    """Combine normalized features into a single score (higher better)."""
    if df.empty or df["adj_close"].isna().all():
        return np.nan
    latest = df.iloc[-1]
    # Normalize features safely
    trend = np.tanh(100 * (latest.get("trend20", 0) or 0))  # -1..1
    momentum = np.tanh(5 * (latest.get("ret_5d", 0) or 0))  # -1..1
    vol = latest.get("vol20", np.nan)
    vol_score = 0 if (vol is None or np.isnan(vol) or vol==0) else np.tanh(0.5/vol)  # lower vol -> higher score
    # Price vs MA20 position (above MA20 favored)
    if pd.notna(latest.get("ma20")) and latest["ma20"]>0:
        pricepos = np.tanh((latest["adj_close"]/latest["ma20"] - 1) * 5)
    else:
        pricepos = 0
    score = (w_trend*trend + w_momentum*momentum + w_vol*vol_score + w_pricepos*pricepos) / max(1e-6, (w_trend+w_momentum+w_vol+w_pricepos))
    # convert to 0~10
    return round((score+1)*5, 2)

# Default sample list (subset of KOSPI200; append ".KS")
DEFAULT_TICKERS = {
    "NAVER": "035420.KS",
    "Samsung Electronics": "005930.KS",
    "Kakao": "035720.KS",
    "Hyundai Motor": "005380.KS",
    "Samsung C&T": "028260.KS",
    "POSCO Holdings": "005490.KS",
    "LG Chem": "051910.KS",
    "SK Hynix": "000660.KS",
    "KB Financial": "105560.KS",
}

# ---------- UI ----------
st.set_page_config(page_title="KOSPI200 Stock Recommendation (Alpha Vantage)", page_icon="📈", layout="wide")
st.title("📈 KOSPI‑style Stock Recommendation System")
st.caption("Data source: Alpha Vantage (requires API key). This demo scans a subset of KOSPI200 due to free‑tier limits.")

with st.sidebar:
    st.header("Settings")
    st.info("Insert your **Alpha Vantage API Key** below or store it in **Secrets** as `ALPHAVANTAGE_API_KEY`.")
    api_key = get_api_key()
    num_reco = st.slider("Number of recommendations", 3, 10, 5, step=1)
    min_avg_volume = st.number_input("Min 20‑day average volume", min_value=0, value=1000000, step=50000)

    st.subheader("Scoring Weights")
    w_trend = st.slider("Trend (20‑day slope)", 0.0, 3.0, 1.0, 0.1)
    w_momentum = st.slider("Momentum (5‑day return)", 0.0, 3.0, 1.0, 0.1)
    w_vol = st.slider("Stability (low volatility)", 0.0, 3.0, 1.0, 0.1)
    w_pos = st.slider("Price above MA20", 0.0, 3.0, 1.0, 0.1)

    st.subheader("Universe (comma‑separated, Alpha Vantage symbols)")
    default_csv = ", ".join(DEFAULT_TICKERS.values())
    user_csv = st.text_area("Symbols to scan", value=default_csv, height=80, help='Use Alpha Vantage symbols (e.g., "005930.KS"). Avoid >10 symbols on free tier.')

if not api_key:
    st.error("No API key provided. Get one free at https://www.alphavantage.co/support/#api-key and paste it in the sidebar.")
    st.stop()

symbols = [s.strip() for s in user_csv.split(",") if s.strip()]
symbols = symbols[:15]  # safety for rate limit

st.subheader("🔍 Analysis")
rows = []
progress = st.progress(0)
for i, sym in enumerate(symbols, start=1):
    progress.progress(i/len(symbols))
    try:
        df = fetch_daily(sym, api_key)
        df = compute_indicators(df)
        # Basic liquidity filter
        df["vol20_ma"] = df["volume"].rolling(20).mean()
        latest = df.iloc[-1]
        if pd.isna(latest.get("vol20_ma")) or latest["vol20_ma"] < min_avg_volume:
            status = "Skipped (low volume)"
            price = latest.get("adj_close", np.nan)
            score = np.nan
        else:
            score = score_stock(df, w_trend, w_momentum, w_vol, w_pos)
            status = "OK"
            price = latest.get("adj_close", np.nan)
        rows.append({
            "Symbol": sym,
            "Price": round(price,2) if pd.notna(price) else None,
            "Score": score,
            "5D Return %": round(latest.get("ret_5d", np.nan)*100,2) if pd.notna(latest.get("ret_5d", np.nan)) else None,
            "20D Volatility %": round((df['ret_1d'].rolling(20).std().iloc[-1] or np.nan)*100,2) if not df.empty else None,
            "MA20": round(latest.get("ma20", np.nan),2) if pd.notna(latest.get("ma20", np.nan)) else None,
            "Status": status,
        })
    except Exception as e:
        rows.append({"Symbol": sym, "Price": None, "Score": None, "5D Return %": None, "20D Volatility %": None, "MA20": None, "Status": f"Error: {e}"})
        time.sleep(12)  # small pause if rate-limited

    # Handle AV free-tier pacing
    if i < len(symbols):
        time.sleep(12)  # ~5 calls/minute

progress.empty()

df_scores = pd.DataFrame(rows).sort_values(["Score"], ascending=[False], na_position="last").reset_index(drop=True)
st.dataframe(df_scores, use_container_width=True)

top = df_scores.dropna(subset=["Score"]).head(num_reco)
st.subheader("🏅 Top Recommendations")
cols = st.columns(len(top) if len(top)>0 else 1)
for i, (_, r) in enumerate(top.iterrows()):
    with cols[i % len(cols)]:
        st.markdown(f"### {i+1}. {r['Symbol']}")
        st.metric("Current Price", f"{r['Price']:,} KRW" if isinstance(r['Price'], (float,int)) else "N/A")
        st.metric("Score", f"{r['Score']} / 10")
        # Simple buy signals list
        signals = []
        if isinstance(r["Price"], (float,int)) and isinstance(r["MA20"], (float,int)):
            if r["Price"] > r["MA20"]:
                signals.append("Price above 20‑day MA")
        if isinstance(r["5D Return %"], (float,int)) and r["5D Return %"] > 0:
            signals.append("Positive 5‑day momentum")
        if isinstance(r["20D Volatility %"], (float,int)) and r["20D Volatility %"] < 3.0:
            signals.append("Low short‑term volatility")
        if r["Status"] != "OK":
            signals.append(r["Status"])
        if not signals:
            signals = ["Neutral conditions"]
        st.write("**Signals**")
        for s in signals:
            st.write("✅", s)

st.markdown("---")
st.caption("Symbols use **Alpha Vantage** format (KOSPI: append `.KS`). Free tier limits apply. This tool is for educational/demo purposes, **not financial advice**.")
