"""Streamlit Stock Market Viewer powered by yfinance."""

from __future__ import annotations

from dataclasses import dataclass

import altair as alt
import pandas as pd
import streamlit as st
import yfinance as yf

TIME_PERIODS: dict[str, dict[str, str]] = {
    "1 day": {"period": "1d", "interval": "5m"},
    "1 week": {"period": "5d", "interval": "1h"},
    "1 month": {"period": "1mo", "interval": "1d"},
    "1 year": {"period": "1y", "interval": "1d"},
    "5 years": {"period": "5y", "interval": "1d"},
    "10 years": {"period": "10y", "interval": "1d"},
    "max": {"period": "max", "interval": "1d"},
}

PRICE_COLUMNS = ["Open", "High", "Low", "Close"]
TABLE_COLUMNS = ["Date", "Open", "High", "Low", "Close", "Volume"]


@dataclass
class StockFetchResult:
    """Result container for a stock data lookup."""

    status: str  # "ok" | "no_data" | "invalid_ticker" | "error"
    ticker: str
    company_name: str = ""
    currency: str = ""
    data: pd.DataFrame | None = None
    error_message: str = ""


def _safe_get_info(ticker_obj: yf.Ticker) -> dict:
    """Safely fetch ticker info dictionary without raising on HTTP/parse failures."""
    try:
        info = ticker_obj.info
        return info if isinstance(info, dict) else {}
    except Exception:
        return {}


def _is_valid_ticker_info(info: dict) -> bool:
    """Return True when yfinance info contains real security metadata."""
    identity_keys = ("longName", "shortName", "quoteType", "regularMarketPrice", "currency")
    return any(info.get(key) not in (None, "") for key in identity_keys)


def _fetch_history(ticker_obj: yf.Ticker, period: str, interval: str) -> pd.DataFrame:
    """Fetch price history and fall back to daily interval when intraday is unavailable."""
    try:
        hist = ticker_obj.history(period=period, interval=interval)
    except Exception:
        hist = pd.DataFrame()

    if hist.empty and interval != "1d":
        try:
            hist = ticker_obj.history(period=period, interval="1d")
        except Exception:
            hist = pd.DataFrame()

    return hist


def fetch_stock_data(ticker_symbol: str, period_label: str) -> StockFetchResult:
    """Fetch stock history and company metadata for a ticker and selected period."""
    cleaned = ticker_symbol.strip().upper()
    if not cleaned:
        return StockFetchResult(status="invalid_ticker", ticker="")

    if period_label not in TIME_PERIODS:
        return StockFetchResult(
            status="error",
            ticker=cleaned,
            error_message=f"Unsupported time period: {period_label}",
        )

    config = TIME_PERIODS[period_label]
    ticker_obj = yf.Ticker(cleaned)

    info = _safe_get_info(ticker_obj)
    hist = _fetch_history(ticker_obj, config["period"], config["interval"])

    if not hist.empty:
        company_name = info.get("longName") or info.get("shortName") or cleaned
        currency = info.get("currency") or ""
        return StockFetchResult(
            status="ok",
            ticker=cleaned,
            company_name=str(company_name),
            currency=str(currency),
            data=hist,
        )

    # Distinguish a valid ticker lacking data for this period from an invalid symbol.
    has_valid_info = _is_valid_ticker_info(info)
    if not has_valid_info and config["period"] != "max":
        max_hist = _fetch_history(ticker_obj, "max", "1d")
        has_valid_info = not max_hist.empty

    if has_valid_info:
        company_name = info.get("longName") or info.get("shortName") or cleaned
        return StockFetchResult(
            status="no_data",
            ticker=cleaned,
            company_name=str(company_name),
        )

    return StockFetchResult(status="invalid_ticker", ticker=cleaned)


@st.cache_data(ttl=300, show_spinner=False)
def get_cached_stock_data(ticker_symbol: str, period_label: str) -> StockFetchResult:
    """Cached wrapper around fetch_stock_data for responsive slider interactions."""
    return fetch_stock_data(ticker_symbol, period_label)


def prepare_stock_dataframe(hist: pd.DataFrame) -> pd.DataFrame:
    """Normalize yfinance history into a clean DataFrame with Date, OHLC, and Volume."""
    df = hist.copy().reset_index()

    # Intraday histories use 'Datetime' as the index name; unify to 'Date'.
    if "Datetime" in df.columns and "Date" not in df.columns:
        df = df.rename(columns={"Datetime": "Date"})

    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"])
        if df["Date"].dt.tz is not None:
            df["Date"] = df["Date"].dt.tz_localize(None)

    available_cols = [col for col in TABLE_COLUMNS if col in df.columns]
    df = df[available_cols].copy()

    for col in PRICE_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").round(2)

    if "Volume" in df.columns:
        df["Volume"] = pd.to_numeric(df["Volume"], errors="coerce").fillna(0).astype("int64")

    return df


def compute_trend_summary(df: pd.DataFrame) -> dict[str, float | str]:
    """Compute latest close, absolute/percentage change, high, low, and trend label."""
    closes = df["Close"].dropna()
    start_price = float(closes.iloc[0])
    latest_price = float(closes.iloc[-1])
    change = latest_price - start_price
    pct_change = (change / start_price * 100.0) if start_price != 0 else 0.0

    if change > 0:
        direction = "Upward"
    elif change < 0:
        direction = "Downward"
    else:
        direction = "Flat"

    period_high = float(df["High"].max()) if "High" in df.columns else float(closes.max())
    period_low = float(df["Low"].min()) if "Low" in df.columns else float(closes.min())

    return {
        "latest_price": latest_price,
        "change": change,
        "pct_change": pct_change,
        "direction": direction,
        "period_high": period_high,
        "period_low": period_low,
    }


def build_trend_chart(
    df: pd.DataFrame,
    company_name: str,
    ticker: str,
    period_label: str,
    currency: str = "",
) -> alt.Chart:
    """Build an interactive Altair area/line chart for the stock price trend."""
    is_up = float(df["Close"].iloc[-1]) >= float(df["Close"].iloc[0])
    line_color = "#16a34a" if is_up else "#dc2626"
    y_title = f"Close Price ({currency})" if currency else "Close Price"

    base = alt.Chart(df).encode(
        x=alt.X("Date:T", title="Date"),
        y=alt.Y(
            "Close:Q",
            title=y_title,
            scale=alt.Scale(zero=False),
        ),
        tooltip=[
            alt.Tooltip("Date:T", title="Date", format="%Y-%m-%d %H:%M"),
            alt.Tooltip("Open:Q", title="Open", format=",.2f"),
            alt.Tooltip("High:Q", title="High", format=",.2f"),
            alt.Tooltip("Low:Q", title="Low", format=",.2f"),
            alt.Tooltip("Close:Q", title="Close", format=",.2f"),
            alt.Tooltip("Volume:Q", title="Volume", format=","),
        ],
    )

    area = base.mark_area(opacity=0.15, color=line_color)
    line = base.mark_line(color=line_color, strokeWidth=2)

    return (
        (area + line)
        .properties(
            title=f"{company_name} ({ticker}) — Stock Price Trend ({period_label})",
            height=380,
        )
        .interactive()
    )


def render_app() -> None:
    """Render the single-page Streamlit stock viewer application."""
    st.set_page_config(
        page_title="Stock Price Viewer",
        page_icon="📈",
        layout="wide",
    )

    st.title("📈 Stock Data & Price Trend Viewer")
    st.caption("Enter a company ticker symbol and select a time period to inspect stock history and price trends.")

    if "active_ticker" not in st.session_state:
        st.session_state["active_ticker"] = ""
    if "submitted" not in st.session_state:
        st.session_state["submitted"] = False

    input_col, button_col = st.columns([4, 1], vertical_alignment="bottom")
    with input_col:
        ticker_input = st.text_input(
            "Ticker Symbol",
            placeholder="e.g., AAPL, MSFT, GOOGL, TSLA",
            help="Enter a stock ticker symbol recognized by Yahoo Finance.",
        )
    with button_col:
        get_data_clicked = st.button("Get Stock Data", type="primary", width="stretch")

    if get_data_clicked:
        st.session_state["active_ticker"] = ticker_input.strip().upper()
        st.session_state["submitted"] = True

    selected_period = st.select_slider(
        "Select Time Period",
        options=list(TIME_PERIODS.keys()),
        value="1 month",
    )

    if not st.session_state["submitted"]:
        st.info("Enter a ticker symbol above and click **Get Stock Data** to view stock prices and trends.")
        return

    active_ticker = st.session_state["active_ticker"]
    if not active_ticker:
        st.error("Invalid ticker symbol")
        return

    with st.spinner(f"Fetching stock data for {active_ticker}..."):
        result = get_cached_stock_data(active_ticker, selected_period)

    if result.status == "invalid_ticker":
        st.error("Invalid ticker symbol")
        return

    if result.status == "no_data":
        st.subheader(f"{result.company_name} ({result.ticker})")
        st.warning("No data available for the selected time period")
        return

    if result.status == "error" or result.data is None:
        st.error(result.error_message or "Unable to retrieve stock data.")
        return

    df = prepare_stock_dataframe(result.data)
    if df.empty or "Close" not in df.columns:
        st.subheader(f"{result.company_name} ({result.ticker})")
        st.warning("No data available for the selected time period")
        return

    # Company Name & Trend Overview
    st.divider()
    st.subheader(f"{result.company_name} ({result.ticker})")

    trend = compute_trend_summary(df)
    currency_prefix = "$" if result.currency == "USD" else (f"{result.currency} " if result.currency else "")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Latest Close",
        f"{currency_prefix}{trend['latest_price']:,.2f}",
        f"{trend['change']:+,.2f} ({trend['pct_change']:+.2f}%)",
    )
    m2.metric("Stock Price Trend", str(trend["direction"]))
    m3.metric("Period High", f"{currency_prefix}{trend['period_high']:,.2f}")
    m4.metric("Period Low", f"{currency_prefix}{trend['period_low']:,.2f}")

    # Stock Price Trend Graph
    chart = build_trend_chart(df, result.company_name, result.ticker, selected_period, result.currency)
    st.altair_chart(chart, width="stretch")

    # Stock Data Table (most recent rows first)
    st.subheader("Stock Data")
    display_df = df.sort_values(by="Date", ascending=False).reset_index(drop=True)
    is_intraday = selected_period in ("1 day", "1 week")
    date_format = "YYYY-MM-DD HH:mm" if is_intraday else "YYYY-MM-DD"

    st.dataframe(
        display_df,
        width="stretch",
        hide_index=True,
        column_config={
            "Date": st.column_config.DatetimeColumn("Date", format=date_format),
            "Open": st.column_config.NumberColumn("Open", format="%.2f"),
            "High": st.column_config.NumberColumn("High", format="%.2f"),
            "Low": st.column_config.NumberColumn("Low", format="%.2f"),
            "Close": st.column_config.NumberColumn("Close", format="%.2f"),
            "Volume": st.column_config.NumberColumn("Volume", format="%d"),
        },
    )


if __name__ == "__main__":
    render_app()
