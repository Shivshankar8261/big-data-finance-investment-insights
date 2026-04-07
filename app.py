import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


st.set_page_config(
    page_title="Big Data in Finance Dashboard",
    page_icon="📊",
    layout="wide",
)

DATA_PATH = "processed_financial_dataset_final.csv"


@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    # Prefer prebuilt parsed date column; fall back to raw date.
    if "date_parsed" in df.columns:
        dt = pd.to_datetime(df["date_parsed"], errors="coerce", dayfirst=True)
    else:
        dt = pd.to_datetime(df["date"], errors="coerce", dayfirst=True)

    # Fallback for ISO-like strings if needed.
    if dt.isna().all() and "date" in df.columns:
        dt = pd.to_datetime(df["date"], errors="coerce")

    df["date_parsed"] = dt
    df = df.dropna(subset=["date_parsed"]).copy()

    numeric_cols = [
        "closing_price",
        "gold_price",
        "silver_price",
        "bitcoin_price",
        "interest_rate",
        "inflation_rate",
        "vix",
        "usd_inr",
        "crude_oil_price",
        "nasdaq_close",
        "nifty50_close",
        "daily_return",
        "volatility_5",
        "risk_adjusted_return",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["year"] = df["date_parsed"].dt.year
    return df


def add_sidebar_filters(df: pd.DataFrame) -> pd.DataFrame:
    st.sidebar.header("Filters")

    min_date = df["date_parsed"].min().date()
    max_date = df["date_parsed"].max().date()
    date_range = st.sidebar.date_input(
        "Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_date, end_date = date_range
    else:
        start_date, end_date = min_date, max_date

    sectors = sorted(df["sector"].dropna().unique().tolist())
    selected_sectors = st.sidebar.multiselect("Sector", options=sectors, default=sectors)

    stocks = sorted(df["stock_name"].dropna().unique().tolist())
    selected_stocks = st.sidebar.multiselect("Stock", options=stocks, default=stocks[:15] if len(stocks) > 15 else stocks)

    sentiments = sorted(df["market_sentiment"].dropna().unique().tolist()) if "market_sentiment" in df.columns else []
    selected_sentiments = st.sidebar.multiselect(
        "Market Sentiment",
        options=sentiments,
        default=sentiments,
    )

    filtered = df[
        (df["date_parsed"].dt.date >= start_date)
        & (df["date_parsed"].dt.date <= end_date)
        & (df["sector"].isin(selected_sectors))
        & (df["stock_name"].isin(selected_stocks))
    ].copy()

    if "market_sentiment" in filtered.columns and selected_sentiments:
        filtered = filtered[filtered["market_sentiment"].isin(selected_sentiments)]

    return filtered


def kpi_cards(df: pd.DataFrame) -> None:
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Rows", f"{len(df):,}")
    c2.metric("Stocks", f"{df['stock_name'].nunique():,}")
    c3.metric("Sectors", f"{df['sector'].nunique():,}")
    c4.metric("Avg Closing Price", f"{df['closing_price'].mean():,.2f}")
    c5.metric("Date Span", f"{df['date_parsed'].min().date()} to {df['date_parsed'].max().date()}")


def yearly_macro_view(df: pd.DataFrame) -> None:
    st.subheader("1) Nifty50 Trend vs Market Volatility (VIX)")
    yearly = (
        df.groupby("year", as_index=False)
        .agg(avg_nifty50=("nifty50_close", "mean"), avg_vix=("vix", "mean"))
        .dropna()
    )
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=yearly["year"],
            y=yearly["avg_nifty50"],
            mode="lines+markers",
            name="Nifty50 (avg)",
            line=dict(color="#1E88E5", width=3),
        )
    )
    fig.add_trace(
        go.Bar(
            x=yearly["year"],
            y=yearly["avg_vix"],
            name="VIX (avg)",
            marker_color="rgba(229,57,53,0.40)",
            yaxis="y2",
        )
    )
    fig.update_layout(
        template="plotly_white",
        xaxis_title="Year",
        yaxis=dict(title="Nifty50"),
        yaxis2=dict(title="VIX", overlaying="y", side="right"),
        legend=dict(orientation="h", y=1.1),
        margin=dict(l=20, r=20, t=20, b=20),
    )
    st.plotly_chart(fig, use_container_width=True)


def bitcoin_vs_gold(df: pd.DataFrame) -> None:
    st.subheader("2) Bitcoin vs Gold (Annual Averages)")
    yearly = (
        df.groupby("year", as_index=False)
        .agg(avg_gold=("gold_price", "mean"), avg_bitcoin=("bitcoin_price", "mean"))
        .dropna()
    )
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=yearly["year"],
            y=yearly["avg_gold"],
            mode="lines+markers",
            name="Gold",
            line=dict(color="#FBC02D", width=3),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=yearly["year"],
            y=yearly["avg_bitcoin"],
            mode="lines+markers",
            name="Bitcoin",
            line=dict(color="#FB8C00", width=3, dash="dot"),
            yaxis="y2",
        )
    )
    fig.update_layout(
        template="plotly_white",
        xaxis_title="Year",
        yaxis=dict(title="Gold (USD)"),
        yaxis2=dict(title="Bitcoin (USD)", overlaying="y", side="right"),
        legend=dict(orientation="h", y=1.1),
        margin=dict(l=20, r=20, t=20, b=20),
    )
    st.plotly_chart(fig, use_container_width=True)


def sentiment_signal(df: pd.DataFrame) -> None:
    st.subheader("3) Sentiment vs Trading Signal")
    if "market_sentiment" not in df.columns or "trading_signal" not in df.columns:
        st.info("Sentiment or trading signal columns are missing.")
        return

    grp = df.groupby(["market_sentiment", "trading_signal"], as_index=False).size()
    fig = px.bar(
        grp,
        x="market_sentiment",
        y="size",
        color="trading_signal",
        barmode="group",
        template="plotly_white",
        color_discrete_map={"Buy": "#43A047", "Hold": "#1E88E5", "Sell": "#E53935"},
        labels={"size": "Count", "market_sentiment": "Market Sentiment"},
    )
    st.plotly_chart(fig, use_container_width=True)


def sector_performance(df: pd.DataFrame) -> None:
    st.subheader("4) Sector-wise Average Closing Price")
    sector = (
        df.groupby("sector", as_index=False)
        .agg(avg_close=("closing_price", "mean"))
        .sort_values("avg_close", ascending=True)
    )
    fig = px.bar(
        sector,
        x="avg_close",
        y="sector",
        orientation="h",
        color="avg_close",
        color_continuous_scale="Blues",
        template="plotly_white",
        labels={"avg_close": "Average Closing Price", "sector": "Sector"},
    )
    st.plotly_chart(fig, use_container_width=True)


def macro_correlation(df: pd.DataFrame) -> None:
    st.subheader("5) Macro Correlation Heatmap")
    cols = [
        "closing_price",
        "gold_price",
        "silver_price",
        "bitcoin_price",
        "interest_rate",
        "inflation_rate",
        "vix",
        "usd_inr",
        "crude_oil_price",
        "nasdaq_close",
        "nifty50_close",
    ]
    cols = [c for c in cols if c in df.columns]
    if len(cols) < 2:
        st.info("Not enough numeric columns to compute correlations.")
        return

    corr = df[cols].corr(numeric_only=True).round(2)
    fig = px.imshow(
        corr,
        zmin=-1,
        zmax=1,
        color_continuous_scale="RdBu_r",
        text_auto=True,
        template="plotly_white",
    )
    fig.update_layout(height=650, margin=dict(l=20, r=20, t=20, b=20))
    st.plotly_chart(fig, use_container_width=True)


def stock_explorer(df: pd.DataFrame) -> None:
    st.subheader("Stock Explorer")
    all_stocks = sorted(df["stock_name"].dropna().unique().tolist())
    selected = st.multiselect(
        "Select up to 8 stocks",
        options=all_stocks,
        default=all_stocks[:5] if len(all_stocks) >= 5 else all_stocks,
    )

    if not selected:
        st.info("Select at least one stock.")
        return

    plot_df = df[df["stock_name"].isin(selected)].copy()
    monthly = (
        plot_df.set_index("date_parsed")
        .groupby("stock_name")["closing_price"]
        .resample("M")
        .mean()
        .reset_index()
    )

    fig = px.line(
        monthly,
        x="date_parsed",
        y="closing_price",
        color="stock_name",
        template="plotly_white",
        labels={"date_parsed": "Date", "closing_price": "Monthly Avg Closing Price"},
    )
    st.plotly_chart(fig, use_container_width=True)

    latest = (
        plot_df.sort_values("date_parsed")
        .groupby("stock_name", as_index=False)
        .tail(1)[["stock_name", "date_parsed", "closing_price", "market_regime", "trading_signal"]]
        .sort_values("closing_price", ascending=False)
    )
    st.dataframe(latest, use_container_width=True)


def anomaly_risk_panel(df: pd.DataFrame) -> None:
    st.subheader("Risk and Anomaly Panel")
    c1, c2 = st.columns(2)

    with c1:
        if "anomaly_flag" in df.columns:
            anomaly_counts = df["anomaly_flag"].fillna("Unknown").value_counts().reset_index()
            anomaly_counts.columns = ["anomaly_flag", "count"]
            fig = px.pie(
                anomaly_counts,
                names="anomaly_flag",
                values="count",
                template="plotly_white",
                title="Anomaly Flag Distribution",
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("`anomaly_flag` column not available.")

    with c2:
        if "volatility_regime" in df.columns:
            vr = df["volatility_regime"].fillna("Unknown").value_counts().reset_index()
            vr.columns = ["volatility_regime", "count"]
            fig = px.bar(
                vr,
                x="volatility_regime",
                y="count",
                color="volatility_regime",
                template="plotly_white",
                title="Volatility Regime Distribution",
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("`volatility_regime` column not available.")


def main() -> None:
    st.title("Big Data in Finance: Turning Market Data into Investment Insights")
    st.caption("Interactive Streamlit dashboard built from your processed financial dataset (2015-2024).")

    try:
        df = load_data(DATA_PATH)
    except FileNotFoundError:
        st.error(f"Dataset not found: `{DATA_PATH}`. Keep CSV in same folder as app.")
        st.stop()

    filtered = add_sidebar_filters(df)
    if filtered.empty:
        st.warning("No records match current filters. Adjust selections in sidebar.")
        st.stop()

    kpi_cards(filtered)

    tab1, tab2, tab3 = st.tabs(["Market Insights", "Stock Explorer", "Risk & Data"])

    with tab1:
        yearly_macro_view(filtered)
        bitcoin_vs_gold(filtered)
        sentiment_signal(filtered)
        sector_performance(filtered)
        macro_correlation(filtered)

    with tab2:
        stock_explorer(filtered)

    with tab3:
        anomaly_risk_panel(filtered)
        st.subheader("Filtered Data Snapshot")
        st.dataframe(filtered.head(1000), use_container_width=True)

    st.markdown(
        """
        ---
        **How to share this dashboard**
        1. Push `app.py` and `processed_financial_dataset_final.csv` to a GitHub repository.  
        2. Deploy on Streamlit Community Cloud and select `app.py` as the entry point.  
        3. You get a permanent public URL to share.
        """
    )


if __name__ == "__main__":
    main()
