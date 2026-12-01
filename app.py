import os
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import numpy as np

st.set_page_config(
    page_title="Multi-Stock Market Analytics",
    page_icon="📈",
    layout="wide"
)

DATA_DIR = "data/raw"
PREDICTION_FILE = "reports/next_day_predictions/next_day_stock_predictions.csv"

COMPANIES = {
    "Amazon": "Amazon.csv",
    "Apple": "Apple.csv",
    "Coca-Cola": "CocaCola.csv",
    "Google": "Google.csv",
    "HDFC Bank": "HDFC_Bank.csv",
    "ICICI Bank": "ICICI_Bank.csv",
    "Infosys": "Infosys.csv",
    "Meta": "Meta.csv",
    "Microsoft": "Microsoft.csv",
    "NVIDIA": "NVIDIA.csv",
    "PepsiCo": "PepsiCo.csv"
}


def normalize(value):
    return str(value).lower().replace("_", "").replace(" ", "").replace("-", "")


def find_column(df, candidates):
    lookup = {normalize(c): c for c in df.columns}
    for candidate in candidates:
        if normalize(candidate) in lookup:
            return lookup[normalize(candidate)]
    return None


@st.cache_data
def load_data(path):
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

    for column in ["Close", "High", "Low", "Open", "Volume"]:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.dropna(subset=["Date", "Close"])
    df = df.sort_values("Date").reset_index(drop=True)

    df["MA7"] = df["Close"].rolling(7).mean()
    df["MA20"] = df["Close"].rolling(20).mean()
    df["MA50"] = df["Close"].rolling(50).mean()
    df["Daily_Return"] = df["Close"].pct_change() * 100

    return df


@st.cache_data
def load_predictions(path):
    return pd.read_csv(path)


@st.cache_data
def calculate_company_comparison():
    records = []

    for company, filename in COMPANIES.items():
        path = os.path.join(DATA_DIR, filename)

        if not os.path.exists(path):
            continue

        df = pd.read_csv(path)
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df["Close"] = pd.to_numeric(df["Close"], errors="coerce")

        df = df.dropna(subset=["Date", "Close"])
        df = df.sort_values("Date").reset_index(drop=True)

        if len(df) < 2:
            continue

        daily_returns = df["Close"].pct_change().dropna() * 100

        average_return = daily_returns.mean()
        daily_volatility = daily_returns.std()
        annualized_volatility = daily_volatility * np.sqrt(252)

        first_close = df["Close"].iloc[0]
        latest_close = df["Close"].iloc[-1]

        total_return = (
            (latest_close - first_close) / first_close
        ) * 100

        records.append({
            "Company": company,
            "Latest_Close": latest_close,
            "Average_Daily_Return_%": average_return,
            "Annualized_Volatility_%": annualized_volatility,
            "Total_Return_%": total_return,
            "Records": len(df),
            "Start_Date": df["Date"].min().date(),
            "End_Date": df["Date"].max().date()
        })

    return pd.DataFrame(records)


# ==================================================
# SIDEBAR
# ==================================================

st.sidebar.title("Dashboard Controls")

selected_company = st.sidebar.selectbox(
    "Select Company",
    list(COMPANIES.keys())
)

st.sidebar.divider()
st.sidebar.info(
    "Data source: Historical CSV datasets for 11 companies"
)

st.title("📈 Multi-Stock Market Analytics Dashboard")
st.caption(
    "Historical stock analysis, machine learning predictions "
    "and company comparison"
)

st.divider()


# ==================================================
# COMPANY COMPARISON
# ==================================================

st.header("🏢 Company Comparison – All 11 Companies")

comparison = calculate_company_comparison()

if comparison.empty:
    st.error("Unable to calculate company comparison.")
    st.stop()

st.caption(
    "Metrics are calculated from each company's available historical "
    "dataset. Returns and volatility are percentages."
)

best_return = comparison.loc[
    comparison["Total_Return_%"].idxmax()
]

highest_volatility = comparison.loc[
    comparison["Annualized_Volatility_%"].idxmax()
]

best_average_return = comparison.loc[
    comparison["Average_Daily_Return_%"].idxmax()
]

c1, c2, c3 = st.columns(3)

c1.metric(
    "Highest Total Return",
    best_return["Company"],
    f"{best_return['Total_Return_%']:+.2f}%"
)

c2.metric(
    "Highest Annualized Volatility",
    highest_volatility["Company"],
    f"{highest_volatility['Annualized_Volatility_%']:.2f}%"
)

c3.metric(
    "Highest Average Daily Return",
    best_average_return["Company"],
    f"{best_average_return['Average_Daily_Return_%']:+.4f}%"
)

st.divider()

# Total historical returns
st.subheader("Total Historical Return by Company")

return_fig = px.bar(
    comparison.sort_values("Total_Return_%", ascending=False),
    x="Company",
    y="Total_Return_%",
    color="Total_Return_%",
    color_continuous_scale="RdYlGn",
    title="Total Price Return (%)"
)

return_fig.add_hline(y=0, line_dash="dash")
return_fig.update_layout(
    xaxis_title="Company",
    yaxis_title="Total Return (%)",
    height=450
)

st.plotly_chart(return_fig, width="stretch")

# Average daily returns
st.subheader("Average Daily Return Comparison")

avg_fig = px.bar(
    comparison.sort_values("Average_Daily_Return_%", ascending=False),
    x="Company",
    y="Average_Daily_Return_%",
    color="Average_Daily_Return_%",
    color_continuous_scale="RdYlGn",
    title="Average Daily Return (%)"
)

avg_fig.add_hline(y=0, line_dash="dash")
avg_fig.update_layout(
    xaxis_title="Company",
    yaxis_title="Average Daily Return (%)",
    height=450
)

st.plotly_chart(avg_fig, width="stretch")

# Annualized volatility
st.subheader("Annualized Volatility Comparison")

volatility_fig = px.bar(
    comparison.sort_values(
        "Annualized_Volatility_%", ascending=False
    ),
    x="Company",
    y="Annualized_Volatility_%",
    color="Annualized_Volatility_%",
    color_continuous_scale="Reds",
    title="Annualized Historical Volatility (%)"
)

volatility_fig.update_layout(
    xaxis_title="Company",
    yaxis_title="Annualized Volatility (%)",
    height=450
)

st.plotly_chart(volatility_fig, width="stretch")

# Risk-return scatter plot
st.subheader("Risk vs Return Comparison")

risk_fig = px.scatter(
    comparison,
    x="Annualized_Volatility_%",
    y="Average_Daily_Return_%",
    text="Company",
    size="Records",
    hover_data=["Total_Return_%"],
    title="Average Daily Return vs Annualized Volatility"
)

risk_fig.add_hline(y=0, line_dash="dash")
risk_fig.update_layout(
    xaxis_title="Annualized Volatility (%)",
    yaxis_title="Average Daily Return (%)",
    height=500
)

st.plotly_chart(risk_fig, width="stretch")

# Comparison table
st.subheader("Complete Company Comparison Table")

display_comparison = comparison.copy()

display_comparison = display_comparison.rename(columns={
    "Latest_Close": "Latest Close",
    "Average_Daily_Return_%": "Average Daily Return (%)",
    "Annualized_Volatility_%": "Annualized Volatility (%)",
    "Total_Return_%": "Total Return (%)"
})

st.dataframe(
    display_comparison,
    width="stretch",
    hide_index=True
)

st.caption(
    "Note: Latest closing prices are shown in each stock's original "
    "dataset currency. Do not compare these nominal prices directly. "
    "Volatility is based on historical daily returns and is not a "
    "guarantee of future risk."
)

st.divider()


# ==================================================
# SELECTED COMPANY ANALYSIS
# ==================================================

st.header(f"📊 Individual Stock Analysis: {selected_company}")

file_path = os.path.join(DATA_DIR, COMPANIES[selected_company])

if not os.path.exists(file_path):
    st.error(f"Dataset not found: {file_path}")
    st.stop()

df = load_data(file_path)

if df.empty:
    st.error("No valid historical records found.")
    st.stop()

latest_close = float(df["Close"].iloc[-1])
average_close = float(df["Close"].mean())
highest_close = float(df["Close"].max())
lowest_close = float(df["Close"].min())
latest_date = df["Date"].iloc[-1]

st.caption(
    f"Historical period: {df['Date'].min().date()} to "
    f"{latest_date.date()} | Records: {len(df)}"
)


# ==================================================
# NEXT-DAY PREDICTION
# ==================================================

st.subheader("🤖 Machine Learning: Next-Day Prediction")

if os.path.exists(PREDICTION_FILE):
    predictions = load_predictions(PREDICTION_FILE)

    company_col = find_column(predictions, ["Company"])
    price_col = find_column(predictions, [
        "Predicted_Next_Close",
        "Predicted_Next_Day_Close",
        "Predicted_Close",
        "Predicted_Price",
        "Next_Day_Prediction"
    ])
    model_col = find_column(predictions, [
        "Best_Model", "Model", "Selected_Model"
    ])
    current_col = find_column(predictions, [
        "Latest_Close", "Current_Close", "Last_Close"
    ])
    change_col = find_column(predictions, [
        "Predicted_Return_Pct",
        "Predicted_Change_Pct",
        "Expected_Change_Percent",
        "Change_Percent",
        "Predicted_Return_Percent"
    ])

    if company_col and price_col:
        match = predictions[
            predictions[company_col].astype(str).apply(normalize)
            == normalize(selected_company)
        ]

        if match.empty:
            match = predictions[
                predictions[company_col].astype(str).apply(normalize)
                == normalize(COMPANIES[selected_company].replace(".csv", ""))
            ]

        if not match.empty:
            prediction = match.iloc[0]
            predicted_price = float(prediction[price_col])

            current_price = (
                float(prediction[current_col])
                if current_col else latest_close
            )

            predicted_change = (
                float(prediction[change_col])
                if change_col
                else (
                    (predicted_price - current_price) / current_price
                ) * 100
            )

            model_name = (
                str(prediction[model_col])
                if model_col else "Not available"
            )

            p1, p2, p3 = st.columns(3)

            p1.metric("Latest Closing Price", f"{current_price:,.2f}")
            p2.metric("Predicted Next-Day Close", f"{predicted_price:,.2f}")
            p3.metric("Expected Change", f"{predicted_change:+.2f}%")

            st.info(f"Selected ML Model: {model_name}")

            st.caption(
                "Prediction is an estimate for the next trading day "
                "after the latest date in the historical dataset."
            )
        else:
            st.warning(f"No prediction found for {selected_company}.")
    else:
        st.error("Prediction report columns could not be identified.")
else:
    st.warning("Task 12 prediction report not found.")

st.divider()


# ==================================================
# HISTORICAL STATISTICS
# ==================================================

st.subheader("Historical Stock Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Latest Close", f"{latest_close:,.2f}")
c2.metric("Average Close", f"{average_close:,.2f}")
c3.metric("Highest Close", f"{highest_close:,.2f}")
c4.metric("Lowest Close", f"{lowest_close:,.2f}")

st.divider()


# ==================================================
# HISTORICAL PRICE CHART
# ==================================================

st.subheader("Historical Closing Price Trend")

fig = px.line(
    df,
    x="Date",
    y="Close",
    title=f"{selected_company} - Closing Price History"
)

fig.update_layout(height=420, hovermode="x unified")
st.plotly_chart(fig, width="stretch")


# ==================================================
# MOVING AVERAGES
# ==================================================

st.subheader("📉 Moving Average Analysis")

ma_fig = go.Figure()

for column, name in [
    ("Close", "Closing Price"),
    ("MA7", "MA7"),
    ("MA20", "MA20"),
    ("MA50", "MA50")
]:
    ma_fig.add_trace(go.Scatter(
        x=df["Date"],
        y=df[column],
        mode="lines",
        name=name
    ))

ma_fig.update_layout(
    title=f"{selected_company} - Moving Averages",
    xaxis_title="Trading Date",
    yaxis_title="Price",
    hovermode="x unified",
    height=500
)

st.plotly_chart(ma_fig, width="stretch")

ma1, ma2, ma3 = st.columns(3)

ma1.metric("Latest MA7", f"{df['MA7'].iloc[-1]:,.2f}")
ma2.metric("Latest MA20", f"{df['MA20'].iloc[-1]:,.2f}")
ma3.metric("Latest MA50", f"{df['MA50'].iloc[-1]:,.2f}")

st.divider()


# ==================================================
# DAILY RETURNS
# ==================================================

st.subheader("📊 Daily Returns Analysis")

returns_df = df.dropna(subset=["Daily_Return"])

return_fig = px.line(
    returns_df,
    x="Date",
    y="Daily_Return",
    title=f"{selected_company} - Daily Percentage Returns"
)

return_fig.add_hline(y=0, line_dash="dash")

return_fig.update_layout(
    xaxis_title="Trading Date",
    yaxis_title="Daily Return (%)",
    hovermode="x unified",
    height=420
)

st.plotly_chart(return_fig, width="stretch")

r1, r2, r3 = st.columns(3)

r1.metric(
    "Average Daily Return",
    f"{returns_df['Daily_Return'].mean():.4f}%"
)

r2.metric(
    "Best Daily Return",
    f"{returns_df['Daily_Return'].max():.4f}%"
)

r3.metric(
    "Worst Daily Return",
    f"{returns_df['Daily_Return'].min():.4f}%"
)

hist_fig = px.histogram(
    returns_df,
    x="Daily_Return",
    nbins=30,
    title=f"{selected_company} - Daily Return Distribution"
)

hist_fig.update_layout(
    xaxis_title="Daily Return (%)",
    yaxis_title="Number of Trading Days",
    height=400
)

st.plotly_chart(hist_fig, width="stretch")


# ==================================================
# DATA TABLES
# ==================================================

with st.expander("View Historical Dataset and Indicators"):
    st.dataframe(df, width="stretch")

with st.expander("View All Companies' Predictions"):
    if os.path.exists(PREDICTION_FILE):
        st.dataframe(predictions, width="stretch")

st.divider()

st.caption(
    "Multi-Stock Market Analytics and Prediction System | "
    "Educational project using historical data. Not financial advice."
)

# TASK 16 PERFORMANCE DASHBOARD
from dashboard_performance import render_dashboard_performance
render_dashboard_performance()
