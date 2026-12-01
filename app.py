import os
import re
import pandas as pd
import streamlit as st
import plotly.express as px

st.set_page_config(
    page_title="Multi-Stock Market Analytics",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Multi-Stock Market Analytics Dashboard")
st.markdown(
    "Historical stock analysis and machine learning predictions for 11 companies."
)
st.divider()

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
    return re.sub(r"[^a-z0-9]", "", str(value).lower())

def find_column(df, candidates):
    normalized_columns = {
        normalize(column): column for column in df.columns
    }

    for candidate in candidates:
        key = normalize(candidate)
        if key in normalized_columns:
            return normalized_columns[key]

    return None

@st.cache_data
def load_stock_data(path):
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

    for column in ["Close", "High", "Low", "Open", "Volume"]:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.dropna(subset=["Date", "Close"])
    return df.sort_values("Date").reset_index(drop=True)

@st.cache_data
def load_predictions(path):
    return pd.read_csv(path)

st.sidebar.title("Dashboard Controls")
selected_company = st.sidebar.selectbox(
    "Select Company",
    options=list(COMPANIES.keys())
)
st.sidebar.divider()
st.sidebar.info("Historical data: CSV datasets")
st.sidebar.info("Prediction source: Task 12 ML prediction report")

stock_path = os.path.join(DATA_DIR, COMPANIES[selected_company])

if not os.path.exists(stock_path):
    st.error(f"Stock dataset not found: {stock_path}")
    st.stop()

try:
    df = load_stock_data(stock_path)
except Exception as error:
    st.error(f"Unable to load stock data: {error}")
    st.stop()

if df.empty:
    st.error("No valid historical records found.")
    st.stop()

latest_close = float(df["Close"].iloc[-1])
average_close = float(df["Close"].mean())
highest_close = float(df["Close"].max())
lowest_close = float(df["Close"].min())
latest_date = df["Date"].iloc[-1]

st.subheader(f"Company Overview: {selected_company}")
st.caption(
    f"Historical period: {df['Date'].min().date()} to "
    f"{latest_date.date()} | Records: {len(df)}"
)

# Load next-day prediction
st.subheader("🤖 Machine Learning: Next-Day Prediction")

if not os.path.exists(PREDICTION_FILE):
    st.error(
        "Prediction report not found. Expected file: "
        + PREDICTION_FILE
    )
else:
    try:
        predictions = load_predictions(PREDICTION_FILE)

        company_col = find_column(
            predictions,
            ["Company", "Stock", "Company_Name"]
        )

        predicted_col = find_column(
            predictions,
            [
                "Predicted_Next_Close",
                "Predicted_Next_Day_Close",
                "Predicted_Close",
                "Predicted_Price",
                "Next_Day_Prediction"
            ]
        )

        current_col = find_column(
            predictions,
            [
                "Latest_Close",
                "Current_Close",
                "Last_Close",
                "Actual_Latest_Close"
            ]
        )

        change_col = find_column(
            predictions,
            [
                "Predicted_Change_Pct",
                "Predicted_Return_Pct",
                "Predicted_Percentage_Change",
                "Predicted_Return_Percentage",
                "Expected_Change_Pct"
            ]
        )

        model_col = find_column(
            predictions,
            ["Best_Model", "Selected_Model", "Model", "Best_ML_Model"]
        )

        if company_col is None or predicted_col is None:
            st.error(
                "Could not identify the company or predicted-price "
                "columns in the prediction report."
            )
            st.write("Available prediction report columns:")
            st.write(list(predictions.columns))
        else:
            selected_key = normalize(selected_company)

            # Handle different company naming formats
            aliases = {
                "cocacola": ["cocacola", "cocacola"],
                "hdfcbank": ["hdfcbank"],
                "icicibank": ["icicibank"]
            }

            possible_names = aliases.get(
                selected_key, [selected_key]
            )

            matching_rows = predictions[
                predictions[company_col].apply(
                    lambda value: normalize(value) in possible_names
                )
            ]

            if matching_rows.empty:
                st.warning(
                    f"No prediction found for {selected_company}."
                )
                st.write("Companies in prediction report:")
                st.write(predictions[company_col].tolist())
            else:
                prediction_row = matching_rows.iloc[0]
                predicted_close = float(
                    prediction_row[predicted_col]
                )

                prediction_current = (
                    float(prediction_row[current_col])
                    if current_col and pd.notna(
                        prediction_row[current_col]
                    )
                    else latest_close
                )

                predicted_change = (
                    float(prediction_row[change_col])
                    if change_col and pd.notna(
                        prediction_row[change_col]
                    )
                    else (
                        (predicted_close - prediction_current)
                        / prediction_current * 100
                    )
                )

                model_name = (
                    str(prediction_row[model_col])
                    if model_col and pd.notna(
                        prediction_row[model_col]
                    )
                    else "Not available"
                )

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Latest Closing Price",
                    f"{prediction_current:,.2f}"
                )

                col2.metric(
                    "Predicted Next-Day Close",
                    f"{predicted_close:,.2f}",
                    f"{predicted_change:+.2f}%"
                )

                col3.metric(
                    "Selected ML Model",
                    model_name
                )

                st.caption(
                    "Prediction is an estimate for the next trading day "
                    "after the latest date in the historical dataset. "
                    "It is not a guaranteed market outcome."
                )

    except Exception as error:
        st.error(f"Unable to load prediction: {error}")

st.divider()

# Historical stock information
st.subheader("📊 Historical Stock Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Latest Close", f"{latest_close:,.2f}")
col2.metric("Average Close", f"{average_close:,.2f}")
col3.metric("Highest Close", f"{highest_close:,.2f}")
col4.metric("Lowest Close", f"{lowest_close:,.2f}")

st.divider()

st.subheader("Historical Closing Price Trend")

figure = px.line(
    df,
    x="Date",
    y="Close",
    title=f"{selected_company} - Closing Price History",
    labels={
        "Date": "Trading Date",
        "Close": "Closing Price"
    }
)

figure.update_layout(
    hovermode="x unified",
    height=500
)

st.plotly_chart(figure, width="stretch")

with st.expander("View Historical Dataset"):
    st.dataframe(df, width="stretch")

st.divider()

st.caption(
    "Multi-Stock Market Analytics and Prediction System | "
    "Educational project using historical data. Not financial advice."
)
