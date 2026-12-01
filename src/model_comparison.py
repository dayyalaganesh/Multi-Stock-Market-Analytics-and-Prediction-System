import os
import warnings

import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

INPUT_FILE = os.path.join(
    BASE_DIR, "data", "processed", "all_stocks_features.csv"
)

OUTPUT_DIR = os.path.join(BASE_DIR, "reports", "model_comparison")
os.makedirs(OUTPUT_DIR, exist_ok=True)

FEATURES = [
    "Close",
    "Volume",
    "Daily_Return",
    "MA7",
    "MA20",
    "MA50",
    "Previous_Close",
    "Previous_Daily_Return"
]

print("\nLoading engineered stock dataset...")

df = pd.read_csv(INPUT_FILE)

print("Dataset shape:", df.shape)

required_columns = [
    "Company",
    "Date",
    "Close",
    "Target_Next_Close"
] + FEATURES

missing_columns = [
    col for col in set(required_columns)
    if col not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing required columns: {missing_columns}")

# Remove duplicate feature names while preserving order.
FEATURES = list(dict.fromkeys(FEATURES))

# Convert numeric columns safely.
for col in FEATURES + ["Target_Next_Close"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

# Calculate next-day return.
df["Target_Next_Return"] = (
    df["Target_Next_Close"] / df["Close"]
) - 1

df.replace([np.inf, -np.inf], np.nan, inplace=True)

df.dropna(
    subset=FEATURES + [
        "Target_Next_Close",
        "Target_Next_Return",
        "Date"
    ],
    inplace=True
)

companies = sorted(df["Company"].unique())

print("Companies found:", len(companies))
print("Clean records:", len(df))

models = {
    "Linear Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ]),

    "Ridge Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=1.0))
    ]),

    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        max_depth=5,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1
    )
}

metrics_results = []
prediction_results = []

for company in companies:

    print("\n" + "=" * 55)
    print("Company:", company)
    print("=" * 55)

    company_df = (
        df[df["Company"] == company]
        .sort_values("Date")
        .reset_index(drop=True)
    )

    X = company_df[FEATURES].to_numpy(dtype=float)
    y = company_df["Target_Next_Return"].to_numpy(dtype=float)

    current_close = company_df["Close"].to_numpy(dtype=float)
    actual_close = company_df["Target_Next_Close"].to_numpy(dtype=float)

    split_index = int(len(company_df) * 0.80)

    if split_index < 2 or len(company_df) - split_index < 2:
        print("Not enough records. Skipping.")
        continue

    X_train = X[:split_index]
    X_test = X[split_index:]

    y_train = y[:split_index]

    test_dates = company_df["Date"].iloc[split_index:]

    actual_test_close = actual_close[split_index:]
    current_test_close = current_close[split_index:]

    # Baseline: tomorrow's closing price = today's closing price.
    baseline_predictions = current_test_close

    baseline_mae = mean_absolute_error(
        actual_test_close,
        baseline_predictions
    )

    baseline_rmse = np.sqrt(
        mean_squared_error(actual_test_close, baseline_predictions)
    )

    print(f"Training records: {len(X_train)}")
    print(f"Testing records: {len(X_test)}")
    print(f"Baseline MAE: {baseline_mae:.4f}")
    print(f"Baseline RMSE: {baseline_rmse:.4f}")

    for model_name, model in models.items():

        model.fit(X_train, y_train)

        predicted_returns = model.predict(X_test)

        # Convert predicted returns into predicted closing prices.
        predicted_close = (
            current_test_close * (1 + predicted_returns)
        )

        mae = mean_absolute_error(
            actual_test_close,
            predicted_close
        )

        rmse = np.sqrt(
            mean_squared_error(actual_test_close, predicted_close)
        )

        r2 = r2_score(actual_test_close, predicted_close)

        metrics_results.append({
            "Company": company,
            "Model": model_name,
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
            "Baseline_MAE": baseline_mae,
            "Baseline_RMSE": baseline_rmse,
            "Test_Records": len(X_test)
        })

        for i in range(len(X_test)):
            prediction_results.append({
                "Company": company,
                "Date": test_dates.iloc[i],
                "Model": model_name,
                "Current_Close": current_test_close[i],
                "Actual_Next_Close": actual_test_close[i],
                "Predicted_Return": predicted_returns[i] * 100,
                "Predicted_Next_Close": predicted_close[i],
                "Baseline_Prediction": baseline_predictions[i]
            })

        print(
            f"{model_name:20s} | "
            f"MAE: {mae:10.4f} | "
            f"RMSE: {rmse:10.4f} | "
            f"R2: {r2:8.4f}"
        )

# Save detailed metrics.
metrics_df = pd.DataFrame(metrics_results)

metrics_file = os.path.join(
    OUTPUT_DIR, "model_comparison_metrics.csv"
)

metrics_df.to_csv(metrics_file, index=False)

# Save individual predictions.
predictions_df = pd.DataFrame(prediction_results)

predictions_file = os.path.join(
    OUTPUT_DIR, "model_comparison_predictions.csv"
)

predictions_df.to_csv(predictions_file, index=False)

print("\n" + "=" * 65)
print("OVERALL MODEL COMPARISON")
print("=" * 65)

if not metrics_df.empty:

    overall = (
        metrics_df.groupby("Model")[["MAE", "RMSE", "R2"]]
        .mean()
        .sort_values("MAE")
    )

    print(overall.round(4).to_string())

    print("\nBaseline average across companies:")
    print(
        "MAE:",
        round(metrics_df["Baseline_MAE"].mean(), 4)
    )

    print(
        "RMSE:",
        round(metrics_df["Baseline_RMSE"].mean(), 4)
    )

    print("\nLowest average MAE model:")
    print(overall["MAE"].idxmin())

else:
    raise RuntimeError("No model results were generated.")

print("\nMetrics saved:", metrics_file)
print("Predictions saved:", predictions_file)

print("\nTASK 10 COMPLETED SUCCESSFULLY!")
