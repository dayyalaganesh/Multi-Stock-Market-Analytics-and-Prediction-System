import os
import sys
import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_FILE = "data/processed/all_stocks_features.csv"
ERROR_FILE = "reports/model_evaluation/company_model_errors.csv"
RAW_DIR = "data/raw"
OUTPUT_DIR = "reports/next_day_predictions"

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


def create_model(model_name):
    name = str(model_name).strip().lower()

    if "ridge" in name:
        return Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=1.0))
        ])

    if "linear" in name:
        return Pipeline([
            ("scaler", StandardScaler()),
            ("model", LinearRegression())
        ])

    if "random" in name or "forest" in name:
        return RandomForestRegressor(
            n_estimators=200,
            max_depth=5,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=-1
        )

    raise ValueError(f"Unknown model name: {model_name}")


def build_latest_features(raw):
    df = raw.copy()

    required = ["Date", "Close", "High", "Low", "Open", "Volume"]

    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing raw columns: {missing}")

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

    for col in ["Close", "Volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["Date", "Close", "Volume"])
    df = df.sort_values("Date").drop_duplicates(
        subset=["Date"], keep="last"
    ).reset_index(drop=True)

    df["Daily_Return"] = df["Close"].pct_change() * 100
    df["MA7"] = df["Close"].rolling(7).mean()
    df["MA20"] = df["Close"].rolling(20).mean()
    df["MA50"] = df["Close"].rolling(50).mean()
    df["Previous_Close"] = df["Close"].shift(1)
    df["Previous_Daily_Return"] = df["Daily_Return"].shift(1)

    df = df.replace([np.inf, -np.inf], np.nan)
    return df.dropna(subset=FEATURES)


print("\nSTEP 1: LOADING HISTORICAL FEATURES AND MODEL RESULTS")

if not os.path.exists(FEATURE_FILE):
    print("ERROR: Feature dataset not found:", FEATURE_FILE)
    sys.exit(1)

if not os.path.exists(ERROR_FILE):
    print("ERROR: Task 11 evaluation file not found:", ERROR_FILE)
    sys.exit(1)

data = pd.read_csv(FEATURE_FILE)
evaluation = pd.read_csv(ERROR_FILE)

print("Historical feature data:", data.shape)
print("Model evaluation data:", evaluation.shape)

required_features = FEATURES + [
    "Company", "Target_Next_Close"
]

missing = [col for col in required_features if col not in data.columns]

if missing:
    print("ERROR: Missing feature dataset columns:", missing)
    print("Available:", data.columns.tolist())
    sys.exit(1)

required_eval = ["Company", "Model", "MAE"]

missing_eval = [
    col for col in required_eval if col not in evaluation.columns
]

if missing_eval:
    print("ERROR: Missing evaluation columns:", missing_eval)
    print("Available:", evaluation.columns.tolist())
    sys.exit(1)


print("\nSTEP 2: SELECTING BEST MODEL FOR EACH COMPANY")

evaluation["MAE"] = pd.to_numeric(
    evaluation["MAE"], errors="coerce"
)

evaluation = evaluation.dropna(
    subset=["Company", "Model", "MAE"]
)

best_models = (
    evaluation.sort_values("MAE")
    .groupby("Company", as_index=False)
    .first()
)

print(
    best_models[["Company", "Model", "MAE"]]
    .to_string(index=False)
)


print("\nSTEP 3: TRAINING SELECTED MODELS AND PREDICTING")

results = []

for _, selection in best_models.iterrows():

    company = str(selection["Company"])
    selected_model = str(selection["Model"])

    print("\n" + "=" * 55)
    print("Company:", company)
    print("Selected model:", selected_model)

    company_data = data[data["Company"] == company].copy()

    for col in FEATURES + ["Target_Next_Close"]:
        company_data[col] = pd.to_numeric(
            company_data[col], errors="coerce"
        )

    company_data = company_data.replace(
        [np.inf, -np.inf], np.nan
    ).dropna(
        subset=FEATURES + ["Target_Next_Close"]
    )

    company_data = company_data[company_data["Close"] > 0]

    if len(company_data) < 30:
        print("SKIPPED: Insufficient training records.")
        continue

    raw_file = os.path.join(RAW_DIR, f"{company}.csv")

    if not os.path.exists(raw_file):
        print("SKIPPED: Raw file not found:", raw_file)
        continue

    raw = pd.read_csv(raw_file)
    latest_data = build_latest_features(raw)

    if latest_data.empty:
        print("SKIPPED: Could not create latest features.")
        continue

    latest = latest_data.iloc[-1]

    X_train = company_data[FEATURES].to_numpy(dtype=float)

    # Predict next-day percentage return.
    y_train = (
        company_data["Target_Next_Close"].to_numpy(dtype=float)
        / company_data["Close"].to_numpy(dtype=float)
    ) - 1

    X_latest = latest[FEATURES].to_numpy(
        dtype=float
    ).reshape(1, -1)

    model = create_model(selected_model)
    model.fit(X_train, y_train)

    predicted_return = float(model.predict(X_latest)[0])

    latest_close = float(latest["Close"])
    predicted_close = latest_close * (1 + predicted_return)

    if not np.isfinite(predicted_close):
        print("SKIPPED: Invalid prediction.")
        continue

    results.append({
        "Company": company,
        "Latest_Date": latest["Date"].date(),
        "Latest_Close": latest_close,
        "Predicted_Return_Percent": predicted_return * 100,
        "Predicted_Next_Close": predicted_close,
        "Selected_Model": selected_model,
        "Training_Records": len(company_data)
    })

    print("Latest trading date:", latest["Date"].date())
    print(f"Latest closing price: {latest_close:.4f}")
    print(f"Predicted return: {predicted_return * 100:.4f}%")
    print(f"Predicted next close: {predicted_close:.4f}")
    print("Training records:", len(company_data))


print("\nSTEP 4: CREATING FINAL PREDICTION REPORT")

if not results:
    print("ERROR: No company predictions were generated.")
    sys.exit(1)

report = pd.DataFrame(results)

report = report.sort_values("Company").reset_index(drop=True)

output_file = os.path.join(
    OUTPUT_DIR, "next_day_stock_predictions.csv"
)

report.to_csv(output_file, index=False)

print("\nFINAL NEXT-DAY PREDICTIONS")
print("=" * 90)

print(
    report[
        [
            "Company",
            "Latest_Close",
            "Predicted_Next_Close",
            "Predicted_Return_Percent",
            "Selected_Model"
        ]
    ].round(4).to_string(index=False)
)

print("\nCompanies predicted:", len(report))
print("Report saved:", output_file)

print("\nTASK 12 COMPLETED SUCCESSFULLY!")
