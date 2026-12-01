import os
import warnings
import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")

INPUT_FILE = "data/processed/all_stocks_features.csv"
OUTPUT_DIR = "reports/ml_model"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("\n===== LOADING DATASET =====")

df = pd.read_csv(INPUT_FILE)
df["Date"] = pd.to_datetime(df["Date"])

print("Dataset shape:", df.shape)
print("Companies:", df["Company"].nunique())

target_column = "Target_Next_Close"

numeric_columns = df.select_dtypes(include=np.number).columns.tolist()

feature_columns = [
    col for col in numeric_columns
    if not col.startswith("Target_")
]

if target_column not in df.columns:
    raise ValueError("Target column not found.")

if not feature_columns:
    raise ValueError("No numeric features found.")

print("\n===== MODEL FEATURES =====")
print(feature_columns)
print("\nTarget:", target_column)

metrics_results = []
prediction_results = []

companies = sorted(df["Company"].dropna().unique())

print("\n===== TRAINING MODELS =====")

for company in companies:

    company_df = df[df["Company"] == company].copy()
    company_df = company_df.sort_values("Date")

    # Remove duplicate column selections.
    selected_columns = list(dict.fromkeys(
        ["Date"] + feature_columns + [target_column]
    ))

    company_df = company_df[selected_columns]

    company_df = company_df.replace(
        [np.inf, -np.inf], np.nan
    )

    company_df = company_df.dropna(
        subset=feature_columns + [target_column]
    )

    if len(company_df) < 30:
        print(f"Skipping {company}: insufficient records")
        continue

    # Chronological 80/20 split.
    split_index = int(len(company_df) * 0.80)

    train_df = company_df.iloc[:split_index]
    test_df = company_df.iloc[split_index:]

    X_train = train_df[feature_columns].to_numpy(dtype=float)
    y_train = train_df[target_column].to_numpy(dtype=float)

    X_test = test_df[feature_columns].to_numpy(dtype=float)
    y_test = test_df[target_column].to_numpy(dtype=float)

    # Train Linear Regression.
    model = LinearRegression()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    # Baseline: tomorrow's price equals today's price.
    baseline_predictions = test_df["Close"].to_numpy(dtype=float)

    # Evaluate model.
    model_mae = mean_absolute_error(y_test, predictions)
    model_rmse = np.sqrt(mean_squared_error(y_test, predictions))
    model_r2 = r2_score(y_test, predictions)

    baseline_mae = mean_absolute_error(
        y_test, baseline_predictions
    )

    baseline_rmse = np.sqrt(
        mean_squared_error(y_test, baseline_predictions)
    )

    metrics_results.append({
        "Company": company,
        "Total_Records": len(company_df),
        "Training_Records": len(train_df),
        "Testing_Records": len(test_df),
        "Model": "Linear Regression",
        "MAE": model_mae,
        "RMSE": model_rmse,
        "R2_Score": model_r2,
        "Baseline_MAE": baseline_mae,
        "Baseline_RMSE": baseline_rmse
    })

    for i, (_, row) in enumerate(test_df.iterrows()):
        prediction_results.append({
            "Company": company,
            "Date": row["Date"],
            "Actual_Next_Close": y_test[i],
            "Predicted_Next_Close": predictions[i],
            "Baseline_Prediction": baseline_predictions[i]
        })

    print(f"\nCompany: {company}")
    print("Training records:", len(train_df))
    print("Testing records:", len(test_df))
    print(f"Linear Regression MAE: {model_mae:.4f}")
    print(f"Linear Regression RMSE: {model_rmse:.4f}")
    print(f"Linear Regression R2: {model_r2:.4f}")
    print(f"Baseline MAE: {baseline_mae:.4f}")

# Save reports.
metrics_df = pd.DataFrame(metrics_results)
predictions_df = pd.DataFrame(prediction_results)

metrics_df.to_csv(
    f"{OUTPUT_DIR}/baseline_model_metrics.csv",
    index=False
)

predictions_df.to_csv(
    f"{OUTPUT_DIR}/baseline_model_predictions.csv",
    index=False
)

print("\n===== FINAL SUMMARY =====")

if not metrics_df.empty:
    print("Companies trained:", len(metrics_df))
    print("Total test predictions:", len(predictions_df))

    print("\nCompany-wise performance:")

    print(
        metrics_df[
            ["Company", "MAE", "RMSE", "R2_Score", "Baseline_MAE"]
        ].round(4).to_string(index=False)
    )

    print(
        "\nAverage Linear Regression MAE:",
        round(metrics_df["MAE"].mean(), 4)
    )

    print(
        "Average Baseline MAE:",
        round(metrics_df["Baseline_MAE"].mean(), 4)
    )
else:
    raise RuntimeError("No company models were successfully trained.")

print("\nReports saved in:", OUTPUT_DIR)
print(" - baseline_model_metrics.csv")
print(" - baseline_model_predictions.csv")

print("\nBASELINE MODEL TRAINING COMPLETED SUCCESSFULLY!")
