import os
import re
import sys
import numpy as np
import pandas as pd

PREDICTIONS_FILE = (
    "reports/model_comparison/model_comparison_predictions.csv"
)
METRICS_FILE = (
    "reports/model_comparison/model_comparison_metrics.csv"
)
OUTPUT_DIR = "reports/model_evaluation"

os.makedirs(OUTPUT_DIR, exist_ok=True)


def normalize(name):
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def find_column(df, candidates):
    lookup = {normalize(col): col for col in df.columns}

    for candidate in candidates:
        if normalize(candidate) in lookup:
            return lookup[normalize(candidate)]

    return None


print("\nSTEP 1: LOADING TASK 10 RESULTS")

if not os.path.exists(PREDICTIONS_FILE):
    print("ERROR: Prediction file not found:", PREDICTIONS_FILE)
    sys.exit(1)

if not os.path.exists(METRICS_FILE):
    print("ERROR: Metrics file not found:", METRICS_FILE)
    sys.exit(1)

predictions = pd.read_csv(PREDICTIONS_FILE)
original_metrics = pd.read_csv(METRICS_FILE)

print("Prediction dataset shape:", predictions.shape)
print("Metrics dataset shape:", original_metrics.shape)
print("Prediction columns:", predictions.columns.tolist())
print("Metrics columns:", original_metrics.columns.tolist())


print("\nSTEP 2: IDENTIFYING REQUIRED COLUMNS")

company_col = find_column(
    predictions, ["Company", "Stock", "Company_Name"]
)

model_col = find_column(
    predictions, ["Model", "Algorithm", "Model_Name"]
)

actual_col = find_column(
    predictions,
    ["Actual_Next_Close", "Actual_Close", "Actual", "Target_Next_Close"]
)

predicted_col = find_column(
    predictions,
    ["Predicted_Next_Close", "Predicted_Close", "Prediction"]
)

baseline_col = find_column(
    predictions,
    [
        "Baseline_Prediction",
        "Baseline_Predicted_Close",
        "Baseline_Next_Close",
        "Baseline_Close",
        "Current_Close",
        "Close"
    ]
)

required = {
    "Company": company_col,
    "Model": model_col,
    "Actual price": actual_col,
    "Predicted price": predicted_col
}

missing = [name for name, col in required.items() if col is None]

if missing:
    print("\nERROR: Could not identify required prediction columns.")
    print("Missing:", missing)
    print("Available columns:", predictions.columns.tolist())
    sys.exit(1)

print("Company column:", company_col)
print("Model column:", model_col)
print("Actual price column:", actual_col)
print("Predicted price column:", predicted_col)
print("Baseline column:", baseline_col)


print("\nSTEP 3: CLEANING PREDICTIONS")

df = predictions.copy()

for col in [actual_col, predicted_col]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

if baseline_col:
    df[baseline_col] = pd.to_numeric(
        df[baseline_col], errors="coerce"
    )

df = df.dropna(
    subset=[company_col, model_col, actual_col, predicted_col]
)

if baseline_col:
    df = df.dropna(subset=[baseline_col])

print("Valid prediction rows:", len(df))
print("Companies:", df[company_col].nunique())
print("Models:", df[model_col].nunique())


print("\nSTEP 4: CALCULATING COMPANY-WISE MODEL ERRORS")

df["Absolute_Error"] = (
    df[actual_col] - df[predicted_col]
).abs()

df["Squared_Error"] = (
    df[actual_col] - df[predicted_col]
) ** 2

company_model = (
    df.groupby([company_col, model_col])
    .agg(
        MAE=("Absolute_Error", "mean"),
        RMSE=("Squared_Error", lambda x: np.sqrt(x.mean())),
        Predictions=(actual_col, "count")
    )
    .reset_index()
)

company_model = company_model.rename(
    columns={
        company_col: "Company",
        model_col: "Model"
    }
)

company_model.to_csv(
    f"{OUTPUT_DIR}/company_model_errors.csv", index=False
)

print(company_model.round(4).to_string(index=False))


print("\nSTEP 5: IDENTIFYING BEST MODEL FOR EACH COMPANY")

best_models = (
    company_model.sort_values("MAE")
    .groupby("Company", as_index=False)
    .first()
)

best_models = best_models.rename(
    columns={
        "Model": "Best_Model",
        "MAE": "Best_Model_MAE",
        "RMSE": "Best_Model_RMSE"
    }
)

print(
    best_models[
        ["Company", "Best_Model", "Best_Model_MAE"]
    ].round(4).to_string(index=False)
)


print("\nSTEP 6: COMPARING ML MODELS WITH BASELINE")

if baseline_col:
    dedup_columns = [company_col, actual_col, baseline_col]

    date_col = find_column(df, ["Date", "Trading_Date"])
    if date_col:
        dedup_columns.insert(1, date_col)

    baseline_data = df.drop_duplicates(
        subset=dedup_columns
    ).copy()

    baseline_data["Baseline_Error"] = (
        baseline_data[actual_col] -
        baseline_data[baseline_col]
    ).abs()

    baseline_metrics = (
        baseline_data.groupby(company_col)
        .agg(
            Baseline_MAE=("Baseline_Error", "mean")
        )
        .reset_index()
        .rename(columns={company_col: "Company"})
    )

    comparison = company_model.merge(
        baseline_metrics, on="Company", how="left"
    )

    comparison["ML_vs_Baseline"] = np.where(
        comparison["MAE"] < comparison["Baseline_MAE"],
        "ML Better",
        np.where(
            comparison["MAE"] > comparison["Baseline_MAE"],
            "Baseline Better",
            "Equal"
        )
    )

    comparison["MAE_Improvement"] = (
        comparison["Baseline_MAE"] - comparison["MAE"]
    )

    comparison.to_csv(
        f"{OUTPUT_DIR}/baseline_comparison.csv", index=False
    )

    print(
        comparison[
            [
                "Company", "Model", "MAE",
                "Baseline_MAE", "ML_vs_Baseline"
            ]
        ].round(4).to_string(index=False)
    )

    print("\nML models beating baseline:")
    print(
        (comparison["ML_vs_Baseline"] == "ML Better").sum()
    )

    print("ML models not beating baseline:")
    print(
        (comparison["ML_vs_Baseline"] == "Baseline Better").sum()
    )

else:
    print(
        "Baseline prediction column not found. "
        "Skipping direct baseline comparison."
    )


print("\nSTEP 7: OVERALL MODEL PERFORMANCE")

model_summary = (
    company_model.groupby("Model")
    .agg(
        Average_MAE=("MAE", "mean"),
        Average_RMSE=("RMSE", "mean"),
        Companies_Evaluated=("Company", "nunique")
    )
    .reset_index()
    .sort_values("Average_MAE")
)

model_summary.to_csv(
    f"{OUTPUT_DIR}/overall_model_evaluation.csv", index=False
)

print(model_summary.round(4).to_string(index=False))


print("\nSTEP 8: IDENTIFYING EASIEST AND HARDEST COMPANIES")

company_summary = (
    company_model.groupby("Company")
    .agg(
        Average_MAE=("MAE", "mean"),
        Average_RMSE=("RMSE", "mean")
    )
    .reset_index()
)

company_summary = company_summary.sort_values("Average_MAE")

company_summary.to_csv(
    f"{OUTPUT_DIR}/company_difficulty_analysis.csv",
    index=False
)

print("\nLowest average prediction error:")
print(company_summary.head(1).round(4).to_string(index=False))

print("\nHighest average prediction error:")
print(company_summary.tail(1).round(4).to_string(index=False))


print("\nSTEP 9: SAVING FINAL REPORT")

print("\nGenerated files:")
for filename in sorted(os.listdir(OUTPUT_DIR)):
    if filename.endswith(".csv"):
        print(" -", filename)

print("\nTASK 11 COMPLETED SUCCESSFULLY!")
