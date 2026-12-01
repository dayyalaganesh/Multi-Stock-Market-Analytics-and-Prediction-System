import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# --------------------------------------------------
# 1. LOAD ENGINEERED DATASET
# --------------------------------------------------

INPUT_FILE = "data/processed/all_stocks_features.csv"
OUTPUT_DIR = "reports/ml_eda"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("\n===== LOADING DATASET =====")

df = pd.read_csv(INPUT_FILE)

print("Dataset shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())

if "Company" not in df.columns:
    raise ValueError("Company column is missing.")

if "Target_Next_Close" not in df.columns:
    raise ValueError("Target_Next_Close column is missing.")

# --------------------------------------------------
# 2. DATA QUALITY CHECK
# --------------------------------------------------

print("\n===== MISSING VALUE ANALYSIS =====")

missing = df.isnull().sum()

missing_report = pd.DataFrame({
    "Column": missing.index,
    "Missing_Values": missing.values,
    "Missing_Percentage": (
        missing.values / len(df) * 100
    ).round(2)
})

print(missing_report.to_string(index=False))

missing_report.to_csv(
    f"{OUTPUT_DIR}/missing_values_report.csv",
    index=False
)

# --------------------------------------------------
# 3. STATISTICAL SUMMARY
# --------------------------------------------------

print("\n===== STATISTICAL SUMMARY =====")

numeric_df = df.select_dtypes(include=np.number)

statistics = numeric_df.describe().T

print(statistics.round(3).to_string())

statistics.to_csv(
    f"{OUTPUT_DIR}/statistical_summary.csv"
)

# --------------------------------------------------
# 4. COMPANY-WISE EDA
# --------------------------------------------------

print("\n===== COMPANY-WISE ANALYSIS =====")

companies = sorted(df["Company"].dropna().unique())

correlation_results = []
company_summaries = []

feature_columns = [
    col for col in numeric_df.columns
    if col != "Target_Next_Close"
]

for company in companies:

    company_df = df[df["Company"] == company].copy()

    company_numeric = company_df.select_dtypes(
        include=np.number
    )

    correlation_matrix = company_numeric.corr()

    target_correlations = (
        correlation_matrix["Target_Next_Close"]
        .drop("Target_Next_Close")
        .dropna()
        .sort_values(ascending=False)
    )

    print(f"\nCompany: {company}")
    print("Records:", len(company_df))

    if not target_correlations.empty:
        print("\nFeature correlations with next-day close:")
        print(target_correlations.round(4).to_string())

        for feature, correlation in target_correlations.items():
            correlation_results.append({
                "Company": company,
                "Feature": feature,
                "Correlation_With_Next_Close": correlation
            })

    company_summaries.append({
        "Company": company,
        "Records": len(company_df),
        "Average_Close": company_df["Close"].mean(),
        "Average_Next_Close": company_df[
            "Target_Next_Close"
        ].mean()
    })

    # --------------------------------------------------
    # 5. CORRELATION HEATMAP
    # --------------------------------------------------

    plt.figure(figsize=(11, 8))

    plt.imshow(
        correlation_matrix,
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        aspect="auto"
    )

    plt.colorbar(label="Correlation")

    plt.xticks(
        range(len(correlation_matrix.columns)),
        correlation_matrix.columns,
        rotation=45,
        ha="right"
    )

    plt.yticks(
        range(len(correlation_matrix.index)),
        correlation_matrix.index
    )

    plt.title(f"{company} - Feature Correlation")

    plt.tight_layout()

    plt.savefig(
        f"{OUTPUT_DIR}/{company}_correlation.png",
        dpi=150
    )

    plt.close()

    # --------------------------------------------------
    # 6. TARGET PRICE DISTRIBUTION
    # --------------------------------------------------

    plt.figure(figsize=(9, 5))

    plt.hist(
        company_df["Target_Next_Close"].dropna(),
        bins=25,
        edgecolor="black"
    )

    plt.xlabel("Next Trading Day Closing Price")
    plt.ylabel("Frequency")
    plt.title(f"{company} - Next-Day Closing Price Distribution")

    plt.tight_layout()

    plt.savefig(
        f"{OUTPUT_DIR}/{company}_target_distribution.png",
        dpi=150
    )

    plt.close()

# --------------------------------------------------
# 7. SAVE REPORTS
# --------------------------------------------------

correlation_report = pd.DataFrame(correlation_results)

correlation_report.to_csv(
    f"{OUTPUT_DIR}/feature_target_correlations.csv",
    index=False
)

company_summary = pd.DataFrame(company_summaries)

company_summary.to_csv(
    f"{OUTPUT_DIR}/company_eda_summary.csv",
    index=False
)

# --------------------------------------------------
# 8. FINAL RESULTS
# --------------------------------------------------

print("\n===== EDA FINAL SUMMARY =====")

print("Total companies:", len(companies))
print("Total records:", len(df))
print("Numeric features:", len(numeric_df.columns))

print("\nCompany-wise record counts:")
print(
    df.groupby("Company").size().to_string()
)

print("\nReports saved in:", OUTPUT_DIR)

print("\nGenerated files:")
print("- missing_values_report.csv")
print("- statistical_summary.csv")
print("- feature_target_correlations.csv")
print("- company_eda_summary.csv")
print("- Company-wise correlation heatmaps")
print("- Company-wise target distribution charts")

print("\nMACHINE LEARNING EDA COMPLETED SUCCESSFULLY!")

