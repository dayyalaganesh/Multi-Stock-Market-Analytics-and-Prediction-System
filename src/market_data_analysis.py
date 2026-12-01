import pandas as pd
from pathlib import Path

RAW_PATH = Path("data/raw")
REPORT_PATH = Path("data/quality_reports")

REPORT_PATH.mkdir(parents=True, exist_ok=True)

analysis_results = []

for file in RAW_PATH.glob("*.csv"):

    df = pd.read_csv(file)
    df["Date"] = pd.to_datetime(df["Date"])

    result = {
        "Company": file.stem,
        "First_Trading_Date": df["Date"].min().date(),
        "Last_Trading_Date": df["Date"].max().date(),
        "Trading_Days": len(df),
        "Average_Close": round(df["Close"].mean(), 2),
        "Minimum_Close": round(df["Close"].min(), 2),
        "Maximum_Close": round(df["Close"].max(), 2),
        "Total_Volume": int(df["Volume"].sum()),
        "Average_Volume": round(df["Volume"].mean(), 2)
    }

    analysis_results.append(result)

    print("\n" + "=" * 55)
    print("Company:", file.stem)
    print("=" * 55)

    for key, value in result.items():
        if key != "Company":
            print(f"{key}: {value}")

# Create final analysis report
report = pd.DataFrame(analysis_results)

report.to_csv(
    REPORT_PATH / "market_data_analysis_report.csv",
    index=False
)

print("\nFINAL MARKET DATA ANALYSIS")
print(report.to_string(index=False))

print("\nTotal Companies Analyzed:", len(report))
print("Total Trading Records:", report["Trading_Days"].sum())

print("\nAnalysis report saved successfully!")
