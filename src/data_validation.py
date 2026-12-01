import pandas as pd
from pathlib import Path

RAW_PATH = Path("data/raw")
REPORT_PATH = Path("data/quality_reports")
REPORT_PATH.mkdir(parents=True, exist_ok=True)

results = []

for file in RAW_PATH.glob("*.csv"):
    df = pd.read_csv(file)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

    invalid_prices = (
        (df[["Open", "High", "Low", "Close"]] <= 0).any(axis=1)
    )
    invalid_high = df["High"] < df[["Open", "Close", "Low"]].max(axis=1)
    invalid_low = df["Low"] > df[["Open", "Close", "High"]].min(axis=1)
    invalid_volume = df["Volume"] < 0

    result = {
        "Company": file.stem,
        "Total_Records": len(df),
        "Invalid_Dates": int(df["Date"].isna().sum()),
        "Duplicate_Dates": int(df["Date"].duplicated().sum()),
        "Invalid_Prices": int(invalid_prices.sum()),
        "Invalid_High": int(invalid_high.sum()),
        "Invalid_Low": int(invalid_low.sum()),
        "Invalid_Volume": int(invalid_volume.sum())
    }

    results.append(result)
    print(result)

report = pd.DataFrame(results)
report.to_csv(REPORT_PATH / "stock_data_validation_report.csv", index=False)

print("\nFINAL VALIDATION REPORT")
print(report.to_string(index=False))
print("\nReport saved successfully.")
