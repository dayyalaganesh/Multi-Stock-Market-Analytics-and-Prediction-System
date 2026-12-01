import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

RAW_PATH = Path("data/raw")
OUTPUT_PATH = Path("reports/stock_trends")

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

trend_results = []

for file in RAW_PATH.glob("*.csv"):

    df = pd.read_csv(file)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date")

    # Find highest and lowest closing prices
    highest = df.loc[df["Close"].idxmax()]
    lowest = df.loc[df["Close"].idxmin()]

    # Create stock price chart
    plt.figure(figsize=(12, 6))

    plt.plot(
        df["Date"],
        df["Close"],
        label="Closing Price"
    )

    plt.scatter(
        highest["Date"],
        highest["Close"],
        label="Highest Close"
    )

    plt.scatter(
        lowest["Date"],
        lowest["Close"],
        label="Lowest Close"
    )

    plt.title(f"{file.stem} - Stock Price Trend (2025)")
    plt.xlabel("Date")
    plt.ylabel("Closing Price")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    # Save chart
    chart_path = OUTPUT_PATH / f"{file.stem}_trend.png"
    plt.savefig(chart_path, dpi=150)
    plt.close()

    result = {
        "Company": file.stem,
        "Highest_Close": round(highest["Close"], 2),
        "Highest_Date": highest["Date"].date(),
        "Lowest_Close": round(lowest["Close"], 2),
        "Lowest_Date": lowest["Date"].date(),
        "Chart_File": chart_path.name
    }

    trend_results.append(result)

    print(f"Chart created: {chart_path}")

# Save summary report
report = pd.DataFrame(trend_results)

report.to_csv(
    OUTPUT_PATH / "stock_trend_summary.csv",
    index=False
)

print("\nSTOCK TREND SUMMARY")
print(report.to_string(index=False))

print("\nCompanies analyzed:", len(report))
print("Charts generated:", len(trend_results))
print("Trend analysis completed successfully!")
