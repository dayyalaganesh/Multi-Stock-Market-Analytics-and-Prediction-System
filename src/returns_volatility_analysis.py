import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np

RAW_PATH = Path("data/raw")
OUTPUT_PATH = Path("reports/stock_trends")

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

results = []

print("=" * 65)
print("DAILY RETURNS AND VOLATILITY ANALYSIS")
print("=" * 65)

for file in sorted(RAW_PATH.glob("*.csv")):

    df = pd.read_csv(file)

    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    # Calculate daily percentage returns
    df["Daily_Return"] = df["Close"].pct_change() * 100

    returns = df["Daily_Return"].dropna()

    # Calculate statistical measures
    average_return = returns.mean()
    maximum_return = returns.max()
    minimum_return = returns.min()
    daily_volatility = returns.std()

    # Annualized volatility using 252 trading days
    annualized_volatility = daily_volatility * np.sqrt(252)

    results.append({
        "Company": file.stem,
        "Average_Daily_Return_%": round(average_return, 4),
        "Maximum_Daily_Return_%": round(maximum_return, 4),
        "Minimum_Daily_Return_%": round(minimum_return, 4),
        "Daily_Volatility_%": round(daily_volatility, 4),
        "Annualized_Volatility_%": round(annualized_volatility, 4)
    })

    # Plot daily returns
    plt.figure(figsize=(12, 5))

    plt.plot(
        df["Date"],
        df["Daily_Return"],
        label="Daily Return",
        linewidth=1
    )

    plt.axhline(
        y=0,
        linestyle="--",
        label="Zero Return"
    )

    plt.title(f"{file.stem} - Daily Returns (2025)")
    plt.xlabel("Date")
    plt.ylabel("Daily Return (%)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    chart_path = OUTPUT_PATH / f"{file.stem}_daily_returns.png"

    plt.savefig(chart_path, dpi=150)
    plt.close()

    print(f"\nCompany: {file.stem}")
    print(f"Average Daily Return: {average_return:.4f}%")
    print(f"Maximum Daily Return: {maximum_return:.4f}%")
    print(f"Minimum Daily Return: {minimum_return:.4f}%")
    print(f"Daily Volatility: {daily_volatility:.4f}%")
    print(f"Annualized Volatility: {annualized_volatility:.4f}%")
    print(f"Chart saved: {chart_path}")

# Create final summary
summary = pd.DataFrame(results)

summary = summary.sort_values(
    "Annualized_Volatility_%",
    ascending=False
)

summary_path = OUTPUT_PATH / "returns_volatility_summary.csv"

summary.to_csv(summary_path, index=False)

print("\n" + "=" * 65)
print("FINAL VOLATILITY SUMMARY")
print("=" * 65)

print(summary.to_string(index=False))

print("\nCompanies analyzed:", len(summary))
print("Daily return charts generated:", len(summary))
print("Summary saved:", summary_path)

print("\nAnalysis completed successfully!")
