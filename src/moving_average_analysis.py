import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

RAW_PATH = Path("data/raw")
OUTPUT_PATH = Path("reports/stock_trends")

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

all_results = []

print("=" * 65)
print("MOVING AVERAGE AND TECHNICAL INDICATOR ANALYSIS")
print("=" * 65)

for file in sorted(RAW_PATH.glob("*.csv")):

    df = pd.read_csv(file)

    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    # Calculate moving averages
    df["MA7"] = df["Close"].rolling(window=7).mean()
    df["MA20"] = df["Close"].rolling(window=20).mean()
    df["MA50"] = df["Close"].rolling(window=50).mean()

    # Detect moving average crossovers
    df["Previous_Difference"] = (
        df["MA20"].shift(1) - df["MA50"].shift(1)
    )

    df["Current_Difference"] = df["MA20"] - df["MA50"]

    df["Signal"] = "No Signal"

    golden_cross = (
        (df["Previous_Difference"] <= 0) &
        (df["Current_Difference"] > 0)
    )

    death_cross = (
        (df["Previous_Difference"] >= 0) &
        (df["Current_Difference"] < 0)
    )

    df.loc[golden_cross, "Signal"] = "Golden Cross"
    df.loc[death_cross, "Signal"] = "Death Cross"

    # Collect crossover events
    events = df[df["Signal"] != "No Signal"]

    for _, event in events.iterrows():
        all_results.append({
            "Company": file.stem,
            "Date": event["Date"].date(),
            "Signal": event["Signal"],
            "Closing_Price": round(event["Close"], 2),
            "MA20": round(event["MA20"], 2),
            "MA50": round(event["MA50"], 2)
        })

    # Create chart
    plt.figure(figsize=(14, 7))

    plt.plot(df["Date"], df["Close"],
             label="Closing Price", alpha=0.45)

    plt.plot(df["Date"], df["MA7"], label="MA7")
    plt.plot(df["Date"], df["MA20"], label="MA20")
    plt.plot(df["Date"], df["MA50"], label="MA50")

    plt.title(f"{file.stem} - Moving Average Analysis")
    plt.xlabel("Date")
    plt.ylabel("Closing Price")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    chart_path = OUTPUT_PATH / f"{file.stem}_moving_averages.png"

    plt.savefig(chart_path, dpi=150)
    plt.close()

    print(f"\nCompany: {file.stem}")
    print("Latest Closing Price:", round(df["Close"].iloc[-1], 2))
    print("Latest MA7:", round(df["MA7"].iloc[-1], 2))
    print("Latest MA20:", round(df["MA20"].iloc[-1], 2))
    print("Latest MA50:", round(df["MA50"].iloc[-1], 2))
    print("Golden Cross Events:", (df["Signal"] == "Golden Cross").sum())
    print("Death Cross Events:", (df["Signal"] == "Death Cross").sum())
    print("Chart saved:", chart_path)

# Save crossover event report
events_df = pd.DataFrame(
    all_results,
    columns=[
        "Company", "Date", "Signal",
        "Closing_Price", "MA20", "MA50"
    ]
)

events_path = OUTPUT_PATH / "moving_average_signals.csv"
events_df.to_csv(events_path, index=False)

print("\n" + "=" * 65)
print("CROSSOVER SUMMARY")
print("=" * 65)

if events_df.empty:
    print("No crossover events found.")
else:
    print(events_df.to_string(index=False))

print("\nCompanies analyzed:", len(list(RAW_PATH.glob("*.csv"))))
print("Crossover events:", len(events_df))
print("Crossover report:", events_path)
print("\nMoving average analysis completed successfully!")
