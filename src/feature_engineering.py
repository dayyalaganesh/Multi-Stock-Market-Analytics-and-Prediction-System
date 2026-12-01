import pandas as pd
from pathlib import Path

RAW_DIR = Path("data/raw")
OUTPUT_DIR = Path("data/processed")
OUTPUT_FILE = OUTPUT_DIR / "all_stocks_features.csv"

all_features = []

print("=" * 65)
print("MULTI-STOCK MARKET - FEATURE ENGINEERING")
print("=" * 65)

csv_files = sorted(RAW_DIR.glob("*.csv"))

if not csv_files:
    raise FileNotFoundError("No CSV files found in data/raw/")

for file in csv_files:

    company = file.stem

    print(f"\nProcessing: {company}")

    df = pd.read_csv(file)

    required_columns = ["Date", "Close", "Volume"]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(f"{file.name} is missing column: {column}")

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
    df["Volume"] = pd.to_numeric(df["Volume"], errors="coerce")

    df = df.dropna(subset=["Date", "Close", "Volume"])
    df = df.sort_values("Date").drop_duplicates(subset=["Date"])
    df = df.reset_index(drop=True)

    # Company identification
    df["Company"] = company

    # Daily percentage return
    df["Daily_Return"] = df["Close"].pct_change() * 100

    # Moving averages
    df["MA7"] = df["Close"].rolling(window=7).mean()
    df["MA20"] = df["Close"].rolling(window=20).mean()
    df["MA50"] = df["Close"].rolling(window=50).mean()

    # Previous trading day's information
    df["Previous_Close"] = df["Close"].shift(1)
    df["Previous_Daily_Return"] = df["Daily_Return"].shift(1)

    # Target: next trading day's closing price
    df["Target_Next_Close"] = df["Close"].shift(-1)

    # Keep only required columns
    feature_columns = [
        "Date",
        "Company",
        "Close",
        "Volume",
        "Daily_Return",
        "MA7",
        "MA20",
        "MA50",
        "Previous_Close",
        "Previous_Daily_Return",
        "Target_Next_Close"
    ]

    df = df[feature_columns]

    original_rows = len(df)

    # Remove rows without sufficient historical or target information
    df = df.dropna().reset_index(drop=True)

    all_features.append(df)

    print(f"Original rows: {original_rows}")
    print(f"Usable feature rows: {len(df)}")
    print(f"Removed rows: {original_rows - len(df)}")

# Combine all companies
final_df = pd.concat(all_features, ignore_index=True)

# Save engineered dataset
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
final_df.to_csv(OUTPUT_FILE, index=False)

print("\n" + "=" * 65)
print("FEATURE ENGINEERING SUMMARY")
print("=" * 65)

print(f"Companies processed: {final_df['Company'].nunique()}")
print(f"Total usable records: {len(final_df)}")
print(f"Total features including target: {len(final_df.columns)}")

print("\nCompany-wise records:")
print(final_df.groupby("Company").size().to_string())

print("\nFinal columns:")
print(final_df.columns.tolist())

print("\nMissing values:")
print(final_df.isnull().sum().to_string())

print("\nSample engineered records:")
print(final_df.head(5).to_string(index=False))

print("\nTarget verification:")
print(
    final_df[
        ["Company", "Date", "Close", "Target_Next_Close"]
    ].head(5).to_string(index=False)
)

print(f"\nDataset saved to: {OUTPUT_FILE}")
print("\nFEATURE ENGINEERING COMPLETED SUCCESSFULLY!")
