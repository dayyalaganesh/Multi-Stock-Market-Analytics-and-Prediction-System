import pandas as pd
from pathlib import Path

data_path = Path("data/raw")

for file in data_path.glob("*.csv"):

    df = pd.read_csv(file)

    dates = pd.to_datetime(df["Date"], errors="coerce")

    print("Invalid Dates:", dates.isna().sum())
    print("Date Range:", dates.min(), "to", dates.max())
    print("Duplicate Dates:", dates.duplicated().sum())
    print("Chronological Order:", dates.is_monotonic_increasing)
    print("\n" + "=" * 50)
    print("Company:", file.stem)
    print("=" * 50)

    print("Shape:", df.shape)
    print("Columns:", list(df.columns))
    print("\nData Types:")
    print(df.dtypes)

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nDuplicate Rows:", df.duplicated().sum())

    print("\nFirst 5 Records:")
    print(df.head())
