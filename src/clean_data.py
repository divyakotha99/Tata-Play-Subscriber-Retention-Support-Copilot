import pandas as pd
from pathlib import Path

# Project folder
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Input and output folders
RAW_DATA = PROJECT_ROOT / "data" / "raw"
CLEAN_DATA = PROJECT_ROOT / "data" / "clean"

# Create clean folder if it does not exist
CLEAN_DATA.mkdir(parents=True, exist_ok=True)

print("Project root:", PROJECT_ROOT)
print("Raw data folder:", RAW_DATA)
print("Clean data folder:", CLEAN_DATA)
def clean_subscribers():
    # Load original subscriber data
    df = pd.read_csv(RAW_DATA / "subscribers.csv")

    print("\nOriginal subscriber records:", len(df))

    # 1. Remove duplicate records
    df = df.drop_duplicates(subset="subscriber_id")

    # 2. Standardize city names
    city_mapping = {
        "bangalore": "Bengaluru",
        "bengaluru": "Bengaluru",
        "bombay": "Mumbai",
        "calcutta": "Kolkata",
        "madras": "Chennai",
        "hyd": "Hyderabad",
        "new delhi": "Delhi"
    }

    df["city"] = (
        df["city"]
        .str.strip()
        .str.lower()
        .replace(city_mapping)
        .str.title()
    )

    # 3. Standardize auto-renew values
    df["auto_renew"] = (
        df["auto_renew"]
        .str.strip()
        .str.lower()
        .replace({"y": "yes", "n": "no"})
        .str.title()
    )

    # 4. Handle invalid ages
    df.loc[(df["age"] < 18) | (df["age"] > 100), "age"] = pd.NA

    # 5. Save cleaned subscriber data
    output_path = CLEAN_DATA / "subscribers_clean.csv"
    df.to_csv(output_path, index=False)

    print("Clean subscriber records:", len(df))
    print("Missing ages after cleaning:", df["age"].isna().sum())
    print("Saved to:", output_path)
def clean_recharges():
    # Load original recharge data
    df = pd.read_csv(RAW_DATA / "recharges.csv")

    print("\nOriginal recharge records:", len(df))

    # 1. Remove duplicate recharge IDs
    df = df.drop_duplicates(subset="recharge_id")

    # 2. Convert amount into numeric values
    df["amount_inr"] = (
        df["amount_inr"]
        .str.replace("INR ", "", regex=False)
        .str.strip()
    )

    df["amount_inr"] = pd.to_numeric(df["amount_inr"])

    # 3. Convert recharge date into datetime
    df["recharge_date"] = pd.to_datetime(
        df["recharge_date"],
        errors="coerce"
    )

    # 4. Standardize status values
    df["status"] = df["status"].str.strip().str.lower()

    # 5. Standardize channel values
    df["channel"] = df["channel"].str.strip().str.lower()

    # 6. Save cleaned recharge data
    output_path = CLEAN_DATA / "recharges_clean.csv"
    df.to_csv(output_path, index=False)

    print("Clean recharge records:", len(df))
    print("Missing values:\n", df.isna().sum().to_string())
    print("Saved to:", output_path)