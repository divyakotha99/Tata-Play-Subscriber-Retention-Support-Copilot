import pandas as pd
import sqlite3
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLEAN_DATA = PROJECT_ROOT / "data" / "clean"
DATABASE_PATH = PROJECT_ROOT / "data" / "tata_play.db"

# Connect to SQLite database
connection = sqlite3.connect(DATABASE_PATH)

print("Connected to SQLite database!")

# Load cleaned datasets
subscribers = pd.read_csv(CLEAN_DATA / "subscribers_clean.csv")
recharges = pd.read_csv(CLEAN_DATA / "recharges_clean.csv")
plans = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "plans.csv")

# Store datasets as database tables
subscribers.to_sql("subscribers", connection, if_exists="replace", index=False)
recharges.to_sql("recharges", connection, if_exists="replace", index=False)
plans.to_sql("plans", connection, if_exists="replace", index=False)

print("Tables created successfully!")
print("1. subscribers")
print("2. recharges")
print("3. plans")

# Close database connection
connection.close()

print("Database saved at:", DATABASE_PATH)