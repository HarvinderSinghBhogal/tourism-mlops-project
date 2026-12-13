"""Data registration: validate the dataset stored in the repository and print a summary."""
import sys
import pandas as pd

DATA_PATH = "tourism_project/data/tourism.csv"

# Every column listed in the data dictionary must be present
EXPECTED_COLUMNS = [
    "CustomerID", "ProdTaken", "Age", "TypeofContact", "CityTier", "DurationOfPitch",
    "Occupation", "Gender", "NumberOfPersonVisiting", "NumberOfFollowups", "ProductPitched",
    "PreferredPropertyStar", "MaritalStatus", "NumberOfTrips", "Passport",
    "PitchSatisfactionScore", "OwnCar", "NumberOfChildrenVisiting", "Designation", "MonthlyIncome",
]

df = pd.read_csv(DATA_PATH)

# Validation: stop the pipeline (non-zero exit) if anything is wrong
missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
if missing:
    sys.exit(f"Validation FAILED. Missing columns: {missing}")
if df.empty:
    sys.exit("Validation FAILED. Dataset has no rows.")
if not set(df["ProdTaken"].unique()) <= {0, 1}:
    sys.exit("Validation FAILED. ProdTaken must contain only 0 and 1.")

# Short summary
print("Validation PASSED")
print(f"Rows: {df.shape[0]}   Columns: {df.shape[1]}")
print(f"Extra columns (not in data dictionary): {[c for c in df.columns if c not in EXPECTED_COLUMNS]}")
print(f"Total missing values: {int(df.isna().sum().sum())}")
print(f"Purchase rate (ProdTaken = 1): {df['ProdTaken'].mean():.2%}")
print("\nColumn data types:")
print(df.dtypes.to_string())
