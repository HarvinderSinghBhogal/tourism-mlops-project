"""Data preparation: clean the data, drop unneeded columns, split into train/test, save locally."""
import pandas as pd
from sklearn.model_selection import train_test_split

# 1. Load the dataset directly from the repository data folder
df = pd.read_csv("tourism_project/data/tourism.csv")
print("Raw shape:", df.shape)

# 2. Remove columns that carry no predictive information (row number and customer ID)
df = df.drop(columns=["Unnamed: 0", "CustomerID"], errors="ignore")

# 3. Fix the inconsistent category label (Single and Unmarried are kept separate: they buy at different rates)
df["Gender"] = df["Gender"].replace({"Fe Male": "Female"})        # typing error

# 4. Remove repeated rows so the same record cannot sit in both train and test
before = len(df)
df = df.drop_duplicates().reset_index(drop=True)
print("Duplicate rows removed:", before - len(df))
print("Clean shape:", df.shape)

# 5. Separate the inputs (X) from the answer we want to predict (y)
X = df.drop(columns=["ProdTaken"])
y = df["ProdTaken"]

# 6. 80/20 split. stratify=y keeps the same share of buyers in both parts
Xtrain, Xtest, ytrain, ytest = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 7. Save locally; the GitHub workflow uploads these files as an artifact
Xtrain.to_csv("Xtrain.csv", index=False)
Xtest.to_csv("Xtest.csv", index=False)
ytrain.to_csv("ytrain.csv", index=False)
ytest.to_csv("ytest.csv", index=False)

print("Train:", Xtrain.shape, " buyers:", f"{ytrain.mean():.2%}")
print("Test :", Xtest.shape, " buyers:", f"{ytest.mean():.2%}")
