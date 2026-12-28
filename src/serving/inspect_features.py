
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "train.csv"
)

data = pd.read_csv(TRAIN_PATH)

features = data.drop(columns=["Revenue"])

print("INPUT FEATURE ANALYSIS")
print("=" * 60)

for column in features.columns:

    values = features[column]

    print(f"\nFeature: {column}")
    print(f"Data type: {values.dtype}")
    print(f"Unique values: {values.nunique()}")

    if pd.api.types.is_bool_dtype(values):

        print(f"Allowed values: {values.unique().tolist()}")

    elif pd.api.types.is_numeric_dtype(values):

        print(f"Minimum: {values.min()}")
        print(f"Maximum: {values.max()}")

        if values.nunique() <= 20:
            print(f"Observed values: {sorted(values.unique().tolist())}")

    else:

        print(f"Observed values: {sorted(values.unique().tolist())}")

print("\nFEATURE ANALYSIS COMPLETED")
