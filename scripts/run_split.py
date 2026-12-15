"""Create the train/test split and the training-based calorie labels."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from src.preprocessing import add_calorie_label
from src.splitting import split_train_test, make_group_key

df = pd.read_pickle("data/processed/foodcom_recipes_norm.pkl")
df = split_train_test(df)

train = df["split"] == "train"
low, high = df.loc[train, "calories"].quantile([1 / 3, 2 / 3])
df, thresholds = add_calorie_label(df, thresholds=(low, high))
print(f"Calorie thresholds from TRAIN only: {low:.1f} and {high:.1f} kcal")

print("\nSplit sizes:\n", df["split"].value_counts().to_string())
for col in ["calorie_label", "diet_label", "vegan_label"]:
    tab = (df.groupby("split")[col].value_counts(normalize=True, dropna=False)
             .unstack("split").round(3))
    print(f"\n{col} (share within each split):\n", tab.to_string())

keys = make_group_key(df["name"])
overlap = set(keys[train]) & set(keys[~train])
print("\nRecipe-name groups appearing in BOTH train and test:", len(overlap))
assert len(overlap) == 0, "group leakage!"

df.to_pickle("data/processed/foodcom_recipes_split.pkl")
print("Saved data/processed/foodcom_recipes_split.pkl")