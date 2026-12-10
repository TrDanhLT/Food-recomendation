"""Read-only inspection of the Food.com files. Run from the project root."""
from pathlib import Path
import pandas as pd

RAW = Path("data/raw/foodcom")

def describe(df: pd.DataFrame, name: str) -> None:
    print("=" * 70)
    print(f"{name}: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print("-" * 70)
    print("Column dtypes:")
    print(df.dtypes.to_string())
    print("\nMissing values per column:")
    print(df.isna().sum().to_string())
    print("\nDuplicate rows:", df.duplicated().sum())
    print("\nFirst 3 rows:")
    with pd.option_context("display.max_columns", None, "display.width", 200,
                           "display.max_colwidth", 80):
        print(df.head(3).to_string())

recipes = pd.read_csv(RAW / "RAW_recipes.csv")
interactions = pd.read_csv(RAW / "RAW_interactions.csv")

describe(recipes, "RAW_recipes.csv")
describe(interactions, "RAW_interactions.csv")

print("=" * 70)
print("Raw 'nutrition' value of the first 3 recipes (still a string):")
print(recipes["nutrition"].head(3).tolist())

print("\nRating distribution:")
print(interactions["rating"].value_counts().sort_index().to_string())

print("\nUnique recipes in interactions:", interactions["recipe_id"].nunique())
print("Unique users:", interactions["user_id"].nunique())

ids_r = set(recipes["id"])
ids_i = set(interactions["recipe_id"])
print("Recipes with no interactions:", len(ids_r - ids_i))
print("Interaction recipe_ids not in recipes:", len(ids_i - ids_r))