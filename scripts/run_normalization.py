"""Normalize Food.com ingredients and report the effect. Run from the project root."""
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from src.ingredients import normalize_column, normalize_ingredient

df = pd.read_pickle("data/processed/foodcom_recipes_clean.pkl")

before = {i for lst in df["ingredients"] for i in lst}
df["ingredients_norm"], mapping = normalize_column(df["ingredients"])
after = {i for lst in df["ingredients_norm"] for i in lst}

print(f"Distinct ingredient strings before: {len(before):,}")
print(f"Distinct ingredient names after:   {len(after):,}")
print("Strings that became empty:", sum(1 for v in mapping.values() if v == ""))

# Which normalized names merged the most original strings?
groups = defaultdict(list)
for original, norm in mapping.items():
    if norm:
        groups[norm].append(original)
biggest = sorted(groups.items(), key=lambda kv: len(kv[1]), reverse=True)[:15]
print("\nLargest merges (normalized name <- number of original strings):")
for norm, originals in biggest:
    print(f"  {norm!r} <- {len(originals)}  e.g. {originals[:4]}")

# Spot-check a few tricky inputs
tests = ["garlic cloves", "eggs", "tomatoes", "fresh ground black pepper", "pork fat",
         "fat-free milk", "all-purpose flour", "salt & pepper", "ground beef",
         "chicken breasts", "molasses", "Parmesan cheese (grated)"]
print("\nSpot checks:")
for t in tests:
    print(f"  {t!r:35} -> {normalize_ingredient(t)!r}")

counts = pd.Series([i for lst in df["ingredients_norm"] for i in lst]).value_counts()
print("\nTop 30 normalized ingredients:\n", counts.head(30).to_string())
print("\nIngredients appearing in >= 5 recipes:", (counts >= 5).sum())

print("\nRecipes with zero ingredients after normalization:",
      (df["ingredients_norm"].apply(len) == 0).sum())

df.to_pickle("data/processed/foodcom_recipes_norm.pkl")
print("Saved data/processed/foodcom_recipes_norm.pkl")