"""Phase 1 final checks (read-only). Run from the project root."""
import ast
from pathlib import Path
import pandas as pd

# 1. USDA SR Legacy: find files wherever they were extracted
usda = Path("data/external/usda/sr_legacy")
nutrient_path = next(usda.rglob("nutrient.csv"))
print("USDA files found in:", nutrient_path.parent)
nutrient = pd.read_csv(nutrient_path)
pattern = "Energy|Protein|Total lipid|Carbohydrate, by difference|Fiber, total"
print(nutrient[nutrient["name"].str.contains(pattern, case=False, regex=True)]
      [["id", "name", "unit_name"]].to_string(index=False))
food = pd.read_csv(next(usda.rglob("food.csv")))
print("data_type counts:", food["data_type"].value_counts().to_dict())
print(food["description"].sample(10, random_state=1).to_string(index=False))

# 2. Food.com: which tags could support dietary labels?
recipes = pd.read_csv("data/raw/foodcom/RAW_recipes.csv", usecols=["id", "tags"])
tags = recipes["tags"].apply(ast.literal_eval)
tag_counts = pd.Series([t for lst in tags for t in lst]).value_counts()
print("\nDistinct Food.com tags:", len(tag_counts))
mask = tag_counts.index.str.contains(
    "meat|poultry|seafood|fish|pork|beef|chicken|lamb|turkey|egg|dairy|vegan|vegetarian|"
    "shellfish|shrimp|bacon|ham", regex=True)
print(tag_counts[mask].to_string())

# 3. Epicurious: label overlap and corrupt values in epi_r.csv
base = Path("data/raw/epicurious")
epr = pd.read_csv(next(base.rglob("epi_r.csv")))
print("\nepi_r: vegan but NOT vegetarian:", ((epr["vegan"] == 1) & (epr["vegetarian"] == 0)).sum())
print("epi_r: rows after dropping exact duplicates:", len(epr.drop_duplicates()))
print(epr[["calories", "protein", "fat", "sodium"]]
      .quantile([0.5, 0.9, 0.99, 0.999]).round(1).to_string())
print("calories > 10,000:", (epr["calories"] > 10000).sum())

# 4. Epicurious JSON: categories and ingredient text
epi = pd.read_json(next(base.rglob("full_format_recipes.json")))
print("\nJSON rows:", len(epi), "| rows without a title:", epi["title"].isna().sum())
epi = epi.dropna(subset=["title"])
cats = epi["categories"].explode().value_counts()
print("Distinct categories:", len(cats))
print(cats.head(40).to_string())
print("Vegan:", cats.get("Vegan", 0), "| Vegetarian:", cats.get("Vegetarian", 0),
      "| Pescatarian:", cats.get("Pescatarian", 0))
print("\nSample ingredient lines:", epi["ingredients"].iloc[0][:5])
print("Duplicate titles:", epi["title"].duplicated().sum())