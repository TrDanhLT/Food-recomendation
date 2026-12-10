"""Deeper read-only inspection of Food.com. Run from the project root."""
import ast
from pathlib import Path
import pandas as pd

RAW = Path("data/raw/foodcom")
recipes = pd.read_csv(RAW / "RAW_recipes.csv")
inter = pd.read_csv(RAW / "RAW_interactions.csv")

# 1. Parse the text lists into real Python lists (in memory only)
nutr_cols = ["calories", "fat_pdv", "sugar_pdv", "sodium_pdv",
             "protein_pdv", "satfat_pdv", "carbs_pdv"]
nutr = pd.DataFrame(recipes["nutrition"].apply(ast.literal_eval).tolist(),
                    columns=nutr_cols)
print("Nutrition columns (ASSUMED order, unverified):")
print(nutr.describe(percentiles=[.01, .25, .5, .75, .99]).T.to_string())

# 2. Calorie sanity: percentile cut-offs and extreme values
print("\nCalories >= 5000:", (nutr["calories"] >= 5000).sum())
print("Calories == 0:", (nutr["calories"] == 0).sum())
print("Calorie terciles (33%, 66%):",
      nutr["calories"].quantile([0.33, 0.66]).round(1).tolist())

# 3. Tags: how many recipes carry dietary tags?
tags = recipes["tags"].apply(ast.literal_eval)
for t in ["vegan", "vegetarian", "dietary", "low-calorie", "low-carb", "high-protein"]:
    print(f"Tag '{t}':", tags.apply(lambda x: t in x).sum())
print("Vegan tagged but NOT vegetarian tagged:",
      (tags.apply(lambda x: "vegan" in x) & ~tags.apply(lambda x: "vegetarian" in x)).sum())

# 4. Ingredients: format and most common items
ings = recipes["ingredients"].apply(ast.literal_eval)
print("\nIngredients per recipe:", ings.apply(len).describe().round(1).to_dict())
top = pd.Series([i for lst in ings for i in lst]).value_counts()
print("Distinct ingredient strings:", len(top))
print(top.head(25).to_string())

# 5. Time and duplicates
print("\nminutes describe:\n", recipes["minutes"].describe(percentiles=[.5, .99]).to_string())
print("Recipes with minutes > 10080 (1 week):", (recipes["minutes"] > 10080).sum())
print("Duplicate recipe names:", recipes["name"].duplicated().sum())

# 6. Interactions
inter["date"] = pd.to_datetime(inter["date"])
print("\nDate range:", inter["date"].min().date(), "->", inter["date"].max().date())
per_user = inter.groupby("user_id").size()
per_item = inter.groupby("recipe_id").size()
print("Ratings per user:", per_user.describe(percentiles=[.5, .9]).round(1).to_dict())
print("Users with >= 5 interactions:", (per_user >= 5).sum())
print("Ratings per recipe:", per_item.describe(percentiles=[.5, .9]).round(1).to_dict())
print("Rating 0 rows with a review text:",
      ((inter["rating"] == 0) & inter["review"].notna()).sum(), "of", (inter["rating"] == 0).sum())