from pathlib import Path
import pandas as pd

root = Path("data/external/usda/sr_legacy")
nutrient = pd.read_csv(root / "nutrient.csv")
wanted = nutrient[nutrient["name"].str.contains(
    "Energy|Protein|Total lipid|Carbohydrate, by difference|Fiber, total", case=False, regex=True)]
print(wanted[["id", "name", "unit_name"]].to_string(index=False))

food = pd.read_csv(root / "food.csv")
print("\nfood.csv data_type values:", food["data_type"].value_counts().to_dict())
print(food["description"].sample(10, random_state=1).to_string(index=False))