"""Create small sample files that are safe to commit. Run from the project root."""
import json
from pathlib import Path

import pandas as pd

out = Path("data/sample")
out.mkdir(parents=True, exist_ok=True)

food = pd.read_pickle("data/processed/foodcom_recipes_split.pkl")
s = food[food["diet_label"].notna()].sample(2000, random_state=42)
cols = ["id", "minutes", "n_steps", "n_ingredients", "calories", "fat_pdv", "sugar_pdv",
        "sodium_pdv", "protein_pdv", "satfat_pdv", "carbs_pdv",
        "calorie_label", "diet_label", "vegan_label", "split"]
sample = s[cols].copy()
sample["ingredients_norm"] = s["ingredients_norm"].apply(json.dumps)
sample.to_csv(out / "foodcom_sample.csv", index=False)

inter = pd.read_csv("data/raw/foodcom/RAW_interactions.csv",
                    usecols=["user_id", "recipe_id", "date", "rating"])
inter[inter["recipe_id"].isin(set(s["id"]))].to_csv(out / "foodcom_interactions_sample.csv",
                                                   index=False)

epi = pd.read_pickle("data/processed/epicurious_clean.pkl")
e = epi[epi["diet_label"].notna()].sample(1000, random_state=42)
e2 = e[["calories", "protein", "fat", "sodium", "diet_label", "vegan_label"]].copy()
e2["ingredients_norm"] = e["ingredients_norm"].apply(json.dumps)
e2.to_csv(out / "epicurious_sample.csv", index=False)

pd.read_csv("data/processed/usda_lookup_verified.csv").to_csv(out / "usda_lookup_verified.csv",
                                                            index=False)
for p in sorted(out.iterdir()):
    print(f"{p.name}: {p.stat().st_size / 1e6:.2f} MB")