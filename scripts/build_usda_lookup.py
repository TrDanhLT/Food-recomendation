"""Per-100g USDA table plus a manually mapped lookup for frequent Food.com ingredients."""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import pandas as pd

ROOT = Path("data/external/usda/sr_legacy")
NUTRIENT_IDS = {1008: "kcal", 1003: "protein_g", 1004: "fat_g", 1005: "carb_g", 1079: "fiber_g"}
EXCLUDE = (r"^(?:babyfood|restaurant|fast foods|school lunch|usda commodity|on the border|"
           r"mcdonald|burger king|wendy|taco bell|pizza hut|domino|papa john|little caesars|"
           r"kfc|campbell|keebler|kraft|kellogg|general mills|applebee|denny|olive garden|"
           r"subway|arby|dairy queen|popeye|hardee|jack in the box|sonic|carl|chick-fil)")

# ingredient -> regex for the exact USDA description (case-insensitive).
# If several USDA rows match, the shortest (most generic) description is used.
OVERRIDES = {
    "salt": r"^Salt, table$",
    "butter": r"^Butter, salted$",
    "garlic": r"^Garlic, raw$",
    "sugar": r"^Sugars, granulated$",
    "brown sugar": r"^Sugars, brown$",
    "egg": r"^Egg, whole, raw, fresh$",
    "onion": r"^Onions, raw$",
    "green onion": r"^Onions, spring or scallions",
    "pepper": r"^Spices, pepper, black$",
    "flour": r"^Wheat flour, white, all-purpose, enriched, bleached$",
    "olive oil": r"^Oil, olive, salad or cooking$",
    "vegetable oil": r"^Oil, soybean, salad or cooking$",
    "water": r"^Beverages, water, tap",
    "milk": r"^Milk, whole, 3\.25% milkfat",
    "lemon juice": r"^Lemon juice, raw$",
    "tomato": r"^Tomatoes, red, ripe, raw",
    "baking powder": r"^Leavening agents, baking powder, double-acting",
    "baking soda": r"^Leavening agents, baking soda$",
    "parmesan cheese": r"^Cheese, parmesan, (?:grated|hard)",
    "parsley": r"^Parsley, fresh$",
    "carrot": r"^Carrots, raw$",
    "sour cream": r"^Cream, sour, cultured$",
    "vanilla extract": r"^Vanilla extract$",
    "chicken breast": r"^Chicken, broilers or fryers, breast, (?:skinless, boneless, )?meat only, raw",
    "cinnamon": r"^Spices, cinnamon, ground$",
    "garlic powder": r"^Spices, garlic powder$",
    "cream cheese": r"^Cheese, cream$",
    "chicken broth": r"^Soup, chicken broth, ready-to-serve",
    "soy sauce": r"^Soy sauce made from soy and wheat",
    "honey": r"^Honey$",
    "cheddar cheese": r"^Cheese, cheddar",
    "celery": r"^Celery, raw$",
    "mayonnaise": r"^Salad dressing, mayonnaise, regular$",
    "ground beef": r"^Beef, ground, 80% lean meat",
    "mushroom": r"^Mushrooms, white, raw$",
    "potato": r"^Potatoes, (?:white, )?flesh and skin, raw$",
    "cilantro": r"^Coriander \(cilantro\) leaves, raw$",
}

# ---- 1. USDA table, nutrients per 100 g ----
food = pd.read_csv(next(ROOT.rglob("food.csv")), usecols=["fdc_id", "description"])
fn = pd.read_csv(next(ROOT.rglob("food_nutrient.csv")), usecols=["fdc_id", "nutrient_id", "amount"])
fn = fn[fn["nutrient_id"].isin(NUTRIENT_IDS)]
wide = (fn.pivot_table(index="fdc_id", columns="nutrient_id", values="amount", aggfunc="first")
          .rename(columns=NUTRIENT_IDS).reset_index())
usda = food.merge(wide, on="fdc_id", how="inner").dropna(subset=["kcal"])
usda = usda[~usda["description"].str.contains(EXCLUDE, case=False, regex=True)].reset_index(drop=True)
Path("data/processed").mkdir(parents=True, exist_ok=True)
usda.to_csv("data/processed/usda_sr_legacy_per100g.csv", index=False)
print("USDA foods kept:", len(usda))

# ---- 2. Apply the manual mapping ----
df = pd.read_pickle("data/processed/foodcom_recipes_norm.pkl")
counts = pd.Series([i for ls in df["ingredients_norm"] for i in ls]).value_counts()

rows = []
print("\nMAPPING RESULTS (check every line):")
for ing, rx in OVERRIDES.items():
    hits = usda[usda["description"].str.contains(rx, case=False, regex=True)]
    if hits.empty:
        print(f"  NO MATCH  {ing!r:18} pattern {rx!r}")
        continue
    pick = hits.loc[hits["description"].str.len().idxmin()]
    print(f"  {ing!r:18} -> {pick['description']!r}  ({len(hits)} candidate(s), "
          f"{pick['kcal']:.0f} kcal/100g)")
    rows.append({"ingredient": ing, "n_recipes": int(counts.get(ing, 0)),
                 "usda_description": pick["description"],
                 **{c: round(pick[c], 1) for c in NUTRIENT_IDS.values()}})

out = pd.DataFrame(rows)
Path("reports/results").mkdir(parents=True, exist_ok=True)
out.to_csv("data/processed/usda_lookup_verified.csv", index=False)

mentions = counts.sum()
covered = out.set_index("ingredient")["n_recipes"].sum()
print(f"\nMapped {len(out)} of {len(OVERRIDES)} patterns. "
      f"These ingredients make up {covered / mentions:.1%} of all ingredient mentions "
      f"({out['n_recipes'].max():,} recipes for the most common one).")