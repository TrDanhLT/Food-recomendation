"""Phase 2 step 1: explore label conflicts and outliers (read-only)."""
import ast, re
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

Path("reports/figures").mkdir(parents=True, exist_ok=True)

# ---------- Food.com ----------
rec = pd.read_csv("data/raw/foodcom/RAW_recipes.csv",
                  usecols=["id", "name", "tags", "ingredients", "nutrition"])
for col in ["tags", "ingredients", "nutrition"]:
    rec[col] = rec[col].apply(ast.literal_eval)
rec["calories"] = rec["nutrition"].apply(lambda x: x[0])
tags = rec["tags"].apply(set)

MEAT_TAGS = {"meat", "poultry", "chicken", "beef", "pork", "seafood", "fish",
             "shellfish", "shrimp", "turkey", "bacon", "ham", "lamb-sheep"}
vegan = tags.apply(lambda s: "vegan" in s)
veg = tags.apply(lambda s: "vegetarian" in s)
meat = tags.apply(lambda s: bool(s & MEAT_TAGS))
eggdairy = tags.apply(lambda s: "eggs-dairy" in s)

print("Vegan tag:", vegan.sum(), "| vegetarian-only:", (veg & ~vegan).sum())
print("Meat/fish tag:", meat.sum())
print("Vegetarian AND meat tag (conflict):", (veg & meat).sum())
print("Vegan AND meat tag (conflict):", (vegan & meat).sum())
print("Vegan AND eggs-dairy tag (conflict):", (vegan & eggdairy).sum())
print("No diet tag at all:", (~veg & ~vegan & ~meat).sum())

# Exploratory word lists (NOT the final dictionary)
def has_word(ings, words):
    pat = re.compile(r"\b(" + "|".join(words) + r")\b")
    return any(pat.search(i) for i in ings)

MEAT_WORDS = ["chicken", "beef", "pork", "bacon", "ham", "sausage", "turkey", "lamb",
              "shrimp", "salmon", "tuna", "fish", "anchovy", "steak"]
ANIMAL_WORDS = ["milk", "butter", "cheese", "egg", "eggs", "honey", "yogurt", "cream",
                "mayonnaise"]
rec["has_meat_word"] = rec["ingredients"].apply(lambda x: has_word(x, MEAT_WORDS))
rec["has_animal_word"] = rec["ingredients"].apply(lambda x: has_word(x, ANIMAL_WORDS))

vt = rec[veg & ~vegan & ~meat]
print("\nVegetarian-tagged recipes containing a meat word:", vt["has_meat_word"].sum(), "of", len(vt))
print(vt[vt["has_meat_word"]][["name", "ingredients"]].head(10).to_string())
vg = rec[vegan]
print("\nVegan-tagged recipes containing an animal word:", vg["has_animal_word"].sum(), "of", len(vg))
print(vg[vg["has_animal_word"]][["name", "ingredients"]].head(10).to_string())
nm = rec[meat & ~veg & ~vegan]
print("\nMeat-tagged recipes with NO meat word in ingredients:", (~nm["has_meat_word"]).sum(), "of", len(nm))

# ---------- Epicurious ----------
epr = pd.read_csv(next(Path("data/raw/epicurious").rglob("epi_r.csv"))).drop_duplicates()
bad = epr[(epr["vegan"] == 1) & (epr["vegetarian"] == 0)]
print("\nEpicurious vegan-but-not-vegetarian rows (after dedup):", len(bad))
print(bad["title"].head(15).tolist())

# ---------- Figures ----------
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
rec["calories"].clip(upper=6000).plot.hist(bins=60, ax=ax[0])
ax[0].set_title("Food.com calories (clipped at 6000 for display)")
epr["calories"].dropna().clip(upper=6000).plot.hist(bins=60, ax=ax[1])
ax[1].set_title("Epicurious calories (clipped at 6000 for display)")
plt.tight_layout()
plt.savefig("reports/figures/calorie_distributions_raw.png", dpi=150)
print("\nSaved reports/figures/calorie_distributions_raw.png")