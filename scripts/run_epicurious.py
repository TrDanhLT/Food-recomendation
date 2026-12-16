"""Clean Epicurious, build labels, and compare its vocabulary with Food.com."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import pandas as pd
from src.epicurious import (load_epicurious, clean_epicurious, add_diet_labels,
                            extract_name, MEAT_CATS, DAIRY_EGG_CATS)

raw = load_epicurious()
df, report = clean_epicurious(raw)
print("CLEANING REPORT")
for rule, n in report:
    print(f"  {rule}: {n:,}")

# Categories: which provisional meat/dairy names really exist, and what else looks relevant
counts = df["categories"].explode().str.lower().value_counts()
print("\nProvisional MEAT categories that exist:",
      {c: int(counts[c]) for c in sorted(MEAT_CATS) if c in counts})
print("Provisional DAIRY/EGG categories that exist:",
      {c: int(counts[c]) for c in sorted(DAIRY_EGG_CATS) if c in counts})
hint = counts[counts.index.str.contains(
    "chicken|beef|pork|lamb|turkey|duck|poultry|fish|seafood|shellfish|meat|ham|bacon|"
    "sausage|veal|steak|shrimp|crab|lobster|salmon|tuna|game|egg|dairy|cheese|cream|butter",
    case=False, regex=True)]
print("\nAll categories containing meat/dairy words:\n", hint.to_string())

df = add_diet_labels(df)
print("\ndiet_label (Task 3):\n", df["diet_label"].value_counts(dropna=False).to_string())
print("\nvegan_label (Task 2):\n", df["vegan_label"].value_counts(dropna=False).to_string())

# Spot-check the ingredient parser on random raw lines
lines = pd.Series([l for ls in df["ingredients_lines"] for l in ls])
print("\nPARSER SPOT CHECK (raw line -> name):")
for l in lines.sample(30, random_state=3):
    print(f"  {l[:60]!r:64} -> {extract_name(l)!r}")

# Vocabulary overlap with Food.com
food = pd.read_pickle("data/processed/foodcom_recipes_split.pkl")
vocab = {i for ls in food["ingredients_norm"] for i in ls}
epi_names = pd.Series([i for ls in df["ingredients_norm"] for i in ls])
print("\nEpicurious ingredient mentions:", len(epi_names))
print(f"Mentions whose name exists in the Food.com vocabulary: {epi_names.isin(vocab).mean():.1%}")
print(f"Distinct Epicurious names: {epi_names.nunique():,} "
      f"| share found in Food.com vocabulary: {pd.Series(epi_names.unique()).isin(vocab).mean():.1%}")
missing = epi_names[~epi_names.isin(vocab)].value_counts().head(30)
print("\nMost frequent Epicurious names NOT in Food.com vocabulary:\n", missing.to_string())

print("\nNutrition after cleaning (values present):")
print(df[["calories", "protein", "fat", "sodium"]].describe(percentiles=[.5, .99]).T.round(1).to_string())

out = Path("data/processed")
df.drop(columns=["ingredients", "directions"]).to_pickle(out / "epicurious_clean.pkl")
print("\nSaved", out / "epicurious_clean.pkl", "| shape:", df.shape)