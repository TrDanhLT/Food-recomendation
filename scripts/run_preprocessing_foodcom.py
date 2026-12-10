"""Run Food.com preprocessing and save the result. Run from the project root."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `src` importable

from src.preprocessing import load_recipes, clean_recipes, add_diet_labels, add_calorie_label

df = load_recipes()
df, report = clean_recipes(df)

print("CLEANING REPORT")
for rule, n in report:
    print(f"  {rule}: {n:,}")

df = add_diet_labels(df)
df, thresholds = add_calorie_label(df)

print("\nCalorie thresholds (terciles, draft):", [round(t, 1) for t in thresholds])
print("\ncalorie_label:\n", df["calorie_label"].value_counts().to_string())
print("\ndiet_label (Task 3):\n", df["diet_label"].value_counts(dropna=False).to_string())
print("\nvegan_label (Task 2):\n", df["vegan_label"].value_counts(dropna=False).to_string())

cols = ["calories", "fat_pdv", "sugar_pdv", "sodium_pdv", "protein_pdv", "satfat_pdv", "carbs_pdv"]
print("\nNutrition after cleaning:")
print(df[cols].describe(percentiles=[.5, .99, .999]).T.round(1).to_string())

out = Path("data/processed")
out.mkdir(parents=True, exist_ok=True)
df.to_pickle(out / "foodcom_recipes_clean.pkl")
print("\nSaved", out / "foodcom_recipes_clean.pkl", "| shape:", df.shape)