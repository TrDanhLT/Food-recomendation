"""EDA figures and summary numbers. Run from the project root."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                 # write files only
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

FIG = Path("reports/figures")
FIG.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid")

rec = pd.read_pickle("data/processed/foodcom_recipes_split.pkl")
epi = pd.read_pickle("data/processed/epicurious_clean.pkl")
train = rec[rec["split"] == "train"]
low, high = train["calories"].quantile([1 / 3, 2 / 3])


def save(name):
    plt.tight_layout()
    plt.savefig(FIG / name, dpi=150)
    plt.close()
    print("saved", name)


# 1. Calorie distribution with class boundaries
fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(rec["calories"].clip(upper=1500), bins=75, color="#4C72B0")
for x in (low, high):
    ax.axvline(x, color="red", linestyle="--")
ax.set(title=f"Food.com calories after cleaning (clipped at 1500 for display); "
             f"boundaries {low:.0f} / {high:.0f} kcal", xlabel="kcal", ylabel="recipes")
save("01_calorie_distribution.png")

# 2. Class balance
fig, ax = plt.subplots(2, 2, figsize=(10, 7))
rec["calorie_label"].value_counts().reindex(["low", "medium", "high"]).plot.bar(ax=ax[0, 0], rot=0)
ax[0, 0].set_title("Food.com: calorie class")
rec["diet_label"].value_counts().plot.bar(ax=ax[0, 1], rot=0)
ax[0, 1].set_title("Food.com: dietary class (labelled recipes only)")
rec["vegan_label"].map({1: "vegan", 0: "non-vegan"}).value_counts().plot.bar(ax=ax[1, 0], rot=0)
ax[1, 0].set_title("Food.com: vegan vs non-vegan")
epi["diet_label"].value_counts().plot.bar(ax=ax[1, 1], rot=0)
ax[1, 1].set_title("Epicurious: dietary class (labelled recipes only)")
for a in ax.ravel():
    a.set_ylabel("recipes")
save("02_class_balance.png")

# 3-4. Interactions (only recipes that survived cleaning)
inter = pd.read_csv("data/raw/foodcom/RAW_interactions.csv",
                    usecols=["user_id", "recipe_id", "date", "rating"])
inter = inter[inter["recipe_id"].isin(set(rec["id"]))]
rated = inter[inter["rating"] > 0]

fig, ax = plt.subplots(figsize=(6, 4))
inter["rating"].value_counts().sort_index().plot.bar(ax=ax, rot=0, color="#55A868")
ax.set(title="Rating distribution (0 = review without stars)", xlabel="rating", ylabel="interactions")
save("03_rating_distribution.png")

per_user = rated.groupby("user_id").size()
per_item = rated.groupby("recipe_id").size()
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for a, s, title in [(ax[0], per_user, "ratings per user"), (ax[1], per_item, "ratings per recipe")]:
    bins = np.logspace(0, np.log10(s.max()) + 0.01, 40)
    a.hist(s, bins=bins, color="#C44E52")
    a.set(xscale="log", yscale="log", title=title, xlabel="number of ratings", ylabel="count")
save("04_interaction_sparsity.png")

# 5. Cooking time and ingredient count
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].hist(rec["minutes"].clip(upper=240), bins=48)
ax[0].set(title="Cooking time (clipped at 240 min for display)", xlabel="minutes")
ax[1].hist(rec["ingredients_norm"].apply(len), bins=range(0, 40))
ax[1].set(title="Ingredients per recipe (after normalization)", xlabel="ingredients")
save("05_time_and_ingredients.png")

# 6. Top ingredients
top = pd.Series([i for ls in rec["ingredients_norm"] for i in ls]).value_counts().head(20)
fig, ax = plt.subplots(figsize=(7, 6))
top[::-1].plot.barh(ax=ax)
ax.set(title="20 most frequent normalized ingredients", xlabel="recipes")
save("06_top_ingredients.png")

# 7. Correlations among numeric features
cols = ["calories", "fat_pdv", "sugar_pdv", "sodium_pdv", "protein_pdv", "satfat_pdv",
        "carbs_pdv", "minutes", "n_steps", "n_ingredients"]
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(rec[cols].corr(method="spearman"), annot=True, fmt=".2f", cmap="vlag",
            center=0, ax=ax)
ax.set_title("Spearman correlations (Food.com, cleaned)")
save("07_correlations.png")

# 8. Calories by dietary class
fig, ax = plt.subplots(figsize=(7, 4))
sns.boxplot(data=rec[rec["diet_label"].notna()], x="diet_label", y="calories",
            order=["vegan", "vegetarian", "non-vegetarian"], showfliers=False, ax=ax)
ax.set(title="Calories by dietary class (outliers hidden)", xlabel="", ylabel="kcal")
save("08_calories_by_diet.png")

# ---- numbers for the report and the recommender design ----
print("\nINTERACTION STATISTICS (recipes kept after cleaning)")
n_u, n_i = rated["user_id"].nunique(), rated["recipe_id"].nunique()
print(f"All interactions: {len(inter):,} | with stars (rating>0): {len(rated):,} "
      f"({len(rated) / len(inter):.1%})")
print(f"Users with stars: {n_u:,} | recipes with stars: {n_i:,} "
      f"| matrix density: {len(rated) / (n_u * n_i):.6%}")
print(f"Mean rating: {rated['rating'].mean():.2f} | share of 5-star: {(rated['rating'] == 5).mean():.1%}")
for k in (2, 5, 10):
    uk = per_user[per_user >= k]
    print(f"Users with >= {k} ratings: {len(uk):,} ({len(uk) / n_u:.1%}), "
          f"holding {uk.sum() / len(rated):.1%} of all rated interactions")
print(f"Recipes with >= 5 ratings: {(per_item >= 5).sum():,} ({(per_item >= 5).mean():.1%})")
print("Date range:", inter["date"].min(), "->", inter["date"].max())

print("\nCalories by dietary class (median):")
print(rec.groupby("diet_label")["calories"].median().round(0).to_string())
print("\nMedian cooking time:", rec["minutes"].median(), "min | median ingredients:",
      rec["ingredients_norm"].apply(len).median())