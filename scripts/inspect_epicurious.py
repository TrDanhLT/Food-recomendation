"""Read-only inspection of the Epicurious files. Run from the project root."""
from pathlib import Path
import pandas as pd

folder = Path("data/raw/epicurious")
files = sorted(p for p in folder.rglob("*") if p.is_file())
print("Files found:")
for p in files:
    print(f"  {p.name}  ({p.stat().st_size / 1e6:.1f} MB)")

for p in files:
    if p.suffix.lower() == ".csv":
        df = pd.read_csv(p)
    elif p.suffix.lower() == ".json":
        df = pd.read_json(p)
    else:
        continue
    print("=" * 70)
    print(f"{p.name}: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print("First 25 columns:", list(df.columns[:25]))
    print("Missing values (top 10 columns):")
    print(df.isna().sum().sort_values(ascending=False).head(10).to_string())
    print("Duplicate rows:", df.duplicated().sum())
    core = [c for c in ["title", "calories", "protein", "fat", "sodium", "rating"] if c in df.columns]
    if core:
        print(df[core].describe().T.to_string())
    for c in df.columns:
        if str(c).lower() in {"vegan", "vegetarian", "pescatarian", "kosher", "paleo"}:
            print(f"Column '{c}':", df[c].value_counts(dropna=False).to_dict())
    if "categories" in df.columns:
        cats = df["categories"].explode().value_counts()
        print("Top categories:\n", cats.head(20).to_string())
        print("Vegan:", cats.get("Vegan", 0), "| Vegetarian:", cats.get("Vegetarian", 0))