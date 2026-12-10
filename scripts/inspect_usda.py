"""Read-only inspection of USDA FoodData Central CSVs."""
from pathlib import Path
import pandas as pd

BASE = Path("data/external/usda")

for folder in ["foundation", "sr_legacy"]:
    root = BASE / folder
    print("=" * 70)
    print(folder, "->", root)
    csvs = sorted(root.rglob("*.csv"))
    for f in csvs:
        df = pd.read_csv(f, low_memory=False, nrows=5)
        n_rows = sum(1 for _ in open(f, encoding="utf-8")) - 1
        print(f"\n{f.name}: ~{n_rows:,} rows, columns = {list(df.columns)}")