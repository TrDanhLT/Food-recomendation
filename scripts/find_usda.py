"""Search USDA descriptions: py scripts\\find_usda.py "chicken, broilers" "cheese, cheddar" """
import sys
import pandas as pd

usda = pd.read_csv("data/processed/usda_sr_legacy_per100g.csv")
for kw in sys.argv[1:]:
    hits = usda[usda["description"].str.contains(kw, case=False, regex=False)]
    print(f"\n'{kw}': {len(hits)} hits")
    print(hits["description"].head(25).to_string(index=False))