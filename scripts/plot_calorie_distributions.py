"""Save raw calorie histograms for Food.com and Epicurious."""
import ast
from pathlib import Path
import matplotlib
matplotlib.use("Agg")          # write files only; no window, no Tcl/Tk needed
import matplotlib.pyplot as plt
import pandas as pd

Path("reports/figures").mkdir(parents=True, exist_ok=True)

rec = pd.read_csv("data/raw/foodcom/RAW_recipes.csv", usecols=["nutrition"])
foodcom_cal = rec["nutrition"].apply(lambda s: ast.literal_eval(s)[0])

epr = pd.read_csv(next(Path("data/raw/epicurious").rglob("epi_r.csv"))).drop_duplicates()

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
foodcom_cal.clip(upper=6000).plot.hist(bins=60, ax=ax[0])
ax[0].set_title("Food.com calories (clipped at 6000 for display)")
epr["calories"].dropna().clip(upper=6000).plot.hist(bins=60, ax=ax[1])
ax[1].set_title("Epicurious calories (clipped at 6000 for display)")
plt.tight_layout()
plt.savefig("reports/figures/calorie_distributions_raw.png", dpi=150)
print("Saved reports/figures/calorie_distributions_raw.png")