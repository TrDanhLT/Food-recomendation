"""Export a random sample of tag-vs-rule disagreements for manual review (train only)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from src.diet_rules import rule_label

Path("reports/results").mkdir(parents=True, exist_ok=True)
df = pd.read_pickle("data/processed/foodcom_recipes_split.pkl")
df = df[df["split"] == "train"].copy()
df["rule_label"] = df["ingredients_norm"].apply(rule_label)

a = df[(df["diet_label"] == "vegetarian") & (df["rule_label"] == "vegan")]
b = df[(df["diet_label"] == "vegan") & df["rule_label"].isin(["vegetarian", "non-vegetarian"])]
a = a.sample(40, random_state=7).assign(group="tag=vegetarian, rule=vegan")
b = b.sample(40, random_state=7).assign(group="tag=vegan, rule=found animal ingredient")

out = pd.concat([a, b])
out["ingredients_original"] = out["ingredients"].apply(lambda x: "; ".join(x))
out["your_judgement"] = ""   # fill in: vegan / vegetarian / non-vegetarian / unsure
out["note"] = ""
cols = ["id", "group", "name", "diet_label", "rule_label",
        "ingredients_original", "your_judgement", "note"]
path = "reports/results/manual_audit_sample.csv"
out[cols].to_csv(path, index=False, encoding="utf-8-sig")
print("Saved", path, "with", len(out), "recipes")