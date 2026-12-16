"""Score the FROZEN rule dictionary on Epicurious (external check). Run once; do not tune."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, classification_report

from src.diet_rules import rule_label

df = pd.read_pickle("data/processed/epicurious_clean.pkl")
df["rule_label"] = df["ingredients_norm"].apply(rule_label)


def score(true, pred, title):
    print(f"\n{title}")
    print(f"  accuracy = {accuracy_score(true, pred):.3f} | "
          f"macro F1 = {f1_score(true, pred, average='macro'):.3f}")
    print(classification_report(true, pred, zero_division=0, digits=3))


sub = df[df["diet_label"].notna()]
unc = sub["rule_label"] == "uncertain"
print(f"TASK 3 on Epicurious: {len(sub):,} labelled recipes; rule 'uncertain' for {unc.sum():,} ({unc.mean():.1%})")
print("rows = tag label, columns = rule label")
print(pd.crosstab(sub["diet_label"], sub["rule_label"]).to_string())
ev = sub[~unc]
score(ev["diet_label"], ev["rule_label"], "Task 3 scores (excluding uncertain):")

sub = df[df["vegan_label"].notna()]
true = sub["vegan_label"].astype(int).map({1: "vegan", 0: "non-vegan"})
pred = sub["rule_label"].map({"vegan": "vegan", "vegetarian": "non-vegan", "non-vegetarian": "non-vegan"})
keep = pred.notna()
print(f"\nTASK 2 on Epicurious: {len(sub):,} labelled recipes; rule 'uncertain' for {(~keep).sum():,} ({(~keep).mean():.1%})")
print(pd.crosstab(true, sub["rule_label"]).to_string())
score(true[keep], pred[keep], "Task 2 scores (excluding uncertain):")