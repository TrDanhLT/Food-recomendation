"""Evaluate the rule-based diet baseline against tag labels. Run from the project root.
Default: TRAIN split only (for developing the dictionary). Add --final to also score TEST."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, classification_report

from src.diet_rules import rule_label, classify_ingredient
from src.preprocessing import MEAT_TAGS

parser = argparse.ArgumentParser()
parser.add_argument("--final", action="store_true", help="also evaluate on the test split")
args = parser.parse_args()

df = pd.read_pickle("data/processed/foodcom_recipes_split.pkl")
df["rule_label"] = df["ingredients_norm"].apply(rule_label)


def score(true, pred, title):
    print(f"\n{title}")
    print(f"  accuracy = {accuracy_score(true, pred):.3f} | "
          f"macro F1 = {f1_score(true, pred, average='macro'):.3f}")
    print(classification_report(true, pred, zero_division=0, digits=3))


def report_task3(sub, name):
    print("=" * 72)
    print(f"TASK 3 (vegan / vegetarian / non-vegetarian), {name}: {len(sub):,} labelled recipes")
    unc = (sub["rule_label"] == "uncertain")
    print(f"  rule says 'uncertain' for {unc.sum():,} ({unc.mean():.1%}); scored on the rest")
    print("  rows = tag label, columns = rule label")
    print(pd.crosstab(sub["diet_label"], sub["rule_label"]).to_string())
    ev = sub[~unc]
    score(ev["diet_label"], ev["rule_label"], "  Scores (excluding uncertain):")


def report_task2(sub, name):
    print("=" * 72)
    print(f"TASK 2 (vegan / non-vegan), {name}: {len(sub):,} labelled recipes")
    true = sub["vegan_label"].astype(int).map({1: "vegan", 0: "non-vegan"})
    pred = sub["rule_label"].map({"vegan": "vegan", "vegetarian": "non-vegan",
                                  "non-vegetarian": "non-vegan"})
    keep = pred.notna()
    print(f"  rule says 'uncertain' for {(~keep).sum():,} ({(~keep).mean():.1%})")
    print(pd.crosstab(true, sub["rule_label"]).to_string())
    score(true[keep], pred[keep], "  Scores (excluding uncertain):")


train = df[df["split"] == "train"]
report_task3(train[train["diet_label"].notna()], "TRAIN")
report_task2(train[train["vegan_label"].notna()], "TRAIN")

# ---- Label-noise probes (TRAIN only) ----
print("\n" + "=" * 72)
print("LABEL-NOISE PROBES (train only)")


def show(rows, extra, n=8):
    for _, r in rows.sample(min(n, len(rows)), random_state=1).iterrows():
        print(f"   - {r['name']} | {extra(r)}")


a = train[(train["diet_label"] == "vegetarian") & (train["rule_label"] == "vegan")]
tot = (train["diet_label"] == "vegetarian").sum()
print(f"\n(a) Tagged vegetarian but NO animal ingredient found: {len(a):,} of {tot:,} "
      f"({len(a) / tot:.1%})  -> probably truly vegan; the tag just lacks 'vegan'")
show(a, lambda r: ", ".join(r["ingredients_norm"][:8]))

b = train[(train["diet_label"] == "vegan") & train["rule_label"].isin(["vegetarian", "non-vegetarian"])]
tot = (train["diet_label"] == "vegan").sum()
print(f"\n(b) Tagged vegan but an animal ingredient was found: {len(b):,} of {tot:,} "
      f"({len(b) / tot:.1%})  -> tag error, or a hole in my plant-exception list")
show(b, lambda r: "found: " + ", ".join(i for i in r["ingredients_norm"]
                                         if classify_ingredient(i) in ("meat", "animal")))

c = train[(train["diet_label"] == "non-vegetarian") & train["rule_label"].isin(["vegan", "vegetarian"])]
tot = (train["diet_label"] == "non-vegetarian").sum()
print(f"\n(c) Tagged non-vegetarian but no meat/fish ingredient found: {len(c):,} of {tot:,} "
      f"({len(c) / tot:.1%})  -> meat tag only, or meat words missing from my list")
show(c, lambda r: f"tags: {sorted(set(r['tags']) & MEAT_TAGS)} | " + ", ".join(r["ingredients_norm"][:8]))

if args.final:
    test = df[df["split"] == "test"]
    print("\n\n" + "#" * 72)
    print("FINAL TEST-SET SCORES (run this only once the dictionary is frozen)")
    report_task3(test[test["diet_label"].notna()], "TEST")
    report_task2(test[test["vegan_label"].notna()], "TEST")