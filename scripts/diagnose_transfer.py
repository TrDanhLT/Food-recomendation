"""Why do ML models drop on Epicurious? Linear SVM, Task 2. Read-only diagnosis."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.svm import LinearSVC

from src.features import make_ingredient_vectorizer

food = pd.read_pickle("data/processed/foodcom_recipes_split.pkl")
epi = pd.read_pickle("data/processed/epicurious_clean.pkl")
tr = food[(food["split"] == "train") & food["vegan_label"].notna()]
ep = epi[epi["vegan_label"].notna()]
y_tr = tr["vegan_label"].astype(int)
y_ep = ep["vegan_label"].astype(int)

vec = make_ingredient_vectorizer(min_df=5)
X_tr = vec.fit_transform(tr["ingredients_norm"])
X_ep = vec.transform(ep["ingredients_norm"])
svm = LinearSVC(class_weight="balanced", max_iter=5000, random_state=42).fit(X_tr, y_tr)
pred = svm.predict(X_ep)

print("Epicurious confusion matrix (rows = true, cols = predicted; order non-vegan, vegan):")
print(confusion_matrix(y_ep, pred))
print(classification_report(y_ep, pred, target_names=["non-vegan", "vegan"], digits=3))

names = np.array(vec.get_feature_names_out())
order = np.argsort(svm.coef_[0])
print("Ingredients pushing toward NON-VEGAN (most negative weights):")
print(", ".join(names[order[:25]]))
print("\nIngredients pushing toward VEGAN (most positive weights):")
print(", ".join(names[order[::-1][:25]]))

ep = ep.assign(pred=pred)
fp = ep[(ep["pred"] == 1) & (ep["vegan_label"] == 0)]
fn = ep[(ep["pred"] == 0) & (ep["vegan_label"] == 1)]
print(f"\nFalse 'vegan' predictions: {len(fp):,} | missed vegan recipes: {len(fn):,}")
print("\nSample false 'vegan' (tag says non-vegan):")
for _, r in fp.sample(min(8, len(fp)), random_state=1).iterrows():
    print(f"  - {r['title'][:50]} | {', '.join(r['ingredients_norm'][:8])}")
print("\nShare of recipes with at least one in-vocabulary ingredient flagged by training set:")
known = set(vec.vocabulary_)
print("  Epicurious mean share of a recipe's ingredients inside the vocabulary:",
      round(np.mean([np.mean([i in known for i in ls]) for ls in ep["ingredients_norm"]]), 3))
print("  Food.com   mean share of a recipe's ingredients inside the vocabulary:",
      round(np.mean([np.mean([i in known for i in ls]) for ls in tr["ingredients_norm"]]), 3))