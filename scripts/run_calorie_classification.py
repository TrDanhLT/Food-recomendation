"""Task 1: calorie class. Usage: py scripts\\run_calorie_classification.py [--quick]"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import matplotlib
matplotlib.use("Agg")                       # write image files only
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
import seaborn as sns
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.naive_bayes import BernoulliNB, GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from src.features import make_ingredient_vectorizer

parser = argparse.ArgumentParser()
parser.add_argument("--quick", action="store_true", help="train on a 40,000-recipe subsample")
args = parser.parse_args()

NUTRITION = ["fat_pdv", "sugar_pdv", "sodium_pdv", "protein_pdv", "satfat_pdv", "carbs_pdv"]
OTHER_NUM = ["minutes", "n_steps", "n_ingredients"]
ORDER = ["low", "medium", "high"]
assert "calories" not in NUTRITION + OTHER_NUM          # leakage guard

df = pd.read_pickle("data/processed/foodcom_recipes_split.pkl")
train, test = df[df["split"] == "train"], df[df["split"] == "test"]
if args.quick:
    train = train.sample(40000, random_state=42)
y_train, y_test = train["calorie_label"].astype(str), test["calorie_label"].astype(str)
print(f"train = {len(train):,} | test = {len(test):,}")
print("class shares in train:", y_train.value_counts(normalize=True).round(3).to_dict())


def numeric_block(cols):
    """log1p + standardization, fitted on the training rows only."""
    f = lambda d: d[cols].to_numpy(dtype=float)     # raw scale: calories are ~linear in nutrient amounts
    scaler = StandardScaler().fit(f(train))
    return scaler.transform(f(train)), scaler.transform(f(test))


vec = make_ingredient_vectorizer(min_df=15 if args.quick else 50)
Xi_tr = vec.fit_transform(train["ingredients_norm"])          # vocabulary from TRAIN only
Xi_te = vec.transform(test["ingredients_norm"])
Xn_tr, Xn_te = numeric_block(NUTRITION)
Xa_tr, Xa_te = numeric_block(NUTRITION + OTHER_NUM)
Xc_tr = sp.hstack([Xi_tr, sp.csr_matrix(Xa_tr)]).tocsr()
Xc_te = sp.hstack([Xi_te, sp.csr_matrix(Xa_te)]).tocsr()


def rf(n):
    return RandomForestClassifier(n_estimators=n, min_samples_leaf=5, n_jobs=-1, random_state=42)


experiments = {
    "A: nutrition only": (Xn_tr, Xn_te, {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Naive Bayes": GaussianNB(),
        "Linear SVM": LinearSVC(max_iter=5000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(min_samples_leaf=20, random_state=42),
        "Random Forest": rf(150),
        "Gradient Boosting": HistGradientBoostingClassifier(random_state=42),
    }),
    "B: ingredients only": (Xi_tr, Xi_te, {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Naive Bayes": BernoulliNB(),
        "Linear SVM": LinearSVC(max_iter=5000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(min_samples_leaf=20, random_state=42),
        "Random Forest": rf(100),
    }),
    "C: nutrition + other + ingredients": (Xc_tr, Xc_te, {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Linear SVM": LinearSVC(max_iter=5000, random_state=42),
        "Random Forest": rf(100),
    }),
}

idx = {c: i for i, c in enumerate(ORDER)}
yt = y_test.map(idx).to_numpy()
rows, best = [], {}
for exp, (Xtr, Xte, models) in experiments.items():
    print(f"\n=== {exp}: {Xtr.shape[1]:,} features ===")
    for name, model in models.items():
        t0 = time.perf_counter()
        model.fit(Xtr, y_train)
        sec = round(time.perf_counter() - t0, 1)
        pred = model.predict(Xte)
        yp = pd.Series(pred).map(idx).to_numpy()
        row = {"experiment": exp, "model": name,
               "accuracy": accuracy_score(y_test, pred),
               "macro_f1": f1_score(y_test, pred, average="macro"),
               "two_classes_off": float(np.mean(np.abs(yt - yp) == 2)),
               "fit_seconds": sec}
        rows.append(row)
        print(f"  {name:20} macro F1 = {row['macro_f1']:.3f} | acc = {row['accuracy']:.3f} | {sec}s")
        if exp not in best or row["macro_f1"] > best[exp][0]:
            best[exp] = (row["macro_f1"], name, pred)

res = pd.DataFrame(rows)
Path("reports/results").mkdir(parents=True, exist_ok=True)
res.to_csv("reports/results/calorie_models.csv", index=False)
print("\nRESULTS (two_classes_off = share of ALL test recipes predicted two classes away)")
print(res.round(3).to_string(index=False))

fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
for ax, (exp, (score, name, pred)) in zip(axes, best.items()):
    cm = confusion_matrix(y_test, pred, labels=ORDER, normalize="true")
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1, cbar=False,
                xticklabels=ORDER, yticklabels=ORDER, ax=ax)
    ax.set_title(f"{exp}\nbest: {name} (macro F1 {score:.3f})", fontsize=10)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
plt.tight_layout()
Path("reports/figures").mkdir(parents=True, exist_ok=True)
plt.savefig("reports/figures/confusion_calorie.png", dpi=150)
print("\nSaved reports/figures/confusion_calorie.png")