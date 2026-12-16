"""Train ingredient-based diet classifiers.
Usage: py scripts\\run_diet_classification.py --task vegan|diet [--features strings|words|words_rules]"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import matplotlib
matplotlib.use("Agg")                       # write image files only
import matplotlib.pyplot as plt
import pandas as pd
import scipy.sparse as sp
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.naive_bayes import BernoulliNB
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from src.diet_rules import rule_label
from src.features import make_ingredient_vectorizer, make_word_vectorizer, rule_flag_matrix

parser = argparse.ArgumentParser()
parser.add_argument("--task", choices=["vegan", "diet"], required=True)
parser.add_argument("--features", choices=["strings", "words", "words_rules"], default="strings")
args = parser.parse_args()
tag = args.task if args.features == "strings" else f"{args.task}_{args.features}"

if args.task == "vegan":                                   # Task 2
    classes = ["non-vegan", "vegan"]

    def get_xy(df):
        df = df[df["vegan_label"].notna()]
        return df, df["vegan_label"].astype(int).map({0: "non-vegan", 1: "vegan"})

    def rule_to_class(r):                                  # 'uncertain' -> majority class
        return "vegan" if r == "vegan" else "non-vegan"
else:                                                      # Task 3
    classes = ["vegan", "vegetarian", "non-vegetarian"]

    def get_xy(df):
        df = df[df["diet_label"].notna()]
        return df, df["diet_label"]

    def rule_to_class(r):
        return "non-vegetarian" if r == "uncertain" else r

food = pd.read_pickle("data/processed/foodcom_recipes_split.pkl")
epi = pd.read_pickle("data/processed/epicurious_clean.pkl")
train_df, y_train = get_xy(food[food["split"] == "train"])
test_df, y_test = get_xy(food[food["split"] == "test"])
epi_df, y_epi = get_xy(epi)

print(f"TASK: {args.task} | FEATURES: {args.features}")
for name, y in [("Food.com train", y_train), ("Food.com test", y_test), ("Epicurious", y_epi)]:
    print(f"{name}: {len(y):,} recipes | {y.value_counts().to_dict()}")

vec = (make_ingredient_vectorizer(min_df=5) if args.features == "strings"
       else make_word_vectorizer(min_df=5))
X_train = vec.fit_transform(train_df["ingredients_norm"])       # vocabulary from TRAIN only
X_test = vec.transform(test_df["ingredients_norm"])
X_epi = vec.transform(epi_df["ingredients_norm"])
if args.features == "words_rules":
    X_train = sp.hstack([X_train, rule_flag_matrix(train_df["ingredients_norm"])]).tocsr()
    X_test = sp.hstack([X_test, rule_flag_matrix(test_df["ingredients_norm"])]).tocsr()
    X_epi = sp.hstack([X_epi, rule_flag_matrix(epi_df["ingredients_norm"])]).tocsr()
print(f"Features: {X_train.shape[1]:,}")

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Naive Bayes": BernoulliNB(),
    "Linear SVM": LinearSVC(class_weight="balanced", max_iter=5000, random_state=42),
    "Decision Tree": DecisionTreeClassifier(min_samples_leaf=5, class_weight="balanced",
                                            random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=150, min_samples_leaf=2,
                                            class_weight="balanced_subsample",
                                            n_jobs=-1, random_state=42),
}

rows, preds_test = [], {}


def record(model, dataset, y_true, y_pred, seconds=None):
    one = dict(labels=["vegan"], average=None, zero_division=0)
    rows.append({
        "model": model, "dataset": dataset,
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "vegan_f1": f1_score(y_true, y_pred, labels=["vegan"], average=None)[0],
        "vegan_precision": precision_score(y_true, y_pred, **one)[0],
        "vegan_recall": recall_score(y_true, y_pred, **one)[0],
        "fit_seconds": seconds,
    })


for name, model in models.items():
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    seconds = round(time.perf_counter() - t0, 1)
    p_test, p_epi = model.predict(X_test), model.predict(X_epi)
    preds_test[name] = p_test
    record(name, "Food.com test", y_test, p_test, seconds)
    record(name, "Epicurious", y_epi, p_epi, seconds)
    r = rows[-2]
    print(f"{name:20} done in {seconds:6.1f}s | Food.com test macro F1 = {r['macro_f1']:.3f}")

# Rule baseline on exactly the same rows ('uncertain' -> majority class)
p_test = test_df["ingredients_norm"].apply(lambda i: rule_to_class(rule_label(i)))
p_epi = epi_df["ingredients_norm"].apply(lambda i: rule_to_class(rule_label(i)))
preds_test["Rule baseline"] = p_test
record("Rule baseline", "Food.com test", y_test, p_test)
record("Rule baseline", "Epicurious", y_epi, p_epi)

res = pd.DataFrame(rows)
Path("reports/results").mkdir(parents=True, exist_ok=True)
res.to_csv(f"reports/results/{tag}_models.csv", index=False)
print("\nRESULTS (macro F1 is the headline metric)")
print(res.round(3).to_string(index=False))

fig, axes = plt.subplots(2, 3, figsize=(14, 8))
for ax, (name, p) in zip(axes.ravel(), preds_test.items()):
    cm = confusion_matrix(y_test, p, labels=classes, normalize="true")
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1, cbar=False,
                xticklabels=classes, yticklabels=classes, ax=ax)
    ax.set_title(name)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
plt.suptitle(f"Food.com test: confusion matrices (rows sum to 1), {tag}")
plt.tight_layout()
Path("reports/figures").mkdir(parents=True, exist_ok=True)
plt.savefig(f"reports/figures/confusion_{tag}.png", dpi=150)
print(f"\nSaved reports/figures/confusion_{tag}.png")