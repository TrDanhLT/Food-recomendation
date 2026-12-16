"""Confirm on TRAIN data only (5-fold CV) that raw scale beats log scale for logistic regression."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

cols = ["fat_pdv", "sugar_pdv", "sodium_pdv", "protein_pdv", "satfat_pdv", "carbs_pdv"]
df = pd.read_pickle("data/processed/foodcom_recipes_split.pkl")
tr = df[df["split"] == "train"]
X, y = tr[cols].to_numpy(float), tr["calorie_label"].astype(str)
cv = StratifiedKFold(5, shuffle=True, random_state=42)

for name, steps in [
    ("raw scale", [StandardScaler(), LogisticRegression(max_iter=2000)]),
    ("log1p scale", [FunctionTransformer(np.log1p), StandardScaler(), LogisticRegression(max_iter=2000)]),
]:
    s = cross_val_score(make_pipeline(*steps), X, y, cv=cv, scoring="f1_macro")
    print(f"{name:12} CV macro F1 = {s.mean():.3f} (+/- {s.std():.3f})")