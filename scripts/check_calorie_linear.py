"""Do linear models do better on raw (non-log) nutrition values? Read-only check."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

cols = ["fat_pdv", "sugar_pdv", "sodium_pdv", "protein_pdv", "satfat_pdv", "carbs_pdv"]
df = pd.read_pickle("data/processed/foodcom_recipes_split.pkl")
tr, te = df[df["split"] == "train"], df[df["split"] == "test"]
sc = StandardScaler().fit(tr[cols])                      # raw scale, NO log transform
Xtr, Xte = sc.transform(tr[cols]), sc.transform(te[cols])
ytr, yte = tr["calorie_label"].astype(str), te["calorie_label"].astype(str)
for name, m in [("Logistic Regression", LogisticRegression(max_iter=2000)),
                ("Linear SVM", LinearSVC(max_iter=10000, random_state=42))]:
    m.fit(Xtr, ytr)
    print(f"{name} (raw scale): macro F1 = {f1_score(yte, m.predict(Xte), average='macro'):.3f}")