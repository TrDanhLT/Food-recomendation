"""Train/test splitting that avoids near-duplicate leakage."""
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

RANDOM_STATE = 42


def make_group_key(names: pd.Series) -> pd.Series:
    """Recipes whose names match after simplification stay on the same side of the split."""
    return (names.str.lower()
                 .str.replace(r"[^a-z0-9]+", " ", regex=True)
                 .str.strip())


def split_train_test(df: pd.DataFrame, test_fraction: float = 0.2,
                     random_state: int = RANDOM_STATE) -> pd.DataFrame:
    """Add a 'split' column with values 'train' / 'test'."""
    n_splits = round(1 / test_fraction)
    y = df["diet_label"].astype(object).fillna("none")
    groups = make_group_key(df["name"])
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    _, test_idx = next(sgkf.split(df, y, groups))

    out = df.copy()
    out["split"] = "train"
    out.iloc[test_idx, out.columns.get_loc("split")] = "test"
    return out