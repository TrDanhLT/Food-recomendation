"""Food.com preprocessing: loading, cleaning, label creation."""
import ast
from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR = Path("data/raw/foodcom")
NUTRITION_COLS = ["calories", "fat_pdv", "sugar_pdv", "sodium_pdv",
                  "protein_pdv", "satfat_pdv", "carbs_pdv"]

# Provisional cleaning thresholds (to be reviewed after the report below)
MAX_CALORIES = 5000
MAX_MINUTES = 10080          # one week

MEAT_TAGS = {"meat", "poultry", "chicken", "beef", "pork", "seafood", "fish",
             "shellfish", "shrimp", "turkey", "bacon", "ham", "lamb-sheep"}
EGG_DAIRY_TAGS = {"eggs-dairy"}


def load_recipes(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Read RAW_recipes.csv and turn text lists into real Python lists."""
    df = pd.read_csv(raw_dir / "RAW_recipes.csv")
    for col in ["tags", "ingredients", "steps", "nutrition"]:
        df[col] = df[col].apply(ast.literal_eval)
    nutr = pd.DataFrame(df["nutrition"].tolist(), columns=NUTRITION_COLS, index=df.index)
    return pd.concat([df.drop(columns="nutrition"), nutr], axis=1)


def clean_recipes(df: pd.DataFrame):
    """Apply documented cleaning rules. Returns (clean_df, report)."""
    report = [("rows before cleaning", len(df))]

    def drop(mask: pd.Series, rule: str) -> None:
        nonlocal df
        report.append((rule, int(mask.sum())))
        df = df[~mask]

    drop(df["name"].isna(), "missing recipe name")
    drop(df["calories"] <= 0, "calories equal to 0")
    drop(df["calories"] > MAX_CALORIES, f"calories above {MAX_CALORIES}")
    drop(df["minutes"] > MAX_MINUTES, f"cooking time above {MAX_MINUTES} minutes")

    key = df["name"] + "|" + df["ingredients"].apply(lambda x: ",".join(sorted(x)))
    drop(key.duplicated(), "duplicate (same name and same ingredients)")

    report.append(("rows after cleaning", len(df)))
    return df.reset_index(drop=True), report


def add_diet_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Create Task 2 and Task 3 labels from Food.com tags (NaN = no reliable label)."""
    df = df.copy()
    tags = df["tags"].apply(set)
    is_vegan = tags.apply(lambda s: "vegan" in s)
    is_veg = tags.apply(lambda s: "vegetarian" in s)
    has_meat = tags.apply(lambda s: bool(s & MEAT_TAGS))
    has_egg_dairy = tags.apply(lambda s: bool(s & EGG_DAIRY_TAGS))

    vegan = is_vegan & ~has_meat & ~has_egg_dairy
    vegetarian = is_veg & ~is_vegan & ~has_meat
    non_veg = has_meat & ~is_veg & ~is_vegan
    df["diet_label"] = pd.Series(
        np.select([vegan, vegetarian, non_veg],
                  ["vegan", "vegetarian", "non-vegetarian"], default=""),
        index=df.index).replace("", np.nan)

    non_vegan = (has_meat | has_egg_dairy) & ~is_vegan
    v = pd.Series(np.select([vegan, non_vegan], [1, 0], default=-1), index=df.index)
    df["vegan_label"] = v.where(v != -1).astype("Int64")
    return df


def add_calorie_label(df: pd.DataFrame, thresholds=None):
    """Low/medium/high calories. thresholds=(low_max, medium_max) or None for terciles."""
    df = df.copy()
    if thresholds is None:
        thresholds = tuple(df["calories"].quantile([1 / 3, 2 / 3]))
    low, high = thresholds
    df["calorie_label"] = pd.cut(df["calories"], bins=[-np.inf, low, high, np.inf],
                                 labels=["low", "medium", "high"])
    return df, thresholds