"""Epicurious loading, cleaning, ingredient-line parsing and diet labels."""
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.ingredients import normalize_ingredient

RAW_DIR = Path("data/raw/epicurious")

# Provisional caps; values above these become NaN (recipe is kept)
NUTRITION_CAPS = {"calories": 5000, "protein": 500, "fat": 500, "sodium": 20000}

UNITS = {
    "cup", "tablespoon", "tbsp", "teaspoon", "tsp", "pound", "lb", "ounce", "oz",
    "gram", "g", "kg", "ml", "liter", "litre", "pinch", "dash", "clove", "stalk",
    "sprig", "slice", "piece", "can", "jar", "package", "bunch", "head", "handful",
    "stick", "quart", "pint", "gallon", "bottle", "bag", "container", "envelope",
    "heaping", "scant", "level", "rounded", "generous",
}
FILLER = {"of", "a", "an"}

# PROVISIONAL category lists: check against the categories the runner prints.
MEAT_CATS = {"Chicken", "Beef", "Pork", "Lamb", "Turkey", "Duck", "Poultry", "Fish",
             "Shellfish", "Bacon", "Ham", "Sausage", "Veal", "Meat", "Steak", "Salmon",
             "Shrimp", "Crab", "Lobster", "Tuna", "Rabbit", "Game", "Seafood"}
DAIRY_EGG_CATS = {"Dairy", "Egg", "Milk/Cream", "Cheese", "Butter", "Yogurt"}


def extract_name(line: str) -> str:
    """'2 stalks celery, chopped' -> 'celery'. Returns '' for headers or empty lines."""
    t = str(line).lower().strip()
    if not t or t.endswith(":"):
        return ""
    t = re.sub(r"\(.*?\)", " ", t)                       # drop (14-ounce) etc.
    t = t.split(",")[0]                                  # drop prep text after comma
    t = re.sub(r"\bto taste\b.*|\bfor (?:serving|garnish|dusting|brushing|greasing|frying)\b.*",
               " ", t)
    t = re.sub(r"[\d\u00bc-\u00be\u2150-\u215e/.\-]+", " ", t)   # numbers, fractions
    tokens = re.findall(r"[a-z&']+", t)
    while tokens and (tokens[0] in FILLER or tokens[0] in UNITS
                      or tokens[0].rstrip("s") in UNITS):
        tokens = tokens[1:]
    return normalize_ingredient(" ".join(tokens))


def parse_ingredient_lines(lines) -> list:
    out = []
    for line in lines or []:
        name = extract_name(line)
        if name and name not in out:
            out.append(name)
    return out


def load_epicurious(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    return pd.read_json(next(raw_dir.rglob("full_format_recipes.json")))


def clean_epicurious(df: pd.DataFrame):
    report = [("rows before cleaning", len(df))]
    df = df.copy()

    def drop(mask, rule):
        nonlocal df
        report.append((rule, int(mask.sum())))
        df = df[~mask]

    drop(df["title"].isna(), "missing title")
    df["title"] = df["title"].str.strip()
    df["ingredients_lines"] = df["ingredients"].apply(lambda x: x if isinstance(x, list) else [])
    df["categories"] = df["categories"].apply(lambda x: x if isinstance(x, list) else [])
    drop(df["ingredients_lines"].apply(len) == 0, "no ingredient lines")

    key = df["title"] + "|" + df["ingredients_lines"].apply(lambda x: ";".join(sorted(x)))
    drop(key.duplicated(), "duplicate (same title and ingredients)")

    for col, cap in NUTRITION_CAPS.items():
        bad = df[col] > cap
        report.append((f"{col} above {cap} set to missing (rows kept)", int(bad.sum())))
        df.loc[bad, col] = np.nan

    df["ingredients_norm"] = df["ingredients_lines"].apply(parse_ingredient_lines)
    drop(df["ingredients_norm"].apply(len) == 0, "no ingredients after parsing")
    report.append(("rows after cleaning", len(df)))
    return df.reset_index(drop=True), report


def add_diet_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Same rules as Food.com, applied to Epicurious categories."""
    df = df.copy()
    cats = df["categories"].apply(set)
    vegan_tag = cats.apply(lambda s: "Vegan" in s)
    veg_tag = cats.apply(lambda s: "Vegetarian" in s) | vegan_tag   # vegan implies vegetarian
    meat = cats.apply(lambda s: bool(s & MEAT_CATS))
    dairy_egg = cats.apply(lambda s: bool(s & DAIRY_EGG_CATS))

    vegan = vegan_tag & ~meat & ~dairy_egg
    vegetarian = veg_tag & ~vegan_tag & ~meat
    non_veg = meat & ~veg_tag
    df["diet_label"] = pd.Series(
        np.select([vegan, vegetarian, non_veg], ["vegan", "vegetarian", "non-vegetarian"],
                  default=""), index=df.index).replace("", np.nan)
    non_vegan = (meat | dairy_egg) & ~vegan_tag
    v = pd.Series(np.select([vegan, non_vegan], [1, 0], default=-1), index=df.index)
    df["vegan_label"] = v.where(v != -1).astype("Int64")
    return df