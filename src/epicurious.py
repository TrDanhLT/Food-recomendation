"""Epicurious loading, cleaning, ingredient-line parsing and diet labels."""
import re
import unicodedata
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
EXTRA_DESCRIPTORS = {
    "finely", "coarsely", "roughly", "thinly", "thickly", "lightly", "firmly",
    "loosely", "packed", "grated", "peeled", "drained", "chilled", "cold",
    "uncooked", "canned", "coarse", "fine", "softened", "melted",
}
TRAILING_UNITS = {"stalk", "slice", "sprig", "wedge"}

# Category names are matched in lower case.
MEAT_CATS = {
    "chicken", "beef", "pork", "lamb", "turkey", "duck", "poultry", "fish", "shellfish",
    "bacon", "ham", "sausage", "veal", "meat", "steak", "salmon", "shrimp", "crab",
    "lobster", "tuna", "rabbit", "game", "seafood", "ground beef", "pork tenderloin",
    "pork chop", "beef tenderloin", "pork rib", "beef rib", "lamb chop", "ground lamb",
    "rack of lamb", "poultry sausage", "lamb shank", "swordfish", "beef shank",
    "meatball", "hamburger", "meatloaf",
}
DAIRY_EGG_CATS = {
    "dairy", "egg", "milk/cream", "cheese", "butter", "yogurt", "sour cream",
    "cream cheese", "goat cheese", "blue cheese", "swiss cheese", "cottage cheese",
    "buttermilk", "egg nog", "ice cream", "macaroni and cheese",
}


def strip_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def extract_name(line: str) -> str:
    """'2 stalks celery, chopped' -> 'celery'. Returns '' for headers or empty lines."""
    t = strip_accents(str(line)).lower().strip()
    if not t or t.endswith(":"):
        return ""
    t = re.sub(r"\(.*?\)", " ", t)                          # drop (14-ounce) etc.
    t = re.sub(r"\bplus\b.*", " ", t)                       # '... plus 2 tablespoons'
    t = re.sub(r"\blow[\s-]?salt\b|\bsalt[\s-]?free\b", " ", t)
    for segment in t.split(","):                            # first segment that yields a name
        seg = re.sub(r"\bto taste\b.*|\bfor (?:serving|garnish|dusting|brushing|greasing|frying)\b.*",
                     " ", segment)
        seg = re.sub(r"[\d\u2044/.\-]+", " ", seg)          # numbers, fractions, dashes
        tokens = re.findall(r"[a-z&']+", seg)
        while tokens and (tokens[0] in FILLER or tokens[0] in UNITS
                          or tokens[0].rstrip("s") in UNITS):
            tokens = tokens[1:]
        tokens = [w for w in tokens if w not in EXTRA_DESCRIPTORS]
        while len(tokens) > 1 and tokens[-1].rstrip("s") in TRAILING_UNITS:
            tokens = tokens[:-1]
        name = normalize_ingredient(" ".join(tokens))
        if name:
            return name
    return ""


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
    """Same rules as Food.com, applied to Epicurious categories (case-insensitive)."""
    df = df.copy()
    cats = df["categories"].apply(lambda cs: {c.lower() for c in cs})
    vegan_tag = cats.apply(lambda s: "vegan" in s)
    veg_tag = cats.apply(lambda s: "vegetarian" in s) | vegan_tag   # vegan implies vegetarian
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