"""Rule-based ingredient name normalization (no external libraries)."""
import re

# Words that describe preparation or size but do not change what the ingredient is.
DESCRIPTORS = {
    "fresh", "freshly", "large", "small", "medium", "chopped", "minced", "sliced",
    "diced", "unsalted", "salted", "boneless", "skinless", "lean", "extra", "virgin",
    "lowfat", "nonfat", "reduced", "low", "fat", "free", "fatfree",
}

# Words that end in "s" but are not plurals.
KEEP_AS_IS = {
    "hummus", "asparagus", "couscous", "molasses", "swiss", "grits", "lemongrass",
    "watercress", "citrus", "bass", "cress", "brussels", "gras", "chickpeas",
    "lentils", "oats", "greens", "sprouts", "glass", "swiss", "plus", "anise",
}

# Irregular plural -> singular
EXCEPTIONS = {
    "cookies": "cookie", "brownies": "brownie", "smoothies": "smoothie",
    "veggies": "veggie", "pies": "pie", "leaves": "leaf", "loaves": "loaf",
    "halves": "half", "berries": "berry", "cherries": "cherry",
}

# Hand-written merges, applied AFTER the other steps.
SYNONYMS = {
    "garlic clove": "garlic",
    "all purpose flour": "flour",
    "plain flour": "flour",
    "white flour": "flour",
    "egg white": "egg white",
    "olive oil": "olive oil",
    "salt pepper": "salt and pepper",
    "black pepper": "pepper",
    "ground black pepper": "pepper",
    "granulated sugar": "sugar",
    "white sugar": "sugar",
    "scallion": "green onion",
    "spring onion": "green onion",
}


def singularize(word: str) -> str:
    """Very small rule set for English plurals; good enough for ingredient names."""
    if word in EXCEPTIONS:
        return EXCEPTIONS[word]
    if word in KEEP_AS_IS or len(word) <= 3:
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("oes",)):
        return word[:-2]
    if word.endswith(("ches", "shes", "xes", "sses")):
        return word[:-2]
    if word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def normalize_ingredient(text: str) -> str:
    """'2 Fresh Garlic Cloves (minced)' -> 'garlic'. Returns '' if nothing is left."""
    t = text.lower()
    t = re.sub(r"\(.*?\)", " ", t)          # remove text in parentheses
    t = re.sub(r"[^a-z\s-]", " ", t)        # drop digits and punctuation
    t = t.replace("-", " ")
    words = [w for w in t.split() if w not in DESCRIPTORS]
    if not words:
        return ""
    words[-1] = singularize(words[-1])
    name = " ".join(words)
    return SYNONYMS.get(name, name)


def normalize_ingredient_list(ingredients):
    """Normalize one recipe's ingredient list; drop empties and repeats, keep order."""
    out = []
    for item in ingredients:
        name = normalize_ingredient(item)
        if name and name not in out:
            out.append(name)
    return out


def normalize_column(series):
    """Normalize a whole column of ingredient lists quickly by caching unique strings."""
    unique = {i for lst in series for i in lst}
    mapping = {i: normalize_ingredient(i) for i in unique}
    def convert(lst):
        out = []
        for i in lst:
            n = mapping[i]
            if n and n not in out:
                out.append(n)
        return out
    return series.apply(convert), mapping