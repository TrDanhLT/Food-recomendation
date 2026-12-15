"""Transparent ingredient dictionary for diet rules (a BASELINE, not the label source)."""
import re
from functools import lru_cache


def _compile(words):
    ordered = sorted(words, key=len, reverse=True)
    return re.compile(r"\b(?:" + "|".join(re.escape(w) for w in ordered) + r")s?\b")


MEAT_FISH = {
    "chicken", "beef", "pork", "bacon", "ham", "sausage", "turkey", "lamb", "veal",
    "duck", "goose", "venison", "bison", "rabbit", "steak", "brisket", "pepperoni",
    "salami", "prosciutto", "pancetta", "chorizo", "hot dog", "hotdog", "bologna",
    "meatball", "meatloaf", "meat", "hamburger", "liver", "anchovy", "shrimp", "prawn",
    "crab", "lobster", "salmon", "tuna", "cod", "tilapia", "trout", "halibut", "fish",
    "scallop", "clam", "oyster", "mussel", "squid", "calamari", "crawfish", "crayfish",
    "sardine", "catfish", "haddock", "swordfish", "snapper", "mahi", "lard", "tallow",
    "suet", "oxtail", "gizzard", "jerky", "kielbasa", "bratwurst",
    "crabmeat", "seafood", "shellfish", "hake", "chuck", "ground round",
    "sirloin", "tenderloin", "foie gras", "frankfurter", "wiener", "hen", "sole", "flounder", "pollock",
    "mackerel", "herring", "perch", "caviar", "pastrami", "mortadella", "pheasant",
    "quail",
}
MEAT_EXCEPTION = re.compile(r"\b(?:oyster mushroom|coconut meat)s?\b|\b(?:bun|bread|roll)s?$")
PLANT_ALTERNATIVE = _compile({
    "vegan", "vegetarian", "veggie", "meatless", "imitation", "mock", "tofu", "soy",
    "seitan", "tempeh", "plant based", "coconut",
})
FLAVOR = re.compile(r"\b(?:flavor|flavored|flavour|flavoured|flavoring|seasoning)\b")

AMBIGUOUS = {"gelatin", "gelatine", "marshmallow", "worcestershire", "rennet",
             "broth", "stock", "bouillon", "egg substitute"}
BROTH_PLANT = _compile({"vegan", "vegetarian", "veggie", "vegetable", "mushroom",
                        "miso", "plant based", "ener g"})

ANIMAL_OTHER = {
    "milk", "butter", "cheese", "cream", "yogurt", "yoghurt", "egg", "honey", "whey",
    "casein", "ghee", "buttermilk", "custard", "mayonnaise", "mayo", "half and half",
    "parmesan", "mozzarella", "cheddar", "ricotta", "feta", "gouda", "brie",
    "mascarpone", "gruyere", "romano", "provolone", "creme fraiche",
}
DAIRY_PLANT = _compile({
    "peanut", "almond", "cashew", "nut", "seed", "sunflower", "apple", "pumpkin",
    "cocoa", "shea", "coconut", "soy", "soya", "rice", "oat", "hemp", "flax", "vegan",
    "dairy free", "non dairy", "nondairy", "tartar", "plant", "hazelnut", "pecan",
    "walnut", "macadamia", "pistachio", "sesame", "butter bean", "butter lettuce",
    "egg replacer", "ener g",
})

MEAT_RE = _compile(MEAT_FISH)
AMBIG_RE = _compile(AMBIGUOUS)
ANIMAL_RE = _compile(ANIMAL_OTHER)


@lru_cache(maxsize=None)
def classify_ingredient(name: str) -> str:
    """Return 'meat', 'ambiguous', 'animal' or 'plant' for one normalized ingredient."""
    if MEAT_RE.search(name) and not MEAT_EXCEPTION.search(name):
        if PLANT_ALTERNATIVE.search(name):
            return "plant"
        if FLAVOR.search(name):
            return "ambiguous"
        return "meat"
    if AMBIG_RE.search(name) and not BROTH_PLANT.search(name):
        return "ambiguous"
    if ANIMAL_RE.search(name) and not DAIRY_PLANT.search(name):
        return "animal"
    return "plant"


def rule_label(ingredients) -> str:
    """'non-vegetarian', 'vegetarian', 'vegan' or 'uncertain' for a normalized list."""
    kinds = {classify_ingredient(i) for i in ingredients}
    if "meat" in kinds:
        return "non-vegetarian"
    if "ambiguous" in kinds:
        return "uncertain"
    if "animal" in kinds:
        return "vegetarian"
    return "vegan"