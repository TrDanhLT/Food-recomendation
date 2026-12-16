"""Shared feature helpers."""
import re

import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer

from src.diet_rules import classify_ingredient
from src.ingredients import singularize


def identity(x):
    """Ingredient lists are already tokenized, so the 'analyzer' just returns them."""
    return x


def make_ingredient_vectorizer(min_df: int = 5) -> CountVectorizer:
    """Binary bag-of-ingredients: 1 if the recipe contains this exact ingredient name."""
    return CountVectorizer(analyzer=identity, binary=True, min_df=min_df)


def ingredient_words(ingredients):
    """Each whole ingredient name PLUS every word inside it ('hanger steak' -> steak too)."""
    out = []
    for name in ingredients:
        out.append(name)
        out.extend(singularize(w) for w in re.findall(r"[a-z]+", name))
    return out


def make_word_vectorizer(min_df: int = 5) -> CountVectorizer:
    return CountVectorizer(analyzer=ingredient_words, binary=True, min_df=min_df)


def rule_flag_matrix(series):
    """Three yes/no columns from the frozen dictionary: has meat / animal / ambiguous."""
    rows = []
    for ingredients in series:
        kinds = {classify_ingredient(i) for i in ingredients}
        rows.append([int("meat" in kinds), int("animal" in kinds), int("ambiguous" in kinds)])
    return sp.csr_matrix(rows, dtype=float)