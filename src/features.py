"""Shared feature helpers."""
from sklearn.feature_extraction.text import CountVectorizer


def identity(x):
    """Ingredient lists are already tokenized, so the 'analyzer' just returns them."""
    return x


def make_ingredient_vectorizer(min_df: int = 5) -> CountVectorizer:
    """Binary bag-of-ingredients: 1 if the recipe contains the ingredient, else 0."""
    return CountVectorizer(analyzer=identity, binary=True, min_df=min_df)