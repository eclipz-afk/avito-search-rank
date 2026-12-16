import re
from functools import lru_cache

import numpy as np
import pandas as pd


RAW_FEATURES = ["pctr", "price", "item_age_days", "category", "location_id"]
CAT_FEATURES = ["category", "location_id"]
PRICE_RATIO = "price_vs_user_logcat_median_7d"
PRICE_DISTANCE = "abs_price_vs_user_logcat_median_7d"
PRICE_MEDIAN = "user_logcat_median_view_price_7d"
FEATURE_COLUMNS = [
    *RAW_FEATURES, "query", "title", "user_item_hours_since_view", PRICE_RATIO, PRICE_MEDIAN,
]
MODEL_FEATURES = [
    *RAW_FEATURES, "query_token_coverage", "has_previous_item_view",
    "query_title_trigram_jaccard", PRICE_RATIO, PRICE_DISTANCE, PRICE_MEDIAN,
]

TOKEN_PATTERN = re.compile(r"[^\W_]+")


def _normalized_words(text: str) -> list[str]:
    normalized = text.lower().replace("ё", "е").replace("[скрыто]", "")
    return TOKEN_PATTERN.findall(normalized)


@lru_cache(maxsize=32_768)
def _tokens(text: str) -> frozenset[str]:
    return frozenset(_normalized_words(text))


def _query_token_coverage(query: str, title: str) -> float:
    if pd.isna(query) or pd.isna(title):
        return np.nan

    query_tokens = _tokens(query)
    if not query_tokens:
        return np.nan

    return len(query_tokens & _tokens(title)) / len(query_tokens)


@lru_cache(maxsize=32_768)
def _trigrams(text: str) -> frozenset[str]:
    words = _normalized_words(text)
    if not words:
        return frozenset()

    padded = " " + " ".join(words) + " "
    return frozenset(padded[index:index + 3] for index in range(len(padded) - 2))


def _trigram_similarity(query: str, title: str) -> float:
    if pd.isna(query) or pd.isna(title):
        return np.nan

    query_grams = _trigrams(query)
    title_grams = _trigrams(title)
    union = query_grams | title_grams
    return len(query_grams & title_grams) / len(union) if union else np.nan


def make_features(source: pd.DataFrame, category_levels: dict[str, pd.Index]) -> pd.DataFrame:
    features = source[RAW_FEATURES].copy()
    for column in ["price", "item_age_days"]:
        features[column] = np.log1p(source[column])

    for column in CAT_FEATURES:
        categories = source[column].astype("category").cat.set_categories(category_levels[column])
        features[column] = categories.astype("Int64").astype("string").fillna("__missing__").astype(object)

    features["has_previous_item_view"] = source["user_item_hours_since_view"].notna().astype("int8")
    features[PRICE_RATIO] = source[PRICE_RATIO]
    features[PRICE_DISTANCE] = source[PRICE_RATIO].abs()
    features[PRICE_MEDIAN] = np.log1p(source[PRICE_MEDIAN])

    pairs = list(zip(source["query"], source["title"]))
    features["query_token_coverage"] = [_query_token_coverage(query, title) for query, title in pairs]
    features["query_title_trigram_jaccard"] = [_trigram_similarity(query, title) for query, title in pairs]
    return features[MODEL_FEATURES]
