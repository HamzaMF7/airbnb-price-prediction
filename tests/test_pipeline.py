"""Tests des étapes où une erreur silencieuse fausserait tout le projet."""

import pandas as pd
import pytest

from src.cleaning import COLUMNS, parse_bathrooms, parse_price
from src.evaluation import split_by_group
from src.features import NUMERIC, distance_km


def test_price_keeps_thousands():
    prices = parse_price(pd.Series(["$83.69", "$1,234.50", None]))
    assert prices[0] == 83.69
    assert prices[1] == 1234.50
    assert pd.isna(prices[2])


def test_bathrooms():
    result = parse_bathrooms(pd.Series(["1 bath", "1.5 shared baths", "Half-bath", None]))
    assert result[:3].tolist() == [1.0, 1.5, 0.5]
    assert pd.isna(result[3])


def test_no_listing_in_both_train_and_test():
    df = pd.DataFrame({"id": [i // 3 for i in range(300)]})
    train, test = split_by_group(df)
    assert not set(train["id"]) & set(test["id"])


def test_no_price_derived_feature():
    for column in COLUMNS + NUMERIC:
        assert "revenue" not in column
        assert column == "price" or not column.startswith("price") or "check" in column


def test_distance_paris_lyon():
    assert distance_km(48.8566, 2.3522, 45.7640, 4.8357) == pytest.approx(392, abs=5)
