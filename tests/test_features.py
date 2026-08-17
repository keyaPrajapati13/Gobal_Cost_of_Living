"""
Tests for feature engineering (Stage 3 output: data/processed/cities_master.csv).

Checks two things: (1) the output file has the shape and completeness the
model training script assumes, and (2) the currency conversion math is
actually correct - it's easy to silently swap a multiply for a divide
when converting currencies, and a spot-check against hand-computed
values catches that immediately.

Run with: python -m pytest tests/ -v
"""

import pandas as pd
import os
import pytest

CSV_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "processed", "cities_master.csv")


@pytest.fixture
def df():
    if not os.path.exists(CSV_PATH):
        pytest.skip("cities_master.csv not found - run `python src/features/feature_engineer.py` first")
    return pd.read_csv(CSV_PATH)


class TestShape:
    def test_row_count(self, df):
        assert len(df) == 18, f"Expected 18 cities, got {len(df)}"

    def test_no_nulls_in_model_features(self, df):
        """train.py uses these three columns directly - a null here would silently
        break Leave-One-Out CV or crash sklearn with a cryptic error."""
        required = ["log_population", "unemployment_rate_pct", "avg_annual_income_ppp_usd", "cost_of_living_index"]
        for col in required:
            n_null = df[col].isnull().sum()
            assert n_null == 0, f"Column '{col}' has {n_null} null values"


class TestCurrencyMath:
    def test_usd_city_income_unchanged_by_conversion(self, df):
        """For USA cities, income_currency == USD, so avg_annual_income_usd
        should equal avg_annual_income exactly (exchange rate = 1.0)."""
        usa_rows = df[df["country_name"] == "USA"]
        assert len(usa_rows) == 4
        for _, row in usa_rows.iterrows():
            assert row["avg_annual_income_usd"] == pytest.approx(row["avg_annual_income"], rel=1e-6), (
                f"{row['city_name']}: USD->USD conversion should be a no-op"
            )

    def test_ppp_income_is_positive(self, df):
        assert (df["avg_annual_income_ppp_usd"] > 0).all(), "Found non-positive PPP-adjusted income"

    def test_india_ppp_income_exceeds_nominal(self, df):
        """A weak-currency, lower-price-level country like India should show
        PPP-adjusted income noticeably higher than nominal USD income - this
        is the core economic effect PPP adjustment is supposed to capture,
        so if it's NOT true, the conversion factors are likely swapped."""
        india_rows = df[df["country_name"] == "India"]
        assert len(india_rows) == 4
        for _, row in india_rows.iterrows():
            assert row["avg_annual_income_ppp_usd"] > row["avg_annual_income_usd"], (
                f"{row['city_name']}: expected PPP income > nominal USD income for India"
            )

    def test_log_population_matches_population(self, df):
        import numpy as np
        for _, row in df.iterrows():
            expected = np.log10(row["population"])
            assert row["log_population"] == pytest.approx(expected, rel=1e-6), (
                f"{row['city_name']}: log_population doesn't match log10(population)"
            )


class TestDataConfidenceScore:
    def test_score_in_valid_range(self, df):
        assert df["data_confidence_score"].between(0, 3).all(), "data_confidence_score must be 0-3"

    def test_singapore_is_fully_city_level(self, df):
        """Singapore is a city-state - all 3 indicators should be genuinely
        city-level, i.e. a perfect confidence score. If this fails, the
        is_city_level() fallback-detection logic likely regressed."""
        singapore = df[df["city_name"] == "Singapore"]
        assert len(singapore) == 1
        assert singapore.iloc[0]["data_confidence_score"] == 3
