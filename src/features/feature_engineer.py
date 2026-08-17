"""
Stage 3: Cleaning & Feature Engineering

Takes the normalized SQLite database (Stage 2) and produces a single
flat, ML-ready CSV (data/processed/cities_master.csv).

Key problem this solves: raw income figures are in 9 different
currencies and are NOT directly comparable. INR 9.6 lakh in Hyderabad
and JPY 4.45 million in Tokyo look wildly different as raw numbers but
represent very different purchasing power once you account for (a) the
exchange rate and (b) how expensive each city actually is to live in.

This script produces THREE versions of income so the model (and anyone
reading the README) can see the difference:
  - avg_annual_income_local   : as collected, original currency (Stage 2)
  - avg_annual_income_usd     : converted at nominal market exchange rate
  - avg_annual_income_ppp_usd : converted using PPP conversion factors,
                                 i.e. "how much this income is actually
                                 worth in local purchasing power, expressed
                                 in international dollars"

It also derives:
  - income_to_col_ratio       : PPP income relative to Numbeo's cost-of-living
                                 index - a rough "real affluence" signal
  - log_population            : population is heavily right-skewed
                                 (Tokyo 37M vs Manchester 2.9M), log-scaling
                                 helps linear models
  - data_confidence_score     : counts how many of the three core indicators
                                 (unemployment, income, population) are
                                 genuinely city-level vs. a regional/national
                                 fallback, per city. 3 = fully city-level,
                                 0 = everything is a fallback. This makes the
                                 granularity honesty from Stage 1 usable as
                                 an actual model feature / filter rather than
                                 just a README footnote.

CAVEAT (documented, not hidden): PPP conversion factors below are static
reference values compiled from IMF/World Bank published figures (2023-2024
vintage — the latest full-coverage release at the time of writing). A live
per-country pull from the World Bank API would be more precise and more
current; these are close approximations, adequate for a student ML project
but should not be treated as exact for financial decision-making.
"""

import sqlite3
import pandas as pd
import numpy as np
import os

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "data", "db", "global_col.sqlite")
OUT_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "data", "processed", "cities_master.csv")

# ------------------------------------------------------------------
# Exchange rates: LCU per 1 USD, nominal market rate.
# Source: mid-market rates, mid-August 2026 (ECB reference rates,
# MTFX, BookMyForex). AED is a hard peg (3.6725), not a market rate.
# ------------------------------------------------------------------
EXCHANGE_RATE_TO_USD = {
    "USD": 1.0,
    "INR": 95.65,
    "GBP": 0.7539,
    "EUR": 0.8714,
    "JPY": 159.35,
    "KRW": 1491.70,
    "AUD": 1.4198,
    "AED": 3.6725,   # fixed peg
    "SGD": 1.2796,
}

# ------------------------------------------------------------------
# PPP conversion factors: LCU per 1 international dollar.
# Source: approximate values compiled from IMF World Economic Outlook /
# World Bank ICP reference data (2023-2024 vintage). See module
# docstring caveat above - these are reference approximations, not a
# live pull.
# ------------------------------------------------------------------
PPP_CONVERSION_FACTOR = {
    "USD": 1.0,
    "INR": 22.9,
    "GBP": 0.70,
    "EUR": 0.74,
    "JPY": 102.0,
    "KRW": 860.0,
    "AUD": 1.46,
    "AED": 2.11,
    "SGD": 0.84,
}


def load_wide(conn):
    return pd.read_sql_query("SELECT * FROM city_indicators_wide", conn)


def is_city_level(granularity_str):
    """
    Returns True if a value appears to be genuinely city/metro-specific,
    False if it's a documented fallback to a broader region/state/country
    aggregate. Detects fallback language rather than requiring the exact
    phrase 'city-level', since Stage 1 used inconsistent but still
    informative wording across countries (e.g. USA rows say 'metro',
    UK/Australia say 'city-level (...)' - both are genuinely city-specific,
    just phrased differently).
    """
    if granularity_str is None:
        return False
    s = str(granularity_str).lower()
    fallback_markers = [
        "national aggregate", "country-level", "region-level",
        "state-level fallback", "million-plus-cities aggregate",
    ]
    return not any(marker in s for marker in fallback_markers)


def main():
    conn = sqlite3.connect(DB_PATH)
    df = load_wide(conn)
    conn.close()

    # --- Currency normalization ---
    df["exchange_rate_to_usd"] = df["income_currency"].map(EXCHANGE_RATE_TO_USD)
    df["ppp_conversion_factor"] = df["income_currency"].map(PPP_CONVERSION_FACTOR)

    df["avg_annual_income_usd"] = df["avg_annual_income"] / df["exchange_rate_to_usd"]
    df["avg_annual_income_ppp_usd"] = df["avg_annual_income"] / df["ppp_conversion_factor"]

    # --- Derived features ---
    # Real affluence proxy: PPP-adjusted income relative to local cost of living.
    # Higher = income goes further locally than the COL index alone would suggest.
    df["income_to_col_ratio"] = df["avg_annual_income_ppp_usd"] / df["cost_of_living_index"]

    # Population is heavily right-skewed (Tokyo 37M vs Manchester 2.9M) - log-scale it
    df["log_population"] = np.log10(df["population"])

    # Data confidence score: how many of the 3 core indicators are genuinely
    # city-level (vs a region/country fallback), 0-3. Makes the Stage 1
    # granularity honesty usable as an actual filter/feature, not just a note.
    df["data_confidence_score"] = (
        df["unemployment_granularity"].apply(is_city_level).astype(int)
        + df["income_granularity"].apply(is_city_level).astype(int)
        + df["population_granularity"].apply(is_city_level).astype(int)
    )

    # --- Column selection & ordering for the final ML-ready table ---
    final_cols = [
        "city_id", "city_name", "country_name", "state_or_region",
        "population", "log_population", "population_granularity",
        "unemployment_rate_pct", "unemployment_granularity",
        "avg_annual_income", "income_currency",
        "avg_annual_income_usd", "avg_annual_income_ppp_usd", "income_granularity",
        "cost_of_living_index", "rent_index", "groceries_index",
        "restaurant_price_index", "local_purchasing_power_index",
        "income_to_col_ratio", "data_confidence_score",
    ]
    df_final = df[final_cols].sort_values("cost_of_living_index", ascending=False).reset_index(drop=True)

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    df_final.to_csv(OUT_PATH, index=False)

    print(f"Wrote {len(df_final)} rows to {OUT_PATH}")
    print("\nData confidence score distribution:")
    print(df_final["data_confidence_score"].value_counts().sort_index())
    print("\nPreview:")
    print(df_final[["city_name", "country_name", "avg_annual_income_usd",
                     "avg_annual_income_ppp_usd", "cost_of_living_index",
                     "income_to_col_ratio", "data_confidence_score"]].to_string(index=False))


if __name__ == "__main__":
    main()
