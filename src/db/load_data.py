"""
Loads all raw CSVs from data/raw/ into the normalized SQLite database
defined in schema.sql.

This script exists because our raw data isn't uniform: different countries
used different column names for income (avg_annual_salary_aud vs
avg_annual_income_local vs median_annual_salary_gbp...), different
currencies, and some files are missing granularity columns entirely
(usa_raw.csv has one shared 'granularity' column instead of separate
ones per indicator). Rather than forcing pandas to reconcile this via a
giant merge, we normalize row-by-row here, city by city.
"""

import sqlite3
import csv
import os

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "raw")
DB_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "data", "db", "global_col.sqlite")
SCHEMA_PATH = os.path.join(os.path.dirname(__file__), "schema.sql")

# Country metadata not present in the raw CSVs but needed for the countries table
COUNTRY_META = {
    "USA":          {"region": "North America",      "currency_code": "USD"},
    "India":        {"region": "South Asia",          "currency_code": "INR"},
    "UK":           {"region": "Western Europe",      "currency_code": "GBP"},
    "Germany":      {"region": "Western Europe",      "currency_code": "EUR"},
    "France":       {"region": "Western Europe",      "currency_code": "EUR"},
    "Japan":        {"region": "East Asia",           "currency_code": "JPY"},
    "South Korea":  {"region": "East Asia",           "currency_code": "KRW"},
    "Australia":    {"region": "Oceania",             "currency_code": "AUD"},
    "UAE":          {"region": "Middle East",         "currency_code": "AED"},
    "Singapore":    {"region": "Southeast Asia",       "currency_code": "SGD"},
}

INDICATOR_TYPES = [
    ("unemployment_rate_pct", "Unemployment Rate (%)", "labour_market", "%"),
    ("avg_annual_income", "Average/Median Annual Income", "income", "local currency / year"),
    ("cost_of_living_index", "Cost of Living Index (NYC=100)", "cost_of_living", "index"),
    ("rent_index", "Rent Index (NYC=100)", "cost_of_living", "index"),
    ("groceries_index", "Groceries Index (NYC=100)", "cost_of_living", "index"),
    ("restaurant_price_index", "Restaurant Price Index (NYC=100)", "cost_of_living", "index"),
    ("local_purchasing_power_index", "Local Purchasing Power Index (NYC=100)", "cost_of_living", "index"),
]


def init_db(conn):
    with open(SCHEMA_PATH) as f:
        conn.executescript(f.read())


def get_or_create_country(conn, country_name):
    cur = conn.execute("SELECT country_id FROM countries WHERE country_name = ?", (country_name,))
    row = cur.fetchone()
    if row:
        return row[0]
    meta = COUNTRY_META.get(country_name, {})
    cur = conn.execute(
        "INSERT INTO countries (country_name, region, currency_code) VALUES (?, ?, ?)",
        (country_name, meta.get("region"), meta.get("currency_code")),
    )
    return cur.lastrowid


def get_or_create_city(conn, city_name, country_id, state_or_region, population, population_year, population_granularity, population_source_notes):
    cur = conn.execute(
        "SELECT city_id FROM cities WHERE city_name = ? AND country_id = ?", (city_name, country_id)
    )
    row = cur.fetchone()
    if row:
        city_id = row[0]
        # City already exists (e.g. created by load_numbeo with no population data yet).
        # If this call brings real population data, backfill it rather than leaving NULLs.
        if population is not None:
            conn.execute(
                """UPDATE cities SET state_or_region = ?, population = ?, population_year = ?,
                   population_granularity = ?, population_source_notes = ?
                   WHERE city_id = ?""",
                (state_or_region, population, population_year, population_granularity, population_source_notes, city_id),
            )
        return city_id
    cur = conn.execute(
        """INSERT INTO cities
           (city_name, country_id, state_or_region, population, population_year, population_granularity, population_source_notes)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (city_name, country_id, state_or_region, population, population_year, population_granularity, population_source_notes),
    )
    return cur.lastrowid


def get_indicator_type_id(conn, code):
    cur = conn.execute("SELECT indicator_type_id FROM indicator_types WHERE indicator_code = ?", (code,))
    return cur.fetchone()[0]


def upsert_city_indicator(conn, city_id, indicator_code, value, currency, period, granularity, source_notes):
    if value is None or value == "":
        return
    indicator_type_id = get_indicator_type_id(conn, indicator_code)
    conn.execute(
        """INSERT INTO city_indicators
           (city_id, indicator_type_id, value, value_currency, period, granularity, source_notes)
           VALUES (?, ?, ?, ?, ?, ?, ?)
           ON CONFLICT(city_id, indicator_type_id) DO UPDATE SET
             value=excluded.value, value_currency=excluded.value_currency,
             period=excluded.period, granularity=excluded.granularity,
             source_notes=excluded.source_notes""",
        (city_id, indicator_type_id, float(value), currency, period, granularity, source_notes),
    )


def load_numbeo(conn):
    """Loads the Numbeo cost-of-living target variable + related indices for all 18 cities."""
    path = os.path.join(RAW_DIR, "numbeo_col_index.csv")
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            country_id = get_or_create_country(conn, row["country"])
            city_id = get_or_create_city(conn, row["city"], country_id, None, None, None, None, None)
            for code, key in [
                ("cost_of_living_index", "cost_of_living_index"),
                ("rent_index", "rent_index"),
                ("groceries_index", "groceries_index"),
                ("restaurant_price_index", "restaurant_price_index"),
                ("local_purchasing_power_index", "local_purchasing_power_index"),
            ]:
                upsert_city_indicator(
                    conn, city_id, code, row[key], None, "2026 (Numbeo mid-year)",
                    "city-level (Numbeo crowdsourced)", "Numbeo Cost of Living Index, 2026 mid-year rankings"
                )


def load_usa(conn):
    path = os.path.join(RAW_DIR, "usa_raw.csv")
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            country_id = get_or_create_country(conn, row["country"])
            city_id = get_or_create_city(
                conn, row["city"], country_id, row["metro_area_official_name"],
                int(row["population_metro"]), int(row["population_year"]), row["granularity"], row["source_notes"]
            )
            upsert_city_indicator(
                conn, city_id, "unemployment_rate_pct", row["unemployment_rate_pct"], None,
                row["unemployment_period"], row["granularity"], row["source_notes"]
            )
            upsert_city_indicator(
                conn, city_id, "avg_annual_income", row["median_household_income_usd"], "USD",
                row["income_year"], row["granularity"], row["source_notes"]
            )


def load_india(conn):
    path = os.path.join(RAW_DIR, "india_raw.csv")
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            country_id = get_or_create_country(conn, row["country"])
            city_id = get_or_create_city(
                conn, row["city"], country_id, row["state"],
                int(row["population_metro"]), int(row["population_year"]), row["population_granularity"], row["source_notes"]
            )
            upsert_city_indicator(
                conn, city_id, "unemployment_rate_pct", row["unemployment_rate_pct"], None,
                row["unemployment_period"], row["unemployment_granularity"], row["source_notes"]
            )
            upsert_city_indicator(
                conn, city_id, "avg_annual_income", row["avg_annual_salary_inr"], "INR",
                row["salary_year"], "city-level (ERI SalaryExpert)", row["source_notes"]
            )


def load_uk(conn):
    path = os.path.join(RAW_DIR, "uk_raw.csv")
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            country_id = get_or_create_country(conn, row["country"])
            city_id = get_or_create_city(
                conn, row["city"], country_id, row["region"],
                int(row["population_metro"]), int(row["population_year"]), row["population_granularity"], row["source_notes"]
            )
            upsert_city_indicator(
                conn, city_id, "unemployment_rate_pct", row["unemployment_rate_pct"], None,
                row["unemployment_period"], row["unemployment_granularity"], row["source_notes"]
            )
            upsert_city_indicator(
                conn, city_id, "avg_annual_income", row["median_annual_salary_gbp"], "GBP",
                row["salary_year"], row["salary_granularity"], row["source_notes"]
            )


def load_germany_france(conn):
    path = os.path.join(RAW_DIR, "germany_france_raw.csv")
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            country_id = get_or_create_country(conn, row["country"])
            city_id = get_or_create_city(
                conn, row["city"], country_id, row["region"],
                int(row["population_metro"]), int(row["population_year"]), row["population_granularity"], row["source_notes"]
            )
            upsert_city_indicator(
                conn, city_id, "unemployment_rate_pct", row["unemployment_rate_pct"], None,
                row["unemployment_period"], row["unemployment_granularity"], row["source_notes"]
            )
            upsert_city_indicator(
                conn, city_id, "avg_annual_income", row["avg_annual_income_local"], "EUR",
                row["income_year"], row["income_granularity"], row["source_notes"]
            )


def load_japan_southkorea(conn):
    path = os.path.join(RAW_DIR, "japan_southkorea_raw.csv")
    currency_map = {"Japan": "JPY", "South Korea": "KRW"}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            country_id = get_or_create_country(conn, row["country"])
            city_id = get_or_create_city(
                conn, row["city"], country_id, None,
                int(row["population_metro"]), int(row["population_year"]), row["population_granularity"], row["source_notes"]
            )
            upsert_city_indicator(
                conn, city_id, "unemployment_rate_pct", row["unemployment_rate_pct"], None,
                row["unemployment_period"], row["unemployment_granularity"], row["source_notes"]
            )
            upsert_city_indicator(
                conn, city_id, "avg_annual_income", row["avg_annual_income_local"], currency_map[row["country"]],
                row["income_year"], row["income_granularity"], row["source_notes"]
            )


def load_australia(conn):
    path = os.path.join(RAW_DIR, "australia_raw.csv")
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            country_id = get_or_create_country(conn, row["country"])
            city_id = get_or_create_city(
                conn, row["city"], country_id, row["state"],
                int(row["population_metro"]), int(row["population_year"]), row["population_granularity"], row["source_notes"]
            )
            upsert_city_indicator(
                conn, city_id, "unemployment_rate_pct", row["unemployment_rate_pct"], None,
                row["unemployment_period"], row["unemployment_granularity"], row["source_notes"]
            )
            upsert_city_indicator(
                conn, city_id, "avg_annual_income", row["avg_annual_salary_aud"], "AUD",
                row["salary_year"], row["salary_granularity"], row["source_notes"]
            )


def load_uae_singapore(conn):
    path = os.path.join(RAW_DIR, "uae_singapore_raw.csv")
    currency_map = {"UAE": "AED", "Singapore": "SGD"}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            country_id = get_or_create_country(conn, row["country"])
            city_id = get_or_create_city(
                conn, row["city"], country_id, None,
                int(row["population_metro"]), int(row["population_year"]), row["population_granularity"], row["source_notes"]
            )
            upsert_city_indicator(
                conn, city_id, "unemployment_rate_pct", row["unemployment_rate_pct"], None,
                row["unemployment_period"], row["unemployment_granularity"], row["source_notes"]
            )
            upsert_city_indicator(
                conn, city_id, "avg_annual_income", row["avg_annual_salary_local"], currency_map[row["country"]],
                row["salary_year"], row["salary_granularity"], row["source_notes"]
            )


def main():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)  # rebuild fresh each run

    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")

    init_db(conn)

    for code, label, category, unit in INDICATOR_TYPES:
        conn.execute(
            "INSERT INTO indicator_types (indicator_code, indicator_label, category, unit) VALUES (?, ?, ?, ?)",
            (code, label, category, unit),
        )

    load_numbeo(conn)
    load_usa(conn)
    load_india(conn)
    load_uk(conn)
    load_germany_france(conn)
    load_japan_southkorea(conn)
    load_australia(conn)
    load_uae_singapore(conn)

    conn.commit()

    # Sanity check
    n_countries = conn.execute("SELECT COUNT(*) FROM countries").fetchone()[0]
    n_cities = conn.execute("SELECT COUNT(*) FROM cities").fetchone()[0]
    n_indicators = conn.execute("SELECT COUNT(*) FROM city_indicators").fetchone()[0]
    print(f"Loaded: {n_countries} countries, {n_cities} cities, {n_indicators} indicator values")

    conn.close()


if __name__ == "__main__":
    main()
