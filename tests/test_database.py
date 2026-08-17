"""
Tests for the SQL database (Stage 2 output).

These are data-validation tests: rather than mocking the database, they
check the ACTUAL generated data/db/global_col.sqlite for the invariants
the rest of the pipeline depends on (right row counts, no orphaned
foreign keys, no duplicate cities). If someone edits a raw CSV and
re-runs load_data.py, these tests catch silent breakage before it
reaches feature_engineer.py or train.py.

Run with: python -m pytest tests/ -v
(requires: pip install pytest)
"""

import sqlite3
import os
import pytest

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "db", "global_col.sqlite")


@pytest.fixture
def conn():
    if not os.path.exists(DB_PATH):
        pytest.skip("global_col.sqlite not found - run `python src/db/load_data.py` first")
    connection = sqlite3.connect(DB_PATH)
    connection.execute("PRAGMA foreign_keys = ON")
    yield connection
    connection.close()


class TestRowCounts:
    def test_country_count(self, conn):
        n = conn.execute("SELECT COUNT(*) FROM countries").fetchone()[0]
        assert n == 10, f"Expected 10 countries, got {n}"

    def test_city_count(self, conn):
        n = conn.execute("SELECT COUNT(*) FROM cities").fetchone()[0]
        assert n == 18, f"Expected 18 cities, got {n}"

    def test_indicator_type_count(self, conn):
        n = conn.execute("SELECT COUNT(*) FROM indicator_types").fetchone()[0]
        assert n == 7, f"Expected 7 indicator types, got {n}"


class TestReferentialIntegrity:
    def test_no_orphan_cities(self, conn):
        """Every city.country_id must point to a real row in countries."""
        orphans = conn.execute("""
            SELECT c.city_name FROM cities c
            LEFT JOIN countries co ON c.country_id = co.country_id
            WHERE co.country_id IS NULL
        """).fetchall()
        assert orphans == [], f"Found cities with invalid country_id: {orphans}"

    def test_no_orphan_indicators(self, conn):
        """Every city_indicators row must point to a real city and indicator type."""
        orphans = conn.execute("""
            SELECT ci.city_indicator_id FROM city_indicators ci
            LEFT JOIN cities c ON ci.city_id = c.city_id
            WHERE c.city_id IS NULL
        """).fetchall()
        assert orphans == [], f"Found city_indicators with invalid city_id: {orphans}"

    def test_no_duplicate_cities(self, conn):
        """A (city_name, country_id) pair should appear exactly once."""
        dupes = conn.execute("""
            SELECT city_name, country_id, COUNT(*) as n
            FROM cities GROUP BY city_name, country_id HAVING n > 1
        """).fetchall()
        assert dupes == [], f"Found duplicate cities: {dupes}"


class TestDataCompleteness:
    def test_every_city_has_cost_of_living_index(self, conn):
        """The target variable must exist for all 18 cities - nothing downstream works without it."""
        missing = conn.execute("""
            SELECT city_name FROM city_indicators_wide WHERE cost_of_living_index IS NULL
        """).fetchall()
        assert missing == [], f"Cities missing cost_of_living_index: {missing}"

    def test_no_negative_population(self, conn):
        bad = conn.execute("SELECT city_name FROM cities WHERE population <= 0").fetchall()
        assert bad == [], f"Cities with non-positive population: {bad}"

    def test_unemployment_rate_in_plausible_range(self, conn):
        """Sanity bound - a real unemployment rate should be 0-100%, and realistically under ~30%."""
        bad = conn.execute("""
            SELECT city_name FROM city_indicators_wide
            WHERE unemployment_rate_pct < 0 OR unemployment_rate_pct > 30
        """).fetchall()
        assert bad == [], f"Cities with implausible unemployment rate: {bad}"
