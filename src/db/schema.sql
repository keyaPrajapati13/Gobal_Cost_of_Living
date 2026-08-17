-- ============================================================
-- Global Cost-of-Living Predictor: Database Schema
-- ============================================================
-- Design rationale:
-- Economic indicators are NOT uniformly available across all 18 cities -
-- different countries publish different metrics at different granularities
-- (city-level vs region-level vs country-level), in different currencies,
-- with different source notes and caveats. Rather than a wide table with
-- dozens of nullable columns (one per possible indicator), this schema
-- uses a normalized fact-table pattern:
--
--   countries       -> one row per country
--   cities          -> one row per city, FK to countries
--   indicator_types -> lookup table defining what CAN be measured
--                      (unemployment_rate, avg_income, cost_of_living_index...)
--   city_indicators -> the actual fact table: one row per
--                      (city, indicator, as-of period), storing the value,
--                      its granularity, and its source note
--
-- This lets each city carry only the indicators it actually has data for,
-- keeps every value traceable to its granularity/source, and makes it
-- trivial to add a new indicator or a new city later without touching
-- the schema.
-- ============================================================

PRAGMA foreign_keys = ON;

-- ------------------------------------------------------------
-- 1. countries
-- ------------------------------------------------------------
CREATE TABLE countries (
    country_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    country_name    TEXT NOT NULL UNIQUE,
    region          TEXT,              -- e.g. 'South Asia', 'Western Europe', 'North America'
    currency_code   TEXT               -- ISO 4217, e.g. 'INR', 'USD', 'GBP'
);

-- ------------------------------------------------------------
-- 2. cities
-- ------------------------------------------------------------
CREATE TABLE cities (
    city_id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    city_name               TEXT NOT NULL,
    country_id              INTEGER NOT NULL,
    state_or_region         TEXT,      -- e.g. 'Telangana', 'North West', 'New South Wales'; NULL where not applicable
    population              INTEGER,
    population_year         INTEGER,
    population_granularity  TEXT,      -- e.g. 'metro', 'city proper', 'metro (Dubai Statistics Centre official estimate)'
    population_source_notes TEXT,
    FOREIGN KEY (country_id) REFERENCES countries(country_id),
    UNIQUE (city_name, country_id)
);

-- ------------------------------------------------------------
-- 3. indicator_types  (lookup / dimension table)
-- ------------------------------------------------------------
CREATE TABLE indicator_types (
    indicator_type_id  INTEGER PRIMARY KEY AUTOINCREMENT,
    indicator_code      TEXT NOT NULL UNIQUE,   -- machine-readable, e.g. 'unemployment_rate_pct'
    indicator_label      TEXT NOT NULL,          -- human-readable, e.g. 'Unemployment Rate (%)'
    category            TEXT,                    -- 'labour_market', 'income', 'cost_of_living', 'demographics'
    unit                 TEXT                     -- '%', 'local currency / year', 'index (NYC=100)'
);

-- ------------------------------------------------------------
-- 4. city_indicators  (the fact table)
-- ------------------------------------------------------------
CREATE TABLE city_indicators (
    city_indicator_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    city_id              INTEGER NOT NULL,
    indicator_type_id    INTEGER NOT NULL,
    value                REAL NOT NULL,
    value_currency        TEXT,        -- currency the raw value is denominated in, NULL for %/index values
    period                TEXT,        -- e.g. 'March 2026 quarter', '2025', 'April 2025'
    granularity           TEXT,        -- e.g. 'city-level', 'region-level (North West)', 'national aggregate (fallback)'
    source_notes          TEXT,
    FOREIGN KEY (city_id) REFERENCES cities(city_id),
    FOREIGN KEY (indicator_type_id) REFERENCES indicator_types(indicator_type_id),
    UNIQUE (city_id, indicator_type_id)  -- one current value per city per indicator
);

-- ------------------------------------------------------------
-- Indexes for common query patterns
-- ------------------------------------------------------------
CREATE INDEX idx_cities_country ON cities(country_id);
CREATE INDEX idx_city_indicators_city ON city_indicators(city_id);
CREATE INDEX idx_city_indicators_type ON city_indicators(indicator_type_id);

-- ------------------------------------------------------------
-- Convenience view: wide-format table for ML / pandas consumption
-- ------------------------------------------------------------
-- Stage 3 (feature engineering) and Stage 4 (modelling) want a flat,
-- one-row-per-city table, not the normalized long format above. This
-- view pivots city_indicators back into columns, so notebooks can just
-- `SELECT * FROM city_indicators_wide` instead of re-implementing the
-- pivot in pandas every time.
-- ------------------------------------------------------------
CREATE VIEW city_indicators_wide AS
SELECT
    c.city_id,
    c.city_name,
    co.country_name,
    c.state_or_region,
    c.population,
    c.population_year,
    c.population_granularity,
    MAX(CASE WHEN it.indicator_code = 'unemployment_rate_pct' THEN ci.value END) AS unemployment_rate_pct,
    MAX(CASE WHEN it.indicator_code = 'unemployment_rate_pct' THEN ci.granularity END) AS unemployment_granularity,
    MAX(CASE WHEN it.indicator_code = 'avg_annual_income' THEN ci.value END) AS avg_annual_income,
    MAX(CASE WHEN it.indicator_code = 'avg_annual_income' THEN ci.value_currency END) AS income_currency,
    MAX(CASE WHEN it.indicator_code = 'avg_annual_income' THEN ci.granularity END) AS income_granularity,
    MAX(CASE WHEN it.indicator_code = 'cost_of_living_index' THEN ci.value END) AS cost_of_living_index,
    MAX(CASE WHEN it.indicator_code = 'rent_index' THEN ci.value END) AS rent_index,
    MAX(CASE WHEN it.indicator_code = 'groceries_index' THEN ci.value END) AS groceries_index,
    MAX(CASE WHEN it.indicator_code = 'restaurant_price_index' THEN ci.value END) AS restaurant_price_index,
    MAX(CASE WHEN it.indicator_code = 'local_purchasing_power_index' THEN ci.value END) AS local_purchasing_power_index
FROM cities c
JOIN countries co ON c.country_id = co.country_id
LEFT JOIN city_indicators ci ON c.city_id = ci.city_id
LEFT JOIN indicator_types it ON ci.indicator_type_id = it.indicator_type_id
GROUP BY c.city_id;
