# Global Cost-of-Living Predictor

Predicting Numbeo's Cost-of-Living Index for 18 major cities across 10 countries, using population, unemployment, and PPP-adjusted income — built end-to-end from raw data collection through a normalized SQL database to a trained regression model.

## Why this project

Cost-of-living comparisons across countries usually either

(a) just compare raw currency figures, which is meaningless once you cross a border, or

(b) hide behind a black-box index with no visible mechanics.

This project tries to do the boring, honest version: collect real economic indicators per city from official statistics where accessible (and reputable aggregators otherwise), be explicit about which ones are genuinely city-level vs. a regional/national fallback, and see how much of the cost-of-living gap between, say, Ahmedabad and Tokyo a handful of independent variables can actually explain.

## Cities covered

18 cities, 10 countries:

- **USA** — New York City, Los Angeles, San Francisco, Seattle
- **India** — Mumbai, Bangalore, Hyderabad, Ahmedabad
- **UK** — London, Manchester
- **Germany** — Berlin
- **France** — Paris
- **Japan** — Tokyo
- **South Korea** — Seoul
- **Australia** — Sydney, Melbourne
- **UAE** — Dubai
- **Singapore** — Singapore

## Pipeline

```
Stage 1: Data Collection    →  data/raw/*.csv          (8 files, hand-curated + sourced per country)
Stage 2: SQL Schema + Load  →  data/db/global_col.sqlite (normalized, fact-table design)
Stage 3: Feature Engineering→  data/processed/cities_master.csv (currency + PPP normalization)
Stage 4: Modeling           →  outputs/figures/*.png, outputs/model_metrics.json
```

Each stage can be re-run independently once the previous stage's output exists:
```bash
pip install -r requirements.txt
python src/db/load_data.py
python src/features/feature_engineer.py
python src/models/train.py
```

## Data sourcing — and its honest limits

Indicators come from official statistics where they were accessible, and from reputable aggregators where they weren't: BLS/Census (USA), MoSPI and ERI SalaryExpert (India), ONS (UK), Destatis and Bundesagentur für Arbeit (Germany), INSEE (France), Tokyo Metropolitan Government (Japan), KOSIS/MOEL (South Korea), ABS (Australia), Dubai Statistics Centre and RemotePeople (UAE), MOM/SingStat (Singapore). Population figures are mostly Macrotrends metro-area estimates, and the cost-of-living target (plus the other price indices) comes from Numbeo's crowdsourced rankings. Every row is tagged with its source and granularity, so you can see exactly which values are official and which are aggregator-based.

**Not every indicator is available at the same granularity for every city**, and this project treats that as something to document, not hide. Each row in the raw data carries a `granularity` note (e.g. *"city-level"*, *"region-level (North West), not Manchester-specific"*, *"national aggregate — no per-city breakdown publicly available"*). Notably:

- **India's unemployment rate** is a verified national aggregate (4.9%) — confirmed directly against MoSPI's June 2026 press note, which does not publish a per-city breakdown despite introducing city-level labour market estimates for 46 million-plus cities.
- **Manchester's** unemployment and salary figures are North West England regional averages, not Manchester-specific — the weakest-granularity row in the dataset (data confidence score 1/3).
- **Singapore** is the cleanest row — as a city-state, its national statistics *are* city statistics, with no granularity loss at all (3/3).
- **Dubai's unemployment** has no published city-level figure at all; the UAE's labour market (majority expatriate workforce, no unemployment insurance system) makes this indicator less standardized than in other countries here.

This is tracked programmatically via a `data_confidence_score` (0–3) in the final dataset, counting how many of {unemployment, income, population} are genuinely city-level per city — so the limitation is queryable, not just a footnote.

## Database design

`data/db/global_col.sqlite` uses a normalized fact-table pattern rather than one wide table:

- `countries`, `cities` — standard dimension tables
- `indicator_types` — lookup table defining what *can* be measured (unemployment rate, income, cost-of-living index, ...)
- `city_indicators` — the fact table: one row per (city, indicator), storing the value, currency, period, granularity, and source note

This was chosen over a wide table (one column per indicator) because indicator availability genuinely varies by country — a wide table would need dozens of mostly-null columns. The long/fact format lets each city carry only the indicators it actually has, with full source traceability, and a `city_indicators_wide` SQL view pivots it back to a flat table for pandas consumption without duplicating that logic in Python.

## Feature engineering

Raw income figures span 9 currencies and aren't directly comparable. `feature_engineer.py` produces three versions of income:
- `avg_annual_income` — as collected, original currency
- `avg_annual_income_usd` — nominal market exchange rate
- `avg_annual_income_ppp_usd` — PPP-adjusted, i.e. what that income is actually worth in local purchasing power

The gap between nominal and PPP income can be large — Mumbai's nominal income is ~$10K, but PPP-adjusted it's ~$42K. This is a mechanical effect of the adjustment (the market exchange rate divided by the PPP factor, roughly 95.65 ÷ 22.9 ≈ 4.2 for INR), so every Indian city gets the same multiplier; it is not a finding about the cities themselves.

**Static reference values, not live data:** the PPP conversion factors are reference values compiled from IMF/World Bank figures (2023–2024 vintage), and the exchange rates are a mid-August 2026 snapshot drawn from several sources rather than a single dated feed. Treat both as reasonable approximations, not exact figures. A live World Bank API pull would be the natural upgrade.

`population` is log-scaled (`log_population`) given the ~13x spread between Manchester and Tokyo.

**Deliberately excluded from modeling:** `rent_index`, `groceries_index`, `restaurant_price_index`, `local_purchasing_power_index`, and `income_to_col_ratio` — the four Numbeo indices come from the same crowdsourced price survey as the target (groceries and restaurant prices feed the cost-of-living index directly; rent has its own separate index but tracks the same price levels), so predicting one from the others would be circular rather than informative. `income_to_col_ratio` is directly derived from the target variable (it divides by it). Including any of these would leak the answer into the features.

## Modeling

Target: Numbeo's Cost-of-Living Index (NYC = 100). Features: `log_population`, `unemployment_rate_pct`, `avg_annual_income_ppp_usd` — the only three genuinely independent economic signals available across all 18 cities.

With only 18 rows, a standard train/test split would leave ~4 cities to evaluate on — too few to trust. Instead, both models are evaluated with **Leave-One-Out cross-validation**: train on 17 cities, predict the 18th, repeated for every city, giving a more honest estimate than a single tiny split.

| Model | LOO R² | LOO MAE |
|---|---|---|
| Linear Regression | 0.461 | 17.61 |
| **Random Forest** | **0.733** | **10.17** |

Random Forest's feature importance is striking: **PPP-adjusted income accounts for 89.5%** of predictive weight, with population and unemployment contributing marginally (~5% each). Once you adjust for local purchasing power, income alone nearly determines a city's relative cost of living — a defensible, economically intuitive result.

**Known weaknesses, visible in `outputs/figures/random_forest_pred_vs_actual.png`:**
- **Leave-One-Out CV is likely optimistic.** When one Indian city is held out, the other Indian cities (similar income, identical unemployment fallback) are still in the training set, so the score probably overstates how well the model would handle a city from a *new country*. Leave-one-country-out validation would be the stricter test and has not been run yet.
- **Tokyo** is the worst miss (predicted 26 vs. actual 54) — none of the three features capture "expensive despite moderate PPP income," a real gap in the feature set.
- **Bangalore** is over-predicted (~50 vs. actual 22) — likely the PPP adjustment overcorrecting for India's genuinely lower cost structure.
- With 18 rows, these metrics will shift noticeably with even one additional or removed city — this is a proof-of-concept on a small, hand-curated dataset, not a production-grade model.

## Tech stack

Python (pandas, numpy, scikit-learn, matplotlib), SQLite, OOP model architecture (abstract base class + `LinearRegressionCOL`/`RandomForestCOL` subclasses implementing a shared interface).

## Project structure

```
├── data/
│   ├── raw/            8 country-level CSVs + Numbeo target variable
│   ├── processed/      cities_master.csv (ML-ready, Stage 3 output)
│   └── db/              global_col.sqlite
├── src/
│   ├── db/              schema.sql, load_data.py
│   ├── features/        feature_engineer.py
│   └── models/           base_model.py, regressor.py, evaluator.py, train.py
└── outputs/
    ├── figures/          4 PNG plots (pred-vs-actual, feature importance x2 models)
    └── model_metrics.json
```