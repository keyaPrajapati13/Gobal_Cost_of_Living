"""
Stage 4: Model training & evaluation.

Loads data/processed/cities_master.csv (Stage 3 output), trains two
models (Linear Regression, Random Forest) using Leave-One-Out CV given
the small sample size (18 cities), and saves:
  - outputs/figures/*.png     (predicted vs actual, feature importance)
  - outputs/model_metrics.json

Feature selection note: cost_of_living_index is the target. We
deliberately EXCLUDE rent_index, groceries_index, restaurant_price_index,
and local_purchasing_power_index from the feature set - these come from
the same crowdsourced Numbeo price survey as the target (groceries and
restaurant prices feed the cost_of_living_index directly; rent has its own
index but tracks the same price levels), so predicting one from the others
would be circular. We also exclude income_to_col_ratio, which is directly
derived from the target: it divides by cost_of_living_index in Stage 3.

The only genuinely independent economic signals we have are: population,
unemployment rate, and income. That's a small feature set for 18 rows,
which is honest given the dataset size - a project claiming to predict
COL from a dozen "independent" features off 18 rows would be quietly
overfitting.
"""

import sys
import os
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models.regressor import LinearRegressionCOL, RandomForestCOL
from models.evaluator import leave_one_out_evaluate, fit_full_model, plot_predicted_vs_actual, plot_feature_importance

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "data", "processed", "cities_master.csv")
METRICS_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "outputs", "model_metrics.json")

FEATURE_COLS = ["log_population", "unemployment_rate_pct", "avg_annual_income_ppp_usd"]
TARGET_COL = "cost_of_living_index"


def main():
    df = pd.read_csv(DATA_PATH)

    # Sanity check: no nulls in the columns we actually model on
    missing = df[FEATURE_COLS + [TARGET_COL]].isnull().sum()
    if missing.sum() > 0:
        print("WARNING - missing values found:\n", missing[missing > 0])
        df = df.dropna(subset=FEATURE_COLS + [TARGET_COL])

    X = df[FEATURE_COLS].values
    y = df[TARGET_COL].values
    city_names = df["city_name"].values

    print(f"Training on {len(df)} cities, {len(FEATURE_COLS)} features: {FEATURE_COLS}\n")

    all_metrics = {}

    for model_class in [LinearRegressionCOL, RandomForestCOL]:
        loo_result = leave_one_out_evaluate(model_class, X, y, FEATURE_COLS, city_names)
        full_model = fit_full_model(model_class, X, y, FEATURE_COLS)
        importance = full_model.feature_importance()

        print(f"=== {full_model.name} ===")
        print(f"Leave-One-Out R²:  {loo_result['r2']:.3f}")
        print(f"Leave-One-Out MAE: {loo_result['mae']:.2f} COL-index points")
        print("Feature importance:", {k: round(v, 3) for k, v in importance.items()})
        print("\nWorst 3 predictions (by absolute error):")
        print(loo_result["results_df"].head(3)[["city_name", "actual_col_index", "predicted_col_index", "residual"]].to_string(index=False))
        print()

        plot_predicted_vs_actual(loo_result["results_df"], full_model.name)
        plot_feature_importance(importance, full_model.name)

        all_metrics[full_model.name] = {
            "loo_r2": loo_result["r2"],
            "loo_mae": loo_result["mae"],
            "feature_importance": {k: float(v) for k, v in importance.items()},
            "per_city_predictions": loo_result["results_df"].to_dict(orient="records"),
        }

    os.makedirs(os.path.dirname(METRICS_PATH), exist_ok=True)
    with open(METRICS_PATH, "w") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"Saved metrics: {METRICS_PATH}")


if __name__ == "__main__":
    main()