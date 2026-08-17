"""
Tests for the model layer (src/models/).

These use small synthetic data rather than the real 18-city dataset, so
they run fast and don't depend on earlier pipeline stages having been
run. They check the OOP contract (every model implements fit/predict/
feature_importance consistently) and that Leave-One-Out evaluation
behaves correctly on data with a known, exact relationship - if the
model can't recover a relationship we deliberately constructed to be
recoverable, something in the evaluation logic is broken.

Run with: python -m pytest tests/ -v
"""

import sys
import os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from models.regressor import LinearRegressionCOL, RandomForestCOL
from models.evaluator import leave_one_out_evaluate, fit_full_model


@pytest.fixture
def linear_synthetic_data():
    """y = 2*x0 + 3*x1, no noise - a linear model should recover this near-perfectly."""
    rng = np.random.RandomState(42)
    X = rng.uniform(0, 10, size=(20, 2))
    y = 2 * X[:, 0] + 3 * X[:, 1]
    feature_names = ["feature_a", "feature_b"]
    city_names = [f"city_{i}" for i in range(20)]
    return X, y, feature_names, city_names


class TestModelInterface:
    def test_linear_model_fit_predict(self, linear_synthetic_data):
        X, y, feature_names, _ = linear_synthetic_data
        model = LinearRegressionCOL()
        model.fit(X, y, feature_names)
        assert model.is_fitted
        preds = model.predict(X)
        assert len(preds) == len(y)

    def test_random_forest_fit_predict(self, linear_synthetic_data):
        X, y, feature_names, _ = linear_synthetic_data
        model = RandomForestCOL()
        model.fit(X, y, feature_names)
        assert model.is_fitted
        preds = model.predict(X)
        assert len(preds) == len(y)

    def test_predict_before_fit_raises(self):
        model = LinearRegressionCOL()
        with pytest.raises(RuntimeError):
            model.predict(np.array([[1, 2]]))

    def test_feature_importance_keys_match_feature_names(self, linear_synthetic_data):
        X, y, feature_names, _ = linear_synthetic_data
        for model_class in [LinearRegressionCOL, RandomForestCOL]:
            model = model_class()
            model.fit(X, y, feature_names)
            importance = model.feature_importance()
            assert set(importance.keys()) == set(feature_names), (
                f"{model.name}: feature_importance() keys don't match input feature_names"
            )


class TestLinearRegressionRecoversKnownRelationship:
    def test_coefficients_close_to_true_values(self, linear_synthetic_data):
        """y = 2*x0 + 3*x1 exactly - a linear model fit on all the data
        should recover coefficients very close to [2, 3]."""
        X, y, feature_names, _ = linear_synthetic_data
        model = fit_full_model(LinearRegressionCOL, X, y, feature_names)
        importance = model.feature_importance()
        assert importance["feature_a"] == pytest.approx(2.0, abs=0.05)
        assert importance["feature_b"] == pytest.approx(3.0, abs=0.05)


class TestLeaveOneOutEvaluate:
    def test_result_length_matches_input(self, linear_synthetic_data):
        X, y, feature_names, city_names = linear_synthetic_data
        result = leave_one_out_evaluate(LinearRegressionCOL, X, y, feature_names, city_names)
        assert len(result["results_df"]) == len(y)

    def test_near_perfect_r2_on_noiseless_linear_data(self, linear_synthetic_data):
        """Since y is an exact linear function of X with zero noise, Leave-One-Out
        R² for a linear model should be very close to 1.0. This is the strongest
        possible sanity check that LOO isn't leaking the held-out point into training
        (a leak would still look fine here, but a bug that broke the fold-splitting
        would show up as a much worse R²)."""
        X, y, feature_names, city_names = linear_synthetic_data
        result = leave_one_out_evaluate(LinearRegressionCOL, X, y, feature_names, city_names)
        assert result["r2"] > 0.999

    def test_every_city_appears_exactly_once(self, linear_synthetic_data):
        X, y, feature_names, city_names = linear_synthetic_data
        result = leave_one_out_evaluate(LinearRegressionCOL, X, y, feature_names, city_names)
        assert sorted(result["results_df"]["city_name"]) == sorted(city_names)
