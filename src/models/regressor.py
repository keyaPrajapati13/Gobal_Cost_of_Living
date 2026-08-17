"""
Concrete model implementations, both subclassing COLPredictor.

Two models are provided deliberately:
  - LinearRegressionCOL: interpretable, coefficients directly show
    "how many COL-index points does +1 unit of feature X buy you".
    Good baseline given we only have 18 rows.
  - RandomForestCOL: captures non-linear effects (e.g. maybe income
    only matters above some threshold), but with only 18 samples it
    will overfit easily - included mainly as a comparison point to
    show the linear model isn't leaving obvious signal on the table.
"""

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from .base_model import COLPredictor


class LinearRegressionCOL(COLPredictor):
    def __init__(self):
        super().__init__(name="Linear Regression")

    def _build_model(self):
        return LinearRegression()

    def feature_importance(self):
        """Raw coefficients: units are 'COL-index points per 1 unit of feature'."""
        if not self.is_fitted:
            raise RuntimeError("Model not fitted yet.")
        return dict(zip(self.feature_names, self.model.coef_))


class RandomForestCOL(COLPredictor):
    def __init__(self, n_estimators=200, max_depth=4, random_state=42):
        self._n_estimators = n_estimators
        self._max_depth = max_depth
        self._random_state = random_state
        super().__init__(name="Random Forest")

    def _build_model(self):
        return RandomForestRegressor(
            n_estimators=self._n_estimators,
            max_depth=self._max_depth,
            random_state=self._random_state,
        )

    def feature_importance(self):
        """Impurity-based importance (0-1, sums to 1 across features)."""
        if not self.is_fitted:
            raise RuntimeError("Model not fitted yet.")
        return dict(zip(self.feature_names, self.model.feature_importances_))
