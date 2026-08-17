"""
Abstract base class for cost-of-living predictor models.

Every concrete model (LinearRegressionCOL, RandomForestCOL, ...) implements
this same interface, so evaluator.py and any calling notebook can swap
models without changing how they're trained, evaluated, or queried for
feature importance.
"""

from abc import ABC, abstractmethod
import numpy as np


class COLPredictor(ABC):
    """Base class for all cost-of-living index predictors."""

    def __init__(self, name):
        self.name = name
        self.model = None       # set by subclass in _build_model()
        self.feature_names = None
        self.is_fitted = False

    @abstractmethod
    def _build_model(self):
        """Return an unfitted sklearn-compatible estimator instance."""
        raise NotImplementedError

    def fit(self, X, y, feature_names):
        self.model = self._build_model()
        self.feature_names = feature_names
        self.model.fit(X, y)
        self.is_fitted = True
        return self

    def predict(self, X):
        if not self.is_fitted:
            raise RuntimeError(f"{self.name} has not been fitted yet.")
        return self.model.predict(X)

    @abstractmethod
    def feature_importance(self):
        """
        Return a dict {feature_name: importance_score}. Meaning of
        'importance' differs by model type (coefficients for linear
        models, impurity-based importance for tree models) - each
        subclass documents its own interpretation.
        """
        raise NotImplementedError

    def __repr__(self):
        status = "fitted" if self.is_fitted else "unfitted"
        return f"<{self.name} ({status})>"
