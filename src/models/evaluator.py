"""
Evaluator for COLPredictor models.

Why Leave-One-Out CV instead of a train/test split:
With only 18 cities, a normal 80/20 split leaves ~4 cities to test on -
too few to trust any single R² score (one unlucky/lucky city swings it
wildly). Leave-One-Out CV instead trains on 17 cities and predicts the
18th, repeated 18 times so every city gets predicted exactly once while
never being in its own training set. This gives a much more honest
estimate of how the model would generalize to a 19th city we haven't
seen, which is really the question we care about.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import r2_score, mean_absolute_error
import matplotlib.pyplot as plt
import os

FIGURES_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "outputs", "figures")


def leave_one_out_evaluate(model_class, X, y, feature_names, city_names, **model_kwargs):
    """
    Runs Leave-One-Out CV for a given model class.
    Returns a DataFrame of per-city predictions/residuals, plus the overall
    R² and MAE computed across all held-out predictions.
    """
    loo = LeaveOneOut()
    predictions = np.zeros(len(y))

    for train_idx, test_idx in loo.split(X):
        model = model_class(**model_kwargs)
        model.fit(X[train_idx], y[train_idx], feature_names)
        predictions[test_idx] = model.predict(X[test_idx])

    r2 = r2_score(y, predictions)
    mae = mean_absolute_error(y, predictions)

    results_df = pd.DataFrame({
        "city_name": city_names,
        "actual_col_index": y,
        "predicted_col_index": predictions,
        "residual": y - predictions,
        "abs_error": np.abs(y - predictions),
    }).sort_values("abs_error", ascending=False).reset_index(drop=True)

    return {"r2": r2, "mae": mae, "results_df": results_df}


def fit_full_model(model_class, X, y, feature_names, **model_kwargs):
    """Fits a model on ALL 18 cities (not held-out) - used for the final
    feature-importance report, since we want the model's read on the full
    dataset, not one fold of it."""
    model = model_class(**model_kwargs)
    model.fit(X, y, feature_names)
    return model


def plot_predicted_vs_actual(results_df, model_name, save=True):
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(results_df["actual_col_index"], results_df["predicted_col_index"],
               s=60, alpha=0.75, edgecolor="black")

    lims = [0, max(results_df["actual_col_index"].max(), results_df["predicted_col_index"].max()) + 10]
    ax.plot(lims, lims, "--", color="gray", linewidth=1, label="Perfect prediction")

    for _, row in results_df.iterrows():
        ax.annotate(row["city_name"], (row["actual_col_index"], row["predicted_col_index"]),
                    fontsize=7, xytext=(4, 4), textcoords="offset points")

    ax.set_xlabel("Actual Cost of Living Index")
    ax.set_ylabel("Predicted Cost of Living Index (Leave-One-Out)")
    ax.set_title(f"{model_name}: Predicted vs Actual COL Index")
    ax.legend()
    fig.tight_layout()

    if save:
        os.makedirs(FIGURES_DIR, exist_ok=True)
        path = os.path.join(FIGURES_DIR, f"{model_name.lower().replace(' ', '_')}_pred_vs_actual.png")
        fig.savefig(path, dpi=150)
        print(f"Saved plot: {path}")
    return fig


def plot_feature_importance(importance_dict, model_name, save=True):
    features = list(importance_dict.keys())
    values = list(importance_dict.values())

    fig, ax = plt.subplots(figsize=(7, 4))
    colors = ["#d62728" if v < 0 else "#1f77b4" for v in values]
    ax.barh(features, values, color=colors)
    ax.set_xlabel("Coefficient / Importance")
    ax.set_title(f"{model_name}: Feature Importance")
    ax.axvline(0, color="black", linewidth=0.8)
    fig.tight_layout()

    if save:
        os.makedirs(FIGURES_DIR, exist_ok=True)
        path = os.path.join(FIGURES_DIR, f"{model_name.lower().replace(' ', '_')}_feature_importance.png")
        fig.savefig(path, dpi=150)
        print(f"Saved plot: {path}")
    return fig
