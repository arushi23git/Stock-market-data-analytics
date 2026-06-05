"""
model.py
--------
ML return forecasting pipeline with proper time-series cross-validation.

Models:
  - Baseline: Ridge regression
  - Ensemble: Gradient Boosted Trees (GBT)
  - Walk-forward validation (no data leakage)
  - Feature importance analysis

Usage:
    from src.model import WalkForwardValidator, train_ensemble
"""

import numpy as np
import pandas as pd
import logging
from typing import Tuple, Dict, List, Optional
from dataclasses import dataclass, field

from sklearn.linear_model import Ridge, Lasso
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings("ignore")

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────
#  Walk-Forward Validation
# ─────────────────────────────────────────────

@dataclass
class WalkForwardResult:
    predictions: pd.Series
    actuals: pd.Series
    rmse: float
    mae: float
    hit_rate: float          # % of correct directional predictions
    feature_importances: Optional[pd.Series] = None
    fold_metrics: List[Dict] = field(default_factory=list)
    
    def summary(self) -> str:
        return (
            f"RMSE: {self.rmse:.4f} | MAE: {self.mae:.4f} | "
            f"Hit Rate: {self.hit_rate:.1%}"
        )


class WalkForwardValidator:
    """
    Walk-forward (expanding window) cross-validation for time series.
    
    Unlike k-fold CV, this respects temporal order:
    each fold trains on all past data and tests on the next window.
    
    Parameters
    ----------
    min_train_size : int    – minimum training samples before first fold
    test_size      : int    – samples per test fold
    n_splits       : int    – number of folds (None = use all available)
    """

    def __init__(self, min_train_size: int = 252, test_size: int = 63, n_splits: Optional[int] = None):
        self.min_train_size = min_train_size
        self.test_size = test_size
        self.n_splits = n_splits

    def split(self, X: pd.DataFrame):
        """Yield (train_idx, test_idx) pairs."""
        n = len(X)
        starts = range(self.min_train_size, n - self.test_size, self.test_size)
        if self.n_splits:
            starts = list(starts)[-self.n_splits:]
        for start in starts:
            yield list(range(start)), list(range(start, min(start + self.test_size, n)))

    def validate(self, model, X: pd.DataFrame, y: pd.Series) -> WalkForwardResult:
        """Run walk-forward validation and return aggregated results."""
        all_preds, all_actuals = [], []
        fold_metrics = []

        for i, (train_idx, test_idx) in enumerate(self.split(X)):
            X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
            X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]

            model.fit(X_train, y_train)
            preds = model.predict(X_test)

            fold_rmse = np.sqrt(mean_squared_error(y_test, preds))
            fold_mae = mean_absolute_error(y_test, preds)
            hit = np.mean(np.sign(preds) == np.sign(y_test))

            fold_metrics.append({
                "fold": i + 1,
                "train_end": X.index[train_idx[-1]].strftime("%Y-%m-%d"),
                "test_start": X.index[test_idx[0]].strftime("%Y-%m-%d"),
                "rmse": round(fold_rmse, 5),
                "mae": round(fold_mae, 5),
                "hit_rate": round(hit, 4),
            })

            all_preds.extend(zip(X.index[test_idx], preds))
            all_actuals.extend(zip(X.index[test_idx], y_test.values))

        pred_series = pd.Series(dict(all_preds))
        actual_series = pd.Series(dict(all_actuals))

        rmse = np.sqrt(mean_squared_error(actual_series, pred_series))
        mae = mean_absolute_error(actual_series, pred_series)
        hit_rate = np.mean(np.sign(pred_series) == np.sign(actual_series))

        # Extract feature importances if available
        feat_imp = None
        if hasattr(model, "feature_importances_"):
            feat_imp = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
        elif hasattr(model, "named_steps"):
            inner = model.named_steps.get("model")
            if inner and hasattr(inner, "feature_importances_"):
                feat_imp = pd.Series(inner.feature_importances_, index=X.columns).sort_values(ascending=False)

        log.info(f"Walk-forward complete | {len(fold_metrics)} folds | RMSE={rmse:.4f} | Hit={hit_rate:.1%}")

        return WalkForwardResult(
            predictions=pred_series,
            actuals=actual_series,
            rmse=rmse,
            mae=mae,
            hit_rate=hit_rate,
            feature_importances=feat_imp,
            fold_metrics=fold_metrics,
        )


# ─────────────────────────────────────────────
#  Model Definitions
# ─────────────────────────────────────────────

def build_ridge_pipeline(alpha: float = 1.0) -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=alpha)),
    ])


def build_lasso_pipeline(alpha: float = 0.001) -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", Lasso(alpha=alpha, max_iter=5000)),
    ])


def build_gbt_pipeline(
    n_estimators: int = 200,
    learning_rate: float = 0.05,
    max_depth: int = 4,
    subsample: float = 0.8,
) -> GradientBoostingRegressor:
    return GradientBoostingRegressor(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        subsample=subsample,
        random_state=42,
    )


def build_rf_pipeline(n_estimators: int = 200, max_depth: int = 6) -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=42,
        n_jobs=-1,
    )


# ─────────────────────────────────────────────
#  Model Comparison
# ─────────────────────────────────────────────

def compare_models(
    X: pd.DataFrame,
    y: pd.Series,
    min_train: int = 252,
    test_size: int = 63,
) -> pd.DataFrame:
    """Run walk-forward CV for multiple models and return comparison table."""
    validator = WalkForwardValidator(min_train_size=min_train, test_size=test_size)

    models = {
        "Ridge": build_ridge_pipeline(),
        "Lasso": build_lasso_pipeline(),
        "GBT": build_gbt_pipeline(),
        "RandomForest": build_rf_pipeline(),
    }

    rows = []
    for name, model in models.items():
        log.info(f"Evaluating {name}...")
        result = validator.validate(model, X, y)
        rows.append({
            "Model": name,
            "RMSE": result.rmse,
            "MAE": result.mae,
            "Hit Rate": result.hit_rate,
        })

    comparison = pd.DataFrame(rows).set_index("Model").sort_values("RMSE")
    return comparison


def train_ensemble(
    X: pd.DataFrame,
    y: pd.Series,
    models: Optional[Dict] = None,
) -> Tuple[np.ndarray, WalkForwardResult]:
    """
    Train a simple ensemble (average of GBT + Ridge predictions).
    Returns averaged predictions and the GBT walk-forward result.
    """
    validator = WalkForwardValidator()

    gbt = build_gbt_pipeline()
    ridge = build_ridge_pipeline()

    log.info("Running GBT walk-forward validation...")
    gbt_result = validator.validate(gbt, X, y)
    
    log.info("Running Ridge walk-forward validation...")
    ridge_result = validator.validate(ridge, X, y)

    ensemble_preds = (gbt_result.predictions + ridge_result.predictions) / 2
    actual = gbt_result.actuals

    rmse = np.sqrt(mean_squared_error(actual, ensemble_preds))
    hit_rate = np.mean(np.sign(ensemble_preds) == np.sign(actual))
    log.info(f"Ensemble RMSE={rmse:.4f} | Hit={hit_rate:.1%}")

    return ensemble_preds, gbt_result


# ─────────────────────────────────────────────
#  Signal generation
# ─────────────────────────────────────────────

def generate_signals(predictions: pd.Series, threshold: float = 0.002) -> pd.Series:
    """
    Convert continuous predictions into long/flat/short signals.
    
    Returns
    -------
    pd.Series of {1: long, 0: flat, -1: short}
    """
    signals = pd.Series(0, index=predictions.index)
    signals[predictions > threshold] = 1
    signals[predictions < -threshold] = -1
    return signals


if __name__ == "__main__":
    import yfinance as yf
    from src.features import build_features, get_feature_names

    log.basicConfig = logging.basicConfig(level=logging.INFO)

    print("Downloading AAPL data...")
    raw = yf.download("AAPL", start="2018-01-01", auto_adjust=True, progress=False)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    features = build_features(raw)
    feat_cols = get_feature_names(features)
    X = features[feat_cols]
    y = features["target"]

    print(f"\nDataset: {X.shape[0]} rows, {X.shape[1]} features")
    print("\n--- Model Comparison ---")
    comparison = compare_models(X, y)
    print(comparison.to_string())
