"""
test_features.py
----------------
Unit tests for the feature engineering and risk modules.

Run with:
    pytest tests/ -v
"""

import pytest
import numpy as np
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.features import (
    sma, ema, rsi, macd, bollinger_bands, atr,
    on_balance_volume, build_features, get_feature_names,
)
from src.risk import (
    var_historical, cvar, drawdown_series, max_drawdown,
    var_parametric, full_risk_report,
)


# ─────────────────────────────────────────────
#  Fixtures
# ─────────────────────────────────────────────

@pytest.fixture
def sample_ohlcv():
    """Synthetic OHLCV data with 500 daily rows."""
    np.random.seed(42)
    n = 500
    dates = pd.date_range("2020-01-01", periods=n, freq="B")
    close = 100 * np.exp(np.cumsum(np.random.normal(0.0003, 0.015, n)))
    high = close * (1 + np.abs(np.random.normal(0, 0.005, n)))
    low = close * (1 - np.abs(np.random.normal(0, 0.005, n)))
    open_ = close * (1 + np.random.normal(0, 0.003, n))
    volume = np.random.randint(1_000_000, 5_000_000, n).astype(float)
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=dates,
    )


@pytest.fixture
def sample_returns(sample_ohlcv):
    return sample_ohlcv["Close"].pct_change().dropna()


@pytest.fixture
def equity_curve(sample_returns):
    return (1 + sample_returns).cumprod()


# ─────────────────────────────────────────────
#  Feature tests
# ─────────────────────────────────────────────

class TestTrendIndicators:

    def test_sma_length(self, sample_ohlcv):
        result = sma(sample_ohlcv["Close"], 20)
        assert len(result) == len(sample_ohlcv)

    def test_sma_first_valid(self, sample_ohlcv):
        result = sma(sample_ohlcv["Close"], 20)
        assert np.isnan(result.iloc[18])
        assert not np.isnan(result.iloc[19])

    def test_sma_correctness(self):
        s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        result = sma(s, 3)
        assert result.iloc[2] == pytest.approx(2.0)
        assert result.iloc[4] == pytest.approx(4.0)

    def test_ema_decay(self, sample_ohlcv):
        result = ema(sample_ohlcv["Close"], 10)
        assert len(result) == len(sample_ohlcv)
        assert not result.dropna().empty

    def test_macd_components(self, sample_ohlcv):
        line, signal, hist = macd(sample_ohlcv["Close"])
        assert len(line) == len(sample_ohlcv)
        diff = (line - signal - hist).dropna()
        assert diff.abs().max() < 1e-10


class TestMomentumIndicators:

    def test_rsi_range(self, sample_ohlcv):
        result = rsi(sample_ohlcv["Close"])
        valid = result.dropna()
        assert (valid >= 0).all() and (valid <= 100).all()

    def test_rsi_default_window(self, sample_ohlcv):
        result = rsi(sample_ohlcv["Close"], 14)
        assert result.isna().sum() == 14


class TestVolatilityIndicators:

    def test_bollinger_bands_ordering(self, sample_ohlcv):
        upper, mid, lower, bw, pct_b = bollinger_bands(sample_ohlcv["Close"])
        valid = pd.concat([upper, mid, lower], axis=1).dropna()
        assert (valid.iloc[:, 0] >= valid.iloc[:, 1]).all()
        assert (valid.iloc[:, 1] >= valid.iloc[:, 2]).all()

    def test_atr_positive(self, sample_ohlcv):
        result = atr(sample_ohlcv["High"], sample_ohlcv["Low"], sample_ohlcv["Close"])
        assert (result.dropna() >= 0).all()


class TestVolumeIndicators:

    def test_obv_cumulative(self, sample_ohlcv):
        result = on_balance_volume(sample_ohlcv["Close"], sample_ohlcv["Volume"])
        # OBV changes each row by ±volume; should be monotone between sign changes
        assert len(result) == len(sample_ohlcv)
        assert result.iloc[0] != result.iloc[-1]  # should have changed


class TestBuildFeatures:

    def test_output_shape(self, sample_ohlcv):
        features = build_features(sample_ohlcv)
        assert len(features.columns) > 30
        assert "target" in features.columns
        assert len(features) < len(sample_ohlcv)  # NaN rows dropped

    def test_no_inf(self, sample_ohlcv):
        features = build_features(sample_ohlcv)
        assert not np.isinf(features).any().any()

    def test_no_nan(self, sample_ohlcv):
        features = build_features(sample_ohlcv)
        assert not features.isnull().any().any()

    def test_feature_names_excludes_target(self, sample_ohlcv):
        features = build_features(sample_ohlcv)
        names = get_feature_names(features)
        assert "target" not in names
        assert len(names) == len(features.columns) - 1


# ─────────────────────────────────────────────
#  Risk tests
# ─────────────────────────────────────────────

class TestVaR:

    def test_var_historical_ordering(self, sample_returns):
        var95 = var_historical(sample_returns, 0.95)
        var99 = var_historical(sample_returns, 0.99)
        assert var99 <= var95  # higher confidence = larger loss

    def test_var_negative(self, sample_returns):
        # VaR for a typical stock should be negative (a loss)
        var95 = var_historical(sample_returns, 0.95)
        assert var95 < 0

    def test_cvar_worse_than_var(self, sample_returns):
        v = var_historical(sample_returns, 0.95)
        cv = cvar(sample_returns, 0.95)
        assert cv <= v  # CVaR is average of tail beyond VaR

    def test_parametric_var_type(self, sample_returns):
        result = var_parametric(sample_returns, 0.95)
        assert isinstance(result, float)


class TestDrawdown:

    def test_drawdown_non_positive(self, equity_curve):
        dd = drawdown_series(equity_curve)
        assert (dd <= 0).all()

    def test_max_drawdown_negative(self, equity_curve):
        assert max_drawdown(equity_curve) < 0

    def test_no_drawdown_flat(self):
        flat = pd.Series([1.0, 1.0, 1.0, 1.0])
        assert drawdown_series(flat).max() == 0.0

    def test_no_drawdown_rising(self):
        rising = pd.Series([1.0, 1.1, 1.2, 1.3])
        assert drawdown_series(rising).max() == pytest.approx(0.0)


class TestFullRiskReport:

    def test_returns_dict(self, sample_returns, equity_curve):
        report = full_risk_report(sample_returns, equity_curve)
        assert isinstance(report, dict)
        assert len(report) >= 8

    def test_keys_present(self, sample_returns, equity_curve):
        report = full_risk_report(sample_returns, equity_curve)
        assert "VaR 95% (Historical)" in report
        assert "CVaR 95%" in report
        assert "Max Drawdown" in report
