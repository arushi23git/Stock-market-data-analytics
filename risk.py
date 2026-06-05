"""
risk.py
-------
Risk analytics: Value at Risk, CVaR, drawdown analysis, stress testing.

Usage:
    from src.risk import var_historical, cvar, full_risk_report
"""

import numpy as np
import pandas as pd
import logging
from typing import Optional, Dict
from scipy import stats

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────
#  Value at Risk
# ─────────────────────────────────────────────

def var_historical(returns: pd.Series, confidence: float = 0.95) -> float:
    """Historical simulation VaR (negative number = loss)."""
    return float(np.percentile(returns, (1 - confidence) * 100))


def var_parametric(returns: pd.Series, confidence: float = 0.95) -> float:
    """Parametric (Gaussian) VaR."""
    mu = returns.mean()
    sigma = returns.std()
    z = stats.norm.ppf(1 - confidence)
    return float(mu + z * sigma)


def var_monte_carlo(
    returns: pd.Series,
    confidence: float = 0.95,
    n_simulations: int = 10_000,
    horizon: int = 1,
) -> float:
    """Monte Carlo VaR over a given horizon (days)."""
    mu = returns.mean()
    sigma = returns.std()
    sim = np.random.normal(mu, sigma, (n_simulations, horizon)).sum(axis=1)
    return float(np.percentile(sim, (1 - confidence) * 100))


def cvar(returns: pd.Series, confidence: float = 0.95) -> float:
    """
    Conditional VaR (Expected Shortfall) — average loss beyond VaR.
    CVaR is a coherent risk measure and preferred over VaR by regulators.
    """
    v = var_historical(returns, confidence)
    tail_losses = returns[returns <= v]
    return float(tail_losses.mean()) if len(tail_losses) > 0 else v


# ─────────────────────────────────────────────
#  Drawdown Analysis
# ─────────────────────────────────────────────

def drawdown_series(equity: pd.Series) -> pd.Series:
    """Return drawdown series (0 to -1)."""
    rolling_max = equity.cummax()
    return (equity - rolling_max) / rolling_max


def max_drawdown(equity: pd.Series) -> float:
    return float(drawdown_series(equity).min())


def drawdown_periods(equity: pd.Series) -> pd.DataFrame:
    """
    Identify drawdown periods with start, trough, end, and depth.
    
    Returns
    -------
    DataFrame sorted by depth (worst drawdowns first)
    """
    dd = drawdown_series(equity)
    periods = []
    in_drawdown = False
    start, trough_date, trough_val = None, None, 0.0

    for date, val in dd.items():
        if not in_drawdown and val < 0:
            in_drawdown = True
            start = date
            trough_date = date
            trough_val = val
        elif in_drawdown:
            if val < trough_val:
                trough_val = val
                trough_date = date
            elif val == 0:
                periods.append({
                    "start": start,
                    "trough": trough_date,
                    "end": date,
                    "depth": trough_val,
                    "duration_days": (date - start).days,
                    "recovery_days": (date - trough_date).days,
                })
                in_drawdown = False

    if in_drawdown:  # drawdown ongoing at end of series
        periods.append({
            "start": start,
            "trough": trough_date,
            "end": None,
            "depth": trough_val,
            "duration_days": (dd.index[-1] - start).days,
            "recovery_days": None,
        })

    return pd.DataFrame(periods).sort_values("depth")


# ─────────────────────────────────────────────
#  Stress Testing
# ─────────────────────────────────────────────

SCENARIOS = {
    "2008 Financial Crisis": {"period": ("2008-09-01", "2009-03-31"), "label": "GFC"},
    "COVID-19 Crash": {"period": ("2020-02-19", "2020-03-23"), "label": "COVID"},
    "2022 Rate Hike Bear": {"period": ("2022-01-03", "2022-10-12"), "label": "2022 Bear"},
    "Dot-com Bust": {"period": ("2000-03-10", "2002-10-09"), "label": "Dot-com"},
}


def stress_test(equity: pd.Series, scenarios: Optional[Dict] = None) -> pd.DataFrame:
    """
    Measure portfolio return over historical stress periods.
    
    Parameters
    ----------
    equity : pd.Series – cumulative equity curve
    
    Returns
    -------
    DataFrame with max drawdown and total return for each scenario
    """
    scenarios = scenarios or SCENARIOS
    rows = []
    for name, spec in scenarios.items():
        start, end = spec["period"]
        mask = (equity.index >= start) & (equity.index <= end)
        slice_ = equity[mask]
        if len(slice_) < 2:
            continue
        period_return = slice_.iloc[-1] / slice_.iloc[0] - 1
        rows.append({
            "Scenario": name,
            "Start": start,
            "End": end,
            "Total Return": f"{period_return:.2%}",
            "Max DD": f"{max_drawdown(slice_):.2%}",
        })
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────
#  Beta & Correlation
# ─────────────────────────────────────────────

def compute_beta(asset_returns: pd.Series, market_returns: pd.Series) -> float:
    """Market beta (sensitivity to benchmark)."""
    cov = np.cov(asset_returns, market_returns)
    return float(cov[0, 1] / cov[1, 1])


def rolling_beta(asset_returns: pd.Series, market_returns: pd.Series, window: int = 60) -> pd.Series:
    """Rolling window beta."""
    combined = pd.DataFrame({"asset": asset_returns, "market": market_returns}).dropna()
    betas = []
    for i in range(window, len(combined)):
        chunk = combined.iloc[i - window:i]
        cov = np.cov(chunk["asset"], chunk["market"])
        betas.append(cov[0, 1] / cov[1, 1])
    return pd.Series(betas, index=combined.index[window:])


# ─────────────────────────────────────────────
#  Full risk report
# ─────────────────────────────────────────────

def full_risk_report(returns: pd.Series, equity: pd.Series) -> Dict:
    """
    Generate a complete risk report for a return series.
    
    Parameters
    ----------
    returns : daily return series
    equity  : cumulative equity curve
    
    Returns
    -------
    dict of labelled risk metrics
    """
    return {
        "VaR 95% (Historical)": f"{var_historical(returns, 0.95):.3%}",
        "VaR 99% (Historical)": f"{var_historical(returns, 0.99):.3%}",
        "VaR 95% (Parametric)": f"{var_parametric(returns, 0.95):.3%}",
        "CVaR 95%": f"{cvar(returns, 0.95):.3%}",
        "CVaR 99%": f"{cvar(returns, 0.99):.3%}",
        "Max Drawdown": f"{max_drawdown(equity):.3%}",
        "Daily Vol (Ann.)": f"{returns.std() * np.sqrt(252):.3%}",
        "Skewness": f"{float(stats.skew(returns)):.3f}",
        "Excess Kurtosis": f"{float(stats.kurtosis(returns)):.3f}",
        "Tail Ratio (95/5)": f"{abs(np.percentile(returns, 95) / np.percentile(returns, 5)):.2f}",
    }


if __name__ == "__main__":
    import yfinance as yf

    print("Downloading SPY...")
    raw = yf.download("SPY", start="2018-01-01", auto_adjust=True, progress=False)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    returns = raw["Close"].pct_change().dropna()
    equity = (1 + returns).cumprod()

    print("\n=== Risk Report ===")
    report = full_risk_report(returns, equity)
    for k, v in report.items():
        print(f"  {k}: {v}")

    print("\n=== Drawdown Periods ===")
    dd_periods = drawdown_periods(equity)
    print(dd_periods.head(5).to_string(index=False))

    print("\n=== Stress Tests ===")
    stress = stress_test(equity)
    print(stress.to_string(index=False))
