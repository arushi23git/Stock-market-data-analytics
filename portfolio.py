"""
portfolio.py
------------
Portfolio construction using Modern Portfolio Theory (Markowitz).

Features:
  - Minimum variance portfolio
  - Maximum Sharpe ratio (tangency portfolio)
  - Efficient frontier generation
  - Equal-weight and market-cap-weight benchmarks
  - Monte Carlo simulation

Usage:
    from src.portfolio import optimize_sharpe, efficient_frontier, backtest_portfolio
"""

import numpy as np
import pandas as pd
import logging
from typing import Optional, Tuple, Dict
from scipy.optimize import minimize
import warnings
warnings.filterwarnings("ignore")

log = logging.getLogger(__name__)

RISK_FREE_RATE = 0.05  # annualized; update to current T-bill rate


# ─────────────────────────────────────────────
#  Core optimizers
# ─────────────────────────────────────────────

def compute_stats(weights: np.ndarray, mu: np.ndarray, cov: np.ndarray) -> Tuple[float, float, float]:
    """Return (annualized_return, annualized_vol, sharpe)."""
    port_return = weights @ mu * 252
    port_vol = np.sqrt(weights @ cov @ weights) * np.sqrt(252)
    sharpe = (port_return - RISK_FREE_RATE) / port_vol
    return port_return, port_vol, sharpe


def optimize_min_variance(mu: np.ndarray, cov: np.ndarray, long_only: bool = True) -> np.ndarray:
    """Minimum variance portfolio weights."""
    n = len(mu)
    constraints = [{"type": "eq", "fun": lambda w: w.sum() - 1}]
    bounds = [(0, 1) if long_only else (-1, 1)] * n

    result = minimize(
        fun=lambda w: w @ cov @ w,
        x0=np.ones(n) / n,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 1000, "ftol": 1e-12},
    )
    return result.x


def optimize_sharpe(
    returns: pd.DataFrame,
    long_only: bool = True,
    max_weight: float = 0.40,
) -> pd.Series:
    """
    Maximum Sharpe Ratio (tangency) portfolio.
    
    Parameters
    ----------
    returns     : DataFrame of daily log returns, one column per asset
    long_only   : enforce non-negative weights
    max_weight  : maximum weight for any single asset
    
    Returns
    -------
    pd.Series of weights indexed by ticker
    """
    mu = returns.mean().values
    cov = returns.cov().values
    n = len(mu)

    def neg_sharpe(w):
        r, vol, s = compute_stats(w, mu, cov)
        return -s

    constraints = [{"type": "eq", "fun": lambda w: w.sum() - 1}]
    bounds = [(0, max_weight) if long_only else (-max_weight, max_weight)] * n

    result = minimize(
        fun=neg_sharpe,
        x0=np.ones(n) / n,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 1000, "ftol": 1e-12},
    )

    weights = pd.Series(result.x, index=returns.columns)
    r, vol, s = compute_stats(result.x, mu, cov)
    log.info(f"Max Sharpe | Return={r:.2%} | Vol={vol:.2%} | Sharpe={s:.2f}")
    return weights


def efficient_frontier(
    returns: pd.DataFrame,
    n_points: int = 50,
    long_only: bool = True,
) -> pd.DataFrame:
    """
    Generate the efficient frontier as a DataFrame of (return, vol, sharpe).
    """
    mu = returns.mean().values
    cov = returns.cov().values
    n = len(mu)

    min_ret = mu.min() * 252
    max_ret = mu.max() * 252
    target_returns = np.linspace(min_ret, max_ret, n_points)

    points = []
    for target in target_returns:
        constraints = [
            {"type": "eq", "fun": lambda w: w.sum() - 1},
            {"type": "eq", "fun": lambda w, t=target: w @ mu * 252 - t},
        ]
        bounds = [(0, 1) if long_only else (-1, 1)] * n

        res = minimize(
            fun=lambda w: w @ cov @ w,
            x0=np.ones(n) / n,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 500, "ftol": 1e-10},
        )

        if res.success:
            r, vol, sharpe = compute_stats(res.x, mu, cov)
            points.append({"return": r, "volatility": vol, "sharpe": sharpe})

    return pd.DataFrame(points)


# ─────────────────────────────────────────────
#  Monte Carlo simulation
# ─────────────────────────────────────────────

def monte_carlo_portfolios(
    returns: pd.DataFrame,
    n_portfolios: int = 5000,
) -> pd.DataFrame:
    """
    Randomly sample portfolios to visualize the attainable set.
    Returns DataFrame with columns: return, volatility, sharpe, weights_*
    """
    mu = returns.mean().values
    cov = returns.cov().values
    n = len(mu)
    tickers = returns.columns.tolist()

    records = []
    for _ in range(n_portfolios):
        w = np.random.dirichlet(np.ones(n))  # random weights summing to 1
        r, vol, s = compute_stats(w, mu, cov)
        row = {"return": r, "volatility": vol, "sharpe": s}
        for i, t in enumerate(tickers):
            row[f"w_{t}"] = w[i]
        records.append(row)

    return pd.DataFrame(records)


# ─────────────────────────────────────────────
#  Portfolio backtest
# ─────────────────────────────────────────────

def backtest_portfolio(
    close_matrix: pd.DataFrame,
    weights: pd.Series,
    rebalance_freq: str = "M",  # 'M' = monthly, 'Q' = quarterly
    transaction_cost: float = 0.001,
) -> pd.Series:
    """
    Backtest a static-weight portfolio with periodic rebalancing.
    
    Returns
    -------
    pd.Series of portfolio cumulative returns (normalized to 1.0)
    """
    tickers = weights.index.tolist()
    prices = close_matrix[tickers].dropna()
    daily_returns = prices.pct_change().dropna()

    rebalance_dates = prices.resample(rebalance_freq).last().index
    
    portfolio_returns = []
    current_weights = weights.values.copy()

    for date, row in daily_returns.iterrows():
        daily_ret = (current_weights * row.values).sum()
        portfolio_returns.append(daily_ret)

        if date in rebalance_dates:
            # Apply transaction costs for rebalancing
            daily_ret -= transaction_cost * np.sum(np.abs(current_weights - weights.values))
            current_weights = weights.values.copy()

    port_series = pd.Series(portfolio_returns, index=daily_returns.index)
    cumulative = (1 + port_series).cumprod()
    return cumulative


def portfolio_metrics(equity_curve: pd.Series) -> Dict:
    """Compute key portfolio performance metrics."""
    daily_ret = equity_curve.pct_change().dropna()
    ann_return = daily_ret.mean() * 252
    ann_vol = daily_ret.std() * np.sqrt(252)
    sharpe = (ann_return - RISK_FREE_RATE) / ann_vol

    # Drawdown
    rolling_max = equity_curve.cummax()
    drawdown = (equity_curve - rolling_max) / rolling_max
    max_drawdown = drawdown.min()

    # Calmar ratio
    calmar = ann_return / abs(max_drawdown) if max_drawdown != 0 else 0

    # Win rate
    win_rate = (daily_ret > 0).mean()

    return {
        "Ann. Return": f"{ann_return:.2%}",
        "Ann. Volatility": f"{ann_vol:.2%}",
        "Sharpe Ratio": f"{sharpe:.2f}",
        "Max Drawdown": f"{max_drawdown:.2%}",
        "Calmar Ratio": f"{calmar:.2f}",
        "Win Rate": f"{win_rate:.2%}",
        "Total Return": f"{(equity_curve.iloc[-1] - 1):.2%}",
    }


if __name__ == "__main__":
    import yfinance as yf

    tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "JPM", "V", "JNJ"]
    print(f"Downloading {tickers}...")
    raw = yf.download(tickers, start="2020-01-01", auto_adjust=True, progress=False)["Close"]
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    returns = np.log(raw / raw.shift(1)).dropna()

    print("\n--- Max Sharpe Portfolio ---")
    weights = optimize_sharpe(returns)
    print(weights.sort_values(ascending=False).to_string())

    print("\n--- Backtest ---")
    equity = backtest_portfolio(raw, weights)
    metrics = portfolio_metrics(equity)
    for k, v in metrics.items():
        print(f"  {k}: {v}")
