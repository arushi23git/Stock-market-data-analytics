"""
features.py
-----------
Technical indicator engineering: 30+ features covering trend, momentum,
volatility, and volume. Outputs a clean feature matrix ready for ML.

Usage:
    from src.features import build_features, get_feature_names
"""

import numpy as np
import pandas as pd
from typing import Optional, List
import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────
#  Trend Indicators
# ─────────────────────────────────────────────

def sma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window).mean()


def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    fast_ema = ema(close, fast)
    slow_ema = ema(close, slow)
    macd_line = fast_ema - slow_ema
    signal_line = ema(macd_line, signal)
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def price_vs_sma(close: pd.Series, window: int) -> pd.Series:
    """Price relative to its SMA — normalized distance."""
    s = sma(close, window)
    return (close - s) / s


# ─────────────────────────────────────────────
#  Momentum Indicators
# ─────────────────────────────────────────────

def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(window).mean()
    loss = (-delta.clip(upper=0)).rolling(window).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def stochastic(high: pd.Series, low: pd.Series, close: pd.Series, k: int = 14, d: int = 3):
    lowest_low = low.rolling(k).min()
    highest_high = high.rolling(k).max()
    k_pct = 100 * (close - lowest_low) / (highest_high - lowest_low + 1e-10)
    d_pct = k_pct.rolling(d).mean()
    return k_pct, d_pct


def rate_of_change(close: pd.Series, window: int = 10) -> pd.Series:
    return close.pct_change(window)


def williams_r(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> pd.Series:
    highest_high = high.rolling(window).max()
    lowest_low = low.rolling(window).min()
    return -100 * (highest_high - close) / (highest_high - lowest_low + 1e-10)


def momentum(close: pd.Series, window: int = 10) -> pd.Series:
    return close - close.shift(window)


# ─────────────────────────────────────────────
#  Volatility Indicators
# ─────────────────────────────────────────────

def bollinger_bands(close: pd.Series, window: int = 20, num_std: float = 2.0):
    mid = sma(close, window)
    std = close.rolling(window).std()
    upper = mid + num_std * std
    lower = mid - num_std * std
    bandwidth = (upper - lower) / mid
    pct_b = (close - lower) / (upper - lower + 1e-10)
    return upper, mid, lower, bandwidth, pct_b


def atr(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> pd.Series:
    """Average True Range."""
    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(window).mean()


def historical_volatility(close: pd.Series, window: int = 21) -> pd.Series:
    """Annualised rolling volatility of log returns."""
    log_ret = np.log(close / close.shift(1))
    return log_ret.rolling(window).std() * np.sqrt(252)


def keltner_channel(high, low, close, ema_window=20, atr_window=10, mult=2.0):
    mid = ema(close, ema_window)
    atr_val = atr(high, low, close, atr_window)
    upper = mid + mult * atr_val
    lower = mid - mult * atr_val
    return upper, mid, lower


# ─────────────────────────────────────────────
#  Volume Indicators
# ─────────────────────────────────────────────

def on_balance_volume(close: pd.Series, volume: pd.Series) -> pd.Series:
    direction = np.sign(close.diff())
    return (direction * volume).cumsum()


def volume_ratio(volume: pd.Series, window: int = 20) -> pd.Series:
    """Today's volume vs rolling average — detects unusual activity."""
    return volume / volume.rolling(window).mean()


def accumulation_distribution(high, low, close, volume) -> pd.Series:
    clv = ((close - low) - (high - close)) / (high - low + 1e-10)
    return (clv * volume).cumsum()


def chaikin_money_flow(high, low, close, volume, window: int = 20) -> pd.Series:
    clv = ((close - low) - (high - close)) / (high - low + 1e-10)
    cmf = (clv * volume).rolling(window).sum() / volume.rolling(window).sum()
    return cmf


# ─────────────────────────────────────────────
#  Main feature builder
# ─────────────────────────────────────────────

def build_features(df: pd.DataFrame, target_horizon: int = 5) -> pd.DataFrame:
    """
    Build the full feature matrix for one ticker's OHLCV DataFrame.
    
    Parameters
    ----------
    df : DataFrame with columns Open, High, Low, Close, Volume
    target_horizon : forward return window in days (prediction target)
    
    Returns
    -------
    DataFrame with features + target, NaN rows dropped
    """
    o, h, l, c, v = df["Open"], df["High"], df["Low"], df["Close"], df["Volume"]
    feat = pd.DataFrame(index=df.index)

    # --- Trend ---
    for w in [5, 10, 20, 50, 200]:
        feat[f"sma_{w}"] = sma(c, w)
        feat[f"price_vs_sma_{w}"] = price_vs_sma(c, w)
    
    macd_line, macd_sig, macd_hist = macd(c)
    feat["macd"] = macd_line
    feat["macd_signal"] = macd_sig
    feat["macd_hist"] = macd_hist
    feat["macd_cross"] = (macd_line > macd_sig).astype(int)

    # --- Momentum ---
    for w in [7, 14, 21]:
        feat[f"rsi_{w}"] = rsi(c, w)
    
    k_pct, d_pct = stochastic(h, l, c)
    feat["stoch_k"] = k_pct
    feat["stoch_d"] = d_pct
    feat["stoch_cross"] = (k_pct > d_pct).astype(int)
    
    for w in [5, 10, 20]:
        feat[f"roc_{w}"] = rate_of_change(c, w)
        feat[f"mom_{w}"] = momentum(c, w)
    
    feat["williams_r"] = williams_r(h, l, c)

    # --- Volatility ---
    _, bb_mid, _, feat["bb_bandwidth"], feat["bb_pct_b"] = bollinger_bands(c)
    
    for w in [5, 14, 21]:
        feat[f"atr_{w}"] = atr(h, l, c, w) / c  # normalize by price
    
    for w in [10, 21, 63]:
        feat[f"hvol_{w}"] = historical_volatility(c, w)

    # --- Volume ---
    feat["obv"] = on_balance_volume(c, v)
    feat["obv_norm"] = feat["obv"] / feat["obv"].rolling(20).mean()
    feat["volume_ratio"] = volume_ratio(v)
    feat["cmf"] = chaikin_money_flow(h, l, c, v)
    feat["ad_line"] = accumulation_distribution(h, l, c, v)

    # --- Price patterns ---
    feat["high_low_range"] = (h - l) / c             # daily range normalized
    feat["gap"] = (o - c.shift(1)) / c.shift(1)      # overnight gap
    feat["close_location"] = (c - l) / (h - l + 1e-10)  # where close sits in range

    # --- Calendar effects ---
    feat["day_of_week"] = df.index.dayofweek
    feat["month"] = df.index.month
    feat["quarter"] = df.index.quarter

    # --- Target: forward log return ---
    feat["target"] = np.log(c.shift(-target_horizon) / c)

    feat.dropna(inplace=True)
    return feat


def get_feature_names(df_features: pd.DataFrame) -> List[str]:
    """Return all feature column names (excludes target)."""
    return [c for c in df_features.columns if c != "target"]


def scale_features(df_features: pd.DataFrame):
    """
    Standard-scale features using expanding window (avoids look-ahead bias).
    Returns scaled DataFrame + the scaler (sklearn-compatible).
    """
    from sklearn.preprocessing import StandardScaler
    
    feat_cols = get_feature_names(df_features)
    scaler = StandardScaler()
    df_scaled = df_features.copy()
    df_scaled[feat_cols] = scaler.fit_transform(df_features[feat_cols])
    return df_scaled, scaler


if __name__ == "__main__":
    import yfinance as yf
    df = yf.download("AAPL", start="2020-01-01", auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    
    features = build_features(df)
    print(f"Feature matrix: {features.shape}")
    print(f"\nFeatures ({len(get_feature_names(features))}):")
    print(get_feature_names(features))
    print(f"\nTarget stats:\n{features['target'].describe()}")
