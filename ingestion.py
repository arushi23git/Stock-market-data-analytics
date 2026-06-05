"""
ingestion.py
------------
Multi-ticker data pipeline with caching and validation.

Usage:
    python src/ingestion.py
    
    Or import:
    from src.ingestion import fetch_universe, load_macro
"""

import os
import json
import time
import logging
import requests
import yfinance as yf
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from typing import List, Dict, Optional

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

RAW_DIR = Path(__file__).parent.parent / "data" / "raw"
PROCESSED_DIR = Path(__file__).parent.parent / "data" / "processed"

# --- S&P 500 sample universe ---
DEFAULT_TICKERS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA",
    "META", "TSLA", "BRK-B", "JPM", "V",
    "JNJ", "WMT", "XOM", "UNH", "MA",
]

# Macro / benchmark
MACRO_TICKERS = {
    "SPY": "S&P 500 ETF",
    "QQQ": "Nasdaq ETF",
    "TLT": "20yr Treasury ETF",
    "GLD": "Gold ETF",
    "^VIX": "CBOE Volatility Index",
}


def ensure_dirs():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def fetch_ticker(
    ticker: str,
    start: str = "2018-01-01",
    end: Optional[str] = None,
    cache: bool = True,
) -> pd.DataFrame:
    """Fetch OHLCV data for a single ticker with disk caching."""
    end = end or datetime.today().strftime("%Y-%m-%d")
    cache_path = RAW_DIR / f"{ticker.replace('^','_')}.parquet"

    if cache and cache_path.exists():
        df = pd.read_parquet(cache_path)
        if df.index[-1].strftime("%Y-%m-%d") >= (datetime.today() - timedelta(days=1)).strftime("%Y-%m-%d"):
            log.info(f"Cache hit: {ticker}")
            return df

    log.info(f"Fetching {ticker} from {start} to {end}...")
    raw = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)

    if raw.empty:
        log.warning(f"No data returned for {ticker}")
        return pd.DataFrame()

    # Flatten multi-level columns if present
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    df = raw[["Open", "High", "Low", "Close", "Volume"]].copy()
    df.index = pd.to_datetime(df.index)
    df.dropna(inplace=True)

    if cache:
        df.to_parquet(cache_path)
    
    return df


def fetch_universe(
    tickers: List[str] = DEFAULT_TICKERS,
    start: str = "2018-01-01",
    end: Optional[str] = None,
    cache: bool = True,
) -> Dict[str, pd.DataFrame]:
    """Fetch a universe of tickers, return dict of DataFrames."""
    ensure_dirs()
    universe = {}
    for ticker in tickers:
        try:
            df = fetch_ticker(ticker, start=start, end=end, cache=cache)
            if not df.empty:
                universe[ticker] = df
            time.sleep(0.1)  # polite rate limiting
        except Exception as e:
            log.error(f"Failed {ticker}: {e}")
    log.info(f"Fetched {len(universe)}/{len(tickers)} tickers successfully.")
    return universe


def load_macro(start: str = "2018-01-01", end: Optional[str] = None) -> pd.DataFrame:
    """Load macro/benchmark data and return aligned DataFrame of close prices."""
    ensure_dirs()
    frames = {}
    for ticker, name in MACRO_TICKERS.items():
        df = fetch_ticker(ticker, start=start, end=end)
        if not df.empty:
            frames[name] = df["Close"]
    
    if not frames:
        return pd.DataFrame()
    
    macro = pd.DataFrame(frames)
    macro = macro.ffill().dropna()
    path = PROCESSED_DIR / "macro.parquet"
    macro.to_parquet(path)
    log.info(f"Saved macro data → {path}")
    return macro


def build_close_matrix(universe: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Build aligned close price matrix from universe dict."""
    closes = {ticker: df["Close"] for ticker, df in universe.items()}
    matrix = pd.DataFrame(closes)
    matrix = matrix.ffill().dropna()
    path = PROCESSED_DIR / "close_matrix.parquet"
    matrix.to_parquet(path)
    log.info(f"Saved close matrix → {path} | shape={matrix.shape}")
    return matrix


def compute_returns(close_matrix: pd.DataFrame) -> pd.DataFrame:
    """Compute daily log returns."""
    returns = np.log(close_matrix / close_matrix.shift(1)).dropna()
    path = PROCESSED_DIR / "returns.parquet"
    returns.to_parquet(path)
    return returns


def validate_data(df: pd.DataFrame, name: str = "") -> bool:
    """Run basic data quality checks."""
    issues = []
    pct_missing = df.isnull().mean().max()
    if pct_missing > 0.05:
        issues.append(f"High missing data: {pct_missing:.1%}")
    
    for col in df.select_dtypes(include="number").columns:
        if (df[col] < 0).any() and col in ("Close", "Open", "High", "Low"):
            issues.append(f"Negative prices in {col}")
    
    if len(df) < 252:
        issues.append(f"Less than 1 year of data ({len(df)} rows)")
    
    if issues:
        log.warning(f"[{name}] Data quality issues: {'; '.join(issues)}")
        return False
    
    log.info(f"[{name}] Data validation passed ✓")
    return True


if __name__ == "__main__":
    log.info("=== Starting data ingestion pipeline ===")
    
    universe = fetch_universe(DEFAULT_TICKERS)
    macro = load_macro()
    close_matrix = build_close_matrix(universe)
    returns = compute_returns(close_matrix)
    
    for ticker, df in universe.items():
        validate_data(df, ticker)
    
    log.info(f"Pipeline complete. Tickers: {list(universe.keys())}")
    log.info(f"Date range: {close_matrix.index[0].date()} → {close_matrix.index[-1].date()}")
    log.info(f"Returns matrix shape: {returns.shape}")
