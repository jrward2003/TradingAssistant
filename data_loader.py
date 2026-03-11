"""
Wilson data_loader.py
---------------------
Loads OHLCV from the SAME place Geoffrey uses:
  <ROOT>/ExportData/<SYMBOL>/<TF>/*.csv

Then computes the feature set expected by app.py/backtester.py:
Returns, Range, Vol_Volume, RSI, Momentum, Volatility, Volume_SMA20,
ADX, EMA50, EMA200, MACD, MACD_Signal

This replaces the yfinance loader so Wilson is purely local.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


# ── Technical indicator helpers ────────────────────────────────────────────────

def _rsi(prices: pd.Series, period: int = 14) -> pd.Series:
    delta = prices.diff()
    gain  = delta.clip(lower=0)
    loss  = (-delta).clip(lower=0)
    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def _adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    tr = pd.concat(
        [high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()],
        axis=1,
    ).max(axis=1)

    up_move  = high.diff()
    dn_move  = -low.diff()
    plus_dm  = up_move.where((up_move > dn_move) & (up_move > 0), 0.0)
    minus_dm = dn_move.where((dn_move > up_move) & (dn_move > 0), 0.0)

    alpha   = 1.0 / period
    atr     = tr.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    plus_di = 100 * plus_dm.ewm(alpha=alpha, adjust=False, min_periods=period).mean() / atr
    minus_di= 100 * minus_dm.ewm(alpha=alpha, adjust=False, min_periods=period).mean() / atr

    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=alpha, adjust=False, min_periods=period).mean()

def _macd(prices: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    ema_fast  = prices.ewm(span=fast, adjust=False).mean()
    ema_slow  = prices.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    sig_line  = macd_line.ewm(span=signal, adjust=False).mean()
    return macd_line, sig_line

def _add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    out["Returns"] = out["Close"].pct_change()
    out["Range"]   = (out["High"] - out["Low"]) / out["Close"]

    out["Vol_Volume"] = out["Volume"].rolling(20).std()

    out["RSI"]        = _rsi(out["Close"])
    out["Momentum"]   = out["Close"].pct_change(10) * 100
    out["Volatility"] = out["Returns"].rolling(20).std() * np.sqrt(6.5) * 100
    out["Volume_SMA20"]= out["Volume"].rolling(20).mean()
    out["ADX"]        = _adx(out["High"], out["Low"], out["Close"])
    out["EMA50"]      = out["Close"].ewm(span=50, adjust=False).mean()
    out["EMA200"]     = out["Close"].ewm(span=200, adjust=False).mean()
    out["MACD"], out["MACD_Signal"] = _macd(out["Close"])

    out = out.replace([np.inf, -np.inf], np.nan).dropna()
    return out


# ── Geoffrey-style local loader ───────────────────────────────────────────────

def _find_export_csv(root: Path, symbol: str, tf: str) -> Path:
    folder = root / "ExportData" / symbol / tf
    if not folder.exists():
        raise FileNotFoundError(f"Export folder not found: {folder}")

    # Prefer HISTORICAL export first
    tf_min = tf.rstrip("m")   # "5m" → "5", "15m" → "15"
    cands = [
        folder / f"{symbol}_{tf_min}_Minute_export_patterns.csv",  # NQ_5_Minute_export_patterns.csv
        folder / f"{symbol}_{tf}.csv",
        folder / f"{symbol}_{tf}_historical.csv",
        folder / f"{symbol}_{tf}_export.csv",
        folder / f"{symbol}_{tf}_export_patterns.csv",
        folder / f"{symbol}_1_minute_processed.csv",
        folder / f"{symbol}_1_Minute_processed.csv",
        folder / f"{symbol}_1_Minute_export_patterns.csv",
        # Realtime stream is LAST
        folder / "ohlcv.csv",
    ]

    for p in cands:
        if p.exists():
            return p

    # Fallback: most-recently-modified CSV, but never Jarvis output files
    _EXCLUDE = {"jarvis_trades.csv", "jarvis_live_signal.csv"}
    csvs = sorted(
        [p for p in folder.glob("*.csv") if p.name not in _EXCLUDE],
        key=lambda p: p.stat().st_mtime, reverse=True,
    )
    if not csvs:
        raise FileNotFoundError(f"No CSV files found in: {folder}")
    return csvs[0]

def load_data(root: str, symbol: str, tf: str) -> pd.DataFrame:
    """
    Returns a feature-enriched OHLCV dataframe indexed by timestamp.
    """
    rootp  = Path(root)
    symbol = symbol.upper()

    path = _find_export_csv(rootp, symbol, tf)
    df = pd.read_csv(path)

    # Find timestamp column
    time_col = None
    for c in ["Time", "Timestamp", "Datetime", "Date"]:
        if c in df.columns:
            time_col = c
            break
    if time_col is None:
        raise RuntimeError(f"No time column found in {path.name}. Expected Time/Timestamp/Datetime/Date.")

    t = pd.to_datetime(df[time_col], errors="coerce")
    if t.isna().all():
        raise RuntimeError(f"Could not parse timestamps from column '{time_col}' in {path.name}.")

    # Ensure OHLCV exist
    need = ["Open", "High", "Low", "Close", "Volume"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise RuntimeError(f"Missing columns in {path.name}: {missing}")

    out = df[need].copy()
    out.index = t
    out = out.sort_index()
    out = out[~out.index.duplicated(keep="last")]

    # Merge realtime ohlcv.csv if present and not already the file we loaded
    rt_path = rootp / "ExportData" / symbol / tf / "ohlcv.csv"
    if rt_path.exists() and rt_path != path:
        try:
            rt = pd.read_csv(rt_path)
            rt.columns = [c.strip() for c in rt.columns]
            if "Time" in rt.columns:
                rt["Time"] = pd.to_datetime(rt["Time"], errors="coerce")
                rt = rt.dropna(subset=["Time"]).set_index("Time").sort_index()
                for c in need:
                    if c in rt.columns:
                        rt[c] = pd.to_numeric(rt[c], errors="coerce")
                rt = rt[[c for c in need if c in rt.columns]]
                out = pd.concat([out, rt])
                out = out.sort_index()
                out = out[~out.index.duplicated(keep="last")]
        except Exception:
            pass  # if rt fails to load, continue with hist only

    return _add_features(out)
