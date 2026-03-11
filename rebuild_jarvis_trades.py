from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

from backtester import run_backtest, RegimeDetector

EXPORT_ROOT = Path(r"C:\Users\Jason\Desktop\TradingBot\ExportData")
OHLCV_FILE  = "ohlcv.csv"
TRADES_FILE = "jarvis_trades.csv"

MAX_STATES      = 8
MIN_ROWS_TO_FIT = 1500
LOOKBACK_DAYS   = 30


def _parse_args():
    parser = argparse.ArgumentParser(description="Rebuild Jarvis historical trades CSV")
    parser.add_argument("--symbol", default="NQ",  help="Instrument symbol, e.g. NQ, ES (default: NQ)")
    parser.add_argument("--tf",     default="5m",  help="Bar timeframe, e.g. 5m, 15m (default: 5m)")
    return parser.parse_args()


def folder(symbol: str, tf: str) -> Path:
    return EXPORT_ROOT / symbol / tf

def hist_path(symbol: str, tf: str) -> Path:
    tf_minutes = int(tf.rstrip("m"))
    suffix = f"_{tf_minutes}_Minute_export_patterns.csv"
    return folder(symbol, tf) / f"{symbol}{suffix}"

def ohlcv_path(symbol: str, tf: str) -> Path:
    return folder(symbol, tf) / OHLCV_FILE

def trades_path(symbol: str, tf: str) -> Path:
    return folder(symbol, tf) / TRADES_FILE


def _read_ohlcv_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if df.empty: return df
    df.columns = [c.strip() for c in df.columns]
    df["Time"] = pd.to_datetime(df["Time"])
    df = df.set_index("Time").sort_index()
    for c in ["Open","High","Low","Close","Volume"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

def _read_historical_export(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if df.empty: return df
    df.columns = [c.strip() for c in df.columns]
    time_candidates = ["Time","time","Timestamp","timestamp","Date","date","DateTime","datetime"]
    time_col = next((c for c in time_candidates if c in df.columns), df.columns[0])
    df[time_col] = pd.to_datetime(df[time_col], errors="coerce")
    df = df.dropna(subset=[time_col]).set_index(time_col).sort_index()
    ren = {}
    for c in df.columns:
        lc = c.lower()
        if lc == "open": ren[c] = "Open"
        elif lc == "high": ren[c] = "High"
        elif lc == "low": ren[c] = "Low"
        elif lc == "close": ren[c] = "Close"
        elif lc in ("volume","vol"): ren[c] = "Volume"
    df = df.rename(columns=ren)
    for c in ["Open","High","Low","Close","Volume"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

def _merge(hist: pd.DataFrame, rt: pd.DataFrame) -> pd.DataFrame:
    if hist is None or hist.empty: return rt.copy()
    if rt is None or rt.empty: return hist.copy()
    needed = [c for c in ["Open","High","Low","Close","Volume"] if c in rt.columns]
    combined = pd.concat([hist, rt[needed]])
    combined = combined.sort_index()
    combined = combined[~combined.index.duplicated(keep="last")]
    return combined

def _ensure_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in ["High","Low","Close","Volume"]:
        if c not in out.columns:
            raise ValueError(f"Missing column: {c}")
    out["Returns"]    = out["Close"].pct_change()
    out["Range"]      = (out["High"] - out["Low"]) / out["Close"].replace(0, pd.NA)
    out["Vol_Volume"] = out["Volume"].rolling(20).std()
    out = out.replace([pd.NA, pd.NaT, float("inf"), float("-inf")], pd.NA)
    out = out.dropna(subset=["Returns","Range","Vol_Volume","High","Low","Close","Volume"])
    return out

def _compute_atr(data: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = data["High"], data["Low"], data["Close"]
    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low  - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(span=period, adjust=False, min_periods=period).mean()


def _normalize_trades(trades_df: pd.DataFrame, data: pd.DataFrame, tf: str, fixed_qty: int = 1) -> pd.DataFrame:
    tf_minutes = int(tf.rstrip("m"))
    floor_str  = f"{tf_minutes}min"

    t = trades_df.copy()
    if t.empty:
        return pd.DataFrame(columns=["EntryTime","ExitTime","Side",
                                     "EntryPrice","ExitPrice","PnL",
                                     "StopLoss","ProfitTarget","Qty"])
    t["EntryTime"]  = pd.to_datetime(t["entry_time"]).dt.floor(floor_str)
    t["ExitTime"]   = pd.to_datetime(t["exit_time"], errors="coerce").dt.floor(floor_str)
    t["Side"]       = t["direction"].astype(str).str.strip()
    t["EntryPrice"] = pd.to_numeric(t["entry_price"], errors="coerce").round(2)
    t["ExitPrice"]  = pd.to_numeric(t["exit_price"],  errors="coerce").round(2)
    t["PnL"]        = t.apply(
        lambda r: round(r["ExitPrice"] - r["EntryPrice"], 2) if r["Side"] == "Long"
                  else round(r["EntryPrice"] - r["ExitPrice"], 2),
        axis=1,
    )
    t["Qty"]        = int(fixed_qty)

    atr = _compute_atr(data)
    stops, targets = [], []
    for _, row in t.iterrows():
        ep = row["EntryPrice"]
        try:
            atr_val = float(atr.asof(row["EntryTime"]))
        except Exception:
            atr_val = float("nan")
        if row["Side"] == "Long":
            stops.append(round(ep - 2.0 * atr_val, 2) if pd.notna(atr_val) else float("nan"))
            targets.append(round(ep + 4.0 * atr_val, 2) if pd.notna(atr_val) else float("nan"))
        else:
            stops.append(round(ep + 2.0 * atr_val, 2) if pd.notna(atr_val) else float("nan"))
            targets.append(round(ep - 4.0 * atr_val, 2) if pd.notna(atr_val) else float("nan"))
    t["StopLoss"]     = stops
    t["ProfitTarget"] = targets

    out = t[["EntryTime","ExitTime","Side","EntryPrice","ExitPrice","PnL",
             "StopLoss","ProfitTarget","Qty"]]
    return out.sort_values("EntryTime")


def main():
    args   = _parse_args()
    symbol = args.symbol.upper()
    tf     = args.tf

    hp = hist_path(symbol, tf)
    if not hp.exists():
        raise FileNotFoundError(f"Historical file not found: {hp}")

    hist = _read_historical_export(hp)
    rp   = ohlcv_path(symbol, tf)
    rt   = _read_ohlcv_csv(rp) if rp.exists() else pd.DataFrame()
    data = _ensure_features(_merge(hist, rt))

    if len(data) < MIN_ROWS_TO_FIT:
        raise RuntimeError(f"{symbol}: not enough usable rows ({len(data)}). Need {MIN_ROWS_TO_FIT}+.")

    det = RegimeDetector(max_states=MAX_STATES)
    det.fit(data)

    _, trades_df, metrics = run_backtest(data, det, trail_stop_pct=None)
    nt_trades = _normalize_trades(trades_df, data=data, tf=tf, fixed_qty=1)

    # Keep only trades whose entry falls within the last 30 days
    last_bar_time = pd.Timestamp(data.index[-1])
    cutoff = last_bar_time - pd.Timedelta(days=LOOKBACK_DAYS)
    nt_trades = nt_trades[nt_trades["EntryTime"] >= cutoff]

    out = trades_path(symbol, tf)
    out.parent.mkdir(parents=True, exist_ok=True)
    nt_trades.to_csv(out, index=False)

    print(f"[Rebuild] {symbol}/{tf}: wrote {len(nt_trades)} trades (last {LOOKBACK_DAYS}d, cutoff={cutoff.date()}) -> {out}")

if __name__ == "__main__":
    main()
