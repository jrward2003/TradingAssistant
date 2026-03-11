from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

from backtester import run_backtest, RegimeDetector

EXPORT_ROOT = Path(r"C:\Users\Jason\Desktop\TradingBot\ExportData")

parser = argparse.ArgumentParser(description="Jarvis debug window trades")
parser.add_argument("--symbol", default="NQ",  help="Instrument symbol (default: NQ)")
parser.add_argument("--tf",     default="5m",  help="Bar timeframe (default: 5m)")
args = parser.parse_args()

SYMBOL = args.symbol.upper()
TF     = args.tf

tf_minutes = int(TF.rstrip("m"))
HIST = EXPORT_ROOT / SYMBOL / TF / f"{SYMBOL}_{tf_minutes}_Minute_export_patterns.csv"
RT   = EXPORT_ROOT / SYMBOL / TF / "ohlcv.csv"


def read_hist(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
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

def read_rt(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    if df.empty:
        return df
    df.columns = [c.strip() for c in df.columns]
    df["Time"] = pd.to_datetime(df["Time"], errors="coerce")
    df = df.dropna(subset=["Time"]).set_index("Time").sort_index()
    for c in ["Open","High","Low","Close","Volume"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

def merge(hist: pd.DataFrame, rt: pd.DataFrame) -> pd.DataFrame:
    if rt is None or rt.empty:
        return hist.copy()
    need = [c for c in ["Open","High","Low","Close","Volume"] if c in rt.columns]
    out = pd.concat([hist, rt[need]])
    out = out.sort_index()
    out = out[~out.index.duplicated(keep="last")]
    return out

def ensure_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["Returns"] = out["Close"].pct_change()
    out["Range"] = (out["High"] - out["Low"]) / out["Close"].replace(0, pd.NA)
    out["Vol_Volume"] = out["Volume"].rolling(20).std()
    out = out.dropna(subset=["Returns","Range","Vol_Volume","High","Low","Close","Volume"])
    return out

data = ensure_features(merge(read_hist(HIST), read_rt(RT)))

det = RegimeDetector(max_states=4)
det.fit(data)

_, trades_df, _ = run_backtest(data, det, trail_stop_pct=None)
floor_str = f"{tf_minutes}min"
trades_df["entry_time"] = pd.to_datetime(trades_df["entry_time"]).dt.floor(floor_str)
trades_df["exit_time"]  = pd.to_datetime(trades_df["exit_time"], errors="coerce").dt.floor(floor_str)

# window: 6pm yesterday -> 9am today
now = pd.Timestamp.now()
today = now.normalize()
start = today - pd.Timedelta(days=1) + pd.Timedelta(hours=18)
end   = today + pd.Timedelta(hours=9)

win = trades_df[(trades_df["entry_time"] >= start) & (trades_df["entry_time"] < end)].copy()

print(f"Symbol: {SYMBOL}  TF: {TF}")
print(f"Data rows: {len(data)}  | last bar: {data.index[-1]}")
print(f"Window: {start} -> {end}")
print(f"Trades in window: {len(win)}")

if len(win):
    print(win[["entry_time","exit_time","direction","exit_reason","pnl"]].to_string(index=False))
else:
    print("No trades should have occurred in that window (per current model/params).")

# Also print current regime + permissions
labels = det.predict(data)
cur = labels[-1]
print(f"Current regime: {cur} | permissions: {det.regime_permissions.get(cur)}")
