"""
watcher.py
----------
Polls the source ExportData CSV every 30 seconds.
When the file's modification time changes, re-runs the Jarvis pipeline
and writes/overwrites jarvis_trades.csv in the same folder.

Usage:
    python watcher.py                   # defaults: NQ  5m
    python watcher.py --symbol ES --tf 15m
    python watcher.py --symbol NQ --tf 5m --interval 60
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from backtester import RegimeDetector, run_backtest
from data_loader import load_data

# ── Config ─────────────────────────────────────────────────────────────────────
ROOT = r"C:\Users\Jason\Desktop\TradingBot"


# ── Helpers ────────────────────────────────────────────────────────────────────

def _find_source_csv(symbol: str, tf: str) -> Path:
    """Return the newest CSV in ExportData/{symbol}/{tf}/, excluding jarvis_trades.csv."""
    folder = Path(ROOT) / "ExportData" / symbol / tf
    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")
    csvs = sorted(
        [p for p in folder.glob("*.csv") if p.name != "jarvis_trades.csv"],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not csvs:
        raise FileNotFoundError(f"No source CSV files in: {folder}")
    return csvs[0]


def _run_pipeline(symbol: str, tf: str, out_path: Path) -> None:
    """Load data, train HMM, run backtest, write trade plan CSV."""
    print(f"[Jarvis] Running pipeline for {symbol}/{tf} ...")

    data = load_data(root=ROOT, symbol=symbol, tf=tf)
    det  = RegimeDetector()
    det.fit(data)
    _, trades_df, metrics = run_backtest(data, det)

    if trades_df.empty:
        print("[Jarvis] No trades generated — CSV not written.")
        return

    pd.DataFrame({
        "EntryTime": pd.to_datetime(trades_df["entry_time"]).dt.strftime("%Y-%m-%d %H:%M:%S"),
        "ExitTime":  pd.to_datetime(trades_df["exit_time"]).dt.strftime("%Y-%m-%d %H:%M:%S"),
        "Side":      trades_df["direction"],
        "Qty":       1,
        "EntryType": "NextBarOpen",
    }).to_csv(out_path, index=False)

    print(f"[Jarvis] {len(trades_df)} trades  →  {out_path}")
    print(f"         Win rate {metrics['win_rate']:.1f}%  |  "
          f"Total return {metrics['total_return']:+.1f}%  |  "
          f"Trades: {metrics['n_trades']}")


# ── Watcher loop ───────────────────────────────────────────────────────────────

def watch(symbol: str, tf: str, interval: int) -> None:
    symbol   = symbol.upper().replace("=F", "")
    out_path = Path(ROOT) / "ExportData" / symbol / tf / "jarvis_trades.csv"
    last_mtime: float | None = None

    print(f"[Jarvis] Watcher started — {symbol}/{tf}  (poll every {interval}s)")
    print(f"[Jarvis] Output → {out_path}")
    print("-" * 60)

    while True:
        try:
            src   = _find_source_csv(symbol, tf)
            mtime = src.stat().st_mtime

            if mtime != last_mtime:
                tag = "startup" if last_mtime is None else "file changed"
                print(f"\n[Jarvis] [{tag}]  {src.name}")
                _run_pipeline(symbol, tf, out_path)
                last_mtime = mtime

        except FileNotFoundError as e:
            print(f"[Jarvis] Waiting — {e}")
        except Exception as e:
            print(f"[Jarvis] Error: {e}")

        time.sleep(interval)


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Jarvis trade-plan watcher")
    parser.add_argument("--symbol",   default="NQ",  help="Instrument symbol, e.g. NQ, ES (default: NQ)")
    parser.add_argument("--tf",       default="5m",  help="Bar timeframe, e.g. 5m, 15m (default: 5m)")
    parser.add_argument("--interval", default=30, type=int, help="Poll interval in seconds (default: 30)")
    args = parser.parse_args()

    watch(symbol=args.symbol, tf=args.tf, interval=args.interval)
