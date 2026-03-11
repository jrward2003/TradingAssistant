from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd

from backtester import run_backtest, RegimeDetector


# --------------------
# Fixed paths / settings
# --------------------
EXPORT_ROOT = Path(r"C:\Users\Jason\Desktop\TradingBot\ExportData")

OHLCV_FILE        = "ohlcv.csv"
TRADES_FILE       = "jarvis_trades.csv"
LIVE_SIGNAL_FILE  = "jarvis_live_signal.csv"

POLL_SECONDS = 10

# Regime stability controls
MIN_ROWS_TO_FIT = 3000
MAX_STATES      = 4

# Only emit trades that are "actionable now" (historical log)
EMIT_LOOKBACK_HOURS = 24

# --------------------
# Runtime config — populated by _configure_globals() from CLI args in main()
# Do NOT set these here; pass --symbol and --tf on the command line instead.
# --------------------
TF_FOLDER: str   = ""    # set by --tf   (e.g. "5m", "15m")
SYMBOL: str      = ""    # set by --symbol (e.g. "NQ", "ES")
BAR_SECONDS: int = 0     # derived from TF_FOLDER
HIST_SUFFIX: str = ""    # derived from TF_FOLDER


def _parse_args():
    parser = argparse.ArgumentParser(description="Jarvis live signal + historical trade generator")
    parser.add_argument("--symbol",       default="NQ",  help="Instrument symbol, e.g. NQ, ES (default: NQ)")
    parser.add_argument("--tf",           default="5m",  help="Bar timeframe, e.g. 5m, 15m (default: 5m)")
    parser.add_argument("--full-history", action="store_true",
                        help="Write ALL historical trades to jarvis_trades.csv (overwrite), not just last 24h.")
    return parser.parse_args()


def _configure_globals(symbol: str, tf: str) -> None:
    """Set module-level config vars from parsed args."""
    global TF_FOLDER, SYMBOL, BAR_SECONDS, HIST_SUFFIX
    TF_FOLDER   = tf
    SYMBOL      = symbol.upper()
    tf_minutes  = int(tf.rstrip("m"))
    BAR_SECONDS = tf_minutes * 60
    HIST_SUFFIX = f"_{tf_minutes}_Minute_export_patterns.csv"

FULL_HISTORY_MODE: bool = False  # set by --full-history flag


@dataclass
class SymbolState:
    last_bar_time: pd.Timestamp | None = None


def folder(symbol: str) -> Path:
    return EXPORT_ROOT / symbol / TF_FOLDER

def hist_path(symbol: str) -> Path:
    return folder(symbol) / f"{symbol}{HIST_SUFFIX}"

def ohlcv_path(symbol: str) -> Path:
    return folder(symbol) / OHLCV_FILE

def trades_path(symbol: str) -> Path:
    return folder(symbol) / TRADES_FILE

def live_signal_path(symbol: str) -> Path:
    return folder(symbol) / LIVE_SIGNAL_FILE


def _get_last_bar_time(symbol: str) -> pd.Timestamp | None:
    """
    Cheaply read hist + ohlcv and return the latest timestamp across both.
    Does NOT build features or run the model — used only for the trigger check.
    """
    _TIME_COLS = ["Time", "time", "Timestamp", "timestamp", "Date", "date", "DateTime", "datetime"]
    candidates: list[pd.Timestamp] = []

    hp = hist_path(symbol)
    if hp.exists():
        try:
            raw = pd.read_csv(hp)
            raw.columns = [c.strip() for c in raw.columns]
            tc = next((c for c in _TIME_COLS if c in raw.columns), None)
            if tc:
                t = pd.to_datetime(raw[tc], errors="coerce").dropna()
                if not t.empty:
                    candidates.append(t.max())
        except Exception:
            pass

    rp = ohlcv_path(symbol)
    if rp.exists():
        try:
            raw = pd.read_csv(rp)
            raw.columns = [c.strip() for c in raw.columns]
            if "Time" in raw.columns:
                t = pd.to_datetime(raw["Time"], errors="coerce").dropna()
                if not t.empty:
                    candidates.append(t.max())
        except Exception:
            pass

    return max(candidates) if candidates else None


# --------------------
# CSV readers
# --------------------
def _read_ohlcv_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if df.empty:
        return df
    df.columns = [c.strip() for c in df.columns]
    if "Time" not in df.columns:
        raise ValueError(f"{path} missing Time column")
    df["Time"] = pd.to_datetime(df["Time"])
    df = df.set_index("Time").sort_index()
    for c in ["Open", "High", "Low", "Close", "Volume"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def _read_historical_export(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if df.empty:
        return df

    df.columns = [c.strip() for c in df.columns]

    time_candidates = ["Time", "time", "Timestamp", "timestamp", "Date", "date", "DateTime", "datetime"]
    time_col = next((c for c in time_candidates if c in df.columns), None)
    if time_col is None:
        time_col = df.columns[0]

    df[time_col] = pd.to_datetime(df[time_col], errors="coerce")
    df = df.dropna(subset=[time_col]).set_index(time_col).sort_index()

    ren = {}
    for c in df.columns:
        lc = c.lower()
        if lc == "open":              ren[c] = "Open"
        elif lc == "high":            ren[c] = "High"
        elif lc == "low":             ren[c] = "Low"
        elif lc == "close":           ren[c] = "Close"
        elif lc in ("volume", "vol"): ren[c] = "Volume"
    df = df.rename(columns=ren)

    for c in ["Open", "High", "Low", "Close", "Volume"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    return df


def _merge_hist_and_realtime(hist: pd.DataFrame, rt: pd.DataFrame) -> pd.DataFrame:
    """Merge by timestamp; rt values win on overlap."""
    if hist is None or hist.empty:
        return rt.copy()
    if rt is None or rt.empty:
        return hist.copy()

    needed = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in rt.columns]
    rt2 = rt[needed].copy()

    combined = pd.concat([hist, rt2])
    combined = combined.sort_index()
    combined = combined[~combined.index.duplicated(keep="last")]
    return combined


# --------------------
# Feature prep
# --------------------
def _ensure_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    for c in ["High", "Low", "Close", "Volume"]:
        if c not in out.columns:
            raise ValueError(f"Data missing required column: {c}")

    out["Returns"]    = out["Close"].pct_change()
    out["Range"]      = (out["High"] - out["Low"]) / out["Close"].replace(0, pd.NA)
    out["Vol_Volume"] = out["Volume"].rolling(20).std()

    out = out.replace([pd.NA, pd.NaT, float("inf"), float("-inf")], pd.NA)
    out = out.dropna(subset=["Returns", "Range", "Vol_Volume", "High", "Low", "Close", "Volume"])
    return out


# --------------------
# ATR helper
# --------------------
def _compute_atr(data: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = data["High"], data["Low"], data["Close"]
    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low  - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(span=period, adjust=False, min_periods=period).mean()


# --------------------
# Trades output (historical log)
# --------------------
def _read_existing_keys(p: Path) -> set[tuple]:
    if not p.exists():
        return set()
    df = pd.read_csv(p)
    if df.empty:
        return set()
    keys = set()
    for _, r in df.iterrows():
        qty_raw = r.get("Qty", 1)
        qty = int(qty_raw) if pd.notna(qty_raw) else 1
        keys.add((str(r.get("EntryTime", "")), str(r.get("Side", "")), qty))
    return keys


def _normalize_trades(trades_df: pd.DataFrame, data: pd.DataFrame, fixed_qty: int = 1) -> pd.DataFrame:
    """
    Convert backtester output columns to the NT-facing CSV schema:
      EntryTime, ExitTime, Side, EntryPrice, ExitPrice, PnL,
      StopLoss (Entry ± 2×ATR14), ProfitTarget (Entry ± 4×ATR14), Qty
    """
    tf_minutes = int(TF_FOLDER.rstrip("m"))
    floor_str  = f"{tf_minutes}min"

    t = trades_df.copy()
    if t.empty:
        return pd.DataFrame(columns=["EntryTime", "ExitTime", "Side",
                                     "EntryPrice", "ExitPrice", "PnL",
                                     "StopLoss", "ProfitTarget", "Qty"])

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
    t["Qty"] = int(fixed_qty)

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
            targets.append(round(ep + 1.0 * atr_val, 2) if pd.notna(atr_val) else float("nan"))
        else:
            stops.append(round(ep + 2.0 * atr_val, 2) if pd.notna(atr_val) else float("nan"))
            targets.append(round(ep - 1.0 * atr_val, 2) if pd.notna(atr_val) else float("nan"))
    t["StopLoss"]     = stops
    t["ProfitTarget"] = targets

    out = t[["EntryTime", "ExitTime", "Side", "EntryPrice", "ExitPrice", "PnL",
             "StopLoss", "ProfitTarget", "Qty"]]
    return out.sort_values("EntryTime")


def _append_new_trades(out_csv: Path, new_trades: pd.DataFrame) -> int:
    """Append only genuinely new rows (deduped by EntryTime+Side+Qty)."""
    existing = _read_existing_keys(out_csv)
    rows = []
    for _, r in new_trades.iterrows():
        qty_raw = r.get("Qty", 1)
        qty = int(qty_raw) if pd.notna(qty_raw) else 1
        key = (str(r["EntryTime"]), str(r["Side"]), qty)
        if key in existing:
            continue
        rows.append(r)

    if not rows:
        return 0

    add = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    write_header = not out_csv.exists()
    add.to_csv(out_csv, mode="a", header=write_header, index=False)
    return len(add)


# --------------------
# Regime CSV writer  (read by JarvisRegimeIndicator in NinjaTrader)
# --------------------
def _write_regime_csv(symbol: str, det: RegimeDetector, combined: pd.DataFrame) -> None:
    """
    Writes jarvis_regime.csv — one row per bar with:
      Timestamp, Regime, Confidence, IsChange
    Used by the JarvisRegimeIndicator to color the chart and show regime overlays.
    Confidence = max posterior probability across HMM states for that bar.
    """
    out_path = folder(symbol) / "jarvis_regime.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    labels = det.predict(combined)  # array of label strings, length == len(combined)

    # Compute per-bar confidence via HMM posteriors
    confidences = np.full(len(labels), float("nan"))
    try:
        raw = np.column_stack([
            np.log1p(combined["Returns"].clip(-0.5, 0.5).values),
            combined["Range"].values,
            combined["Vol_Volume"].values,
        ])
        X_sc = det.scaler.transform(raw)
        posteriors   = det.model.predict_proba(X_sc)   # (n_bars, n_states)
        confidences  = posteriors.max(axis=1)
    except Exception:
        pass  # leave as NaN if posteriors unavailable

    is_change = np.zeros(len(labels), dtype=bool)
    for i in range(1, len(labels)):
        is_change[i] = labels[i] != labels[i - 1]

    df = pd.DataFrame({
        "Timestamp":  combined.index.strftime("%Y-%m-%d %H:%M:%S"),
        "Regime":     labels,
        "Confidence": np.round(confidences, 4),
        "IsChange":   is_change,
    })
    df.to_csv(out_path, index=False)
    print(f"[JarvisPoll] {symbol} regime CSV: {len(df)} bars -> {out_path.name}")


# --------------------
# Live signal writer
# --------------------
def _write_live_signal(
    symbol:    str,
    det:       RegimeDetector,
    combined:  pd.DataFrame,
    fixed_qty: int = 1,
) -> None:
    """
    Writes (or clears) jarvis_live_signal.csv — a single-row file that always
    contains the NEXT actionable entry based on the current regime.

    • If the current regime is tradeable → write 1 row with EntryTime = next bar
    • If the current regime has no edge   → write an empty file (header only)
      so NinjaTrader sees 0 pending trades and stays flat
    """
    tf_minutes = int(TF_FOLDER.rstrip("m"))
    floor_str  = f"{tf_minutes}min"

    out_path = live_signal_path(symbol)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cols = ["EntryTime", "ExitTime", "Side", "EntryPrice", "ExitPrice",
            "PnL", "StopLoss", "ProfitTarget", "Qty"]

    # Identify current regime
    current_labels = det.predict(combined)
    current_regime = str(current_labels[-1])
    allow_long, allow_short, sf = det.regime_permissions.get(
        current_regime, (False, False, 0.0)
    )

    last_bar_time = pd.Timestamp(combined.index[-1]).floor(floor_str)
    next_bar_time = last_bar_time + pd.Timedelta(seconds=BAR_SECONDS)

    if not (allow_long or allow_short) or sf == 0.0:
        # No trade — write empty file so NT has nothing to execute
        pd.DataFrame(columns=cols).to_csv(out_path, index=False)
        print(f"[JarvisPoll] {symbol} live_signal=NONE (regime={current_regime}, no edge) -> {out_path.name}")
        return

    side       = "Long" if allow_long else "Short"
    last_close = float(combined["Close"].iloc[-1])

    # ATR-based stop / target
    atr     = _compute_atr(combined)
    atr_val = float(atr.iloc[-1]) if not pd.isna(atr.iloc[-1]) else float("nan")

    if side == "Long":
        stop_loss     = round(last_close - 1.3 * atr_val, 2) if pd.notna(atr_val) else float("nan")
        profit_target = round(last_close + 1.0 * atr_val, 2) if pd.notna(atr_val) else float("nan")
    else:
        stop_loss     = round(last_close + 1.5 * atr_val, 2) if pd.notna(atr_val) else float("nan")
        profit_target = round(last_close - 1.0 * atr_val, 2) if pd.notna(atr_val) else float("nan")

    # Estimated exit = next_bar + (average regime duration remaining × bar size)
    state_idx = next(
        (s for s, lbl in det.state_labels.items() if lbl == current_regime), None
    )
    avg_dur_bars = det.profiles.get(state_idx, {}).get("mean_duration", 5.0)

    # Count how many consecutive bars are already in this regime
    regime_arr   = det.predict(combined)
    current_run  = 0
    for rv in reversed(regime_arr):
        if str(rv) == current_regime:
            current_run += 1
        else:
            break
    remaining_bars = max(avg_dur_bars - current_run, 1.0)
    est_exit_time  = next_bar_time + pd.Timedelta(seconds=BAR_SECONDS * remaining_bars)

    row = {
        "EntryTime":    next_bar_time.strftime("%Y-%m-%d %H:%M:%S"),
        "ExitTime":     est_exit_time.strftime("%Y-%m-%d %H:%M:%S"),
        "Side":         side,
        "EntryPrice":   round(last_close, 2),
        "ExitPrice":    "",
        "PnL":          "",
        "StopLoss":     stop_loss,
        "ProfitTarget": profit_target,
        "Qty":          fixed_qty,
    }

    pd.DataFrame([row], columns=cols).to_csv(out_path, index=False)
    print(
        f"[JarvisPoll] {symbol} live_signal={side} "
        f"entry={next_bar_time} exit~{est_exit_time} "
        f"close={last_close:.2f} stop={stop_loss} target={profit_target} "
        f"(regime={current_regime}) -> {out_path.name}"
    )


# --------------------
# Main work per symbol
# --------------------
def build_and_append(symbol: str, fixed_qty: int = 1) -> int:
    """
    1. Load + merge historical and realtime OHLCV
    2. Fit HMM regime detector
    3. Run full backtest → append new historical trades to jarvis_trades.csv
    4. Write/overwrite jarvis_live_signal.csv with the current forward signal
    Returns the number of new historical trades appended.
    """
    hp = hist_path(symbol)
    rp = ohlcv_path(symbol)

    if not hp.exists():
        raise FileNotFoundError(f"Historical file not found: {hp}")

    hist = _read_historical_export(hp)

    rt = pd.DataFrame()
    if rp.exists():
        rt = _read_ohlcv_csv(rp)

    combined = _merge_hist_and_realtime(hist, rt)
    combined = _ensure_features(combined)

    if len(combined) < MIN_ROWS_TO_FIT:
        print(f"[JarvisPoll] {symbol}: not enough usable rows ({len(combined)}). Need {MIN_ROWS_TO_FIT}+.")
        return 0

    det = RegimeDetector(max_states=MAX_STATES)
    det.fit(combined)

    # ── Regime CSV (always written — used by JarvisRegimeIndicator) ──────────
    _write_regime_csv(symbol, det, combined)

    # ── Live signal (always written, overwrites previous) ─────────────────────
    _write_live_signal(symbol, det, combined, fixed_qty=fixed_qty)

    # ── Historical trade log (append-only) ────────────────────────────────────
    df, trades_df, metrics = run_backtest(combined, det, trail_stop_pct=None)

    if trades_df is None or trades_df.empty:
        return 0

    tf_minutes    = int(TF_FOLDER.rstrip("m"))
    floor_str     = f"{tf_minutes}min"
    nt_trades_all = _normalize_trades(trades_df, data=combined, fixed_qty=fixed_qty)

    last_bar_time = pd.Timestamp(combined.index[-1]).floor(floor_str)
    if FULL_HISTORY_MODE:
        nt_trades = nt_trades_all
    else:
        cutoff    = last_bar_time - pd.Timedelta(hours=EMIT_LOOKBACK_HOURS)
        nt_trades = nt_trades_all[nt_trades_all["EntryTime"] >= cutoff]

    current_regime = str(det.predict(combined)[-1])
    print(
        f"[JarvisPoll] {symbol} last_bar={last_bar_time} regime={current_regime} "
        f"trades_total={len(nt_trades_all)} kept={len(nt_trades)}"
    )

    added = _append_new_trades(trades_path(symbol), nt_trades)
    return added


def main():
    global FULL_HISTORY_MODE
    args = _parse_args()
    _configure_globals(args.symbol, args.tf)
    FULL_HISTORY_MODE = args.full_history

    if FULL_HISTORY_MODE:
        # Overwrite jarvis_trades.csv with all historical trades then exit.
        tp = trades_path(SYMBOL)
        if tp.exists():
            tp.unlink()  # delete so _append_new_trades writes a fresh file
        print(f"[JarvisPoll] --full-history mode: writing ALL trades to {tp}")
        added = build_and_append(SYMBOL, fixed_qty=1)
        print(f"[JarvisPoll] Done. {added} trades written to {tp}")
        return

    state = SymbolState()

    print(f"[JarvisPoll] Triggering on new bar timestamp (poll every {POLL_SECONDS}s)")
    print(f"[JarvisPoll] Symbol={SYMBOL}  TF={TF_FOLDER}  BAR_SECONDS={BAR_SECONDS}")
    print(f"[JarvisPoll] Using historical base: <symbol>{HIST_SUFFIX}")
    print(f"[JarvisPoll] MIN_ROWS_TO_FIT={MIN_ROWS_TO_FIT}, MAX_STATES={MAX_STATES}, EMIT_LOOKBACK_HOURS={EMIT_LOOKBACK_HOURS}")
    print(f"[JarvisPoll] Live signal file: {LIVE_SIGNAL_FILE}  ← point NinjaTrader TradePlanFileName here")
    print(f"[JarvisPoll] {SYMBOL} hist        = {hist_path(SYMBOL)}")
    print(f"[JarvisPoll] {SYMBOL} rt          = {ohlcv_path(SYMBOL)}")
    print(f"[JarvisPoll] {SYMBOL} hist log    = {trades_path(SYMBOL)}")
    print(f"[JarvisPoll] {SYMBOL} live signal = {live_signal_path(SYMBOL)}")

    heartbeat_interval = 60  # print a status line every N seconds even if no new bar
    last_heartbeat     = 0.0

    while True:
        try:
            last_bar = _get_last_bar_time(SYMBOL)
            now      = time.time()

            if last_bar is None:
                if now - last_heartbeat >= heartbeat_interval:
                    last_heartbeat = now
                    print(f"[JarvisPoll] {pd.Timestamp.now()} WAITING — no data found at {hist_path(SYMBOL)}")
                time.sleep(POLL_SECONDS)
                continue

            if state.last_bar_time is not None and last_bar <= state.last_bar_time:
                # No new bar yet — print a heartbeat so we know the poller is alive
                if now - last_heartbeat >= heartbeat_interval:
                    last_heartbeat = now
                    rt_exists = ohlcv_path(SYMBOL).exists()
                    print(
                        f"[JarvisPoll] {pd.Timestamp.now()} {SYMBOL} "
                        f"waiting for new bar | last={state.last_bar_time} "
                        f"| ohlcv.csv={'exists' if rt_exists else 'MISSING — NinjaTrader must write this'}"
                    )
                time.sleep(POLL_SECONDS)
                continue

            prev = state.last_bar_time
            state.last_bar_time = last_bar
            last_heartbeat = time.time()
            added = build_and_append(SYMBOL, fixed_qty=1)
            print(
                f"[JarvisPoll] {pd.Timestamp.now()} {SYMBOL} "
                f"new bar {last_bar} (prev={prev}) -> added_trades={added}"
            )
        except Exception as e:
            print(f"[JarvisPoll] ERROR {SYMBOL}: {e}")

        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()
