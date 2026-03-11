from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
import pandas as pd

from backtester import run_backtest, RegimeDetector


# --------------------
# Paths / settings
# --------------------
EXPORT_ROOT = Path(r"C:\Users\Jason\Desktop\TradingBot\ExportData")
TF_FOLDER = "5m"

# Start with NQ only; add others later.
SYMBOLS = ["NQ"]

# Your manual historical export file name pattern:
# ExportData/<symbol>/5m/<symbol>_5_Minute_export_patterns.csv
HIST_SUFFIX = "_5_Minute_export_patterns.csv"

OHLCV_FILE        = "ohlcv.csv"               # realtime stream from NT indicator
TRADES_FILE       = "wilson_trades.csv"        # historical trade log (for dashboard)
LIVE_SIGNAL_FILE  = "wilson_live_signal.csv"   # ← single-row forward signal for NT strategy

POLL_SECONDS = 10

# Bar size in seconds — must match TF_FOLDER
BAR_SECONDS = 300   # 5 minutes

# Regime stability controls
MIN_ROWS_TO_FIT = 1500       # require enough history (5m bars) before fitting
MAX_STATES = 8

# Only emit trades that are "actionable now" (historical log)
EMIT_LOOKBACK_HOURS = 24     # keep entries whose EntryTime is within the last 24 hours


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
    """
    Reads ohlcv.csv written by NT indicator:
      Time,Open,High,Low,Close,Volume
    """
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
    """
    Reads your manual export_patterns file.
    We only require OHLCV to exist; extra columns are ok.
    We try to auto-detect a timestamp column.
    """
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
    """
    Ensure the three HMM features expected by RegimeDetector are present.
    Always recomputes from OHLCV to avoid stale/incompatible columns from
    the historical export file.
    """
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
    t = trades_df.copy()
    if t.empty:
        return pd.DataFrame(columns=["EntryTime", "ExitTime", "Side",
                                     "EntryPrice", "ExitPrice", "PnL",
                                     "StopLoss", "ProfitTarget", "Qty"])

    t["EntryTime"]  = pd.to_datetime(t["entry_time"]).dt.floor("5min")
    t["ExitTime"]   = pd.to_datetime(t["exit_time"], errors="coerce").dt.floor("5min")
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
            targets.append(round(ep + 4.0 * atr_val, 2) if pd.notna(atr_val) else float("nan"))
        else:
            stops.append(round(ep + 2.0 * atr_val, 2) if pd.notna(atr_val) else float("nan"))
            targets.append(round(ep - 4.0 * atr_val, 2) if pd.notna(atr_val) else float("nan"))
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
# Live signal writer
# --------------------
def _write_live_signal(
    symbol:       str,
    det:          RegimeDetector,
    combined:     pd.DataFrame,
    fixed_qty:    int = 1,
) -> None:
    """
    Writes (or clears) wilson_live_signal.csv — a single-row file that always
    contains the NEXT actionable entry based on the current regime.

    • If the current regime is tradeable → write 1 row with EntryTime = next bar
    • If the current regime has no edge   → write an empty file (header only)
      so NinjaTrader sees 0 pending trades and stays flat

    NinjaTrader should point TradePlanFileName at wilson_live_signal.csv.
    Because the file is always overwritten (not appended) and only ever has
    one row, nextIdx never runs past the end and no entries are skipped.
    """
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

    last_bar_time = pd.Timestamp(combined.index[-1]).floor("5min")
    next_bar_time = last_bar_time + pd.Timedelta(seconds=BAR_SECONDS)

    if not (allow_long or allow_short) or sf == 0.0:
        # No trade — write empty file so NT has nothing to execute
        pd.DataFrame(columns=cols).to_csv(out_path, index=False)
        print(f"[WilsonPoll] {symbol} live_signal=NONE (regime={current_regime}, no edge) -> {out_path.name}")
        return

    side      = "Long" if allow_long else "Short"
    last_close = float(combined["Close"].iloc[-1])

    # ATR-based stop / target
    atr     = _compute_atr(combined)
    atr_val = float(atr.iloc[-1]) if not pd.isna(atr.iloc[-1]) else float("nan")

    if side == "Long":
        stop_loss     = round(last_close - 2.0 * atr_val, 2) if pd.notna(atr_val) else float("nan")
        profit_target = round(last_close + 4.0 * atr_val, 2) if pd.notna(atr_val) else float("nan")
    else:
        stop_loss     = round(last_close + 2.0 * atr_val, 2) if pd.notna(atr_val) else float("nan")
        profit_target = round(last_close - 4.0 * atr_val, 2) if pd.notna(atr_val) else float("nan")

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
        #"ExitTime":     est_exit_time.strftime("%Y-%m-%d %H:%M:%S"),
        "ExitTime":     "",
        "Side":         side,
        "EntryPrice":   round(last_close, 2),
        "ExitPrice":    "",          # unknown until exit fires
        "PnL":          "",
        "StopLoss":     stop_loss,
        "ProfitTarget": profit_target,
        "Qty":          fixed_qty,
    }

    pd.DataFrame([row], columns=cols).to_csv(out_path, index=False)
    print(
        f"[WilsonPoll] {symbol} live_signal={side} "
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
    3. Run full backtest → append new historical trades to wilson_trades.csv
    4. Write/overwrite wilson_live_signal.csv with the current forward signal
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
        print(f"[WilsonPoll] {symbol}: not enough usable rows ({len(combined)}). Need {MIN_ROWS_TO_FIT}+.")
        return 0

    det = RegimeDetector(max_states=MAX_STATES)
    det.fit(combined)

    # ── Live signal (always written, overwrites previous) ─────────────────────
    _write_live_signal(symbol, det, combined, fixed_qty=fixed_qty)

    # ── Historical trade log (append-only) ────────────────────────────────────
    df, trades_df, metrics = run_backtest(combined, det, trail_stop_pct=None)

    if trades_df is None or trades_df.empty:
        return 0

    nt_trades_all = _normalize_trades(trades_df, data=combined, fixed_qty=fixed_qty)

    last_bar_time = pd.Timestamp(combined.index[-1]).floor("5min")
    cutoff        = last_bar_time - pd.Timedelta(hours=EMIT_LOOKBACK_HOURS)
    nt_trades     = nt_trades_all[nt_trades_all["EntryTime"] >= cutoff]

    current_regime = str(det.predict(combined)[-1])
    print(
        f"[WilsonPoll] {symbol} last_bar={last_bar_time} regime={current_regime} "
        f"trades_total={len(nt_trades_all)} kept={len(nt_trades)}"
    )

    added = _append_new_trades(trades_path(symbol), nt_trades)
    return added


def main():
    states = {s: SymbolState() for s in SYMBOLS}

    print(f"[WilsonPoll] Triggering on new bar timestamp (poll every {POLL_SECONDS}s)")
    print(f"[WilsonPoll] Using historical base: <symbol>{HIST_SUFFIX}")
    print(f"[WilsonPoll] MIN_ROWS_TO_FIT={MIN_ROWS_TO_FIT}, MAX_STATES={MAX_STATES}, EMIT_LOOKBACK_HOURS={EMIT_LOOKBACK_HOURS}")
    print(f"[WilsonPoll] Live signal file: {LIVE_SIGNAL_FILE}  ← point NinjaTrader TradePlanFileName here")

    for s in SYMBOLS:
        print(f"[WilsonPoll] {s} hist        = {hist_path(s)}")
        print(f"[WilsonPoll] {s} rt          = {ohlcv_path(s)}")
        print(f"[WilsonPoll] {s} hist log    = {trades_path(s)}")
        print(f"[WilsonPoll] {s} live signal = {live_signal_path(s)}")

    while True:
        for symbol, st in states.items():
            try:
                last_bar = _get_last_bar_time(symbol)
                if last_bar is None:
                    continue
                if st.last_bar_time is not None and last_bar <= st.last_bar_time:
                    continue

                prev = st.last_bar_time
                st.last_bar_time = last_bar
                added = build_and_append(symbol, fixed_qty=1)
                print(
                    f"[WilsonPoll] {pd.Timestamp.now()} {symbol} "
                    f"new bar {last_bar} (prev={prev}) -> added_trades={added}"
                )
            except Exception as e:
                print(f"[WilsonPoll] ERROR {symbol}: {e}")

        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()