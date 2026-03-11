"""
backtester.py  v5.1
-------------------
Entry logic no longer uses 8 confirmation signals.
Regimes are traded purely on their statistical personality:
  • Positive drift + sufficient edge + adequate persistence → LONG
  • Negative drift + sufficient edge + adequate persistence → SHORT
  • Near-zero drift | high vol with no direction | short-lived  → NO TRADE

HMM stabilisation (v5.1):
  • covariance_type = "diag"   (fewer params, far less prone to singularity)
  • min_covar = 1e-3          (hard floor on diagonal variances)
  • tol = 1e-3                (looser convergence → fewer degenerate solutions)
  • n_iter = 150              (enough for diag; full needed 200+)
  • random_state fixed = 42   (reproducible across runs)
  • RobustScaler (resistant to outlier bars)
  • Multi-restart: each k tried N_RESTARTS times; best log-prob kept before BIC
  • BIC likelihood scaling FIXED: hmmlearn.score(X) is TOTAL log-likelihood (no * n)
  • Skip non-converged fits: ignore models whose monitor_ reports not converged
  • Permissions hardened:
        - minimum state occupancy (% time / bars) to avoid tiny/noisy states
        - optional t-stat style drift test so drift isn't washed out by volatility
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from hmmlearn import hmm
from sklearn.preprocessing import RobustScaler

# ── Constants ──────────────────────────────────────────────────────────────────
INITIAL_CAPITAL = 10_000.0
LEVERAGE        = 1.5
COOLDOWN_HOURS  = 1

# Statistical thresholds for regime trade eligibility
# NOTE: If you get "0 trades" after an update, these are the knobs that most
# often shut everything off. Start looser, then tighten.
_MIN_EDGE        = 0.07   # |mean_return| / std_return  (per-bar Sharpe-ish floor)
_MIN_TSTAT       = 1.50   # drift t-stat floor (uses state sample count)
_MIN_DURATION    = 5.0    # minimum average run length in bars
_MIN_STATE_BARS  = 30     # minimum number of training bars assigned to the state
_MIN_PCT_TIME    = 0.03   # minimum fraction of training time in the state (3%)

# Session close — force-exit any open trade; block new entries at or after this time
_SESSION_CLOSE = (15, 59)  # 3:59 PM (CST, matches NinjaTrader data timestamps)

SRC_COLS = ["Returns", "Range", "Vol_Volume"]

# HMM stability knobs — centralised so they're easy to tune
_HMM_COV_TYPE   = "diag"   # "diag" >> "full" for stability on financial data
_HMM_MIN_COVAR  = 1e-3     # floor on diagonal variances (prevents singularity)
_HMM_TOL        = 1e-3     # convergence tolerance (looser = more stable)
_HMM_N_ITER     = 150      # EM iterations (diag converges faster than full)
_HMM_RAND_STATE = 42       # fixed seed → reproducible fits
_N_RESTARTS     = 5        # independent random restarts per k; best kept


# ══════════════════════════════════════════════════════════════════════════════
#  Feature extraction
# ══════════════════════════════════════════════════════════════════════════════

def _extract_raw(df: pd.DataFrame) -> np.ndarray:
    """
    3 HMM features — used together so the model sees both direction AND
    volatility structure simultaneously:

      log-return  → directional drift
      range       → intrabar volatility / expansion vs compression
      vol_volume  → participation shifts (volume regime proxy)

    Clipping returns at ±50% before log1p removes extreme outlier bars that
    would otherwise destabilise EM means.
    """
    log_ret = np.log1p(df["Returns"].clip(-0.5, 0.5)).values
    rng     = df["Range"].values
    vol_vol = df["Vol_Volume"].values
    return np.column_stack([log_ret, rng, vol_vol])


# ══════════════════════════════════════════════════════════════════════════════
#  BIC model-selection  (with multi-restart for stability)
# ══════════════════════════════════════════════════════════════════════════════

def _fit_single(X: np.ndarray, k: int, seed: int) -> hmm.GaussianHMM | None:
    """
    Fit one GaussianHMM and return it, or None on failure.
    Uses diag covariance + min_covar floor for numerical stability.

    IMPORTANT:
      - hmmlearn's monitor_ tells you if EM converged. If it didn't, we drop the
        model so a bad local optimum doesn't poison live selection.
    """
    try:
        m = hmm.GaussianHMM(
            n_components    = k,
            covariance_type = _HMM_COV_TYPE,
            min_covar       = _HMM_MIN_COVAR,
            n_iter          = _HMM_N_ITER,
            tol             = _HMM_TOL,
            random_state    = seed,
            verbose         = False,
        )
        m.fit(X)

        # Skip non-converged fits (common cause of regime flapping / no-edge)
        if hasattr(m, "monitor_") and getattr(m.monitor_, "converged", True) is False:
            return None

        return m
    except Exception:
        return None


def _select_n_states(
    X:            np.ndarray,
    min_k:        int = 2,
    max_k:        int = 8,
    random_state: int = _HMM_RAND_STATE,
    n_restarts:   int = _N_RESTARTS,
) -> tuple[int, hmm.GaussianHMM, dict[int, float]]:
    """
    For each k in [min_k, max_k]:
      1) Fit n_restarts independent models (different seeds)
      2) Keep the one with the highest training log-likelihood
      3) Compute BIC for that winner

    BIC formula for diag covariance:
      n_params = (k-1)          ← initial state probs (k-1 free)
               + k*(k-1)        ← transition matrix (k rows, k-1 free each)
               + k*d            ← means (k states × d features)
               + k*d            ← diagonal variances (one per feature per state)

    NOTE:
      hmmlearn.score(X) returns TOTAL log-likelihood for the full sequence.
      DO NOT multiply by n.
    """
    n, d = X.shape
    bic_scores: dict[int, float] = {}
    best_k, best_model, best_bic = min_k, None, np.inf

    for k in range(min_k, max_k + 1):
        best_m_k: hmm.GaussianHMM | None = None
        best_ll_k = -np.inf

        for r in range(n_restarts):
            seed = random_state + r * 97
            m = _fit_single(X, k, seed)
            if m is None:
                continue
            try:
                ll = float(m.score(X))  # TOTAL log-likelihood
                if ll > best_ll_k:
                    best_ll_k = ll
                    best_m_k  = m
            except Exception:
                continue

        if best_m_k is None:
            bic_scores[k] = np.inf
            continue

        log_prob = best_ll_k  # TOTAL log-likelihood (no * n)
        n_params = (k - 1) + k * (k - 1) + k * d + k * d
        bic      = -2.0 * log_prob + n_params * np.log(n)
        bic_scores[k] = float(bic)

        if bic < best_bic:
            best_bic, best_k, best_model = float(bic), k, best_m_k

    if best_model is None:
        raise RuntimeError("HMM model-selection failed: all fits failed or were non-converged.")

    return best_k, best_model, bic_scores


# ══════════════════════════════════════════════════════════════════════════════
#  Regime smoothing
# ══════════════════════════════════════════════════════════════════════════════

def _smooth_states(states: np.ndarray, min_bars: int = 3) -> np.ndarray:
    """Eliminate short-lived flips (< min_bars) by merging into prior state."""
    result = states.copy()
    n = len(result)
    for _ in range(4):
        changed = False
        i = 0
        while i < n:
            j = i + 1
            while j < n and result[j] == result[i]:
                j += 1
            if (j - i) < min_bars and i > 0:
                result[i:j] = result[i - 1]
                changed = True
            i = j
        if not changed:
            break
    return result


# ══════════════════════════════════════════════════════════════════════════════
#  Regime characterisation + labelling
# ══════════════════════════════════════════════════════════════════════════════

def _characterize_states(
    data: pd.DataFrame, states: np.ndarray, n_states: int
) -> dict[int, dict]:
    """Rich per-state statistics computed on TRAINING data only."""
    n = len(states)
    run_lengths: dict[int, list[int]] = {s: [] for s in range(n_states)}
    i = 0
    while i < n:
        j = i + 1
        while j < n and states[j] == states[i]:
            j += 1
        run_lengths[int(states[i])].append(j - i)
        i = j

    profiles: dict[int, dict] = {}
    for s in range(n_states):
        mask = states == s
        if not mask.any():
            profiles[s] = dict(
                mean_return=0.0, std_return=1e-6, mean_range=0.0,
                win_rate=0.5, mean_duration=1.0, pct_time=0.0, n_obs=0
            )
            continue

        rows = data[mask]
        rl   = run_lengths[s]
        profiles[s] = dict(
            mean_return   = float(rows["Returns"].mean()),
            std_return    = float(rows["Returns"].std()),
            mean_range    = float(rows["Range"].mean()),
            win_rate      = float((rows["Returns"] > 0).mean()),
            mean_duration = float(np.mean(rl)) if rl else 1.0,
            pct_time      = float(mask.sum() / n),
            n_obs         = int(mask.sum()),
        )
    return profiles


def _auto_label_states(profiles: dict[int, dict]) -> dict[int, str]:
    """Assign human-readable labels; appends numeric suffix to avoid duplicates."""
    rets     = np.array([p["mean_return"] for p in profiles.values()], dtype=float)
    vols     = np.array([p["std_return"]  for p in profiles.values()], dtype=float)
    ret_mean = float(rets.mean()) if len(rets) else 0.0
    ret_std  = float(max(rets.std(), 1e-9)) if len(rets) else 1e-9
    vol_med  = float(np.median(vols)) if len(vols) else 1e-9

    labels: dict[int, str] = {}
    for s, p in profiles.items():
        r, sig  = float(p["mean_return"]), float(p["std_return"])
        is_bull = r  >  ret_mean + 0.4 * ret_std
        is_bear = r  <  ret_mean - 0.4 * ret_std
        hi_vol  = sig > vol_med * 1.40
        lo_vol  = sig < vol_med * 0.72

        if   is_bear and hi_vol: label = "Panic / Crash"
        elif is_bull and hi_vol: label = "Bull Expansion"
        elif is_bull and lo_vol: label = "Quiet Bull"
        elif is_bull:            label = "Bull Trend"
        elif is_bear and lo_vol: label = "Quiet Bear"
        elif is_bear:            label = "Bear Trend"
        elif lo_vol:             label = "Low Vol Drift"
        elif hi_vol:             label = "High Vol Chop"
        else:                    label = "Neutral"
        labels[int(s)] = label

    # Deduplicate with numeric suffix
    seen: dict[str, int] = {}
    for s in sorted(labels):
        lbl = labels[s]
        seen[lbl] = seen.get(lbl, 0) + 1
        if seen[lbl] > 1:
            labels[s] = f"{lbl} {seen[lbl]}"
    return labels


# ══════════════════════════════════════════════════════════════════════════════
#  Statistical regime-permission engine
# ══════════════════════════════════════════════════════════════════════════════

def _compute_regime_permissions(
    profiles:     dict[int, dict],
    state_labels: dict[int, str],
) -> dict[str, tuple[bool, bool, float]]:
    """
    Determines per-label trading permissions purely from the regime's
    statistical personality — no hardcoded label rules.

    Tradeable LONG  : mean_return > 0 AND (edge >= _MIN_EDGE OR tstat >= _MIN_TSTAT)
                      AND duration >= _MIN_DURATION AND occupancy sufficient
    Tradeable SHORT : mean_return < 0 AND (edge >= _MIN_EDGE OR tstat >= _MIN_TSTAT)
                      AND duration >= _MIN_DURATION AND occupancy sufficient

    Size is reduced to 50% for regimes with above-median volatility.
    """
    all_vols = [float(p["std_return"]) for p in profiles.values()]
    med_vol  = float(np.median(all_vols)) if all_vols else 1e-9

    perms: dict[str, tuple[bool, bool, float]] = {}
    for s, lbl in state_labels.items():
        p   = profiles[int(s)]
        mr  = float(p["mean_return"])
        sr  = float(p["std_return"])
        dur = float(p["mean_duration"])
        pct = float(p.get("pct_time", 0.0))
        n_obs = int(p.get("n_obs", 0))

        # Occupancy filter: tiny states are noisy and should not be traded
        if pct < _MIN_PCT_TIME or n_obs < _MIN_STATE_BARS:
            perms[lbl] = (False, False, 0.0)
            continue

        edge   = abs(mr) / max(sr, 1e-9)
        t_stat = abs(mr) / (max(sr, 1e-9) / np.sqrt(max(n_obs, 1)))

        hi_vol   = sr > med_vol * 1.40
        has_edge = ((edge >= _MIN_EDGE) or (t_stat >= _MIN_TSTAT)) and (dur >= _MIN_DURATION)

        allow_long  = has_edge and (mr > 0)
        allow_short = has_edge and (mr < 0)

        sfrac = 0.5 if hi_vol else 1.0
        if not allow_long and not allow_short:
            sfrac = 0.0

        perms[lbl] = (allow_long, allow_short, sfrac)

    return perms


# ══════════════════════════════════════════════════════════════════════════════
#  Regime Detector
# ══════════════════════════════════════════════════════════════════════════════

class RegimeDetector:
    """
    Self-contained HMM regime engine.

    Fit pipeline (v5.1 — stabilised):
      1. Winsorise outliers using training quantiles only (no leakage)
      2. RobustScaler fitted on training data only
      3. BIC-select optimal k (2–8) with multi-restart EM
      4. diag covariance + min_covar floor — no singularity
      5. Smooth predictions (min N-bar runs)
      6. Characterise each state on training data only
      7. Assign human-readable labels
      8. Derive trade permissions from statistics + occupancy filters
    """

    FEATURES = SRC_COLS

    def __init__(
        self,
        min_states:   int   = 2,
        max_states:   int   = 8,
        min_persist:  int   = 3,
        train_frac:   float = 0.70,
        clip_pct:     float = 0.01,
        random_state: int   = _HMM_RAND_STATE,
        n_restarts:   int   = _N_RESTARTS,
    ) -> None:
        self.min_states   = min_states
        self.max_states   = max_states
        self.min_persist  = min_persist
        self.train_frac   = train_frac
        self.clip_pct     = clip_pct
        self.random_state = random_state
        self.n_restarts   = n_restarts

        self.n_states:           int                    = 0
        self.bic_scores:         dict[int, float]       = {}
        self.profiles:           dict[int, dict]        = {}
        self.state_labels:       dict[int, str]         = {}
        self.regime_permissions: dict[str, tuple]       = {}
        self.train_cutoff:       pd.Timestamp | None    = None
        self.scaler:             RobustScaler | None    = None
        self.model:              hmm.GaussianHMM | None  = None
        self._clip_lo:           np.ndarray | None      = None
        self._clip_hi:           np.ndarray | None      = None
        self._cache_idx:         pd.Index | None        = None
        self._cache_states:      np.ndarray | None      = None

    # ------------------------------------------------------------------
    def fit(self, data: pd.DataFrame) -> "RegimeDetector":
        n_total  = len(data)
        if n_total < 50:
            raise ValueError(f"Need more data to fit regimes (got {n_total} rows).")

        n_train  = int(n_total * self.train_frac)
        n_train  = max(min(n_train, n_total - 10), 30)  # keep sane bounds

        X_raw    = _extract_raw(data)
        X_tr_raw = X_raw[:n_train]

        # Step 1 — winsorise on training data (no leakage)
        p = self.clip_pct * 100
        self._clip_lo = np.percentile(X_tr_raw, p,       axis=0)
        self._clip_hi = np.percentile(X_tr_raw, 100 - p, axis=0)

        X_tr_clip  = np.clip(X_tr_raw, self._clip_lo, self._clip_hi)
        X_all_clip = np.clip(X_raw,    self._clip_lo, self._clip_hi)

        # Step 2 — RobustScaler fitted on training only
        self.scaler  = RobustScaler()
        X_tr_sc      = self.scaler.fit_transform(X_tr_clip)
        X_all_sc     = self.scaler.transform(X_all_clip)

        # Step 3 — model selection
        best_k, self.model, self.bic_scores = _select_n_states(
            X_tr_sc,
            min_k        = self.min_states,
            max_k        = self.max_states,
            random_state = self.random_state,
            n_restarts   = self.n_restarts,
        )
        self.n_states = best_k

        # Step 4 — predict + smooth
        raw_all    = self.model.predict(X_all_sc)
        smooth_all = _smooth_states(raw_all, self.min_persist)

        # Step 5 — characterize on training only
        train_states      = smooth_all[:n_train]
        self.profiles     = _characterize_states(data.iloc[:n_train], train_states, best_k)
        self.state_labels = _auto_label_states(self.profiles)

        # Step 6 — permissions
        self.regime_permissions = _compute_regime_permissions(self.profiles, self.state_labels)

        self.train_cutoff  = data.index[n_train]
        self._cache_idx    = data.index
        self._cache_states = smooth_all
        return self

    # ------------------------------------------------------------------
    def predict(self, data: pd.DataFrame) -> np.ndarray:
        if (self._cache_idx is not None
                and len(data) == len(self._cache_idx)
                and data.index.equals(self._cache_idx)):
            states = self._cache_states
        else:
            if self.model is None or self.scaler is None or self._clip_lo is None or self._clip_hi is None:
                raise RuntimeError("RegimeDetector must be fit() before predict().")

            X_raw  = _extract_raw(data)
            X_clip = np.clip(X_raw, self._clip_lo, self._clip_hi)
            X_sc   = self.scaler.transform(X_clip)
            raw    = self.model.predict(X_sc)
            states = _smooth_states(raw, self.min_persist)

        return np.array([self.state_labels.get(int(s), "Neutral") for s in states])

    # ------------------------------------------------------------------
    def state_summary(self) -> pd.DataFrame:
        rows = []
        for s, lbl in sorted(self.state_labels.items()):
            p   = self.profiles[int(s)]
            alg, ash, sf = self.regime_permissions.get(lbl, (False, False, 0.0))
            edge = abs(p["mean_return"]) / max(p["std_return"], 1e-9)
            tstat = abs(p["mean_return"]) / (max(p["std_return"], 1e-9) / np.sqrt(max(int(p.get("n_obs", 0)), 1)))
            rows.append({
                "Regime Label":  lbl,
                "Mean Ret /bar": f"{p['mean_return']*100:+.4f}%",
                "Volatility":    f"{p['std_return']*100:.4f}%",
                "Edge Ratio":    f"{edge:.3f}",
                "t-stat":        f"{tstat:.2f}",
                "Win Rate":      f"{p['win_rate']*100:.1f}%",
                "Avg Duration":  f"{p['mean_duration']:.1f} bars",
                "% Time":        f"{p['pct_time']*100:.1f}%",
                "Bars":          int(p.get("n_obs", 0)),
                "Long ✓":        "✅" if alg else "—",
                "Short ✓":       "✅" if ash else "—",
                "Size":          f"{sf*100:.0f}%" if (alg or ash) else "0%",
            })
        return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════════════════
#  Backtester
# ══════════════════════════════════════════════════════════════════════════════

def run_backtest(
    data:            pd.DataFrame,
    detector:        RegimeDetector,
    initial_capital: float        = INITIAL_CAPITAL,
    leverage:        float        = LEVERAGE,
    cooldown_hours:  int          = COOLDOWN_HOURS,
    trail_stop_pct:  float | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Event-driven backtest. Entry is purely regime-driven — no extra filters.
    Exit triggers (in priority order each bar):
      1. Trailing stop  (intrabar High/Low fill at stop price)
      2. Regime exit    (regime no longer allows the direction)
    """
    df           = data.copy()
    df["Regime"] = detector.predict(df)
    df["Is_OOS"] = df.index >= detector.train_cutoff

    cash           = initial_capital
    position: dict | None = None
    last_exit_time = None
    equity_arr     = np.full(len(df), np.nan, dtype=float)
    trades: list[dict] = []

    def _close(xp: float, reason: str, ts: pd.Timestamp, is_oos: bool) -> None:
        nonlocal cash, position, last_exit_time
        ep = float(position["entry_price"])
        if position["direction"] == "long":
            raw_ret = (xp - ep) / ep
        else:
            raw_ret = (ep - xp) / ep

        pnl  = raw_ret * leverage * float(position["pos_cap"])
        cash = float(position["free_cash"]) + float(position["pos_cap"]) + pnl

        trades.append(dict(
            direction    = position["direction"].capitalize(),
            entry_time   = position["entry_time"],
            exit_time    = ts,
            entry_price  = ep,
            exit_price   = float(xp),
            pnl          = float(pnl),
            return_pct   = float(raw_ret * leverage * 100),
            exit_reason  = reason,
            regime_label = position["regime_label"],
            size_frac    = float(position["size_frac"]),
            is_oos       = bool(is_oos),
        ))
        last_exit_time = ts
        position = None

    for i, (ts, row) in enumerate(df.iterrows()):
        label                       = str(row["Regime"])
        allow_long, allow_short, sf = detector.regime_permissions.get(label, (False, False, 0.0))
        is_oos     = bool(row["Is_OOS"])
        near_close = (ts.hour, ts.minute) >= _SESSION_CLOSE

        # ── SESSION CLOSE: force-exit at 3:59 PM; block new entries ───────────
        if near_close and position is not None:
            _close(float(row["Close"]), "Session Close", ts, is_oos)

        # ── 1. TRAILING STOP ──────────────────────────────────────────────────
        if position is not None and trail_stop_pct is not None:
            hi = float(row["High"])
            lo = float(row["Low"])
            if position["direction"] == "long":
                position["trail_ref"] = max(float(position["trail_ref"]), hi)
                stp = float(position["trail_ref"]) * (1 - trail_stop_pct)
                if lo <= stp:
                    _close(stp, f"Trail Stop ({trail_stop_pct:.0%})", ts, is_oos)
            else:
                position["trail_ref"] = min(float(position["trail_ref"]), lo)
                stp = float(position["trail_ref"]) * (1 + trail_stop_pct)
                if hi >= stp:
                    _close(stp, f"Trail Stop ({trail_stop_pct:.0%})", ts, is_oos)

        # ── 2. REGIME EXIT ────────────────────────────────────────────────────
        if position is not None:
            exit_now = (
                (position["direction"] == "long"  and not allow_long) or
                (position["direction"] == "short" and not allow_short)
            )
            if exit_now:
                _close(float(row["Close"]), f"Regime → {label}", ts, is_oos)

        # ── 3. ENTRY ──────────────────────────────────────────────────────────
        if position is None and sf > 0 and not near_close:
            in_cd = (
                last_exit_time is not None
                and (ts - last_exit_time).total_seconds() / 3600 < cooldown_hours
            )
            if not in_cd:
                direction = ("long" if allow_long else "short" if allow_short else None)
                if direction:
                    pos_cap  = cash * sf
                    position = dict(
                        direction    = direction,
                        entry_price  = float(row["Close"]),
                        entry_time   = ts,
                        pos_cap      = float(pos_cap),
                        free_cash    = float(cash - pos_cap),
                        regime_label = label,
                        size_frac    = float(sf),
                        trail_ref    = float(row["Close"]),
                    )

        # ── 4. MARK-TO-MARKET ─────────────────────────────────────────────────
        if position is not None:
            cur = float(row["Close"])
            ep  = float(position["entry_price"])
            if position["direction"] == "long":
                mtm = (cur - ep) / ep
            else:
                mtm = (ep - cur) / ep

            equity_arr[i] = (
                float(position["free_cash"])
                + float(position["pos_cap"])
                + mtm * leverage * float(position["pos_cap"])
            )
        else:
            equity_arr[i] = float(cash)

    # ── Close open position at end of data ────────────────────────────────────
    if position is not None:
        _close(float(df.iloc[-1]["Close"]), "End of Data", df.index[-1], bool(df.iloc[-1]["Is_OOS"]))

    df["Equity"] = equity_arr
    _cols = [
        "direction", "entry_time", "exit_time", "entry_price", "exit_price",
        "pnl", "return_pct", "exit_reason", "regime_label", "size_frac", "is_oos"
    ]
    trades_df = pd.DataFrame(trades, columns=_cols) if trades else pd.DataFrame(columns=_cols)

    # ── Metrics ───────────────────────────────────────────────────────────────
    def _metrics(df_s: pd.DataFrame, t_s: pd.DataFrame, cap_s: float, cap_e: float) -> dict:
        eq = pd.Series(df_s["Equity"].dropna())
        rm = eq.expanding().max()
        dd = float(((eq - rm) / rm * 100).min()) if len(eq) > 1 else 0.0

        tr = (cap_e - cap_s) / cap_s * 100 if cap_s else 0.0
        bh = ((float(df_s["Close"].iloc[-1]) - float(df_s["Close"].iloc[0]))
              / float(df_s["Close"].iloc[0]) * 100) if len(df_s) > 0 else 0.0
        wr = float((t_s["pnl"] > 0).mean() * 100) if len(t_s) else 0.0

        return dict(
            total_return=tr,
            bah_return=bh,
            alpha=tr - bh,
            win_rate=wr,
            max_drawdown=dd,
            n_trades=len(t_s),
            n_long=int((t_s["direction"] == "Long").sum()) if len(t_s) else 0,
            n_short=int((t_s["direction"] == "Short").sum()) if len(t_s) else 0,
        )

    is_mask  = ~df["Is_OOS"]
    oos_mask = df["Is_OOS"]
    t_is     = trades_df[~trades_df["is_oos"]] if len(trades_df) else trades_df
    t_oos    = trades_df[trades_df["is_oos"]]  if len(trades_df) else trades_df

    is_eq       = df.loc[is_mask,  "Equity"].dropna()
    oos_eq      = df.loc[oos_mask, "Equity"].dropna()
    is_cap_end  = float(is_eq.iloc[-1])  if len(is_eq)  else initial_capital
    oos_cap_end = float(oos_eq.iloc[-1]) if len(oos_eq) else is_cap_end

    m_all = _metrics(df,           trades_df, initial_capital, cash)
    m_is  = _metrics(df[is_mask],  t_is,      initial_capital, is_cap_end)
    m_oos = _metrics(df[oos_mask], t_oos,     is_cap_end,      oos_cap_end)

    metrics = {
        **{f"all_{k}": v for k, v in m_all.items()},
        **{f"is_{k}":  v for k, v in m_is.items()},
        **{f"oos_{k}": v for k, v in m_oos.items()},
        "final_capital": float(cash),
        "train_cutoff":  detector.train_cutoff,
        "n_hmm_states":  detector.n_states,
        # convenience aliases
        "total_return":  m_all["total_return"],
        "bah_return":    m_all["bah_return"],
        "alpha":         m_all["alpha"],
        "win_rate":      m_all["win_rate"],
        "max_drawdown":  m_all["max_drawdown"],
        "n_trades":      m_all["n_trades"],
        "n_long":        m_all["n_long"],
        "n_short":       m_all["n_short"],
    }
    return df, trades_df, metrics