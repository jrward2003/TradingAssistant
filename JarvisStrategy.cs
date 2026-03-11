#region Using declarations
using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.ComponentModel.DataAnnotations;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using NinjaTrader.Cbi;
using NinjaTrader.Data;
using NinjaTrader.NinjaScript;
#endregion

// JarvisStrategy.cs  v5
// ----------------------
// Key fixes vs v4:
// 1) TryAutoReload no longer fast-forwards nextIdx past a freshly written
//    live-signal row.  When IsLiveSignalMode=true the file is always
//    overwritten (1 row), so we reset nextIdx=0 on every reload instead
//    of taking Max(old, new).
// 2) LoadTradesFromCsv returns an empty list (not throws) when the CSV
//    has only a header row — this is the "no trade" signal from Python.
// 3) OnBarUpdate skips SkipMissedEntriesIfNeeded when IsLiveSignalMode=true
//    so the single forward row is never consumed by the skip loop.
// 4) Default TradePlanFileName changed to jarvis_live_signal.csv.
// 5) Default TimeToleranceSeconds raised to 600.

namespace NinjaTrader.NinjaScript.Strategies
{
    public class JarvisStrategy : Strategy
    {
        #region Inputs

        [NinjaScriptProperty]
        [Display(Name = "UseAutoTradePlanPath", Description = "RECOMMENDED: Keep true. Path is built automatically as ExportDataRoot + instrument (from data series) + timeframe (from data series) + TradePlanFileName. Set false only to override with a manual TradePlanCsvPath.", Order = 1, GroupName = "Jarvis")]
        public bool UseAutoTradePlanPath { get; set; } = true;

        [NinjaScriptProperty]
        [Display(Name = "ExportDataRoot", Description = "Root ExportData folder. Example: C:\\Users\\Jason\\Desktop\\TradingBot\\ExportData", Order = 2, GroupName = "Jarvis")]
        public string ExportDataRoot { get; set; } = @"C:\Users\Jason\Desktop\TradingBot\ExportData";

        [NinjaScriptProperty]
        [Display(Name = "TradePlanFileName", Description = "CSV filename inside the auto-built folder (ExportDataRoot/Instrument/Timeframe/). Default: jarvis_live_signal.csv for live trading or jarvis_trades.csv for historical replay.", Order = 3, GroupName = "Jarvis")]
        public string TradePlanFileName { get; set; } = "jarvis_live_signal.csv";

        [NinjaScriptProperty]
        [Display(Name = "TradePlanCsvPath", Description = "MANUAL OVERRIDE — only used when UseAutoTradePlanPath=false. Leave blank when using auto path.", Order = 4, GroupName = "Jarvis")]
        public string TradePlanCsvPath { get; set; } = "";

        [NinjaScriptProperty]
        [Display(Name = "IsLiveSignalMode", Description = "Set true when using jarvis_live_signal.csv (single-row, always overwritten). Resets nextIdx=0 on every reload instead of fast-forwarding past the new row.", Order = 5, GroupName = "Jarvis")]
        public bool IsLiveSignalMode { get; set; } = true;

        [NinjaScriptProperty]
        [Display(Name = "TimeToleranceSeconds", Description = "Allowed timestamp mismatch (seconds) when matching entry/exit times.", Order = 6, GroupName = "Jarvis")]
        public int TimeToleranceSeconds { get; set; } = 600;

        [NinjaScriptProperty]
        [Display(Name = "EnableExitReplay", Description = "If true, use ExitTime to exit trades.", Order = 7, GroupName = "Jarvis")]
        public bool EnableExitReplay { get; set; } = true;

        [NinjaScriptProperty]
        [Display(Name = "SkipMissedTrades", Description = "Skip trades whose EntryTime is too far in the past. Automatically disabled in IsLiveSignalMode.", Order = 8, GroupName = "Jarvis")]
        public bool SkipMissedTrades { get; set; } = false;

        // ---- Contracts control
        [NinjaScriptProperty]
        [Display(Name = "UseCsvQty", Description = "If true, use Qty from CSV when available; otherwise use FixedQty.", Order = 9, GroupName = "Risk")]
        public bool UseCsvQty { get; set; } = true;

        [NinjaScriptProperty]
        [Display(Name = "FixedQty", Description = "Fallback quantity when UseCsvQty is false or CSV qty is missing.", Order = 10, GroupName = "Risk")]
        public int FixedQty { get; set; } = 1;

        // ---- Session PnL limits
        [NinjaScriptProperty]
        [Display(Name = "EnableSessionPnLLimits", Description = "Enable profit/loss limits that reset each session.", Order = 11, GroupName = "Limits")]
        public bool EnableSessionPnLLimits { get; set; } = true;

        [NinjaScriptProperty]
        [Display(Name = "SessionProfitLimit", Description = "Stop new trades once session realized PnL >= this value. 0 disables.", Order = 12, GroupName = "Limits")]
        public double SessionProfitLimit { get; set; } = 0;

        [NinjaScriptProperty]
        [Display(Name = "SessionLossLimit", Description = "Stop new trades once session realized PnL <= -this value. 0 disables.", Order = 13, GroupName = "Limits")]
        public double SessionLossLimit { get; set; } = 0;

        [NinjaScriptProperty]
        [Display(Name = "FlattenOnLimitBreach", Description = "Flatten open position if session PnL breaches limit.", Order = 14, GroupName = "Limits")]
        public bool FlattenOnLimitBreach { get; set; } = false;

        // ---- Auto reload
        [NinjaScriptProperty]
        [Display(Name = "AutoReloadSeconds", Description = "Reload trade plan when file changes (0 disables). Uses wall-clock time.", Order = 20, GroupName = "Jarvis")]
        public int AutoReloadSeconds { get; set; } = 10;

        // ---- Missed trade logging
        [NinjaScriptProperty]
        [Display(Name = "LogMissedTradesToCsv", Description = "Append missed entries/exits to jarvis_missed.csv.", Order = 21, GroupName = "Debug")]
        public bool LogMissedTradesToCsv { get; set; } = true;

        [NinjaScriptProperty]
        [Display(Name = "HeartbeatEachBar", Description = "Print a status line once per bar in realtime.", Order = 22, GroupName = "Debug")]
        public bool HeartbeatEachBar { get; set; } = true;

        [NinjaScriptProperty]
        [Display(Name = "RequireRealtimeForEntry", Description = "Entries only fire on live realtime bars. Set false only for Strategy Analyzer backtesting.", Order = 23, GroupName = "Jarvis")]
        public bool RequireRealtimeForEntry { get; set; } = true;

        // ---- Time parsing
        public enum JarvisTimeKind { Unspecified, Local, Utc }

        [NinjaScriptProperty]
        [Display(Name = "TimeKind", Description = "How to interpret timestamps: Unspecified, Local, Utc.", Order = 14, GroupName = "Parsing")]
        public JarvisTimeKind TimeKind { get; set; } = JarvisTimeKind.Unspecified;

        [NinjaScriptProperty]
        [Display(Name = "AllowedDateFormats", Description = "Pipe-separated formats. Example: yyyy-MM-dd HH:mm:ss|M/d/yyyy H:mm", Order = 15, GroupName = "Parsing")]
        public string AllowedDateFormats { get; set; } = "yyyy-MM-dd HH:mm:ss|yyyy-MM-dd HH:mm|M/d/yyyy H:mm:ss|M/d/yyyy H:mm|MM/dd/yyyy HH:mm:ss|MM/dd/yyyy HH:mm";

        [NinjaScriptProperty]
        [Display(Name = "VerboseLog", Description = "Print key events (load counts, matches, skips, limit hits).", Order = 16, GroupName = "Debug")]
        public bool VerboseLog { get; set; } = true;

        #endregion

        #region Internal types

        public enum JarvisSide { Long, Short }

        private class JarvisTrade
        {
            public DateTime  EntryTime;
            public DateTime? ExitTime;
            public JarvisSide Side;
            public int        Qty;
            public double     StopLoss     = double.NaN;
            public double     ProfitTarget = double.NaN;
            public string     RawLine;

            public override string ToString() =>
                $"Entry={EntryTime:yyyy-MM-dd HH:mm:ss}, " +
                $"Exit={(ExitTime.HasValue ? ExitTime.Value.ToString("yyyy-MM-dd HH:mm:ss") : "null")}, " +
                $"Side={Side}, Qty={Qty}";
        }

        #endregion

        #region State

        private List<JarvisTrade> _trades    = new List<JarvisTrade>();
        private int               _nextIdx   = 0;
        private DateTime          _lastBarTime = Core.Globals.MinDate;
        private JarvisTrade       _activeTrade = null;
        private bool              _loadedOk    = false;
        private string[]          _dateFormats = Array.Empty<string>();

        // Session PnL
        private double _sessionStartCumProfit = 0.0;
        private bool   _blockedByLimits       = false;

        // Auto reload
        private DateTime _nextReloadWallClock = Core.Globals.MinDate;
        private DateTime _lastFileWriteTime   = Core.Globals.MinDate;

        // Missed tracking
        private int    _missedEntries   = 0;
        private int    _missedExits     = 0;
        private string _lastMissedEntry = "";
        private string _lastMissedExit  = "";

        // Path cache
        private string _resolvedPath  = null;
        private string _missedLogPath = null;

        // Heartbeat
        private DateTime _lastHeartbeatBar = Core.Globals.MinDate;

        // File lock
        private readonly object _fileLock = new object();

        #endregion

        #region Ninja plumbing

        protected override void OnStateChange()
        {
            if (State == State.SetDefaults)
            {
                Name                         = "JarvisStrategy";
                Calculate                    = Calculate.OnBarClose;
                EntriesPerDirection          = 1;
                EntryHandling                = EntryHandling.AllEntries;
                IsExitOnSessionCloseStrategy = false;
                IsUnmanaged                  = false;
                DefaultQuantity              = 1;
            }
            else if (State == State.Configure)
            {
                _dateFormats = (AllowedDateFormats ?? "")
                    .Split(new[] { '|' }, StringSplitOptions.RemoveEmptyEntries)
                    .Select(s => s.Trim())
                    .Where(s => s.Length > 0)
                    .ToArray();
            }
            else if (State == State.DataLoaded)
            {
                _trades.Clear();
                _nextIdx     = 0;
                _activeTrade = null;
                _loadedOk    = false;

                _sessionStartCumProfit = 0.0;
                _blockedByLimits       = false;

                _missedEntries   = 0;
                _missedExits     = 0;
                _lastMissedEntry = "";
                _lastMissedExit  = "";

                _nextReloadWallClock = DateTime.Now.AddSeconds(Math.Max(1, AutoReloadSeconds));
                _lastFileWriteTime   = Core.Globals.MinDate;

                try
                {
                    _resolvedPath  = ResolveTradePlanPath();
                    _missedLogPath = BuildMissedLogPath(_resolvedPath);

                    _trades   = LoadTradesFromCsv(_resolvedPath).OrderBy(t => t.EntryTime).ToList();
                    _loadedOk = true;   // empty list is valid — means "no signal yet"

                    if (VerboseLog)
                        Print($"[JarvisReplay] Loaded trades: {_trades.Count} from {_resolvedPath}");
                }
                catch (Exception ex)
                {
                    Print($"[JarvisReplay] ERROR loading CSV: {ex.Message}");
                    _loadedOk = false;
                }
            }
        }

        protected override void OnBarUpdate()
        {
            if (!_loadedOk) return;
            if (CurrentBar < BarsRequiredToTrade) return;

            DateTime barTime = Times[0][0];

            // Reset limits at start of session
            if (Bars.IsFirstBarOfSession)
                ResetSessionLimits(barTime);

            // Wall-clock reload schedule
            if (AutoReloadSeconds > 0 && DateTime.Now >= _nextReloadWallClock)
            {
                _nextReloadWallClock = DateTime.Now.AddSeconds(Math.Max(1, AutoReloadSeconds));
                TryAutoReload();
            }

            // Only process forward-moving bar times
            if (_lastBarTime != Core.Globals.MinDate && barTime < _lastBarTime)
                return;
            _lastBarTime = barTime;

            // Update limit block
            if (EnableSessionPnLLimits)
                UpdateLimitState(barTime);

            // Optional flatten on limit breach
            if (EnableSessionPnLLimits && FlattenOnLimitBreach && _blockedByLimits
                && Position.MarketPosition != MarketPosition.Flat)
            {
                if (Position.MarketPosition == MarketPosition.Long)
                    ExitLong("JarvisLimitFlatten", "JarvisLong");
                else if (Position.MarketPosition == MarketPosition.Short)
                    ExitShort("JarvisLimitFlatten", "JarvisShort");
            }

            // Handle exit replay first
            if (EnableExitReplay && _activeTrade != null)
                TryReplayExit(barTime);

            // Heartbeat
            if (HeartbeatEachBar && State == State.Realtime && barTime != _lastHeartbeatBar)
            {
                _lastHeartbeatBar = barTime;
                PrintHeartbeat(barTime);
            }

            // Nothing pending
            if (_nextIdx >= _trades.Count && _activeTrade == null)
                return;

            // Entry gating
            if (Position.MarketPosition == MarketPosition.Flat && _activeTrade == null)
            {
                if (EnableSessionPnLLimits && _blockedByLimits)
                    return;

                // SkipMissedTrades is disabled automatically in live-signal mode
                // because the single-row file is always fresh — skipping would
                // consume the only row before TryReplayEntry can see it.
                bool doSkip = SkipMissedTrades && !IsLiveSignalMode;
                if (doSkip)
                    SkipMissedEntriesIfNeeded(barTime);

                TryReplayEntry(barTime);
            }
        }

        #endregion

        #region TradePlan path resolution + auto reload

        private string ResolveTradePlanPath()
        {
            if (!UseAutoTradePlanPath)
            {
                if (string.IsNullOrWhiteSpace(TradePlanCsvPath))
                    throw new ArgumentException("TradePlanCsvPath is empty. Either enable UseAutoTradePlanPath or enter a full CSV path.");
                Print($"[JarvisReplay] PATH (manual): {TradePlanCsvPath} | exists={File.Exists(TradePlanCsvPath)}");
                return TradePlanCsvPath;
            }

            string root = (ExportDataRoot ?? "").Trim();
            if (string.IsNullOrWhiteSpace(root))
                throw new ArgumentException("ExportDataRoot is empty.");

            // Use MasterInstrument.Name only — gives the bare symbol ("NQ", "ES", etc.)
            // Never use FullName ("NQ MAR26") as that is not a folder on disk.
            string inst = Instrument?.MasterInstrument?.Name;
            if (string.IsNullOrWhiteSpace(inst))
                throw new InvalidOperationException("Instrument name not available to build auto path.");

            string tf   = GetTimeframeFolderName();
            string path = Path.Combine(root, inst, tf, TradePlanFileName);
            Print($"[JarvisReplay] PATH: {path} | exists={File.Exists(path)}");

            return path;
        }

        private string BuildMissedLogPath(string tradePlanPath)
        {
            try   { return Path.Combine(Path.GetDirectoryName(tradePlanPath), "jarvis_missed.csv"); }
            catch { return null; }
        }

        private void TryAutoReload()
        {
            // File never changes during a backtest; skip to avoid fast-forwarding
            // _nextIdx past trades that haven't fired yet.
            if (State == State.Historical) return;

            try
            {
                string path = _resolvedPath ?? ResolveTradePlanPath();
                if (!File.Exists(path)) return;

                DateTime wt = File.GetLastWriteTime(path);
                if (_lastFileWriteTime != Core.Globals.MinDate && wt <= _lastFileWriteTime)
                    return;

                _lastFileWriteTime = wt;

                // LoadTradesFromCsv now returns empty list (not throws) for header-only files
                var newTrades = LoadTradesFromCsv(path).OrderBy(t => t.EntryTime).ToList();

                // Preserve active trade across reloads
                if (_activeTrade != null)
                {
                    var match = newTrades.FirstOrDefault(x =>
                        x.EntryTime == _activeTrade.EntryTime &&
                        x.Side      == _activeTrade.Side);
                    if (match != null)
                        _activeTrade = match;
                }

                _trades = newTrades;

                if (IsLiveSignalMode)
                {
                    // Live-signal file is always a single fresh row written by Python
                    // just before this reload fires.  Always restart from index 0 so
                    // the new row is not skipped.
                    _nextIdx = 0;
                }
                else
                {
                    // Historical multi-row file: fast-forward past rows that are
                    // definitively in the past (older than barTime - tolerance).
                    DateTime nowBar = Times[0][0];
                    int newIdx = 0;
                    while (newIdx < newTrades.Count
                           && newTrades[newIdx].EntryTime < nowBar.AddSeconds(-TimeToleranceSeconds))
                        newIdx++;
                    _nextIdx = Math.Max(_nextIdx, newIdx);
                }

                if (VerboseLog)
                    Print($"[JarvisReplay] AutoReload: trades={_trades.Count}, nextIdx={_nextIdx}, fileTime={wt:yyyy-MM-dd HH:mm:ss}");
            }
            catch (Exception ex)
            {
                Print($"[JarvisReplay] AutoReload ERROR: {ex.Message}");
            }
        }

        private string GetTimeframeFolderName()
        {
            if (BarsPeriod.BarsPeriodType == BarsPeriodType.Minute) return $"{BarsPeriod.Value}m";
            if (BarsPeriod.BarsPeriodType == BarsPeriodType.Second) return $"{BarsPeriod.Value}s";
            if (BarsPeriod.BarsPeriodType == BarsPeriodType.Day)    return $"{BarsPeriod.Value}d";
            if (BarsPeriod.BarsPeriodType == BarsPeriodType.Week)   return $"{BarsPeriod.Value}w";
            if (BarsPeriod.BarsPeriodType == BarsPeriodType.Month)  return $"{BarsPeriod.Value}mo";
            return $"{BarsPeriod.Value}{BarsPeriod.BarsPeriodType}";
        }

        #endregion

        #region Session limits

        private void ResetSessionLimits(DateTime barTime)
        {
            _sessionStartCumProfit = SystemPerformance.AllTrades.TradesPerformance.Currency.CumProfit;
            _blockedByLimits = false;
            if (VerboseLog)
                Print($"[JarvisReplay] Session reset @ {barTime:yyyy-MM-dd HH:mm:ss} | baselineCumProfit={_sessionStartCumProfit:F2}");
        }

        private double GetSessionRealizedPnL()
        {
            double cum = SystemPerformance.AllTrades.TradesPerformance.Currency.CumProfit;
            return cum - _sessionStartCumProfit;
        }

        private double GetSessionTotalPnLIncludingUnrealized()
        {
            double realized = GetSessionRealizedPnL();
            double unreal   = Position.GetUnrealizedProfitLoss(PerformanceUnit.Currency, Close[0]);
            return realized + unreal;
        }

        private void UpdateLimitState(DateTime barTime)
        {
            if (_blockedByLimits) return;

            double realized = GetSessionRealizedPnL();
            bool hitProfit  = SessionProfitLimit > 0 && realized >=  SessionProfitLimit;
            bool hitLoss    = SessionLossLimit   > 0 && realized <= -SessionLossLimit;

            if (hitProfit || hitLoss)
            {
                _blockedByLimits = true;
                if (VerboseLog)
                {
                    string which = hitProfit ? "PROFIT" : "LOSS";
                    Print($"[JarvisReplay] LIMIT HIT ({which}) @ {barTime:yyyy-MM-dd HH:mm:ss} | sessionRealized={realized:F2}");
                }
            }
        }

        #endregion

        #region Entry/Exit Replay

        private int ResolveQty(JarvisTrade t)
        {
            int csvQty = t?.Qty ?? 0;
            if (UseCsvQty && csvQty > 0) return csvQty;
            if (FixedQty > 0)            return FixedQty;
            return Math.Max(1, DefaultQuantity);
        }

        private void TryReplayEntry(DateTime barTime)
        {
            if (RequireRealtimeForEntry && State == State.Historical) return;
            if (_nextIdx >= _trades.Count) return;

            JarvisTrade t = _trades[_nextIdx];

            if (IsTimeMatch(barTime, t.EntryTime, TimeToleranceSeconds))
            {
                int qty = ResolveQty(t);

                // Apply ATR-based stop and target from CSV if available.
                // These act as a safety net alongside the time-based exit.
                if (!double.IsNaN(t.StopLoss) && !double.IsNaN(t.ProfitTarget))
                {
                    SetStopLoss("JarvisLong",  CalculationMode.Price, t.StopLoss,     false);
                    SetStopLoss("JarvisShort", CalculationMode.Price, t.StopLoss,     false);
                    SetProfitTarget("JarvisLong",  CalculationMode.Price, t.ProfitTarget);
                    SetProfitTarget("JarvisShort", CalculationMode.Price, t.ProfitTarget);
                }

                if (t.Side == JarvisSide.Long)
                    EnterLong(qty, "JarvisLong");
                else
                    EnterShort(qty, "JarvisShort");

                _activeTrade = t;

                if (VerboseLog)
                    Print($"[JarvisReplay] ENTRY match @ {barTime:yyyy-MM-dd HH:mm:ss} -> {_activeTrade} stop={t.StopLoss} target={t.ProfitTarget}");

                _nextIdx++;
            }
        }

        private void TryReplayExit(DateTime barTime)
        {
            if (_activeTrade == null)              return;
            if (!_activeTrade.ExitTime.HasValue)   return;

            DateTime exitTime = _activeTrade.ExitTime.Value;

            if (IsTimeMatch(barTime, exitTime, TimeToleranceSeconds))
            {
                if (Position.MarketPosition == MarketPosition.Long)
                    ExitLong("JarvisExit", "JarvisLong");
                else if (Position.MarketPosition == MarketPosition.Short)
                    ExitShort("JarvisExit", "JarvisShort");

                if (VerboseLog)
                    Print($"[JarvisReplay] EXIT match @ {barTime:yyyy-MM-dd HH:mm:ss} -> {_activeTrade}");

                _activeTrade = null;
            }
            else if (barTime > exitTime.AddSeconds(TimeToleranceSeconds))
            {
                if (Position.MarketPosition == MarketPosition.Long)
                    ExitLong("JarvisExitLate", "JarvisLong");
                else if (Position.MarketPosition == MarketPosition.Short)
                    ExitShort("JarvisExitLate", "JarvisShort");

                _missedExits++;
                _lastMissedExit = $"{_activeTrade.EntryTime:yyyy-MM-dd HH:mm:ss} {_activeTrade.Side} plannedExit={exitTime:yyyy-MM-dd HH:mm:ss}";
                if (VerboseLog)
                    Print($"[JarvisReplay] EXIT missed; forcing exit @ {barTime:yyyy-MM-dd HH:mm:ss} -> {_lastMissedExit}");

                LogMissed("MissedExit", barTime, _activeTrade.EntryTime, exitTime,
                          _activeTrade.Side, ResolveQty(_activeTrade), _lastMissedExit);

                _activeTrade = null;
            }
        }

        private void SkipMissedEntriesIfNeeded(DateTime barTime)
        {
            while (_nextIdx < _trades.Count)
            {
                JarvisTrade t = _trades[_nextIdx];
                if (barTime > t.EntryTime.AddSeconds(TimeToleranceSeconds))
                {
                    _missedEntries++;
                    _lastMissedEntry = $"{t.EntryTime:yyyy-MM-dd HH:mm:ss} {t.Side} Qty={ResolveQty(t)}";
                    if (VerboseLog)
                        Print($"[JarvisReplay] SKIP missed entry #{_missedEntries} -> {_lastMissedEntry} (bar={barTime:yyyy-MM-dd HH:mm:ss})");

                    LogMissed("MissedEntry", barTime, t.EntryTime, t.ExitTime,
                              t.Side, ResolveQty(t), "Entry time passed beyond tolerance");
                    _nextIdx++;
                    continue;
                }
                break;
            }
        }

        private bool IsTimeMatch(DateTime a, DateTime b, int tolSeconds)
            => Math.Abs((a - b).TotalSeconds) <= tolSeconds;

        #endregion

        #region Heartbeat / status

        private void PrintHeartbeat(DateTime barTime)
        {
            try
            {
                JarvisTrade next   = _nextIdx < _trades.Count ? _trades[_nextIdx] : null;
                string nextStr     = next != null
                    ? $"{next.EntryTime:yyyy-MM-dd HH:mm:ss} {next.Side} qty={ResolveQty(next)}"
                    : "none";
                double realized    = EnableSessionPnLLimits ? GetSessionRealizedPnL() : 0.0;
                string act         = _activeTrade != null ? $"{_activeTrade.EntryTime:HH:mm} {_activeTrade.Side}" : "flat";
                string block       = EnableSessionPnLLimits && _blockedByLimits ? "BLOCKED" : "ok";

                Print($"[JarvisReplay] STATUS bar={barTime:yyyy-MM-dd HH:mm:ss} next={nextStr} " +
                      $"active={act} pnl={realized:F2} limits={block} " +
                      $"missedE={_missedEntries} missedX={_missedExits}");
            }
            catch { }
        }

        #endregion

        #region Missed CSV logging

        private void LogMissed(string kind, DateTime barTime, DateTime entryTime,
                               DateTime? exitTime, JarvisSide side, int qty, string note)
        {
            if (!LogMissedTradesToCsv) return;
            if (string.IsNullOrWhiteSpace(_missedLogPath)) return;

            try
            {
                lock (_fileLock)
                {
                    bool exists = File.Exists(_missedLogPath);
                    using (var fs = new FileStream(_missedLogPath, FileMode.Append,
                                                   FileAccess.Write, FileShare.ReadWrite))
                    using (var sw = new StreamWriter(fs, Encoding.UTF8))
                    {
                        if (!exists)
                            sw.WriteLine("Kind,BarTime,EntryTime,ExitTime,Side,Qty,Note");

                        sw.WriteLine(string.Format(CultureInfo.InvariantCulture,
                            "{0},{1},{2},{3},{4},{5},{6}",
                            EscapeCsv(kind),
                            EscapeCsv(barTime.ToString("yyyy-MM-dd HH:mm:ss",  CultureInfo.InvariantCulture)),
                            EscapeCsv(entryTime.ToString("yyyy-MM-dd HH:mm:ss", CultureInfo.InvariantCulture)),
                            EscapeCsv(exitTime.HasValue
                                ? exitTime.Value.ToString("yyyy-MM-dd HH:mm:ss", CultureInfo.InvariantCulture)
                                : ""),
                            EscapeCsv(side.ToString()),
                            qty,
                            EscapeCsv(note ?? "")));
                        sw.Flush();
                    }
                }
            }
            catch (Exception ex)
            {
                if (VerboseLog)
                    Print($"[JarvisReplay] MissedLog ERROR: {ex.Message}");
            }
        }

        private string EscapeCsv(string s)
        {
            if (s == null) return "";
            if (s.Contains(",") || s.Contains("\"") || s.Contains("\n") || s.Contains("\r"))
                return "\"" + s.Replace("\"", "\"\"") + "\"";
            return s;
        }

        #endregion

        #region CSV Parsing (robust)

        private List<JarvisTrade> LoadTradesFromCsv(string path)
        {
            if (string.IsNullOrWhiteSpace(path))
                throw new ArgumentException("Trade plan path is empty.");

            if (!File.Exists(path))
                throw new FileNotFoundException("Trade plan CSV not found.", path);

            var lines = File.ReadAllLines(path);

            // FIX: header-only file means "no signal" — return empty list, do not throw.
            // Python writes an empty file when the current regime has no edge.
            if (lines.Length < 2)
                return new List<JarvisTrade>();

            int headerLineIndex = FindHeaderLineIndex(lines);
            if (headerLineIndex < 0)
                throw new InvalidOperationException("Could not find a header line in the CSV.");

            var header = SplitCsvLine(lines[headerLineIndex]);
            var map    = BuildHeaderMap(header);

            int idxEntry  = FindColumn(map, new[] { "entrytime", "entry_time", "entry", "time", "timestamp" }, required: true);
            int idxSide   = FindColumn(map, new[] { "side", "direction", "dir", "signal" },                    required: true);
            int idxExit   = FindColumn(map, new[] { "exittime", "exit_time", "exit", "closetime" },             required: false);
            int idxQty    = FindColumn(map, new[] { "qty", "quantity", "contracts", "size" },                   required: false);
            int idxStop   = FindColumn(map, new[] { "stoploss", "stop_loss", "stop" },                         required: false);
            int idxTarget = FindColumn(map, new[] { "profittarget", "profit_target", "target", "take_profit" }, required: false);

            var result = new List<JarvisTrade>();

            for (int i = headerLineIndex + 1; i < lines.Length; i++)
            {
                string line = lines[i];
                if (string.IsNullOrWhiteSpace(line)) continue;

                var fields = SplitCsvLine(line);
                if (fields.Count < Math.Max(idxEntry, idxSide) + 1) continue;

                string sEntry  = GetField(fields, idxEntry);
                string sSide   = GetField(fields, idxSide);
                string sExit   = idxExit   >= 0 ? GetField(fields, idxExit)   : null;
                string sQty    = idxQty    >= 0 ? GetField(fields, idxQty)    : null;
                string sStop   = idxStop   >= 0 ? GetField(fields, idxStop)   : null;
                string sTarget = idxTarget >= 0 ? GetField(fields, idxTarget) : null;

                if (string.IsNullOrWhiteSpace(sEntry) || string.IsNullOrWhiteSpace(sSide))
                    continue;

                DateTime entry;
                try   { entry = ParseDateTimeFlexible(sEntry); }
                catch { continue; }

                DateTime? exit = null;
                if (!string.IsNullOrWhiteSpace(sExit))
                {
                    try   { exit = ParseDateTimeFlexible(sExit); }
                    catch { exit = null; }
                }

                JarvisSide side;
                try   { side = ParseSide(sSide); }
                catch { continue; }

                int qty = 0;
                if (!string.IsNullOrWhiteSpace(sQty))
                    int.TryParse(sQty.Trim(), NumberStyles.Integer, CultureInfo.InvariantCulture, out qty);

                double stopLoss = double.NaN;
                if (!string.IsNullOrWhiteSpace(sStop))
                    double.TryParse(sStop.Trim(), NumberStyles.Any, CultureInfo.InvariantCulture, out stopLoss);

                double profitTarget = double.NaN;
                if (!string.IsNullOrWhiteSpace(sTarget))
                    double.TryParse(sTarget.Trim(), NumberStyles.Any, CultureInfo.InvariantCulture, out profitTarget);

                if (exit.HasValue && exit.Value < entry)
                    exit = null;

                result.Add(new JarvisTrade
                {
                    EntryTime    = entry,
                    ExitTime     = exit,
                    Side         = side,
                    Qty          = qty,
                    StopLoss     = stopLoss,
                    ProfitTarget = profitTarget,
                    RawLine      = line,
                });
            }

            // Header-only or all rows unparseable → empty list (not an error)
            return result;
        }

        private int FindHeaderLineIndex(string[] lines)
        {
            for (int i = 0; i < Math.Min(lines.Length, 50); i++)
            {
                string l = lines[i];
                if (string.IsNullOrWhiteSpace(l)) continue;

                var lower = SplitCsvLine(l).Select(s => s.Trim().Trim('"').ToLowerInvariant()).ToList();
                bool hasEntry = lower.Any(f => f.Contains("entry"));
                bool hasSide  = lower.Any(f => f == "side" || f.Contains("direction") || f.Contains("dir"));
                if (hasEntry && hasSide) return i;
            }
            return -1;
        }

        private Dictionary<string, int> BuildHeaderMap(List<string> headerFields)
        {
            var map = new Dictionary<string, int>(StringComparer.InvariantCultureIgnoreCase);
            for (int i = 0; i < headerFields.Count; i++)
            {
                string key = (headerFields[i] ?? "").Trim().Trim('"');
                if (!string.IsNullOrWhiteSpace(key) && !map.ContainsKey(key))
                    map[key] = i;
            }
            return map;
        }

        private int FindColumn(Dictionary<string, int> headerMap, string[] candidates, bool required)
        {
            foreach (var cand in candidates)
            {
                var match = headerMap.Keys.FirstOrDefault(k => NormalizeHeader(k) == NormalizeHeader(cand));
                if (match != null) return headerMap[match];
            }
            foreach (var cand in candidates)
            {
                string nc   = NormalizeHeader(cand);
                var match   = headerMap.Keys.FirstOrDefault(k => NormalizeHeader(k).Contains(nc));
                if (match != null) return headerMap[match];
            }
            if (required)
                throw new InvalidOperationException($"Required column not found. Tried: {string.Join(", ", candidates)}");
            return -1;
        }

        private string NormalizeHeader(string s)
        {
            if (s == null) return "";
            return new string(s.ToLowerInvariant().Where(char.IsLetterOrDigit).ToArray());
        }

        private List<string> SplitCsvLine(string line)
        {
            var  res      = new List<string>();
            bool inQuotes = false;
            var  cur      = new StringBuilder();

            foreach (char c in line ?? "")
            {
                if (c == '"')
                {
                    inQuotes = !inQuotes;
                }
                else if (c == ',' && !inQuotes)
                {
                    res.Add(cur.ToString());
                    cur.Clear();
                }
                else
                {
                    cur.Append(c);
                }
            }
            res.Add(cur.ToString());
            return res;
        }

        private string GetField(List<string> fields, int idx)
        {
            if (idx < 0 || idx >= fields.Count) return null;
            return (fields[idx] ?? "").Trim().Trim('"');
        }

        private JarvisSide ParseSide(string s)
        {
            if (string.IsNullOrWhiteSpace(s))
                throw new InvalidOperationException("Side value is blank.");

            string x = s.Trim().Trim('"').ToLowerInvariant();
            if (x == "long"  || x == "buy"  || x == "b"  || x == "1"  || x.Contains("long"))  return JarvisSide.Long;
            if (x == "short" || x == "sell" || x == "s"  || x == "-1" || x.Contains("short")) return JarvisSide.Short;

            throw new InvalidOperationException($"Unknown Side value: '{s}'");
        }

        private DateTime ParseDateTimeFlexible(string s)
        {
            if (string.IsNullOrWhiteSpace(s))
                throw new InvalidOperationException("DateTime string is blank.");

            s = s.Trim().Trim('"');
            DateTimeStyles styles = DateTimeStyles.AllowWhiteSpaces;

            if (_dateFormats?.Length > 0)
            {
                if (DateTime.TryParseExact(s, _dateFormats, CultureInfo.InvariantCulture, styles, out var dt1))
                    return ApplyKind(dt1);
            }
            if (DateTime.TryParse(s, CultureInfo.InvariantCulture, styles, out var dt2)) return ApplyKind(dt2);
            if (DateTime.TryParse(s, CultureInfo.CurrentCulture,   styles, out var dt3)) return ApplyKind(dt3);

            throw new InvalidOperationException($"Could not parse DateTime: '{s}'");
        }

        private DateTime ApplyKind(DateTime dt)
        {
            switch (TimeKind)
            {
                case JarvisTimeKind.Utc:   return DateTime.SpecifyKind(dt, DateTimeKind.Utc);
                case JarvisTimeKind.Local: return DateTime.SpecifyKind(dt, DateTimeKind.Local);
                default:                   return DateTime.SpecifyKind(dt, DateTimeKind.Unspecified);
            }
        }

        #endregion
    }
}
