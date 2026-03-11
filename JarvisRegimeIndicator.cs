// JarvisRegimeIndicator.cs
// -------------------------
// NinjaTrader 8 indicator that reads jarvis_regime.csv (written by
// poll_jarvis_generator.py) and renders:
//   • colored bar backgrounds  (green=bull, red=bear, gray=chop, orange=volatile)
//   • top-left text overlay    (Regime label + confidence %)
//   • small dot on every regime-change bar

#region Using declarations
using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.ComponentModel.DataAnnotations;
using System.Globalization;
using System.IO;
using System.Windows.Media;
using NinjaTrader.Cbi;
using NinjaTrader.Data;
using NinjaTrader.Gui;
using NinjaTrader.Gui.Chart;
using NinjaTrader.Gui.Tools;
using NinjaTrader.NinjaScript;
using NinjaTrader.NinjaScript.DrawingTools;
using SharpDX.Direct2D1;
#endregion

namespace NinjaTrader.NinjaScript.Indicators
{
    public class JarvisRegimeIndicator : Indicator
    {
        #region Inputs

        [NinjaScriptProperty]
        [Display(Name = "UseAutoPath", Description = "Build CSV path from ExportDataRoot + instrument + timeframe automatically.", Order = 1, GroupName = "Jarvis")]
        public bool UseAutoPath { get; set; } = true;

        [NinjaScriptProperty]
        [Display(Name = "ExportDataRoot", Description = "Root ExportData folder. Example: C:\\Users\\Jason\\Desktop\\TradingBot\\ExportData", Order = 2, GroupName = "Jarvis")]
        public string ExportDataRoot { get; set; } = @"C:\Users\Jason\Desktop\TradingBot\ExportData";

        [NinjaScriptProperty]
        [Display(Name = "RegimeCsvPath", Description = "MANUAL OVERRIDE — full path to jarvis_regime.csv. Only used when UseAutoPath=false.", Order = 3, GroupName = "Jarvis")]
        public string RegimeCsvPath { get; set; } = "";

        [NinjaScriptProperty]
        [Display(Name = "AutoReloadSeconds", Description = "How often to check for an updated regime CSV (seconds). 0 disables. Default 30.", Order = 4, GroupName = "Jarvis")]
        public int AutoReloadSeconds { get; set; } = 30;

        [NinjaScriptProperty]
        [Display(Name = "BackgroundOpacity", Description = "Transparency of regime background color (0=invisible, 255=solid). Default 25.", Order = 5, GroupName = "Display")]
        public int BackgroundOpacity { get; set; } = 25;

        [NinjaScriptProperty]
        [Display(Name = "ShowConfidence", Description = "Append confidence % to the regime label text.", Order = 6, GroupName = "Display")]
        public bool ShowConfidence { get; set; } = true;

        [NinjaScriptProperty]
        [Display(Name = "ShowChangeMarkers", Description = "Draw a small dot above the bar when the regime changes.", Order = 7, GroupName = "Display")]
        public bool ShowChangeMarkers { get; set; } = true;

        #endregion

        #region Internal types

        private struct RegimeBar
        {
            public string Regime;
            public double Confidence;
            public bool   IsChange;
        }

        #endregion

        #region State

        private Dictionary<DateTime, RegimeBar> _regimes     = new Dictionary<DateTime, RegimeBar>();
        private string   _csvPath            = null;
        private DateTime _lastFileWriteTime  = DateTime.MinValue;
        private DateTime _nextReloadAt       = DateTime.MinValue;

        // Current-bar regime (updated in OnBarUpdate, used in OnRender overlay)
        private string _currentRegime     = "—";
        private double _currentConfidence = 0.0;

        // SharpDX brushes (created lazily in OnRender, disposed on Terminated)
        private SharpDX.Direct2D1.SolidColorBrush _bullBrush;
        private SharpDX.Direct2D1.SolidColorBrush _bearBrush;
        private SharpDX.Direct2D1.SolidColorBrush _chopBrush;
        private SharpDX.Direct2D1.SolidColorBrush _volBrush;
        private SharpDX.Direct2D1.SolidColorBrush _panicBrush;

        #endregion

        #region Ninja plumbing

        protected override void OnStateChange()
        {
            if (State == State.SetDefaults)
            {
                Name             = "JarvisRegime";
                Description      = "HMM regime overlay — colors bar backgrounds and shows regime label";
                IsOverlay        = true;
                DrawOnPricePanel = true;
                DisplayInDataBox = false;
                BarsRequiredToPlot = 1;

                // A single transparent plot — required for NT to accept the indicator
                AddPlot(Brushes.Transparent, "Regime");
            }
            else if (State == State.DataLoaded)
            {
                _csvPath = BuildCsvPath();
                LoadCsv(_csvPath);
                _nextReloadAt = DateTime.Now.AddSeconds(Math.Max(5, AutoReloadSeconds));
            }
            else if (State == State.Terminated)
            {
                DisposeBrushes();
            }
        }

        protected override void OnBarUpdate()
        {
            // Wall-clock reload schedule
            if (AutoReloadSeconds > 0 && DateTime.Now >= _nextReloadAt)
            {
                _nextReloadAt = DateTime.Now.AddSeconds(Math.Max(5, AutoReloadSeconds));
                TryAutoReload();
            }

            Values[0][0] = double.NaN;   // keep the dummy plot invisible

            DateTime barTime = Times[0][0];
            RegimeBar rb;
            if (!_regimes.TryGetValue(barTime, out rb))
                return;

            _currentRegime     = rb.Regime;
            _currentConfidence = rb.Confidence;

            // Regime-change dot above the bar
            if (ShowChangeMarkers && rb.IsChange)
            {
                System.Windows.Media.Brush dotBrush = GetWpfBrush(rb.Regime);
                Draw.Dot(this, "rc_" + CurrentBar, false, 0,
                         High[0] + TickSize * 5, dotBrush);
            }

            // Text overlay — replace tag each bar so only one label shows
            if (CurrentBar == BarsArray[0].Count - 1)
            {
                string label = rb.Regime;
                if (ShowConfidence && !double.IsNaN(rb.Confidence) && rb.Confidence > 0)
                    label += $"  {rb.Confidence:P0}";

                Draw.TextFixed(this, "jarvis_regime_text", label, TextPosition.TopLeft,
                               GetWpfBrush(rb.Regime),
                               new SimpleFont("Arial", 14) { Bold = true },
                               Brushes.Transparent, Brushes.Transparent, 0);
            }
        }

        protected override void OnRender(ChartControl chartControl, ChartScale chartScale)
        {
            base.OnRender(chartControl, chartScale);

            if (RenderTarget == null || _regimes.Count == 0)
                return;

            EnsureBrushes();

            float alpha = Math.Max(0, Math.Min(255, BackgroundOpacity)) / 255f;

            int first = ChartBars.FromIndex;
            int last  = ChartBars.ToIndex;

            for (int idx = first; idx <= last; idx++)
            {
                if (idx < 0 || idx >= ChartBars.Bars.Count)
                    continue;

                DateTime barTime = ChartBars.Bars.GetTime(idx);
                RegimeBar rb;
                if (!_regimes.TryGetValue(barTime, out rb))
                    continue;

                SharpDX.Direct2D1.SolidColorBrush bg = GetDxBrush(rb.Regime);
                if (bg == null)
                    continue;

                // Save + override alpha for this bar's background opacity
                float savedAlpha = bg.Opacity;
                bg.Opacity = alpha;

                float x        = chartControl.GetXByBarIndex(ChartBars, idx);
                float barWidth = chartControl.GetBarPaintWidth(ChartBars);
                float x0       = x - barWidth / 2f;
                float y0       = chartScale.GetYByValue(chartScale.MaxValue);
                float y1       = chartScale.GetYByValue(chartScale.MinValue);

                RenderTarget.FillRectangle(
                    new SharpDX.RectangleF(x0, y0, barWidth, y1 - y0),
                    bg);

                bg.Opacity = savedAlpha;
            }
        }

        #endregion

        #region Path resolution

        private string BuildCsvPath()
        {
            if (!UseAutoPath)
            {
                if (!string.IsNullOrWhiteSpace(RegimeCsvPath))
                    return RegimeCsvPath;
            }

            string root = (ExportDataRoot ?? "").Trim();
            string inst = Instrument?.MasterInstrument?.Name ?? "";
            string tf   = GetTfFolder();
            string path = System.IO.Path.Combine(root, inst, tf, "jarvis_regime.csv");
            Print($"[JarvisRegime] CSV path: {path}");
            return path;
        }

        private string GetTfFolder()
        {
            if (BarsPeriod.BarsPeriodType == BarsPeriodType.Minute) return $"{BarsPeriod.Value}m";
            if (BarsPeriod.BarsPeriodType == BarsPeriodType.Second) return $"{BarsPeriod.Value}s";
            if (BarsPeriod.BarsPeriodType == BarsPeriodType.Day)    return $"{BarsPeriod.Value}d";
            if (BarsPeriod.BarsPeriodType == BarsPeriodType.Week)   return $"{BarsPeriod.Value}w";
            if (BarsPeriod.BarsPeriodType == BarsPeriodType.Month)  return $"{BarsPeriod.Value}mo";
            return $"{BarsPeriod.Value}{BarsPeriod.BarsPeriodType}";
        }

        #endregion

        #region CSV loading

        private void LoadCsv(string path)
        {
            if (string.IsNullOrWhiteSpace(path) || !File.Exists(path))
            {
                Print($"[JarvisRegime] CSV not found: {path}");
                return;
            }

            try
            {
                string[] lines = File.ReadAllLines(path);
                var dict = new Dictionary<DateTime, RegimeBar>(lines.Length);

                for (int i = 1; i < lines.Length; i++)
                {
                    string line = lines[i];
                    if (string.IsNullOrWhiteSpace(line)) continue;

                    string[] f = line.Split(',');
                    if (f.Length < 3) continue;

                    DateTime ts;
                    if (!DateTime.TryParse(f[0].Trim(), CultureInfo.InvariantCulture,
                                           DateTimeStyles.None, out ts))
                        continue;

                    double conf = 0;
                    double.TryParse(f[2].Trim(), NumberStyles.Any,
                                    CultureInfo.InvariantCulture, out conf);

                    bool isChange = f.Length > 3 &&
                                    f[3].Trim().Equals("True", StringComparison.OrdinalIgnoreCase);

                    dict[ts] = new RegimeBar
                    {
                        Regime     = f[1].Trim(),
                        Confidence = conf,
                        IsChange   = isChange,
                    };
                }

                _regimes           = dict;
                _lastFileWriteTime = File.GetLastWriteTime(path);
                Print($"[JarvisRegime] Loaded {_regimes.Count} bars from {System.IO.Path.GetFileName(path)}");
            }
            catch (Exception ex)
            {
                Print($"[JarvisRegime] Load error: {ex.Message}");
            }
        }

        private void TryAutoReload()
        {
            if (string.IsNullOrWhiteSpace(_csvPath) || !File.Exists(_csvPath))
                return;

            DateTime wt = File.GetLastWriteTime(_csvPath);
            if (wt <= _lastFileWriteTime)
                return;

            LoadCsv(_csvPath);
        }

        #endregion

        #region Color helpers

        // WPF brushes for Draw.* methods (must be frozen)
        private static System.Windows.Media.Brush GetWpfBrush(string regime)
        {
            string r = (regime ?? "").ToLowerInvariant();
            if (r.Contains("panic") || r.Contains("crash"))  return Brushes.DarkRed;
            if (r.Contains("bull"))                           return Brushes.LimeGreen;
            if (r.Contains("bear"))                           return Brushes.Red;
            if (r.Contains("vol") || r.Contains("high vol")) return Brushes.Orange;
            return Brushes.Gray;
        }

        // SharpDX brushes for OnRender background fill
        private SharpDX.Direct2D1.SolidColorBrush GetDxBrush(string regime)
        {
            string r = (regime ?? "").ToLowerInvariant();
            if (r.Contains("panic") || r.Contains("crash"))  return _panicBrush;
            if (r.Contains("bull"))                           return _bullBrush;
            if (r.Contains("bear"))                           return _bearBrush;
            if (r.Contains("vol") || r.Contains("high vol")) return _volBrush;
            return _chopBrush;
        }

        private void EnsureBrushes()
        {
            if (_bullBrush != null && !_bullBrush.IsDisposed)
                return;   // already created for this RenderTarget

            // Colors: R,G,B,A  (alpha handled separately via Opacity)
            _bullBrush  = new SharpDX.Direct2D1.SolidColorBrush(RenderTarget,
                              new SharpDX.Color4(0f, 1f, 0f, 1f));          // green
            _bearBrush  = new SharpDX.Direct2D1.SolidColorBrush(RenderTarget,
                              new SharpDX.Color4(1f, 0f, 0f, 1f));          // red
            _chopBrush  = new SharpDX.Direct2D1.SolidColorBrush(RenderTarget,
                              new SharpDX.Color4(0.6f, 0.6f, 0.6f, 1f));   // gray
            _volBrush   = new SharpDX.Direct2D1.SolidColorBrush(RenderTarget,
                              new SharpDX.Color4(1f, 0.55f, 0f, 1f));       // orange
            _panicBrush = new SharpDX.Direct2D1.SolidColorBrush(RenderTarget,
                              new SharpDX.Color4(0.7f, 0f, 0.15f, 1f));    // dark red
        }

        private void DisposeBrushes()
        {
            _bullBrush?.Dispose();  _bullBrush  = null;
            _bearBrush?.Dispose();  _bearBrush  = null;
            _chopBrush?.Dispose();  _chopBrush  = null;
            _volBrush?.Dispose();   _volBrush   = null;
            _panicBrush?.Dispose(); _panicBrush = null;
        }

        #endregion
    }
}
