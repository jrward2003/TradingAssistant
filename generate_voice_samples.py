"""
generate_voice_samples.py
--------------------------
Run this ONCE on your Windows machine to generate British-accent voice alert
WAV files for Wilson signal notifications.

Three methods are tried in order of quality — the script automatically uses
whichever is available on your system:

  METHOD 1  →  edge-tts  (Microsoft Edge neural TTS, free, requires internet)
               Voice: en-GB-SoniaNeural  (female, BBC-quality)
               Voice: en-GB-RyanNeural   (male, deep & authoritative)
               pip install edge-tts

  METHOD 2  →  pyttsx3  (offline, uses Windows SAPI voices)
               Automatically selects the first British English voice found.
               pip install pyttsx3

  METHOD 3  →  Windows SAPI via PowerShell (zero pip installs needed)
               Uses whatever British voices are installed in Windows Settings →
               Time & Language → Speech → Add voices → English (United Kingdom)

Output files (created in the same folder as this script):
  wilson_long.wav          ← entry: long signal
  wilson_short.wav         ← entry: short signal
  wilson_cash.wav          ← regime goes no-trade / cash
  wilson_exit_profit.wav   ← trade closed in profit
  wilson_exit_loss.wav     ← trade closed at a loss (stop hit)
  wilson_exit_flat.wav     ← forced flat (session close / unknown P&L)

Usage:
  python generate_voice_samples.py
  python generate_voice_samples.py --method 2   # force a specific method
  python generate_voice_samples.py --out C:\\sounds\\  # custom output folder
  python generate_voice_samples.py --list-voices       # show available voices

After generating, update app.py SOUNDS dict to point at these files.
"""
from __future__ import annotations

import argparse
import asyncio
import os
import shutil
import subprocess
import sys
from pathlib import Path

# ── Signal phrases ─────────────────────────────────────────────────────────────
# Edit these to your liking before running the script.
PHRASES: dict[str, str] = {
    # ── Entry alerts ──────────────────────────────────────────────────────────
    "long":         "Wilson signal. Long trade available. Buy the next bar.",
    "short":        "Wilson signal. Short trade available. Sell the next bar.",
    "cash":         "Regime has shifted. No edge detected. Moving to cash.",
    # ── Exit alerts ───────────────────────────────────────────────────────────
    "exit_profit":  "Trade closed. Target reached. Profit taken.",
    "exit_loss":    "Trade closed. Stop loss triggered. Position exited.",
    "exit_flat":    "Position closed. Session complete. Now flat.",
}

# edge-tts voice options — run with --list-voices to see all en-GB voices
EDGE_VOICES: dict[str, str] = {
    # Uncomment the voice pair you prefer, comment out the rest.

    # ── Female — Sonia (BBC newsreader quality, clear and crisp) ──
    "long":         "en-GB-SoniaNeural",
    "short":        "en-GB-SoniaNeural",
    "cash":         "en-GB-SoniaNeural",
    "exit_profit":  "en-GB-SoniaNeural",
    "exit_loss":    "en-GB-SoniaNeural",
    "exit_flat":    "en-GB-SoniaNeural",

    # ── Male — Ryan (deep, authoritative) ──
    # "long":         "en-GB-RyanNeural",
    # "short":        "en-GB-RyanNeural",
    # "cash":         "en-GB-RyanNeural",
    # "exit_profit":  "en-GB-RyanNeural",
    # "exit_loss":    "en-GB-RyanNeural",
    # "exit_flat":    "en-GB-RyanNeural",
}

# Speaking rate adjustment per signal type
EDGE_RATES: dict[str, str] = {
    "long":         "+0%",
    "short":        "+0%",
    "cash":         "-5%",
    "exit_profit":  "+0%",
    "exit_loss":    "+0%",
    "exit_flat":    "-5%",
}

# Pitch adjustment
EDGE_PITCHES: dict[str, str] = {
    "long":         "+5Hz",    # slightly brighter for long entry
    "short":        "-5Hz",    # slightly lower for short entry
    "cash":         "+0Hz",
    "exit_profit":  "+8Hz",    # upbeat for profit
    "exit_loss":    "-8Hz",    # sombre for loss
    "exit_flat":    "+0Hz",
}


# ══════════════════════════════════════════════════════════════════════════════
#  METHOD 1 — edge-tts  (best quality, needs internet + pip install edge-tts)
# ══════════════════════════════════════════════════════════════════════════════

async def _edge_generate(out_dir: Path, phrases: dict | None = None) -> bool:
    try:
        import edge_tts  # noqa: F401
    except ImportError:
        print("[edge-tts] Not installed. Run:  pip install edge-tts")
        return False

    import edge_tts

    phrases = phrases if phrases is not None else PHRASES
    print("[edge-tts] Generating samples…")
    for sig, phrase in phrases.items():
        out_mp3 = out_dir / f"wilson_{sig}_raw.mp3"
        out_wav = out_dir / f"wilson_{sig}.wav"
        voice   = EDGE_VOICES.get(sig, "en-GB-SoniaNeural")
        rate    = EDGE_RATES.get(sig,  "+0%")
        pitch   = EDGE_PITCHES.get(sig, "+0Hz")

        print(f"  [{sig:5s}] voice={voice}  rate={rate}  pitch={pitch}")
        print(f"           phrase: \"{phrase}\"")

        communicate = edge_tts.Communicate(phrase, voice, rate=rate, pitch=pitch)
        await communicate.save(str(out_mp3))

        # Convert MP3 → WAV using ffmpeg when available; otherwise keep as MP3.
        # Use replace() not rename() so re-runs never hit FileExistsError.
        if shutil.which("ffmpeg"):
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(out_mp3), str(out_wav)],
                capture_output=True, check=True,
            )
            out_mp3.unlink(missing_ok=True)   # delete the _raw.mp3 temp file
            print(f"           → {out_wav}  ({out_wav.stat().st_size // 1024} KB)")
        else:
            # No ffmpeg — keep as MP3 (pygame / playsound handle MP3 natively)
            final_mp3 = out_dir / f"wilson_{sig}.mp3"
            out_mp3.replace(final_mp3)        # replace() overwrites if already exists
            print(f"           → {final_mp3}  ({final_mp3.stat().st_size // 1024} KB)")
            print("           (ffmpeg not found — saved as MP3; pygame/playsound plays it fine)")

    return True


# ══════════════════════════════════════════════════════════════════════════════
#  METHOD 2 — pyttsx3  (offline, SAPI, lower quality than edge-tts)
# ══════════════════════════════════════════════════════════════════════════════

def _pyttsx3_generate(out_dir: Path, phrases: dict | None = None) -> bool:
    try:
        import pyttsx3
    except ImportError:
        print("[pyttsx3] Not installed. Run:  pip install pyttsx3")
        return False

    engine = pyttsx3.init()
    voices = engine.getProperty("voices")

    # Find a British English voice
    brit_voice = None
    for v in voices:
        langs = getattr(v, "languages", []) or []
        lang_str = " ".join(str(l) for l in langs).lower()
        name_str = v.name.lower()
        if "en-gb" in lang_str or "en_gb" in lang_str or "british" in name_str or "united kingdom" in name_str:
            brit_voice = v
            break

    if brit_voice:
        print(f"[pyttsx3] Using British voice: {brit_voice.name}")
        engine.setProperty("voice", brit_voice.id)
    else:
        print("[pyttsx3] No British voice found. Using system default.")
        print("  To add British voices: Windows Settings → Time & Language →")
        print("  Speech → Manage voices → Add English (United Kingdom)")

    engine.setProperty("rate",   165)   # words per minute (140 slow, 165 normal, 190 fast)
    engine.setProperty("volume", 1.0)

    phrases = phrases if phrases is not None else PHRASES
    print("[pyttsx3] Generating samples…")
    for sig, phrase in phrases.items():
        out_wav = out_dir / f"wilson_{sig}.wav"
        print(f"  [{sig:5s}] → {out_wav}")
        engine.save_to_file(phrase, str(out_wav))

    engine.runAndWait()
    return True


# ══════════════════════════════════════════════════════════════════════════════
#  METHOD 3 — Windows SAPI via PowerShell  (zero pip installs)
# ══════════════════════════════════════════════════════════════════════════════

def _powershell_generate(out_dir: Path, phrases: dict | None = None) -> bool:
    if sys.platform != "win32":
        print("[PowerShell] Only available on Windows.")
        return False

    ps = shutil.which("powershell") or shutil.which("pwsh")
    if not ps:
        print("[PowerShell] Not found.")
        return False

    phrases = phrases if phrases is not None else PHRASES
    print("[PowerShell] Generating samples via Windows SAPI…")

    for sig, phrase in phrases.items():
        out_wav = out_dir / f"wilson_{sig}.wav"
        # PowerShell SAPI script — selects British voice if available
        script = f"""
$phrase = '{phrase.replace("'", "''")}';
$out    = '{str(out_wav).replace(chr(92), '/')}';
$synth  = New-Object System.Speech.Synthesis.SpeechSynthesizer;
$voices = $synth.GetInstalledVoices() | Where-Object {{ $_.VoiceInfo.Culture -like 'en-GB*' }};
if ($voices.Count -gt 0) {{
    $synth.SelectVoice($voices[0].VoiceInfo.Name);
    Write-Host "  Using voice: $($voices[0].VoiceInfo.Name)";
}} else {{
    Write-Host "  No en-GB voice — using default. Install via Windows Settings > Speech.";
}}
$synth.Rate   = 1;
$synth.Volume = 100;
$synth.SetOutputToWaveFile($out);
$synth.Speak($phrase);
$synth.Dispose();
Write-Host "  Saved: $out";
"""
        result = subprocess.run(
            [ps, "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", script],
            capture_output=True, text=True,
        )
        if result.returncode == 0:
            print(result.stdout.strip())
        else:
            print(f"  ERROR: {result.stderr.strip()}")
            return False

    return True


# ══════════════════════════════════════════════════════════════════════════════
#  List available edge-tts voices  (--list-voices)
# ══════════════════════════════════════════════════════════════════════════════

async def _list_edge_voices():
    try:
        import edge_tts
    except ImportError:
        print("edge-tts not installed: pip install edge-tts")
        return
    voices = await edge_tts.list_voices()
    print("\nAvailable en-GB voices in edge-tts:\n")
    for v in sorted(voices, key=lambda x: x["ShortName"]):
        if v["Locale"].startswith("en-GB"):
            print(f"  {v['ShortName']:35s}  {v['Gender']:8s}  {v.get('FriendlyName','')}")
    print()


# ══════════════════════════════════════════════════════════════════════════════
#  main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Generate Wilson British-accent voice alert WAVs")
    parser.add_argument("--method", type=int, choices=[1, 2, 3], default=0,
                        help="Force a specific method (1=edge-tts, 2=pyttsx3, 3=PowerShell)")
    parser.add_argument("--out", type=str, default="",
                        help="Output folder (default: same folder as this script)")
    parser.add_argument("--list-voices", action="store_true",
                        help="List available en-GB edge-tts voices and exit")
    parser.add_argument("--only-missing", action="store_true",
                        help="Skip any file that already exists — only generate new ones")
    args = parser.parse_args()

    if args.list_voices:
        asyncio.run(_list_edge_voices())
        return

    out_dir = Path(args.out) if args.out else Path(__file__).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nOutput directory: {out_dir}\n")

    # If --only-missing, filter PHRASES down to keys whose output file is absent
    active_phrases = dict(PHRASES)  # work on a local copy, never touch the global
    if args.only_missing:
        for sig, phrase in PHRASES.items():
            mp3 = out_dir / f"wilson_{sig}.mp3"
            wav = out_dir / f"wilson_{sig}.wav"
            if mp3.exists() or wav.exists():
                found = mp3 if mp3.exists() else wav
                print(f"  [skip] wilson_{sig}  — already exists ({found.name})")
                del active_phrases[sig]
        if not active_phrases:
            print("\n✅ All files already exist. Nothing to generate.")
            print("   Delete the files you want to re-generate, or run without --only-missing.")
            return
        print(f"\nGenerating {len(active_phrases)} missing file(s): {', '.join(active_phrases.keys())}\n")

    methods = [args.method] if args.method else [1, 2, 3]

    for m in methods:
        if m == 1:
            ok = asyncio.run(_edge_generate(out_dir, active_phrases))
        elif m == 2:
            ok = _pyttsx3_generate(out_dir, active_phrases)
        else:
            ok = _powershell_generate(out_dir, active_phrases)

        if ok:
            print(f"\n✅ Done (method {m}). Files written to: {out_dir}")
            print("\nAll sound files present:")
            # Always show status of every expected file
            all_sigs = ["long", "short", "cash", "exit_profit", "exit_loss", "exit_flat"]
            for sig in all_sigs:
                for ext in ("mp3", "wav"):
                    p = out_dir / f"wilson_{sig}.{ext}"
                    if p.exists():
                        print(f"  ✅ {p.name}  ({p.stat().st_size // 1024} KB)")
                        break
                else:
                    print(f"  ❌ wilson_{sig}.mp3 / .wav  — MISSING")
            _print_app_snippet(out_dir)
            return

    print("\n❌ All methods failed. Check errors above.")
    print("Recommended fix: pip install edge-tts  (requires internet)")


def _print_app_snippet(out_dir: Path):
    def _p(name): return out_dir / f"wilson_{name}.wav"
    print("─" * 60)
    print("SOUNDS dict for app.py (already wired in if you used the latest app.py):\n")
    print(f"""SOUNDS = {{
    # Entry alerts
    "Long":         r"{_p('long')}",
    "Short":        r"{_p('short')}",
    "Cash":         r"{_p('cash')}",
    # Exit alerts
    "exit_profit":  r"{_p('exit_profit')}",
    "exit_loss":    r"{_p('exit_loss')}",
    "exit_flat":    r"{_p('exit_flat')}",
}}
""")
    print("─" * 60)


if __name__ == "__main__":
    main()
