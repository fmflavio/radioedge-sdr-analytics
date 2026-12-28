"""
main.py — Entry point for RadioEdge (Real-Time SDR & Edge-AI Broadcast Analytics).

Usage:
    # Launch interactive PyQt6 spectrum & Edge-AI desktop workstation:
    python main.py

    # Run headless batch Edge-NLP & figure reproduction on an existing session CSV:
    python main.py --analyze data/sessions/session_20260525_2212/transcriptions_session_20260525_2212.csv
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

ROOT_DIR = os.path.abspath(os.path.dirname(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from config import DEFAULT_LANGUAGE, RTL_SDR_DLL_DIR  # noqa: E402

if os.path.isdir(RTL_SDR_DLL_DIR):
    os.environ["PATH"] = RTL_SDR_DLL_DIR + os.pathsep + os.environ.get("PATH", "")

# Automatically locate winget-managed FFmpeg on Windows hosts if not already on PATH
_WINGET_DIR = os.path.join(os.environ.get("LOCALAPPDATA", ""), "Microsoft", "WinGet", "Packages")
if os.path.isdir(_WINGET_DIR):
    for pkg in os.listdir(_WINGET_DIR):
        if pkg.startswith("Gyan.FFmpeg"):
            for root, _, files in os.walk(os.path.join(_WINGET_DIR, pkg)):
                if "ffmpeg.exe" in files and root not in os.environ.get("PATH", ""):
                    os.environ["PATH"] = root + os.pathsep + os.environ.get("PATH", "")
                    break
            break

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="RadioEdge: Real-Time RTL-SDR Demodulation & Edge-AI Broadcast Analytics"
    )
    parser.add_argument(
        "--analyze",
        metavar="CSV_PATH",
        help="Run headless Edge-NLP analysis and generate 300-DPI figures from a session CSV.",
    )
    parser.add_argument(
        "--output",
        metavar="OUTPUT_DIR",
        default=None,
        help="Target directory for generated figures and statistical matrices.",
    )
    parser.add_argument(
        "--lang",
        default=DEFAULT_LANGUAGE,
        choices=["en", "pt", "auto"],
        help="Stopword and ontology language profile (default: pt).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.analyze:
        from src.analytics import BroadcastAnalyzer

        out_dir = args.output or os.path.join(os.path.dirname(os.path.abspath(args.analyze)), "analytics")
        analyzer = BroadcastAnalyzer(
            csv_path=os.path.abspath(args.analyze),
            output_dir=out_dir,
            language=args.lang,
        )
        analyzer.run_analysis()
        return

    from PyQt6.QtWidgets import QApplication
    from app import MainWindow

    qt_app = QApplication(sys.argv)
    qt_app.setApplicationName("RadioEdge — SDR & Edge-AI Broadcast Analytics")
    window = MainWindow()
    window.show()
    sys.exit(qt_app.exec())


if __name__ == "__main__":
    main()
