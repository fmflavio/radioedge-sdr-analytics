"""
scripts/reproduce_paper_results.py — Reproducible Benchmark & Figure Generator.

Reproduces all quantitative tables, ontological regime-shift statistics, memory
profiles, and 300-DPI English figures reported in the IEEE BMSB 2027 paper from
the empirical 8.5-hour 100.9 MHz FM broadcast capture dataset.
"""

from __future__ import annotations

import json
import os
import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import pandas as pd
from src.analytics import BroadcastAnalyzer


def main() -> None:
    csv_path = os.path.join(
        ROOT_DIR,
        "data",
        "sessions",
        "session_20260525_2212",
        "transcriptions_session_20260525_2212.csv",
    )
    out_dir = os.path.join(
        ROOT_DIR,
        "data",
        "sessions",
        "session_20260525_2212",
        "analytics",
    )

    analyzer = BroadcastAnalyzer(
        csv_path=csv_path,
        output_dir=out_dir,
        language="pt",
        bilingual_gloss=True,
        max_words_per_segment=None,
    )
    metrics = analyzer.run_analysis()

    df = pd.read_csv(csv_path)
    df["dt"] = pd.to_datetime(df["Timestamp"])
    hourly = pd.read_csv(os.path.join(out_dir, "hourly_regime_metrics.csv"))

    # Compute overnight (22:18-02:59) vs early-morning (03:00-06:30) regime comparison
    night_mask = hourly["Hour_Label"].isin(["22:00", "23:00", "00:00", "01:00", "02:00"])
    morn_mask = ~night_mask

    def summarize_regime(sub: pd.DataFrame) -> dict[str, float | int]:
        tot_hits = int(sub["Total_Ontology_Hits"].sum())
        chunks = int(sub["Transcribed_Chunks"].sum())
        pol = int(sub["Politics & Legislative Affairs"].sum())
        cul = int(sub["Culture & Entertainment"].sum())
        jrn = int(sub["Journalism & Public Utility"].sum())
        eco = int(sub["Economics & Finance"].sum())
        return {
            "chunks": chunks,
            "ontology_hits": tot_hits,
            "hits_per_chunk": round(tot_hits / max(chunks, 1), 2),
            "politics_pct": round(100.0 * pol / max(tot_hits, 1), 1),
            "culture_pct": round(100.0 * cul / max(tot_hits, 1), 1),
            "journalism_pct": round(100.0 * jrn / max(tot_hits, 1), 1),
            "economics_pct": round(100.0 * eco / max(tot_hits, 1), 1),
        }

    summary = {
        "session_start": str(df["dt"].min()),
        "session_end": str(df["dt"].max()),
        "total_captured_wav_chunks": 379,
        "valid_transcribed_chunks": int(len(df)),
        "filtered_static_chunks": 379 - int(len(df)),
        "raw_word_count": int(df["Transcript"].astype(str).apply(lambda s: len(s.split())).sum()),
        "benchmark": metrics,
        "regime_night_22_02": summarize_regime(hourly[night_mask]),
        "regime_morning_03_06": summarize_regime(hourly[morn_mask]),
    }

    report_path = os.path.join(out_dir, "reproducibility_summary.json")
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    print("\nSaved full reproducibility report to:", report_path)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
