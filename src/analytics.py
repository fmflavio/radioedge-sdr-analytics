"""
src/analytics.py — Statistical Edge-NLP & Ontological Broadcast Analytics Engine.

Processes session transcription logs in batch mode using lazy-loaded scientific
libraries to keep runtime memory minimal. Extracts filtered content unigrams,
adjacent bigrams, hierarchical domain ontology distributions, and chronological
hourly regime shifts (correctly handling overnight midnight-crossing sessions),
exporting 300-DPI PNG and vector PDF publication figures in English.
"""

from __future__ import annotations

import gc
import os
import re
import sys
import time
import tracemalloc
from collections import Counter
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    import seaborn as sns
except Exception:  # pragma: no cover
    sns = None

try:
    from wordcloud import WordCloud
except Exception:  # pragma: no cover
    WordCloud = None

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.abspath(os.path.join(CURRENT_DIR, "..")) if os.path.basename(CURRENT_DIR) == "src" else CURRENT_DIR
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import config


class BroadcastAnalyzer:
    """Batch statistical NLP, ontological mapper, and publication figure generator."""

    LEGACY_COLUMN_MAP: dict[str, str] = {
        "Data_Hora": "Timestamp",
        "Frequencia_MHz": "Frequency_MHz",
        "Caminho_Audio": "Audio_Path",
        "Texto_Transcrito": "Transcript",
    }

    def __init__(
        self,
        csv_path: str | None = None,
        output_dir: str | None = None,
        language: str = config.DEFAULT_LANGUAGE,
        bilingual_gloss: bool = True,
        max_words_per_segment: int | None = None,
        log_callback: Callable[[str], None] | None = None,
    ) -> None:
        self.csv_path: str | None = csv_path
        self.output_dir: str = output_dir or os.path.join(BASE_DIR, "data", "analytics_output")
        self.language: str = language
        self.bilingual_gloss: bool = bilingual_gloss
        self.max_words_per_segment: int | None = max_words_per_segment
        self.log_callback = log_callback
        os.makedirs(self.output_dir, exist_ok=True)

        self.unigrams: list[str] = []
        self.bigrams: list[str] = []
        self.ontology_hits: list[str] = []
        self.subdomain_hits: Counter[tuple[str, str]] = Counter()

    def log(self, message: str) -> None:
        if self.log_callback:
            self.log_callback(message)
        else:
            print(message)

    @staticmethod
    def clean_text(text: Any) -> str:
        """Normalize transcript to lowercase letters and whitespace, stripping digits/punctuation."""
        normalized = re.sub(r"[^\w\s]", " ", str(text).lower())
        normalized = re.sub(r"\b\d+\b", " ", normalized)
        return re.sub(r"\s+", " ", normalized).strip()

    @staticmethod
    def extract_bigrams(tokens: list[str]) -> list[str]:
        return [f"{tokens[i]} {tokens[i + 1]}" for i in range(len(tokens) - 1)]

    def format_label(self, term: str) -> str:
        """Attach an English gloss to non-English terms for international readability."""
        if not self.bilingual_gloss:
            return term
        gloss = config.PORTUGUESE_TO_ENGLISH_GLOSS.get(term)
        if gloss:
            return f'{term} ("{gloss}")'
        return term

    def map_ontology_tokens(self, tokens: list[str]) -> Counter[str]:
        """Match filtered tokens against the hierarchical broadcast domain ontology."""
        segment_domains: Counter[str] = Counter()
        for token in tokens:
            for domain, subdomains in config.BROADCAST_ONTOLOGY.items():
                for subdomain, keywords in subdomains.items():
                    if token in keywords:
                        self.ontology_hits.append(domain)
                        self.subdomain_hits[(domain, subdomain)] += 1
                        segment_domains[domain] += 1
        return segment_domains

    def process_segment(self, text: Any) -> Counter[str]:
        """Run lexical sanitization, stopword filtering, n-gram extraction, and ontology mapping."""
        cleaned = self.clean_text(text)
        words = cleaned.split()
        if self.max_words_per_segment is not None and len(words) > self.max_words_per_segment:
            words = words[: self.max_words_per_segment]

        stopwords = config.STOPWORDS_BY_LANG.get(self.language, config.STOPWORDS_BY_LANG["auto"])
        useful = [w for w in words if w not in stopwords and len(w) > 2]

        self.unigrams.extend(useful)
        if len(useful) > 1:
            self.bigrams.extend(self.extract_bigrams(useful))
        return self.map_ontology_tokens(useful)

    def _load_dataframe(self) -> pd.DataFrame:
        assert self.csv_path is not None
        probe = pd.read_csv(self.csv_path, nrows=1, header=None)
        first_cell = str(probe.iloc[0, 0]).strip()
        if first_cell in ("Timestamp", "Data_Hora"):
            df = pd.read_csv(self.csv_path)
        else:
            df = pd.read_csv(
                self.csv_path,
                header=None,
                names=["Timestamp", "Frequency_MHz", "Audio_Path", "Transcript"],
            )
        df = df.rename(columns=self.LEGACY_COLUMN_MAP)
        return df

    def generate_figures(self, df: pd.DataFrame, hourly_domains: pd.DataFrame) -> None:
        """Render clean, non-overlapping 300-DPI PNG and vector PDF charts in English."""
        if not self.unigrams:
            self.log("[WARN] No valid lexical tokens found for figure generation.")
            return

        self.log("Rendering publication-grade English figures (300 DPI PNG + vector PDF)...")
        plt.rcParams.update({
            "font.family": "sans-serif",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
        })

        # ---------------------------------------------------------------------
        # FIGURE 1: Top 10 Extracted Content Unigrams (with English Glosses)
        # ---------------------------------------------------------------------
        top_uni = Counter(self.unigrams).most_common(10)
        fig, ax = plt.subplots(figsize=(7.2, 4.2))
        labels_uni = [self.format_label(t) for t, _ in reversed(top_uni)]
        counts_uni = [c for _, c in reversed(top_uni)]
        colors_uni = plt.cm.viridis(np.linspace(0.25, 0.85, len(top_uni)))
        bars = ax.barh(labels_uni, counts_uni, color=colors_uni, edgecolor="#1e293b", linewidth=0.6)
        ax.set_xlabel("Absolute Occurrences Across Session")
        ax.set_title("Top Extracted Broadcast Content Entities (Unigrams)", fontweight="bold")
        ax.grid(axis="x", linestyle="--", alpha=0.5)
        ax.set_axisbelow(True)
        for bar, val in zip(bars, counts_uni):
            ax.text(val + max(counts_uni) * 0.015, bar.get_y() + bar.get_height() / 2, f"{val}", va="center", fontsize=9)
        ax.set_xlim(0, max(counts_uni) * 1.14)
        fig.tight_layout()
        fig.savefig(os.path.join(self.output_dir, "fig1_top_entities.png"), dpi=300, bbox_inches="tight")
        fig.savefig(os.path.join(self.output_dir, "fig1_top_entities.pdf"), bbox_inches="tight")
        plt.close(fig)

        # ---------------------------------------------------------------------
        # FIGURE 2: Top 10 Informative Broadcast Bigrams (filtering vocal repetitions)
        # ---------------------------------------------------------------------
        if self.bigrams:
            informative_bi = [
                (bg, cnt)
                for bg, cnt in Counter(self.bigrams).most_common(40)
                if len(set(bg.split())) > 1
            ][:10]
            if informative_bi:
                fig, ax = plt.subplots(figsize=(7.4, 4.2))
                labels_bi = [self.format_label(t) for t, _ in reversed(informative_bi)]
                counts_bi = [c for _, c in reversed(informative_bi)]
                colors_bi = plt.cm.plasma(np.linspace(0.2, 0.8, len(informative_bi)))
                bars = ax.barh(labels_bi, counts_bi, color=colors_bi, edgecolor="#1e293b", linewidth=0.6)
                ax.set_xlabel("Co-occurrence Count")
                ax.set_title("Top Multi-Word Broadcast Expressions (Bigrams)", fontweight="bold")
                ax.grid(axis="x", linestyle="--", alpha=0.5)
                ax.set_axisbelow(True)
                for bar, val in zip(bars, counts_bi):
                    ax.text(val + max(counts_bi) * 0.015, bar.get_y() + bar.get_height() / 2, f"{val}", va="center", fontsize=9)
                ax.set_xlim(0, max(counts_bi) * 1.15)
                fig.tight_layout()
                fig.savefig(os.path.join(self.output_dir, "fig2_bigram_expressions.png"), dpi=300, bbox_inches="tight")
                fig.savefig(os.path.join(self.output_dir, "fig2_bigram_expressions.pdf"), bbox_inches="tight")
                plt.close(fig)

        # ---------------------------------------------------------------------
        # FIGURE 3: Chronological Hourly Telemetry & Thematic Regime Shift
        # ---------------------------------------------------------------------
        if not hourly_domains.empty:
            fig, ax1 = plt.subplots(figsize=(7.6, 4.0))
            x = np.arange(len(hourly_domains))
            x_labels = hourly_domains["Hour_Label"].tolist()

            pol_col = "Politics & Legislative Affairs"
            cul_col = "Culture & Entertainment"
            jrn_col = "Journalism & Public Utility"

            pol_vals = hourly_domains.get(pol_col, pd.Series(0, index=hourly_domains.index)).values
            cul_vals = hourly_domains.get(cul_col, pd.Series(0, index=hourly_domains.index)).values
            jrn_vals = hourly_domains.get(jrn_col, pd.Series(0, index=hourly_domains.index)).values

            width = 0.26
            ax1.bar(x - width, cul_vals, width=width, label="Culture & Entertainment", color="#2a9d8f")
            ax1.bar(x, pol_vals, width=width, label="Politics & Legislative Affairs", color="#1d3557")
            ax1.bar(x + width, jrn_vals, width=width, label="Journalism & Public Utility", color="#e76f51")

            ax1.set_xticks(x)
            ax1.set_xticklabels(x_labels, rotation=0)
            ax1.set_xlabel("Chronological Broadcast Hour (Local Time, UTC-5)")
            ax1.set_ylabel("Ontological Entity Detections / Hour")
            ax1.grid(axis="y", linestyle="--", alpha=0.45)
            ax1.set_axisbelow(True)

            ax2 = ax1.twinx()
            ax2.plot(
                x,
                hourly_domains["Transcribed_Chunks"].values,
                color="#6a040f",
                marker="o",
                linewidth=2.0,
                linestyle="--",
                label="Transcribed Chunks (right axis)",
            )
            ax2.set_ylabel("Active Transcribed Chunks / Hour", color="#6a040f")
            ax2.tick_params(axis="y", labelcolor="#6a040f")
            ax2.set_ylim(0, max(hourly_domains["Transcribed_Chunks"].max() * 1.25, 55))

            lines1, labels1 = ax1.get_legend_handles_labels()
            lines2, labels2 = ax2.get_legend_handles_labels()
            ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8.5, framealpha=0.92)
            ax1.set_title("Chronological Broadcast Telemetry and Overnight-to-Morning Regime Shift", fontweight="bold")
            fig.tight_layout()
            fig.savefig(os.path.join(self.output_dir, "fig3_temporal_dynamics.png"), dpi=300, bbox_inches="tight")
            fig.savefig(os.path.join(self.output_dir, "fig3_temporal_dynamics.pdf"), bbox_inches="tight")
            plt.close(fig)

        # ---------------------------------------------------------------------
        # FIGURE 4: Semantic Density Word Cloud (optional dependency)
        # ---------------------------------------------------------------------
        if WordCloud is not None:
            try:
                wc = WordCloud(
                    width=1000,
                    height=600,
                    background_color="white",
                    colormap="viridis",
                    min_font_size=10,
                ).generate(" ".join(self.unigrams))
                fig, ax = plt.subplots(figsize=(7.5, 4.8))
                ax.imshow(wc, interpolation="bilinear")
                ax.axis("off")
                ax.set_title("Broadcast Semantic Density Cloud", fontweight="bold", pad=12)
                fig.tight_layout()
                fig.savefig(os.path.join(self.output_dir, "fig4_wordcloud.png"), dpi=300)
                plt.close(fig)
            except Exception as exc:
                self.log(f"[WARN] WordCloud skipped: {exc}")

        # ---------------------------------------------------------------------
        # FIGURE 5: Ontological Domain Distribution (Zero-Overlap Horizontal Bar)
        # ---------------------------------------------------------------------
        if self.ontology_hits:
            onto_counts = Counter(self.ontology_hits).most_common()
            total_hits = sum(c for _, c in onto_counts)
            fig, ax = plt.subplots(figsize=(7.4, 4.2))
            dom_labels = [d for d, _ in reversed(onto_counts)]
            dom_pcts = [100.0 * c / total_hits for _, c in reversed(onto_counts)]
            dom_raw = [c for _, c in reversed(onto_counts)]
            palette = plt.cm.Blues(np.linspace(0.35, 0.88, len(onto_counts)))

            bars = ax.barh(dom_labels, dom_pcts, color=palette, edgecolor="#0f172a", linewidth=0.6)
            ax.set_xlabel("Share of Ontological Domain Detections (%)")
            ax.set_title(f"Broadcast Ontological Domain Distribution (N = {total_hits:,} Detections)", fontweight="bold")
            ax.grid(axis="x", linestyle="--", alpha=0.5)
            ax.set_axisbelow(True)
            for bar, pct, raw in zip(bars, dom_pcts, dom_raw):
                ax.text(
                    pct + 0.6,
                    bar.get_y() + bar.get_height() / 2,
                    f"{pct:.1f}% ({raw})",
                    va="center",
                    fontsize=8.8,
                )
            ax.set_xlim(0, max(dom_pcts) * 1.24)
            fig.tight_layout()
            fig.savefig(os.path.join(self.output_dir, "fig5_ontological_domains.png"), dpi=300, bbox_inches="tight")
            fig.savefig(os.path.join(self.output_dir, "fig5_ontological_domains.pdf"), bbox_inches="tight")
            plt.close(fig)

    def run_analysis(self, limit: int | None = None) -> dict[str, Any]:
        """Execute full batch NLP analysis, export CSV matrices & figures, and return benchmark metrics."""
        if not self.csv_path or not os.path.exists(self.csv_path):
            raise FileNotFoundError(f"Session CSV not found: {self.csv_path}")

        self.unigrams.clear()
        self.bigrams.clear()
        self.ontology_hits.clear()
        self.subdomain_hits.clear()

        tracemalloc.start()
        t_start = time.perf_counter()

        df = self._load_dataframe()
        if limit is not None:
            df = df.tail(limit).copy()

        df["Parsed_DT"] = pd.to_datetime(df["Timestamp"], format="mixed", errors="coerce")
        df = df.sort_values("Parsed_DT").reset_index(drop=True)
        total_rows = len(df)
        self.log(f"Starting Edge-NLP & Ontology analysis on {total_rows} transcribed segments...")

        hourly_records: dict[pd.Timestamp, Counter[str]] = {}
        hourly_chunks: Counter[pd.Timestamp] = Counter()

        for idx, row in df.iterrows():
            seg_domains = self.process_segment(row["Transcript"])
            dt = row["Parsed_DT"]
            if pd.notna(dt):
                bucket = dt.floor("h")
                hourly_chunks[bucket] += 1
                if bucket not in hourly_records:
                    hourly_records[bucket] = Counter()
                hourly_records[bucket].update(seg_domains)

            step = idx + 1
            if step % 100 == 0 or step == total_rows:
                self.log(f"Processed {step}/{total_rows} segments...")

        # Build chronological hourly DataFrame
        hourly_rows = []
        for bucket in sorted(hourly_chunks.keys()):
            entry: dict[str, Any] = {
                "Hour_Timestamp": bucket.strftime("%Y-%m-%d %H:00"),
                "Hour_Label": bucket.strftime("%H:00"),
                "Transcribed_Chunks": hourly_chunks[bucket],
                "Total_Ontology_Hits": sum(hourly_records[bucket].values()),
            }
            for dom in config.BROADCAST_ONTOLOGY.keys():
                entry[dom] = hourly_records[bucket].get(dom, 0)
            hourly_rows.append(entry)
        hourly_df = pd.DataFrame(hourly_rows)

        self.generate_figures(df, hourly_df)

        elapsed_s = time.perf_counter() - t_start
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_ram_mb = peak_bytes / (1024.0 * 1024.0)

        # Export CSV summary artifacts
        if self.unigrams:
            uni_rows = [
                {
                    "Term": term,
                    "English_Gloss": config.PORTUGUESE_TO_ENGLISH_GLOSS.get(term, ""),
                    "Occurrences": count,
                }
                for term, count in Counter(self.unigrams).most_common(100)
            ]
            pd.DataFrame(uni_rows).to_csv(
                os.path.join(self.output_dir, "statistical_matrix.csv"),
                index=False,
                encoding="utf-8-sig",
            )

        if self.ontology_hits:
            tot_onto = len(self.ontology_hits)
            onto_rows = [
                {
                    "Domain": dom,
                    "Detections": cnt,
                    "Share_Percent": round(100.0 * cnt / tot_onto, 2),
                }
                for dom, cnt in Counter(self.ontology_hits).most_common()
            ]
            pd.DataFrame(onto_rows).to_csv(
                os.path.join(self.output_dir, "ontological_distribution.csv"),
                index=False,
                encoding="utf-8-sig",
            )

        if not hourly_df.empty:
            hourly_df.to_csv(
                os.path.join(self.output_dir, "hourly_regime_metrics.csv"),
                index=False,
                encoding="utf-8-sig",
            )

        metrics = {
            "segments_processed": total_rows,
            "total_filtered_tokens": len(self.unigrams),
            "unique_vocabulary": len(set(self.unigrams)),
            "total_ontology_detections": len(self.ontology_hits),
            "elapsed_seconds": round(elapsed_s, 3),
            "peak_ram_mb": round(peak_ram_mb, 2),
            "top_unigrams": Counter(self.unigrams).most_common(10),
            "top_ontology": Counter(self.ontology_hits).most_common(),
        }

        self.log("-" * 56)
        self.log("EDGE-NLP BENCHMARK REPORT:")
        self.log(f"  * Segments Processed      : {total_rows}")
        self.log(f"  * Filtered Lexical Tokens : {len(self.unigrams):,} ({len(set(self.unigrams)):,} unique)")
        self.log(f"  * Ontology Detections     : {len(self.ontology_hits):,}")
        self.log(f"  * Execution Time          : {elapsed_s:.3f} s")
        self.log(f"  * Peak Traced RAM         : {peak_ram_mb:.2f} MB")
        self.log("-" * 56)

        gc.collect()
        return metrics
