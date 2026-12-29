# 📡 RadioEdge: Edge-AI Software-Defined Radio Pipeline for Automated FM Broadcast Transcription and Semantic Monitoring

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyQt6](https://img.shields.io/badge/GUI-PyQt6%20%7C%20pyqtgraph-41CD52?logo=qt&logoColor=white)](https://www.riverbankcomputing.com/software/pyqt/)
[![Edge AI](https://img.shields.io/badge/Edge%20AI-Whisper%20ASR%20%7C%20NLP-FF6F00)](https://github.com/openai/whisper)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](./LICENSE)

**RadioEdge** is an open-source, fully offline **Edge-AI and Software-Defined Radio (SDR)** framework that automates baseband wideband FM (WBFM) acquisition, multi-stage digital signal demodulation, real-time spectral visualization, local neural speech-to-text transcription, and statistical/ontological content monitoring on commodity personal computers—with **zero cloud API dependencies**.

Designed under the *"Audio as Data"* empirical research paradigm, RadioEdge transforms volatile analog terrestrial radio broadcasts into auditable, timestamped text corpora, lexical frequency matrices, and thematic regime-shift dashboards for broadcast compliance auditing, media monitoring, and computational social science.

<p align="center">
  <img src="./assets/radioedge_gui_en.png" alt="RadioEdge English PyQt6 Desktop Workstation" width="96%"/>
  <br/>
  <em>Figure 1 — RadioEdge native PyQt6 desktop workstation displaying real-time 4,096-point FFT Power Spectral Density (100.9 MHz WBFM carrier), configurable ITU-R de-emphasis (75 µs / 50 µs), and live Edge-ASR/NLP telemetry.</em>
</p>

---

## ✨ Key Architectural Highlights

- **📻 Multi-Threaded Stateful WBFM DSP Engine (`src/dsp_engine.py`):**
  - Decouples blocking USB I/Q transfers (`sdr-reader`, $1.024\text{ MS/s}$, $262{,}144$ complex samples/block) from vectorized baseband processing (`dsp-worker`).
  - Two-stage decimation ($1.024\text{ MHz} \xrightarrow{\div 4} 256\text{ kHz} \xrightarrow{\div 8} 32\text{ kHz}$) paired with a stateful 3rd-order Butterworth channel filter ($170\text{ kHz}$ passband, preserving delay states `zi` across block boundaries), a polar phase-difference FM discriminator, and **configurable ITU FM de-emphasis** ($\tau = 75\,\mu\text{s}$ for Americas / ITU Region 2; $\tau = 50\,\mu\text{s}$ for Europe, Australia & Asia-Pacific / ITU Regions 1 & 3).
  - Feeds live speaker monitoring through a **lock-free Single-Producer Single-Consumer (SPSC) ring buffer** ($128{,}000$ samples, $4\text{ s}$ @ $32\text{ kHz}$) to eliminate GIL and audio-driver contention.
- **🎙️ Hallucination-Resilient Local Edge ASR (`src/transcriber.py`):**
  - Accumulates deterministic $76.8\text{-second}$ PCM WAV chunks ($300 \times 0.256\text{ s}$ blocks) and dispatches concurrent background inference via a bounded `ThreadPoolExecutor` running OpenAI Whisper (`base`, FP32 CPU-compatible).
  - Suppresses RF-noise-induced autoregressive repetition loops (`condition_on_previous_text=False`, `no_speech_threshold=0.6`, degenerate token-loop rejection) and writes mutex-synchronized CSV transcripts.
- **🧠 Low-Footprint Multilingual Edge-NLP & Domain Ontology (`src/analytics.py`):**
  - Uses lazy module loading to keep baseline GUI memory minimal; batch processing over the 8.5-hour corpus (39,374 raw words) completes in **~4.6 seconds** (including 300-DPI PNG & vector PDF rendering) with a peak traced Python heap of **18.1 MB**.
  - Supports pluggable English (`en`) and Portuguese (`pt`) broadcast stopword profiles, bilingual lexical glosses, chronological overnight midnight-crossing telemetry, and a 9-domain hierarchical broadcast ontology (*Politics & Legislative Affairs*, *Culture & Entertainment*, *Journalism & Public Utility*, *Economics & Finance*, *Public Safety & Crime*, *Sports*, *Religion & Faith*, *Traffic & Logistics*, and *Society & Events*).
- **🖥️ GPU-Accelerated Desktop Workstation (`app.py`):**
  - Dark-themed PyQt6 + `pyqtgraph` interface rendering real-time $4{,}096$-point FFT Power Spectral Density (PSD), manual/duration/scheduled capture controls, and archive re-transcription.

---

## 🏗️ End-to-End Pipeline

<p align="center">
  <img src="./assets/architecture_pipeline.png" alt="RadioEdge Multi-Threaded Edge Architecture" width="98%"/>
</p>

For full software engineering specifications, thread concurrency invariants, and mathematical formulations, see **[ARCHITECTURE.md](./ARCHITECTURE.md)**.

---

## 📊 Empirical Field Validation Showcase (8.5-Hour 100.9 MHz Capture)

To validate long-running edge stability without cloud dependencies, RadioEdge monitored a live **100.9 MHz public legislative FM broadcaster** continuously for **8.5 hours** overnight (22:18 to 06:30 UTC-5), capturing **379 deterministic 76.8-s WAV segments** with zero USB buffer overruns, automatically rejecting **12 static/non-vocal segments (3.2%)**, and transcribing **367 speech segments (39,374 words)** within a **18.1 MB** peak Python analytics heap footprint:

| Chronological Telemetry & 03:00 Regime Shift | Nine-Domain Ontological Distribution ($N = 1{,}146$) |
| :---: | :---: |
| ![Temporal Dynamics](./data/sessions/session_20260525_2212/analytics/fig3_temporal_dynamics.png) | ![Ontological Domains](./data/sessions/session_20260525_2212/analytics/fig5_ontological_domains.png) |
| **Top Extracted Broadcast Entities (Unigrams)** | **Top Multi-Word Broadcast Expressions (Bigrams)** |
| ![Top Entities](./data/sessions/session_20260525_2212/analytics/fig1_top_entities.png) | ![Bigram Expressions](./data/sessions/session_20260525_2212/analytics/fig2_bigram_expressions.png) |

---

## 🚀 Quick Start

### 1. Prerequisites
- **Python 3.10+**
- **FFmpeg** available on `PATH` (required by Whisper audio decoding)
- *(For live RF capture only)* **RTL-SDR V4** USB receiver + `librtlsdr` native library (see [`tools/rtl-sdr/README.md`](./tools/rtl-sdr/README.md))

### 2. Installation
```bash
git clone https://github.com/fmflavio/radioedge-sdr-analytics.git
cd radioedge-sdr-analytics

python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Reproduce the Paper's 8.5-Hour Empirical Benchmark & Figures (No Hardware Required)
This repository includes the complete empirical 8.5-hour FM broadcast dataset (`379` captured segments; `367` valid speech transcripts after static/silence filtering, recorded continuously from 22:18 to 06:30 on a 100.9 MHz public legislative FM broadcaster):

```bash
python scripts/reproduce_paper_results.py
```

Or run the headless CLI analyzer on any session CSV:
```bash
python main.py --analyze data/sessions/session_20260525_2212/transcriptions_session_20260525_2212.csv --lang pt
```

Generated 300-DPI PNG and vector PDF charts (`fig1_top_entities`, `fig2_bigram_expressions`, `fig3_temporal_dynamics`, `fig4_wordcloud`, `fig5_ontological_domains`) and statistical CSV summaries are written to `data/sessions/session_20260525_2212/analytics/`.

### 4. Run Automated Unit Tests
```bash
python -m unittest discover -s tests -v
```

### 5. Launch the Interactive Desktop Workstation
```bash
python main.py
```

---

## 📂 Repository Structure

```text
radioedge-sdr-analytics/
├── main.py                          # Cross-platform bootstrap & headless CLI entry point
├── app.py                           # PyQt6 + pyqtgraph real-time spectrum & Edge-AI GUI
├── config.py                        # DSP constants, ITU de-emphasis, multilingual lexicons & ontology
├── requirements.txt                 # Python dependencies
├── CITATION.cff                     # Academic citation metadata
├── ARCHITECTURE.md                  # Detailed DSP, concurrency & software architecture specification
├── LICENSE                          # GNU General Public License v3.0 (GPL-3.0)
├── src/
│   ├── dsp_engine.py                # Multi-threaded RTL-SDR reader, stateful WBFM DSP & SPSC ring
│   ├── transcriber.py               # Thread-safe local Whisper ASR & RF anti-hallucination filter
│   └── analytics.py                 # Batch Edge-NLP, ontological mapper & publication figure engine
├── scripts/
│   └── reproduce_paper_results.py   # One-command reproduction of all paper tables & figures
├── tests/
│   └── test_pipeline.py             # Unit tests for DSP math, ring buffer, ASR guards & NLP
├── tools/rtl-sdr/
│   └── README.md                    # Cross-platform librtlsdr / WinUSB setup guide
└── data/sessions/
    └── session_20260525_2212/       # Empirical 8.5-hour 100.9 MHz FM validation dataset
        ├── transcriptions_session_20260525_2212.csv
        └── analytics/               # Reproducible CSV matrices, JSON summary & 300-DPI/PDF figures
```

---

## 📄 License

Distributed under the **GNU General Public License v3.0 (GPL-3.0)**. See [`LICENSE`](./LICENSE) for full terms.
