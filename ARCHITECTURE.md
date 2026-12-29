# 📐 RadioEdge Technical & Architectural Specification

## 1. System Overview

<p align="center">
  <img src="./assets/architecture_pipeline.png" alt="RadioEdge Decoupled Multi-Threaded Architecture" width="98%"/>
</p>

**RadioEdge** implements a decoupled, three-tier local edge-computing architecture for continuous analog FM broadcast monitoring:

1. **Physical & Baseband DSP Tier (`src/dsp_engine.py`):** Interfaces with commodity RTL2832U / R828D tuners (RTL-SDR V4) at $f_s = 1.024\text{ MS/s}$, performing multi-stage decimation, stateful channel filtering, polar FM demodulation, ITU de-emphasis, and lock-free audio ring buffering.
2. **Neural Speech-to-Text Tier (`src/transcriber.py`):** Slices demodulated $32\text{ kHz}$ PCM audio into deterministic $76.8\text{-second}$ windows and executes local OpenAI Whisper inference across worker threads with RF-specific anti-hallucination guardrails.
3. **Statistical & Ontological Edge-NLP Tier (`src/analytics.py`):** Performs regex lexical sanitization, broadcast stopword filtering, unigram/bigram extraction, chronological hourly regime tracking, and deterministic classification over a 9-domain hierarchical broadcast ontology.

---

## 2. Mathematical Signal Processing Formulation

### 2.1 Baseband Acquisition and Two-Stage Decimation
Raw complex baseband samples $x[n] = I[n] + jQ[n]$ are acquired in blocks of $N_{\text{blk}} = 262{,}144$ samples ($T_{\text{blk}} = N_{\text{blk}} / f_s = 0.256\text{ s}$).

- **Stage-1 I/Q Decimation ($\div 4$):** Reduces the complex rate from $1.024\text{ MS/s}$ to $f_{s,1} = 256\text{ kHz}$ (Nyquist frequency $128\text{ kHz}$).
- **Stateful Channel Filtering:** A 3rd-order IIR Butterworth low-pass filter with cutoff $f_c = B_{\text{WBFM}} / 2 = 85\text{ kHz}$ isolates the $170\text{ kHz}$ wideband FM channel while preserving filter delay states $\mathbf{z}_i$ across consecutive $256\text{ ms}$ blocks to eliminate boundary phase clicks.

### 2.2 Polar Phase-Difference FM Discriminator
Instantaneous frequency deviation is extracted without costly trigonometric arctangent look-up tables via complex conjugate multiplication across adjacent filtered samples (retaining $y[-1]$ from the prior block):

$$d[k] = \arg\!\left(y[k]\cdot y^*[k-1]\right)$$

### 2.3 Audio Decimation and Configurable ITU De-Emphasis
Stage-2 decimation ($\div 8$) yields a $f_{s,a} = 32\text{ kHz}$ audio stream, matching twice the $16\text{ kHz}$ internal mel-spectrogram front-end of Whisper while preserving speech intelligibility for live monitoring. Commercial FM transmitters apply high-frequency pre-emphasis; RadioEdge restores flat spectral balance via a single-pole IIR de-emphasis filter with configurable time constant $\tau \in \{75\,\mu\text{s}, 50\,\mu\text{s}\}$:

$$\alpha = \frac{\Delta t}{\tau + \Delta t}, \quad \Delta t = \frac{1}{f_{s,a}}, \qquad H_{\text{deemp}}(z) = \frac{\alpha}{1 - (1 - \alpha)z^{-1}}$$

### 2.4 Real-Time Power Spectral Density (PSD)
Every $220\text{ ms}$, the GUI thread computes a $4{,}096$-point FFT over the latest complex I/Q reference buffer without locking the DSP pipeline:

$$\text{PSD}_{\text{dB}}(f) = 10 \log_{10}\!\left(\left|\mathcal{F}_{4096}\{x[n]\}\right|^2 + \epsilon\right), \quad \epsilon = 10^{-12}$$

---

## 3. Concurrency & Memory Engineering Patterns

1. **USB Reader / DSP Worker Decoupling:** `sdr-reader` executes only `sdr.read_samples()` and enqueues NumPy array pointers into a bounded `queue.Queue(maxsize=4)`, preventing Python GIL or filter arithmetic stalls from overflowing hardware USB buffers.
2. **Lock-Free SPSC Audio Ring Buffer:** `dsp-worker` (single producer) writes demodulated float32 frames into a preallocated $128{,}000$-sample array before updating `ring_write`; PortAudio's real-time callback (single consumer) snapshots `ring_write` once per $2{,}048$-frame callback without mutex locking.
3. **Mutex-Guarded Concurrent ASR Persistence:** Up to 2 concurrent Whisper worker threads transcribe $76.8\text{ s}$ WAV chunks ($300 \times 0.256\text{ s}$) in background FP32 mode and serialize CSV appends through `threading.Lock()`.
4. **Lazy Analytics Loading:** Heavy scientific plotting libraries (`pandas`, `matplotlib`, `seaborn`, `wordcloud`) are imported strictly inside the batch analytics worker, keeping runtime heap usage minimal (`tracemalloc` peak $\approx 18.1\text{ MB}$ during full corpus analytics and chart rendering).
