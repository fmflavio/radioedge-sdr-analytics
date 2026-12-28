"""
src/dsp_engine.py — Multi-threaded WBFM Software-Defined Radio DSP Engine.

Architecture:
    RTL-SDR (USB) -> Bounded I/Q Queue -> DSP Worker (2-Stage Decimation +
    Stateful Butterworth Channel Filter + Polar FM Discriminator + Configurable
    ITU De-Emphasis) -> Lock-Free SPSC Ring Buffer (Live Audio) & WAV Chunk Accumulator.

Internal Threads:
    - sdr-reader : Dedicated blocking USB I/Q transfer (~256 ms/block). Zero DSP overhead.
    - dsp-worker : Vectorized complex filtering, FM demodulation, SPSC audio streaming,
                   and deterministic chunk accumulation for Edge ASR.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from typing import Callable

import numpy as np
import scipy.signal as signal

try:
    import sounddevice as sd
except Exception:  # pragma: no cover - headless environments without PortAudio
    sd = None

try:
    from rtlsdr import RtlSdr
except Exception:  # pragma: no cover - environments without librtlsdr
    RtlSdr = None

from config import (
    AUDIO_CALLBACK_FRAMES,
    AUDIO_DECIMATION,
    AUDIO_SAMPLE_RATE_HZ,
    BLOCKS_PER_CHUNK,
    BUTTERWORTH_ORDER,
    DEFAULT_DEEMPHASIS_TAU,
    DEFAULT_FREQ_MHZ,
    DEFAULT_GAIN_DB,
    IQ_DECIMATION,
    RING_BUFFER_SAMPLES,
    SDR_BLOCK_SIZE,
    SDR_SAMPLE_RATE_HZ,
    WBFM_BANDWIDTH_HZ,
)

logger = logging.getLogger(__name__)

# Post-Stage-1 I/Q Nyquist frequency: (1.024 MHz / 4) / 2 = 128 kHz
_POST_IQ_NYQUIST_HZ: float = (SDR_SAMPLE_RATE_HZ / IQ_DECIMATION) / 2.0


class DSPEngine:
    """Real-time WBFM baseband capture, demodulation, and lock-free audio streaming engine."""

    def __init__(
        self,
        frequency_mhz: float = DEFAULT_FREQ_MHZ,
        gain_db: float = DEFAULT_GAIN_DB,
        deemphasis_tau: float = DEFAULT_DEEMPHASIS_TAU,
    ) -> None:
        self.frequency_mhz: float = frequency_mhz
        self.gain_db: float = gain_db
        self.bandwidth_hz: float = WBFM_BANDWIDTH_HZ
        self.deemphasis_tau: float = deemphasis_tau
        self.volume: float = 1.0

        # Runtime state flags
        self._running: bool = False
        self.live_audio_enabled: bool = False
        self.recording_enabled: bool = False

        # Hardware handles
        self.sdr = None
        self.audio_stream = None

        # Bounded producer-consumer I/Q queue between sdr-reader and dsp-worker
        self._iq_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=4)

        # Lock-free Single-Producer Single-Consumer (SPSC) audio ring buffer
        self.ring_buffer: np.ndarray = np.zeros(RING_BUFFER_SAMPLES, dtype=np.float32)
        self.ring_write: int = 0
        self.ring_read: int = 0
        self._reset_lock: threading.Lock = threading.Lock()

        # Latest raw I/Q frame reference exposed to the GUI spectrum analyzer
        self.spectrum_iq_frame: np.ndarray | None = None

        # ASR chunk accumulation buffer
        self.asr_chunk_buffer: list[np.ndarray] = []

        # Event callbacks wired by the GUI or CLI controller
        self.on_actual_gain: Callable[[float], None] | None = None
        self.on_hardware_error: Callable[[str], None] | None = None
        self.on_chunk_ready: Callable[[np.ndarray], None] | None = None
        self.on_check_schedule: Callable[[], None] | None = None

    # =========================================================================
    # PUBLIC CONTROL API
    # =========================================================================

    def start(self) -> None:
        """Launch isolated background threads for USB I/Q capture and WBFM DSP."""
        self._running = True
        threading.Thread(
            target=self._sdr_reader_loop,
            daemon=True,
            name="sdr-reader",
        ).start()
        threading.Thread(
            target=self._dsp_worker_loop,
            daemon=True,
            name="dsp-worker",
        ).start()
        logger.info(
            "DSPEngine started (%.1f MHz, %.1f dB, tau=%.0f us)",
            self.frequency_mhz,
            self.gain_db,
            self.deemphasis_tau * 1e6,
        )

    def stop(self) -> None:
        """Gracefully stop worker threads and release audio/USB hardware handles."""
        self._running = False
        self._close_audio_stream()
        self._close_sdr()
        logger.info("DSPEngine stopped")

    def set_frequency(self, mhz: float) -> None:
        self.frequency_mhz = mhz
        if self.sdr is not None:
            try:
                self.sdr.center_freq = mhz * 1e6
            except Exception:
                logger.warning("Failed to retune RTL-SDR to %.1f MHz", mhz)

    def set_gain(self, db: float) -> None:
        """Snap requested RF gain (dB) to the closest discrete tuner gain step."""
        self.gain_db = db
        if self.sdr is None:
            return
        try:
            valid_steps = self.sdr.valid_gains_db
            snapped = min(valid_steps, key=lambda g: abs(g - db))
            self.sdr.set_manual_gain_enabled(True)
            self.sdr.gain = snapped
            if self.on_actual_gain:
                self.on_actual_gain(snapped)
        except Exception:
            logger.warning("Failed to apply RF gain %.1f dB", db)

    def set_deemphasis(self, tau_seconds: float) -> None:
        """Update FM de-emphasis time constant (e.g., 75e-6 or 50e-6 s)."""
        self.deemphasis_tau = tau_seconds

    def set_volume(self, linear_gain: float) -> None:
        self.volume = linear_gain

    def reset_ring_buffer(self) -> None:
        """Atomically clear SPSC ring buffer pointers when toggling live audio."""
        with self._reset_lock:
            self.ring_buffer.fill(0.0)
            self.ring_write = 0
            self.ring_read = 0

    # =========================================================================
    # PURE DSP HELPER METHODS (UNIT-TESTABLE WITHOUT HARDWARE)
    # =========================================================================

    @staticmethod
    def compute_deemphasis_coeffs(
        tau: float, sample_rate: int = AUDIO_SAMPLE_RATE_HZ
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute single-pole IIR de-emphasis filter coefficients H(z) = alpha / (1 - (1-alpha)z^-1)."""
        dt = 1.0 / sample_rate
        alpha = dt / (tau + dt)
        b = np.array([alpha], dtype=np.float64)
        a = np.array([1.0, -(1.0 - alpha)], dtype=np.float64)
        return b, a

    @staticmethod
    def compute_psd_db(iq_samples: np.ndarray, fft_size: int = 4096) -> np.ndarray:
        """Compute shifted Power Spectral Density (PSD) in decibels with numerical floor."""
        window = iq_samples[:fft_size]
        spectrum = np.fft.fftshift(np.fft.fft(window))
        return 10.0 * np.log10(np.abs(spectrum) ** 2 + 1e-12)

    @staticmethod
    def polar_discriminator(iq_filtered: np.ndarray, prev_sample: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Demodulate FM instantaneous frequency deviation via consecutive phase difference."""
        iq_concat = np.concatenate((prev_sample, iq_filtered))
        next_prev = np.array([iq_filtered[-1]], dtype=complex)
        demod = np.angle(iq_concat[1:] * np.conj(iq_concat[:-1]))
        return demod, next_prev

    # =========================================================================
    # REAL-TIME AUDIO DRIVER CALLBACK (CONSUMER)
    # =========================================================================

    def audio_callback(self, out: np.ndarray, frames: int, time_info, status) -> None:
        """Feed PortAudio output stream from the lock-free SPSC ring buffer."""
        wr = self.ring_write
        rd = self.ring_read
        available = (wr - rd) % RING_BUFFER_SAMPLES

        if available >= frames:
            end = rd + frames
            if end <= RING_BUFFER_SAMPLES:
                out[:, 0] = self.ring_buffer[rd:end]
            else:
                first_part = RING_BUFFER_SAMPLES - rd
                out[:first_part, 0] = self.ring_buffer[rd:]
                out[first_part:, 0] = self.ring_buffer[: frames - first_part]
            self.ring_read = (rd + frames) % RING_BUFFER_SAMPLES
        else:
            out.fill(0.0)
            if status:
                logger.debug("Audio buffer underrun: available=%d, requested=%d", available, frames)

    # =========================================================================
    # THREAD 1 — USB I/Q READER
    # =========================================================================

    def _sdr_reader_loop(self) -> None:
        if RtlSdr is None:
            msg = "pyrtlsdr / librtlsdr is not installed or unavailable in PATH."
            logger.warning(msg)
            if self.on_hardware_error:
                self.on_hardware_error(msg)
            return

        try:
            self.sdr = RtlSdr()
            self.sdr.sample_rate = SDR_SAMPLE_RATE_HZ
            self.sdr.center_freq = self.frequency_mhz * 1e6
            self._apply_initial_gain()
            logger.info(
                "RTL-SDR initialized: %.3f MHz @ %d kS/s",
                self.frequency_mhz,
                SDR_SAMPLE_RATE_HZ // 1000,
            )

            consecutive_errors = 0
            max_errors = 5

            while self._running:
                try:
                    samples = self.sdr.read_samples(SDR_BLOCK_SIZE)
                    consecutive_errors = 0
                    self.spectrum_iq_frame = samples
                    try:
                        self._iq_queue.put_nowait(samples)
                    except queue.Full:
                        logger.debug("I/Q queue full — dropping oldest cycle")

                except OSError as exc:
                    logger.error("Unrecoverable RTL-SDR USB disconnect: %s", exc)
                    self._running = False
                    if self.on_hardware_error:
                        self.on_hardware_error(f"SDR hardware disconnected: {exc}")
                    break

                except Exception:
                    consecutive_errors += 1
                    logger.exception("SDR read error (%d/%d)", consecutive_errors, max_errors)
                    if consecutive_errors >= max_errors:
                        self._running = False
                        if self.on_hardware_error:
                            self.on_hardware_error("Maximum consecutive SDR read errors reached.")
                        break
                    time.sleep(0.5)

        except Exception as exc:
            logger.info("RTL-SDR hardware not connected (offline analysis mode ready): %s", exc)
            if self.on_hardware_error:
                self.on_hardware_error(str(exc))

    def _apply_initial_gain(self) -> None:
        try:
            valid_steps = self.sdr.valid_gains_db
            snapped = min(valid_steps, key=lambda g: abs(g - self.gain_db))
            self.sdr.set_manual_gain_enabled(True)
            self.sdr.gain = snapped
            if self.on_actual_gain:
                self.on_actual_gain(snapped)
        except Exception:
            logger.warning("Falling back to automatic RTL-SDR tuner gain")

    # =========================================================================
    # THREAD 2 — STATEFUL WBFM DSP WORKER (PRODUCER)
    # =========================================================================

    def _dsp_worker_loop(self) -> None:
        cached_tau: float = -1.0
        b_deemp = a_deemp = zi_deemp = None

        cached_bw: float = 0.0
        b_chan = a_chan = zi_chan = None
        prev_iq = np.array([0j], dtype=complex)

        if sd is not None:
            try:
                self.audio_stream = sd.OutputStream(
                    samplerate=AUDIO_SAMPLE_RATE_HZ,
                    channels=1,
                    dtype="float32",
                    blocksize=AUDIO_CALLBACK_FRAMES,
                    callback=self.audio_callback,
                    latency="high",
                )
                self.audio_stream.start()
            except Exception as exc:
                logger.warning("Audio output device unavailable (headless mode): %s", exc)

        while self._running:
            try:
                samples = self._iq_queue.get(timeout=1.0)
            except queue.Empty:
                continue

            try:
                if not (self.live_audio_enabled or self.recording_enabled):
                    continue

                # 1. Stage-1 I/Q Decimation (1.024 MHz -> 256 kHz)
                iq_dec = samples[::IQ_DECIMATION]

                # 2. Stateful 3rd-order Butterworth channel filter
                if self.bandwidth_hz != cached_bw:
                    cached_bw = self.bandwidth_hz
                    cutoff_norm = min(cached_bw / 2.0, _POST_IQ_NYQUIST_HZ - 1.0) / _POST_IQ_NYQUIST_HZ
                    b_chan, a_chan = signal.butter(BUTTERWORTH_ORDER, cutoff_norm, btype="low")
                    zi_chan = signal.lfilter_zi(b_chan, a_chan) * iq_dec[0]

                iq_filt, zi_chan = signal.lfilter(b_chan, a_chan, iq_dec, zi=zi_chan)

                # 3. Polar FM Phase-Difference Discriminator
                demod, prev_iq = self.polar_discriminator(iq_filt, prev_iq)

                # 4. Stage-2 Audio Decimation (256 kHz -> 32 kHz) + ITU De-emphasis
                if self.deemphasis_tau != cached_tau:
                    cached_tau = self.deemphasis_tau
                    b_deemp, a_deemp = self.compute_deemphasis_coeffs(cached_tau, AUDIO_SAMPLE_RATE_HZ)
                    zi_deemp = signal.lfilter_zi(b_deemp, a_deemp) * 0.0

                audio_dec = demod[::AUDIO_DECIMATION]
                audio_filt, zi_deemp = signal.lfilter(b_deemp, a_deemp, audio_dec, zi=zi_deemp)
                audio_pcm = (audio_filt * self.volume * 0.5).astype(np.float32)

                # 5. Publish to SPSC Ring Buffer
                if self.live_audio_enabled:
                    self._write_ring_buffer(audio_pcm)

                # 6. Accumulate deterministic 76.8-s chunks for Edge ASR
                if self.recording_enabled:
                    self.asr_chunk_buffer.append(audio_pcm)
                    if len(self.asr_chunk_buffer) >= BLOCKS_PER_CHUNK:
                        chunk = np.concatenate(self.asr_chunk_buffer[:BLOCKS_PER_CHUNK])
                        self.asr_chunk_buffer = self.asr_chunk_buffer[BLOCKS_PER_CHUNK:]
                        if self.on_chunk_ready:
                            self.on_chunk_ready(chunk)
                        if self.on_check_schedule:
                            self.on_check_schedule()

            except Exception:
                logger.exception("Error inside WBFM DSP worker")

    def _write_ring_buffer(self, audio: np.ndarray) -> None:
        """Write samples to SPSC ring buffer; overwrite oldest samples on overflow."""
        n = len(audio)
        wr = self.ring_write
        rd = self.ring_read
        free_space = (rd - wr - 1) % RING_BUFFER_SAMPLES

        if n > free_space:
            overflow = n - free_space
            self.ring_read = (rd + overflow) % RING_BUFFER_SAMPLES

        end = wr + n
        if end <= RING_BUFFER_SAMPLES:
            self.ring_buffer[wr:end] = audio
        else:
            first_part = RING_BUFFER_SAMPLES - wr
            self.ring_buffer[wr:] = audio[:first_part]
            self.ring_buffer[: n - first_part] = audio[first_part:]

        self.ring_write = (wr + n) % RING_BUFFER_SAMPLES

    def _close_audio_stream(self) -> None:
        if self.audio_stream is not None:
            try:
                self.audio_stream.stop()
                self.audio_stream.close()
            except Exception:
                logger.exception("Error closing audio stream")
            finally:
                self.audio_stream = None

    def _close_sdr(self) -> None:
        if self.sdr is not None:
            try:
                self.sdr.close()
            except Exception:
                logger.exception("Error closing RTL-SDR device")
            finally:
                self.sdr = None
