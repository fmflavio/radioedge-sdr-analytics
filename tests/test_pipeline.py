"""
tests/test_pipeline.py — Automated Unit Test Suite for RadioEdge.

Verifies mathematical correctness of the WBFM DSP chain (ITU 75 us / 50 us
de-emphasis IIR coefficients, polar FM phase-difference discriminator, 4,096-pt
PSD calculation, lock-free SPSC ring buffer wrap-around), Whisper anti-hallucination
guards, and Edge-NLP ontological analytics without requiring physical SDR hardware.
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.analytics import BroadcastAnalyzer
from src.dsp_engine import DSPEngine
from src.transcriber import BroadcastTranscriber


class TestDSPEngine(unittest.TestCase):
    def test_deemphasis_coefficients_stability(self) -> None:
        for tau in (75e-6, 50e-6):
            b, a = DSPEngine.compute_deemphasis_coeffs(tau, sample_rate=32_000)
            self.assertEqual(len(b), 1)
            self.assertEqual(len(a), 2)
            # Single-pole IIR pole must lie strictly inside unit circle
            pole = -a[1]
            self.assertGreater(pole, 0.0)
            self.assertLess(pole, 1.0)
            # DC gain must equal 1.0
            dc_gain = b[0] / (1.0 + a[1])
            self.assertAlmostEqual(dc_gain, 1.0, places=9)

    def test_polar_fm_discriminator_recover_tone(self) -> None:
        fs = 256_000.0
        n = np.arange(2048)
        f_offset = 12_000.0  # Constant +12 kHz carrier offset
        phase = 2.0 * np.pi * (f_offset / fs) * n
        iq = np.exp(1j * phase)
        prev = np.array([np.exp(-1j * 2.0 * np.pi * (f_offset / fs))], dtype=complex)
        demod, next_prev = DSPEngine.polar_discriminator(iq, prev)
        expected_rad = 2.0 * np.pi * (f_offset / fs)
        np.testing.assert_allclose(demod, expected_rad, atol=1e-6)
        self.assertEqual(next_prev.shape, (1,))

    def test_psd_db_detects_carrier_peak(self) -> None:
        n = np.arange(4096)
        iq = np.exp(1j * 2.0 * np.pi * 0.125 * n)  # Strong tone at +fs/8
        psd = DSPEngine.compute_psd_db(iq, fft_size=4096)
        self.assertEqual(psd.shape, (4096,))
        peak_bin = int(np.argmax(psd))
        self.assertEqual(peak_bin, 2048 + 512)
        self.assertGreater(psd[peak_bin] - np.median(psd), 50.0)

    def test_spsc_ring_buffer_wraparound(self) -> None:
        engine = DSPEngine()
        chunk = np.ones(80_000, dtype=np.float32) * 0.25
        engine._write_ring_buffer(chunk)
        engine._write_ring_buffer(chunk)  # Forces wrap-around & overflow handling across 128k ring
        out = np.zeros((2048, 1), dtype=np.float32)
        engine.audio_callback(out, 2048, None, 0)
        np.testing.assert_allclose(out[:, 0], 0.25, atol=1e-6)


class TestTranscriberGuards(unittest.TestCase):
    def test_anti_hallucination_filter(self) -> None:
        self.assertFalse(BroadcastTranscriber.is_valid_transcript(""))
        self.assertFalse(BroadcastTranscriber.is_valid_transcript("..."))
        self.assertFalse(BroadcastTranscriber.is_valid_transcript("Obrigado."))
        self.assertFalse(BroadcastTranscriber.is_valid_transcript("Thank you."))
        self.assertFalse(BroadcastTranscriber.is_valid_transcript(" ".join(["no"] * 12)))
        self.assertTrue(
            BroadcastTranscriber.is_valid_transcript(
                "Senate committee debates public health budget bill in plenary session."
            )
        )


class TestBroadcastAnalyzer(unittest.TestCase):
    def test_midnight_crossing_and_multilingual_ontology(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_file = os.path.join(tmpdir, "sample.csv")
            rows = [
                {
                    "Timestamp": "2026-05-25 23:15:00",
                    "Frequency_MHz": 100.9,
                    "Audio_Path": "audios/a1.wav",
                    "Transcript": "Radio broadcast plays Brazilian music and singer interview.",
                },
                {
                    "Timestamp": "2026-05-26 05:20:00",
                    "Frequency_MHz": 100.9,
                    "Audio_Path": "audios/a2.wav",
                    "Transcript": "Senate committee voting on federal tax bill and budget legislation.",
                },
            ]
            pd.DataFrame(rows).to_csv(csv_file, index=False)

            out_dir = os.path.join(tmpdir, "out")
            analyzer = BroadcastAnalyzer(csv_path=csv_file, output_dir=out_dir, language="en")
            metrics = analyzer.run_analysis()

            self.assertEqual(metrics["segments_processed"], 2)
            self.assertGreater(metrics["total_ontology_detections"], 4)
            hourly = pd.read_csv(os.path.join(out_dir, "hourly_regime_metrics.csv"))
            # Verify chronological order across midnight (23:00 before 05:00)
            self.assertEqual(hourly["Hour_Label"].tolist(), ["23:00", "05:00"])
            self.assertTrue(os.path.exists(os.path.join(out_dir, "fig1_top_entities.pdf")))
            self.assertTrue(os.path.exists(os.path.join(out_dir, "fig5_ontological_domains.pdf")))


if __name__ == "__main__":
    unittest.main()
