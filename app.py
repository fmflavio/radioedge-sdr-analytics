"""
app.py — PyQt6 Real-Time Desktop GUI for RadioEdge.

Provides GPU-accelerated RF Power Spectral Density (PSD) visualization via
pyqtgraph, live WBFM audio monitoring, configurable ITU de-emphasis (75 us / 50 us),
multilingual local Whisper ASR session management, concurrent re-transcription,
and one-click batch Edge-NLP statistical dashboard generation.
"""

from __future__ import annotations

import logging
import os
import threading
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import numpy as np
import pyqtgraph as pg
import qtawesome as qta
from PyQt6.QtCore import QSize, Qt, QTime, QTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QSlider,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QTextEdit,
    QTimeEdit,
    QVBoxLayout,
    QWidget,
)

from config import (
    AUDIO_SAMPLE_RATE_HZ,
    DEEMPHASIS_STANDARDS,
    DEFAULT_DEEMPHASIS_TAU,
    DEFAULT_FREQ_MHZ,
    DEFAULT_GAIN_DB,
    DEFAULT_LANGUAGE,
    DEFAULT_WHISPER_MODEL,
    FFT_SIZE,
    MAX_WHISPER_WORKERS,
    SESSIONS_DIR,
    SIDEBAR_WIDTH_PX,
    SPECTRUM_TIMER_MS,
)
from src.dsp_engine import DSPEngine
from src.transcriber import BroadcastTranscriber

logger = logging.getLogger(__name__)

GLOBAL_STYLESHEET = """
QMainWindow {
    background-color: #0f1015;
    color: #e2e8f0;
    font-family: 'Segoe UI', system-ui, sans-serif;
}
QWidget { font-size: 13px; color: #e2e8f0; }
QLabel { color: #e2e8f0; }
QTabWidget::pane {
    border: 1px solid #2d3748;
    background-color: #1a202c;
    border-radius: 6px;
    margin-top: -1px;
}
QTabBar::tab {
    background: #2d3748;
    color: #a0aec0;
    padding: 8px 16px;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    margin-right: 4px;
}
QTabBar::tab:selected {
    background: #1a202c;
    color: #00ffcc;
    font-weight: bold;
    border: 1px solid #2d3748;
    border-bottom: 1px solid #1a202c;
}
QGroupBox {
    border: 1px solid #2d3748;
    border-radius: 8px;
    margin-top: 18px;
    padding-top: 15px;
    font-weight: bold;
    color: #cbd5e0;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 5px;
    color: #00ffcc;
}
QSlider::groove:horizontal {
    border: 1px solid #2d3748;
    height: 6px;
    background: #0f1015;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #00ffcc;
    width: 16px;
    margin: -5px 0;
    border-radius: 8px;
}
QLineEdit, QDoubleSpinBox, QSpinBox, QTimeEdit, QComboBox {
    background-color: #0f1015;
    border: 1px solid #2d3748;
    border-radius: 4px;
    padding: 6px;
    color: #e2e8f0;
}
QTextEdit {
    background-color: #0a0b0e;
    color: #33ffdb;
    font-family: 'Consolas', 'Courier New', monospace;
    font-size: 12px;
    border: 1px solid #2d3748;
    border-radius: 6px;
    padding: 8px;
}
QPushButton {
    background-color: #2d3748;
    border: 1px solid #4a5568;
    border-radius: 4px;
    padding: 8px;
    color: white;
    font-weight: bold;
}
QPushButton:hover {
    background-color: #4a5568;
    border: 1px solid #00ffcc;
}
QPushButton:disabled {
    background-color: #1a202c;
    color: #4a5568;
    border: 1px solid #2d3748;
}
"""


class MainWindow(QMainWindow):
    """Primary desktop window orchestrating RTL-SDR DSP, Whisper ASR, and Edge-NLP."""

    sig_log = pyqtSignal(str)
    sig_gain = pyqtSignal(float)
    sig_retranscribe_done = pyqtSignal()
    sig_analytics_done = pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("RadioEdge — Real-Time SDR Spectrum & Edge-AI Broadcast Analytics")
        self.resize(1320, 860)
        self.setMinimumWidth(1020)
        self.setStyleSheet(GLOBAL_STYLESHEET)

        self.sig_log.connect(self._append_log)
        self.sig_gain.connect(self._update_gain_label)
        self.sig_retranscribe_done.connect(self._restore_retranscribe_ui)
        self.sig_analytics_done.connect(self._restore_analytics_ui)

        self.recording_active = False
        self.capture_start_ts = 0.0
        self.target_duration_s = 0.0
        self.target_clock_hhmm = ""
        self._retranscribing = False
        self._cancel_retranscribe = False

        self.current_session_name = f"session_{datetime.now().strftime('%Y%m%d_%H%M')}"
        self.session_dir = ""
        self.audio_dir = ""
        self.figures_dir = ""
        self.csv_path = ""
        self._configure_session_paths(self.current_session_name)

        self._freq_axis_offset = np.linspace(-0.512, 0.512, FFT_SIZE)

        self.dsp = DSPEngine(
            frequency_mhz=DEFAULT_FREQ_MHZ,
            gain_db=DEFAULT_GAIN_DB,
            deemphasis_tau=DEFAULT_DEEMPHASIS_TAU,
        )
        self.dsp.on_actual_gain = lambda g: self.sig_gain.emit(g)
        self.dsp.on_hardware_error = lambda msg: self.sig_log.emit(f"[SDR] {msg}")
        self.dsp.on_chunk_ready = self._submit_chunk

        self.transcriber = BroadcastTranscriber(
            model_size=DEFAULT_WHISPER_MODEL,
            csv_path=self.csv_path,
            language=DEFAULT_LANGUAGE,
            lazy_load=True,
        )
        self.chunk_pool = ThreadPoolExecutor(
            max_workers=MAX_WHISPER_WORKERS,
            thread_name_prefix="whisper-worker",
        )

        self.spectrum_timer = QTimer()
        self.spectrum_timer.timeout.connect(self._refresh_spectrum)

        self.schedule_timer = QTimer()
        self.schedule_timer.timeout.connect(self._check_schedule_cutoff)
        self.schedule_timer.start(1000)

        self._build_ui()
        self._update_spectrum_axes()
        self.spectrum_timer.start(SPECTRUM_TIMER_MS)
        self.dsp.start()

    def _configure_session_paths(self, session_name: str) -> None:
        self.current_session_name = session_name
        self.session_dir = os.path.join(SESSIONS_DIR, session_name)
        self.audio_dir = os.path.join(self.session_dir, "audios")
        self.figures_dir = os.path.join(self.session_dir, "analytics")
        # Auto-detect existing legacy or new CSV naming inside the session directory
        candidate_en = os.path.join(self.session_dir, f"transcriptions_{session_name}.csv")
        candidate_pt = os.path.join(self.session_dir, f"transcricoes_{session_name}.csv")
        self.csv_path = candidate_pt if (os.path.exists(candidate_pt) and not os.path.exists(candidate_en)) else candidate_en
        if hasattr(self, "transcriber"):
            self.transcriber.csv_path = self.csv_path

    def closeEvent(self, event) -> None:
        self.recording_active = False
        self.dsp.recording_enabled = False
        self.spectrum_timer.stop()
        self.schedule_timer.stop()
        time.sleep(0.25)
        self.chunk_pool.shutdown(wait=False)
        self.dsp.stop()
        event.accept()

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QHBoxLayout(central)
        root_layout.setContentsMargins(10, 10, 10, 10)
        root_layout.setSpacing(15)

        sidebar = QWidget()
        sidebar.setFixedWidth(SIDEBAR_WIDTH_PX)
        side_col = QVBoxLayout(sidebar)
        side_col.setContentsMargins(0, 0, 0, 0)
        side_col.setSpacing(14)

        self.lbl_freq = QLabel(f"{DEFAULT_FREQ_MHZ:.1f} MHz")
        self.lbl_freq.setStyleSheet(
            "font-size: 44px; font-weight: bold; color: #00ffcc;"
            "background-color: #0a0b0e; border: 2px solid #2d3748;"
            "border-radius: 10px; padding: 14px 10px; letter-spacing: 2px;"
        )
        self.lbl_freq.setAlignment(Qt.AlignmentFlag.AlignCenter)
        side_col.addWidget(self.lbl_freq)

        tabs = QTabWidget()
        tabs.setIconSize(QSize(18, 18))

        # --- TAB 1: RF TUNER & DSP ---
        tab_tuner = QWidget()
        lay_tuner = QVBoxLayout(tab_tuner)
        lay_tuner.setSpacing(16)
        lay_tuner.setContentsMargins(14, 18, 14, 14)

        grp_rf = QGroupBox("RF Tuner && WBFM Demodulator")
        lay_rf = QVBoxLayout(grp_rf)
        lay_rf.setSpacing(10)

        row_freq = QHBoxLayout()
        row_freq.addWidget(QLabel("FM Carrier:"))
        row_freq.addStretch()
        btn_minus = QPushButton("-")
        btn_minus.setFixedWidth(28)
        btn_minus.clicked.connect(lambda: self._on_freq_spin(self.spin_freq.value() - 0.1))

        self.spin_freq = QDoubleSpinBox()
        self.spin_freq.setRange(24.0, 1766.0)
        self.spin_freq.setDecimals(1)
        self.spin_freq.setSingleStep(0.1)
        self.spin_freq.setValue(DEFAULT_FREQ_MHZ)
        self.spin_freq.setSuffix(" MHz")
        self.spin_freq.setFixedWidth(112)
        self.spin_freq.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.spin_freq.valueChanged.connect(self._on_freq_spin)

        btn_plus = QPushButton("+")
        btn_plus.setFixedWidth(28)
        btn_plus.clicked.connect(lambda: self._on_freq_spin(self.spin_freq.value() + 0.1))

        row_freq.addWidget(btn_minus)
        row_freq.addWidget(self.spin_freq)
        row_freq.addWidget(btn_plus)
        lay_rf.addLayout(row_freq)

        self.slider_freq = QSlider(Qt.Orientation.Horizontal)
        self.slider_freq.setRange(875, 1080)
        self.slider_freq.setValue(int(DEFAULT_FREQ_MHZ * 10))
        self.slider_freq.valueChanged.connect(self._on_freq_slider)
        lay_rf.addWidget(self.slider_freq)

        row_gain = QHBoxLayout()
        row_gain.addWidget(QLabel("Tuner RF Gain:"))
        row_gain.addStretch()
        self.lbl_gain = QLabel(f"{DEFAULT_GAIN_DB:.1f} dB")
        self.lbl_gain.setStyleSheet("color: #a0aec0;")
        row_gain.addWidget(self.lbl_gain)
        lay_rf.addLayout(row_gain)

        self.slider_gain = QSlider(Qt.Orientation.Horizontal)
        self.slider_gain.setRange(0, 500)
        self.slider_gain.setValue(int(DEFAULT_GAIN_DB * 10))
        self.slider_gain.valueChanged.connect(lambda v: self.dsp.set_gain(v / 10.0))
        lay_rf.addWidget(self.slider_gain)

        row_deemp = QHBoxLayout()
        row_deemp.addWidget(QLabel("De-Emphasis:"))
        self.combo_deemp = QComboBox()
        self.combo_deemp.addItems(list(DEEMPHASIS_STANDARDS.keys()))
        self.combo_deemp.currentTextChanged.connect(
            lambda label: self.dsp.set_deemphasis(DEEMPHASIS_STANDARDS[label])
        )
        row_deemp.addWidget(self.combo_deemp)
        lay_rf.addLayout(row_deemp)
        lay_tuner.addWidget(grp_rf)

        grp_audio = QGroupBox("Live Audio Monitor (SPSC Ring Buffer)")
        lay_audio = QVBoxLayout(grp_audio)
        lay_audio.setSpacing(12)

        row_vol = QHBoxLayout()
        row_vol.addWidget(QLabel("Audio Gain:"))
        row_vol.addStretch()
        self.lbl_vol = QLabel("100%")
        row_vol.addWidget(self.lbl_vol)
        lay_audio.addLayout(row_vol)

        self.slider_vol = QSlider(Qt.Orientation.Horizontal)
        self.slider_vol.setRange(0, 200)
        self.slider_vol.setValue(100)
        self.slider_vol.valueChanged.connect(self._on_volume_change)
        lay_audio.addWidget(self.slider_vol)

        self.btn_audio = QPushButton(" Monitor Live Audio")
        self.btn_audio.setIcon(qta.icon("fa5s.play", color="white"))
        self.btn_audio.setStyleSheet("background-color:#2f855a; border-color:#276749;")
        self.btn_audio.clicked.connect(self._toggle_audio)
        lay_audio.addWidget(self.btn_audio)
        lay_tuner.addWidget(grp_audio)
        lay_tuner.addStretch()

        tabs.addTab(tab_tuner, qta.icon("fa5s.broadcast-tower", color="#a0aec0"), "RF Tuner")

        # --- TAB 2: EDGE ASR & ANALYTICS ---
        tab_edge = QWidget()
        lay_edge = QVBoxLayout(tab_edge)
        lay_edge.setSpacing(14)
        lay_edge.setContentsMargins(14, 18, 14, 14)

        grp_sess = QGroupBox("Session Workspace")
        lay_sess = QVBoxLayout(grp_sess)
        row_sess = QHBoxLayout()
        self.input_session = QLineEdit(self.current_session_name)
        btn_set = QPushButton(" Set")
        btn_set.setIcon(qta.icon("fa5s.check", color="white"))
        btn_set.setFixedWidth(74)
        btn_set.clicked.connect(self._apply_session_name)

        btn_browse = QPushButton()
        btn_browse.setIcon(qta.icon("fa5s.folder-open", color="white"))
        btn_browse.setToolTip("Open existing capture session...")
        btn_browse.setFixedWidth(40)
        btn_browse.clicked.connect(self._browse_session)

        row_sess.addWidget(self.input_session)
        row_sess.addWidget(btn_set)
        row_sess.addWidget(btn_browse)
        lay_sess.addLayout(row_sess)

        self.lbl_session_path = QLabel(f"Active: .../{self.current_session_name}")
        self.lbl_session_path.setStyleSheet("font-size:11px; color:#a0aec0;")
        self.lbl_session_path.setWordWrap(True)
        lay_sess.addWidget(self.lbl_session_path)
        lay_edge.addWidget(grp_sess)

        grp_pipe = QGroupBox("Edge-AI Pipeline (Whisper ASR + NLP)")
        lay_pipe = QVBoxLayout(grp_pipe)
        lay_pipe.setSpacing(11)

        row_lang = QHBoxLayout()
        row_lang.addWidget(QLabel("ASR / NLP Profile:"))
        self.combo_lang = QComboBox()
        self.combo_lang.addItems(["pt (Portuguese)", "en (English)", "auto (Multilingual)"])
        self.combo_lang.currentTextChanged.connect(self._on_language_change)
        row_lang.addWidget(self.combo_lang)
        lay_pipe.addLayout(row_lang)

        row_sched = QHBoxLayout()
        row_sched.addWidget(QLabel("Schedule:"))
        self.combo_mode = QComboBox()
        self.combo_mode.addItems(["Manual", "Fixed Duration", "Until Clock Time"])
        self.combo_mode.currentIndexChanged.connect(self._on_schedule_mode)

        self.spin_duration = QSpinBox()
        self.spin_duration.setRange(1, 1440)
        self.spin_duration.setValue(60)
        self.spin_duration.setSuffix(" min")
        self.spin_duration.hide()

        self.time_cutoff = QTimeEdit()
        self.time_cutoff.setDisplayFormat("HH:mm")
        self.time_cutoff.setTime(QTime.currentTime().addSecs(3600))
        self.time_cutoff.hide()

        row_sched.addWidget(self.combo_mode)
        row_sched.addWidget(self.spin_duration)
        row_sched.addWidget(self.time_cutoff)
        lay_pipe.addLayout(row_sched)

        self.btn_capture = QPushButton(" 1. Record & Transcribe Live")
        self.btn_capture.setIcon(qta.icon("fa5s.microphone", color="white"))
        self.btn_capture.setStyleSheet("background-color:#c53030; border-color:#9b2c2c;")
        self.btn_capture.clicked.connect(self._toggle_capture)
        lay_pipe.addWidget(self.btn_capture)

        self.btn_retranscribe = QPushButton(" 2. Re-Transcribe WAV Archive")
        self.btn_retranscribe.setIcon(qta.icon("fa5s.sync-alt", color="white"))
        self.btn_retranscribe.setStyleSheet("background-color:#2b6cb0; border-color:#2c5282;")
        self.btn_retranscribe.clicked.connect(self._toggle_retranscribe)
        lay_pipe.addWidget(self.btn_retranscribe)

        self.btn_analytics = QPushButton(" 3. Generate NLP & Ontology Figures")
        self.btn_analytics.setIcon(qta.icon("fa5s.chart-line", color="white"))
        self.btn_analytics.setStyleSheet("background-color:#6b46c1; border-color:#553c9a;")
        self.btn_analytics.clicked.connect(self._trigger_analytics)
        lay_pipe.addWidget(self.btn_analytics)

        lay_edge.addWidget(grp_pipe)
        lay_edge.addStretch()

        tabs.addTab(tab_edge, qta.icon("fa5s.cogs", color="#a0aec0"), "Edge AI && NLP")
        side_col.addWidget(tabs)
        root_layout.addWidget(sidebar)

        # --- RIGHT PANE: GPU SPECTRUM + EVENT TELEMETRY ---
        right_splitter = QSplitter(Qt.Orientation.Vertical)
        right_splitter.setHandleWidth(8)

        spectrum_box = QWidget()
        lay_spec = QVBoxLayout(spectrum_box)
        lay_spec.setContentsMargins(0, 0, 0, 0)
        lay_spec.setSpacing(5)

        toolbar = QFrame()
        toolbar.setStyleSheet("background-color: #1a202c; border: 1px solid #2d3748; border-radius: 6px;")
        lay_tb = QHBoxLayout(toolbar)
        lay_tb.setContentsMargins(10, 8, 10, 8)

        self.slider_zoom_x = QSlider(Qt.Orientation.Horizontal)
        self.slider_zoom_x.setRange(5, 200)
        self.slider_zoom_x.setValue(50)
        self.slider_zoom_x.setFixedWidth(120)
        self.slider_zoom_x.valueChanged.connect(self._update_spectrum_axes)

        self.slider_y_max = QSlider(Qt.Orientation.Horizontal)
        self.slider_y_max.setRange(-20, 100)
        self.slider_y_max.setValue(40)
        self.slider_y_max.setFixedWidth(120)
        self.slider_y_max.valueChanged.connect(self._update_spectrum_axes)

        self.slider_y_min = QSlider(Qt.Orientation.Horizontal)
        self.slider_y_min.setRange(-120, 20)
        self.slider_y_min.setValue(-60)
        self.slider_y_min.setFixedWidth(120)
        self.slider_y_min.valueChanged.connect(self._update_spectrum_axes)

        lay_tb.addWidget(QLabel("Span X:"))
        lay_tb.addWidget(self.slider_zoom_x)
        lay_tb.addSpacing(18)
        lay_tb.addWidget(QLabel("Ceiling dB:"))
        lay_tb.addWidget(self.slider_y_max)
        lay_tb.addSpacing(12)
        lay_tb.addWidget(QLabel("Floor dB:"))
        lay_tb.addWidget(self.slider_y_min)
        lay_tb.addStretch()
        lay_spec.addWidget(toolbar)

        pg.setConfigOption("background", "#0a0b0e")
        pg.setConfigOption("foreground", "#a0aec0")
        self.spectrum_plot = pg.PlotWidget(title="Real-Time Baseband Power Spectral Density (4,096-pt FFT)")
        self.spectrum_plot.setLabel("bottom", "Frequency", units="MHz")
        self.spectrum_plot.setLabel("left", "PSD", units="dB")
        self.spectrum_plot.showGrid(x=True, y=True, alpha=0.3)
        self.spectrum_plot.setMouseEnabled(x=False, y=False)
        self.spectrum_plot.hideButtons()

        self.psd_curve = self.spectrum_plot.plot(pen=pg.mkPen("#00ffcc", width=2))
        self.channel_region = pg.LinearRegionItem(
            values=[DEFAULT_FREQ_MHZ - 0.085, DEFAULT_FREQ_MHZ + 0.085],
            movable=False,
            brush=pg.mkBrush(255, 0, 0, 30),
        )
        self.spectrum_plot.addItem(self.channel_region)
        lay_spec.addWidget(self.spectrum_plot)
        right_splitter.addWidget(spectrum_box)

        console_box = QWidget()
        lay_con = QVBoxLayout(console_box)
        lay_con.setContentsMargins(0, 5, 0, 0)
        lbl_con = QLabel("Edge Pipeline Telemetry & Live ASR Stream:")
        lbl_con.setStyleSheet("color:#a0aec0; font-weight:bold;")
        lay_con.addWidget(lbl_con)
        self.console = QTextEdit()
        self.console.setReadOnly(True)
        lay_con.addWidget(self.console)
        right_splitter.addWidget(console_box)
        right_splitter.setSizes([590, 220])

        root_layout.addWidget(right_splitter, stretch=1)

    # =========================================================================
    # UI EVENT HANDLERS
    # =========================================================================

    def _browse_session(self) -> None:
        os.makedirs(SESSIONS_DIR, exist_ok=True)
        chosen = QFileDialog.getExistingDirectory(self, "Select Session Folder", SESSIONS_DIR)
        if chosen:
            self.input_session.setText(os.path.basename(chosen))
            self._apply_session_name()

    def _apply_session_name(self) -> None:
        name = self.input_session.text().strip()
        if name:
            self._configure_session_paths(name)
            self.lbl_session_path.setText(f"Active: .../{self.current_session_name}")
            self.sig_log.emit(f"[SESSION] Active workspace set to: {self.current_session_name}")

    def _on_language_change(self, label: str) -> None:
        code = label.split()[0].strip()
        self.transcriber.language = code
        self.sig_log.emit(f"[PROFILE] Language profile switched to '{code}'")

    def _on_freq_slider(self, value: int) -> None:
        freq = round(value / 10.0, 1)
        self.spin_freq.blockSignals(True)
        self.spin_freq.setValue(freq)
        self.spin_freq.blockSignals(False)
        self._apply_frequency(freq)

    def _on_freq_spin(self, freq: float) -> None:
        freq = round(freq, 1)
        self.spin_freq.setValue(freq)
        self.slider_freq.blockSignals(True)
        self.slider_freq.setValue(int(freq * 10))
        self.slider_freq.blockSignals(False)
        self._apply_frequency(freq)

    def _apply_frequency(self, freq: float) -> None:
        self.dsp.set_frequency(freq)
        self.lbl_freq.setText(f"{freq:.1f} MHz")
        self._update_spectrum_axes()

    def _on_volume_change(self, val: int) -> None:
        self.dsp.set_volume(val / 100.0)
        self.lbl_vol.setText(f"{val}%")

    def _update_gain_label(self, gain: float) -> None:
        self.lbl_gain.setText(f"{gain:.1f} dB")

    def _update_spectrum_axes(self) -> None:
        ymin = self.slider_y_min.value()
        ymax = max(self.slider_y_max.value(), ymin + 1)
        self.spectrum_plot.setYRange(ymin, ymax, padding=0)
        freq = self.dsp.frequency_mhz
        span = self.slider_zoom_x.value() / 100.0
        self.spectrum_plot.setXRange(freq - span, freq + span, padding=0)
        self.channel_region.setRegion([freq - 0.085, freq + 0.085])

    def _toggle_audio(self) -> None:
        self.dsp.live_audio_enabled = not self.dsp.live_audio_enabled
        if self.dsp.live_audio_enabled:
            self.dsp.reset_ring_buffer()
            self.btn_audio.setIcon(qta.icon("fa5s.stop", color="white"))
            self.btn_audio.setText(" Mute Live Audio")
            self.btn_audio.setStyleSheet("background-color:#c53030; border-color:#9b2c2c;")
        else:
            self.btn_audio.setIcon(qta.icon("fa5s.play", color="white"))
            self.btn_audio.setText(" Monitor Live Audio")
            self.btn_audio.setStyleSheet("background-color:#2f855a; border-color:#276749;")

    def _refresh_spectrum(self) -> None:
        iq = self.dsp.spectrum_iq_frame
        if iq is not None:
            psd = DSPEngine.compute_psd_db(iq, FFT_SIZE)
            self.psd_curve.setData(self._freq_axis_offset + self.dsp.frequency_mhz, psd)

    def _on_schedule_mode(self, idx: int) -> None:
        self.spin_duration.setVisible(idx == 1)
        self.time_cutoff.setVisible(idx == 2)

    def _submit_chunk(self, audio: np.ndarray) -> None:
        self.chunk_pool.submit(self._persist_and_transcribe_chunk, audio)

    def _toggle_capture(self) -> None:
        if self.recording_active:
            self.recording_active = False
            self.dsp.recording_enabled = False
            self.combo_mode.setEnabled(True)
            self.btn_capture.setIcon(qta.icon("fa5s.microphone", color="white"))
            self.btn_capture.setText(" 1. Record & Transcribe Live")
            self.btn_capture.setStyleSheet("background-color:#c53030; border-color:#9b2c2c;")
            self.sig_log.emit("[CAPTURE] Recording stopped.")
        else:
            self.dsp.asr_chunk_buffer.clear()
            self.recording_active = True
            self.dsp.recording_enabled = True
            self.combo_mode.setEnabled(False)
            idx = self.combo_mode.currentIndex()
            if idx == 1:
                self.target_duration_s = self.spin_duration.value() * 60
            elif idx == 2:
                self.target_clock_hhmm = self.time_cutoff.time().toString("HH:mm")
            self.capture_start_ts = time.time()
            self.btn_capture.setIcon(qta.icon("fa5s.stop-circle", color="white"))
            self.btn_capture.setText(" Stop Recording")
            self.btn_capture.setStyleSheet("background-color:#dd6b20; border-color:#c05621;")
            self.sig_log.emit(f"[CAPTURE] Recording active for session '{self.current_session_name}'...")

    def _check_schedule_cutoff(self) -> None:
        if not self.recording_active:
            return
        idx = self.combo_mode.currentIndex()
        if idx == 1 and (time.time() - self.capture_start_ts) >= self.target_duration_s:
            self.sig_log.emit(f"[SCHEDULE] Fixed duration reached ({self.spin_duration.value()} min). Stopping.")
            self._toggle_capture()
        elif idx == 2 and datetime.now().strftime("%H:%M") >= self.target_clock_hhmm:
            self.sig_log.emit(f"[SCHEDULE] Target cutoff time ({self.target_clock_hhmm}) reached. Stopping.")
            self._toggle_capture()

    def _persist_and_transcribe_chunk(self, audio: np.ndarray) -> None:
        os.makedirs(self.audio_dir, exist_ok=True)
        stamp = datetime.now().strftime("%Hh%Mm%Ss")
        wav_path = os.path.join(self.audio_dir, f"audio_{stamp}.wav")
        try:
            with wave.open(wav_path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(AUDIO_SAMPLE_RATE_HZ)
                wf.writeframes((np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16).tobytes())

            transcript = self.transcriber.transcribe(wav_path, self.dsp.frequency_mhz)
            preview = (transcript or "Filtered static/silence")[:85]
            self.sig_log.emit(f"[ASR] ({stamp}) {preview}...")
        except Exception:
            logger.exception("Chunk persistence/ASR error")
            self.sig_log.emit(f"[ERROR] Failed processing chunk ({stamp})")

    def _toggle_retranscribe(self) -> None:
        if self._retranscribing:
            self._cancel_retranscribe = True
            self.btn_retranscribe.setEnabled(False)
            self.btn_retranscribe.setText(" Cancelling...")
            return

        if not os.path.exists(self.session_dir):
            self.sig_log.emit("[WARN] Session directory does not exist.")
            return

        wav_files = sorted(
            os.path.join(root, f)
            for root, _, files in os.walk(self.session_dir)
            for f in files
            if f.lower().endswith(".wav")
        )
        if not wav_files:
            self.sig_log.emit(f"[WARN] No WAV files found under {self.session_dir}")
            return

        if os.path.exists(self.csv_path):
            os.remove(self.csv_path)

        self._retranscribing = True
        self._cancel_retranscribe = False
        self.btn_retranscribe.setIcon(qta.icon("fa5s.times", color="white"))
        self.btn_retranscribe.setText(" Cancel Re-Transcription")

        def worker() -> None:
            for idx, path in enumerate(wav_files, 1):
                if self._cancel_retranscribe:
                    self.sig_log.emit("[ASR] Re-transcription cancelled by operator.")
                    break
                self.transcriber.transcribe(path, self.dsp.frequency_mhz)
                self.sig_log.emit(f"[ASR] ({idx}/{len(wav_files)}) {os.path.basename(path)}")
            self.sig_retranscribe_done.emit()

        threading.Thread(target=worker, daemon=True).start()

    def _restore_retranscribe_ui(self) -> None:
        self._retranscribing = False
        self.btn_retranscribe.setEnabled(True)
        self.btn_retranscribe.setIcon(qta.icon("fa5s.sync-alt", color="white"))
        self.btn_retranscribe.setText(" 2. Re-Transcribe WAV Archive")
        if not self._cancel_retranscribe:
            self.sig_log.emit("[ASR] Archive re-transcription completed.")
        self._cancel_retranscribe = False

    def _trigger_analytics(self) -> None:
        if not os.path.exists(self.csv_path):
            self.sig_log.emit(f"[WARN] No session CSV found at {self.csv_path}")
            return
        self.btn_analytics.setEnabled(False)
        self.btn_analytics.setText(" Running Edge-NLP...")
        threading.Thread(target=self._run_analytics_worker, daemon=True).start()

    def _run_analytics_worker(self) -> None:
        try:
            # Lazy import keeps baseline GUI memory footprint minimal
            from src.analytics import BroadcastAnalyzer

            analyzer = BroadcastAnalyzer(
                csv_path=self.csv_path,
                output_dir=self.figures_dir,
                language=self.transcriber.language,
                log_callback=lambda msg: self.sig_log.emit(msg),
            )
            analyzer.run_analysis()
            self.sig_log.emit(f"[NLP] Figures & CSV matrices exported to: {self.figures_dir}")
        except Exception as exc:
            logger.exception("Edge-NLP execution failed")
            self.sig_log.emit(f"[ERROR] Analytics failure: {exc}")
        finally:
            self.sig_analytics_done.emit()

    def _restore_analytics_ui(self) -> None:
        self.btn_analytics.setEnabled(True)
        self.btn_analytics.setText(" 3. Generate NLP & Ontology Figures")

    def _append_log(self, msg: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        self.console.append(f"[{ts}] {msg}")
