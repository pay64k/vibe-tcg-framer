from __future__ import annotations

import logging
import time
from pathlib import Path

from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from tcg_framer.model import GAME_PROMPTS, download_models, run_inference

logger = logging.getLogger(__name__)


class ImagePreview(QFrame):
    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self.setObjectName("ImagePanel")
        self._pixmap = QPixmap()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)

        header = QHBoxLayout()
        self.title = QLabel(title)
        self.title.setObjectName("PanelTitle")
        self.dimensions = QLabel("No image loaded")
        self.dimensions.setObjectName("Muted")
        self.dimensions.setAlignment(Qt.AlignmentFlag.AlignRight)
        header.addWidget(self.title)
        header.addWidget(self.dimensions, 1)
        layout.addLayout(header)

        self.image = QLabel("Choose a PNG image to begin")
        self.image.setObjectName("PreviewCanvas")
        self.image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image.setMinimumSize(300, 360)
        layout.addWidget(self.image, 1)

    def set_image(self, pixmap: QPixmap, empty_text: str = "No generated image yet"):
        self._pixmap = pixmap
        self.dimensions.setText(
            f"{pixmap.width()} × {pixmap.height()}" if not pixmap.isNull() else "No image loaded"
        )
        self.image.setText(empty_text if pixmap.isNull() else "")
        self._update_pixmap()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_pixmap()

    def _update_pixmap(self):
        if not self._pixmap.isNull():
            self.image.setPixmap(
                self._pixmap.scaled(
                    self.image.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )


class ModelWorker(QThread):
    download_progress = Signal(int)
    inference_progress = Signal(int)
    status_changed = Signal(str)
    downloaded = Signal()
    image_ready = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        mode: str,
        image_path: Path | None = None,
        prompt: str = "",
        steps: int = 20,
        guidance_scale: float = 4.0,
        seed: int = 42,
    ):
        super().__init__()
        self.mode = mode
        self.image_path = image_path
        self.prompt = prompt
        self.steps = steps
        self.guidance_scale = guidance_scale
        self.seed = seed

    def run(self):
        try:
            if self.mode == "download":
                download_models(self.download_progress.emit, self.status_changed.emit)
                self.downloaded.emit()
                return
            if self.image_path is None:
                raise ValueError("Choose a PNG image before starting inference.")
            self.image_ready.emit(
                run_inference(
                    self.image_path,
                    self.prompt,
                    self.steps,
                    self.guidance_scale,
                    self.seed,
                    self.inference_progress.emit,
                    self.status_changed.emit,
                )
            )
        except Exception as error:
            logger.exception("Model worker failed")
            self.failed.emit(str(error))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("TCG Framer")
        self.resize(1280, 850)
        self.setMinimumSize(1000, 760)
        self.input_path: Path | None = None
        self.result_image = None
        self.worker: ModelWorker | None = None
        self._inference_started_at: float | None = None
        self._inference_progress_started_at: float | None = None
        self._inference_progress_start: int | None = None
        self._inference_timer = QTimer(self)
        self._inference_timer.setInterval(1000)
        self._inference_timer.timeout.connect(self._update_inference_time)
        self._build_ui()
        self._apply_theme()

    def _build_ui(self):
        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(14)

        header = QHBoxLayout()
        brand = QVBoxLayout()
        eyebrow = QLabel("LOCAL IMAGE EDITING")
        eyebrow.setObjectName("Eyebrow")
        title = QLabel("TCG Framer")
        title.setObjectName("Brand")
        brand.addWidget(eyebrow)
        brand.addWidget(title)
        header.addLayout(brand, 1)
        self.choose_button = QPushButton("Choose PNG")
        self.choose_button.setObjectName("AccentButton")
        self.choose_button.clicked.connect(self._choose_image)
        self.download_button = QPushButton("Download model")
        self.download_button.clicked.connect(self._download_model)
        header.addWidget(self.choose_button)
        header.addWidget(self.download_button)
        root.addLayout(header)

        comparison = QHBoxLayout()
        comparison.setSpacing(14)
        self.original_preview = ImagePreview("Original")
        self.result_preview = ImagePreview("Frame removed")
        comparison.addWidget(self.original_preview, 1)
        comparison.addWidget(self.result_preview, 1)
        root.addLayout(comparison, 1)

        controls = QFrame()
        controls.setObjectName("ControlPanel")
        form = QVBoxLayout(controls)
        form.setContentsMargins(16, 14, 16, 14)
        form.setSpacing(10)

        prompt_header = QHBoxLayout()
        prompt_title = QLabel("Edit instruction")
        prompt_title.setObjectName("PanelTitle")
        self.game_selector = QComboBox()
        self.game_selector.addItems(GAME_PROMPTS)
        self.game_selector.currentTextChanged.connect(self._select_game_prompt)
        prompt_header.addWidget(prompt_title, 1)
        prompt_header.addWidget(QLabel("Prompt example"))
        prompt_header.addWidget(self.game_selector)
        form.addLayout(prompt_header)

        self.prompt_input = QTextEdit()
        self.prompt_input.setPlaceholderText("Describe which card frame elements to remove…")
        self.prompt_input.setFixedHeight(82)
        self.game_selector.setCurrentText("Pokémon")
        form.addWidget(self.prompt_input)

        options = QHBoxLayout()
        options.addWidget(QLabel("Preset"))
        self.sampling_preset = QComboBox()
        self.sampling_preset.addItems(
            ("Quality · 20 steps", "Quick · 5 steps", "Custom")
        )
        self.sampling_preset.setCurrentIndex(1)
        self.sampling_preset.setToolTip(
            "Quick uses fewer denoising steps at the original resolution and may lose detail."
        )
        options.addWidget(self.sampling_preset)
        options.addSpacing(10)
        options.addWidget(QLabel("Steps"))
        self.steps_input = QSpinBox()
        self.steps_input.setRange(1, 50)
        self.steps_input.setValue(5)
        self.steps_input.setToolTip("Quality uses the model-card recommendation of 20–25 steps.")
        options.addWidget(self.steps_input)
        self._updating_sampling_preset = False
        self.sampling_preset.currentIndexChanged.connect(self._select_sampling_preset)
        self.steps_input.valueChanged.connect(self._sync_sampling_preset)
        options.addSpacing(10)
        options.addWidget(QLabel("Guidance"))
        self.guidance_input = QDoubleSpinBox()
        self.guidance_input.setRange(0.0, 10.0)
        self.guidance_input.setSingleStep(0.5)
        self.guidance_input.setValue(4.0)
        options.addWidget(self.guidance_input)
        options.addSpacing(10)
        options.addWidget(QLabel("Seed"))
        self.seed_input = QSpinBox()
        self.seed_input.setRange(0, 2147483647)
        self.seed_input.setValue(42)
        options.addWidget(self.seed_input)
        options.addStretch(1)
        self.status_label = QLabel("Choose a PNG image to start.")
        self.status_label.setObjectName("Muted")
        options.addWidget(self.status_label, 1)
        self.run_button = QPushButton("Remove frame")
        self.run_button.setObjectName("PrimaryButton")
        self.run_button.clicked.connect(self._run_inference)
        self.save_button = QPushButton("Save result")
        self.save_button.setEnabled(False)
        self.save_button.clicked.connect(self._save_result)
        options.addWidget(self.run_button)
        options.addWidget(self.save_button)
        form.addLayout(options)

        self.download_progress = QProgressBar()
        self.download_progress.setRange(0, 100)
        self.download_progress.setValue(0)
        self.download_progress.setFormat("Model download  •  %p%")
        self.inference_progress = QProgressBar()
        self.inference_progress.setRange(0, 100)
        self.inference_progress.setValue(0)
        self.inference_progress.setFormat("Inference  •  %p%")
        form.addWidget(self.download_progress)
        inference_status = QHBoxLayout()
        inference_status.addWidget(self.inference_progress, 1)
        self.inference_time_label = QLabel("Elapsed: 00:00")
        self.inference_time_label.setObjectName("Muted")
        inference_status.addWidget(self.inference_time_label)
        form.addLayout(inference_status)
        root.addWidget(controls)

        self.setCentralWidget(central)

    def _select_sampling_preset(self, index: int):
        steps = {0: 20, 1: 5}.get(index)
        if steps is None:
            return
        self._updating_sampling_preset = True
        self.steps_input.setValue(steps)
        self._updating_sampling_preset = False

    def _sync_sampling_preset(self, steps: int):
        if self._updating_sampling_preset:
            return
        preset_index = {20: 0, 5: 1}.get(steps, 2)
        self.sampling_preset.setCurrentIndex(preset_index)

    def _apply_theme(self):
        self.setStyleSheet(
            """
            QWidget {
                color: #e9edf4; background: #11151b;
                font-family: "Arial"; font-size: 10pt;
            }
            QLabel { background: transparent; }
            QFrame#ImagePanel, QFrame#ControlPanel {
                background: #1b222c; border: 1px solid #354151; border-radius: 12px;
            }
            QFrame#ControlPanel { background: #202833; }
            QLabel#Eyebrow { color: #9aa7b8; font-size: 8pt; font-weight: 700; }
            QLabel#Brand { font-size: 20pt; font-weight: 750; }
            QLabel#PanelTitle { font-size: 12pt; font-weight: 700; }
            QLabel#Muted { color: #9aa7b8; font-size: 9pt; }
            QLabel#PreviewCanvas {
                color: #9aa7b8; background: #12171e; border: 1px solid #354151;
                border-radius: 8px; padding: 8px;
            }
            QPushButton {
                color: #e9edf4; background: #293341; border: 1px solid #354151;
                border-radius: 9px; padding: 9px 13px; font-weight: 650;
            }
            QPushButton:hover { background: #354151; }
            QPushButton:disabled { color: #667386; background: #202833; }
            QPushButton#AccentButton {
                color: #10131b; background: #8b83ff; border-color: #b5afff;
            }
            QPushButton#PrimaryButton {
                color: #17111a; background: #ef65c2; border-color: #ff9bdd;
                font-weight: 750;
            }
            QComboBox, QSpinBox, QDoubleSpinBox, QTextEdit {
                color: #e9edf4; background: #1b222c; border: 1px solid #354151;
                border-radius: 6px; padding: 6px;
            }
            QProgressBar {
                color: #e9edf4; background: #12171e; border: 1px solid #354151;
                border-radius: 6px; min-height: 19px; text-align: center;
            }
            QProgressBar::chunk { background: #8b83ff; border-radius: 5px; }
            """
        )

    def _choose_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Choose a trading card PNG", "", "PNG images (*.png)"
        )
        if not path:
            return
        pixmap = QPixmap(path)
        if pixmap.isNull():
            QMessageBox.warning(self, "Could not open image", "The selected PNG could not be read.")
            return
        self.input_path = Path(path)
        self.result_image = None
        self.original_preview.set_image(pixmap)
        self.result_preview.set_image(QPixmap())
        self.save_button.setEnabled(False)
        self.inference_progress.setValue(0)
        self.inference_time_label.setText("Elapsed: 00:00")
        self.status_label.setText(f"Ready: {self.input_path.name}")

    def _select_game_prompt(self, game: str):
        prompt = GAME_PROMPTS.get(game)
        if prompt:
            self.prompt_input.setPlainText(prompt)

    def _download_model(self):
        self.download_progress.setValue(0)
        self._start_worker(ModelWorker("download"))

    def _run_inference(self):
        if self.input_path is None:
            QMessageBox.information(self, "Choose an image", "Choose a PNG image before removing its frame.")
            return
        self.inference_progress.setValue(0)
        self._start_worker(
            ModelWorker(
                "inference",
                image_path=self.input_path,
                prompt=self.prompt_input.toPlainText(),
                steps=self.steps_input.value(),
                guidance_scale=self.guidance_input.value(),
                seed=self.seed_input.value(),
            )
        )

    def _start_worker(self, worker: ModelWorker):
        self.worker = worker
        self._set_busy(True)
        if worker.mode == "inference":
            self._inference_started_at = time.monotonic()
            self._inference_progress_started_at = None
            self._inference_progress_start = None
            self.inference_time_label.setText("Elapsed: 00:00")
            self._inference_timer.start()
        worker.download_progress.connect(self.download_progress.setValue)
        worker.inference_progress.connect(self._on_inference_progress)
        worker.status_changed.connect(self.status_label.setText)
        worker.downloaded.connect(self._download_finished)
        worker.image_ready.connect(self._inference_finished)
        worker.failed.connect(self._worker_failed)
        worker.finished.connect(lambda: self._set_busy(False))
        worker.start()

    def _set_busy(self, busy: bool):
        self.choose_button.setEnabled(not busy)
        self.download_button.setEnabled(not busy)
        self.run_button.setEnabled(not busy)
        self.save_button.setEnabled(not busy and self.result_image is not None)

    def _download_finished(self):
        self.status_label.setText("Model files ready locally. Start frame removal when ready.")

    @staticmethod
    def _format_duration(seconds: float) -> str:
        total_seconds = max(0, int(seconds))
        hours, remainder = divmod(total_seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        if hours:
            return f"{hours:02}:{minutes:02}:{seconds:02}"
        return f"{minutes:02}:{seconds:02}"

    def _on_inference_progress(self, progress: int):
        self.inference_progress.setValue(progress)
        if 0 < progress < 100 and self._inference_progress_started_at is None:
            self._inference_progress_started_at = time.monotonic()
            self._inference_progress_start = progress
        self._update_inference_time()

    def _update_inference_time(self):
        if self._inference_started_at is None:
            return
        now = time.monotonic()
        elapsed = now - self._inference_started_at
        progress = self.inference_progress.value()
        remaining = None
        if (
            self._inference_progress_started_at is not None
            and self._inference_progress_start is not None
            and progress > self._inference_progress_start
            and progress < 100
        ):
            measured_progress = progress - self._inference_progress_start
            measured_seconds = now - self._inference_progress_started_at
            remaining = measured_seconds * (100 - progress) / measured_progress
        elapsed_text = self._format_duration(elapsed)
        if remaining is None:
            self.inference_time_label.setText(f"Elapsed: {elapsed_text}")
        else:
            remaining_text = self._format_duration(remaining)
            self.inference_time_label.setText(
                f"Elapsed: {elapsed_text} · ~{remaining_text} remaining"
            )

    def _finish_inference_timing(self, outcome: str) -> str | None:
        if self._inference_started_at is None:
            return None
        elapsed = self._format_duration(time.monotonic() - self._inference_started_at)
        self._inference_timer.stop()
        self._inference_started_at = None
        self._inference_progress_started_at = None
        self._inference_progress_start = None
        self.inference_time_label.setText(f"{outcome} in {elapsed}")
        return elapsed

    def _inference_finished(self, image):
        elapsed = self._finish_inference_timing("Completed")
        self.result_image = image
        self.result_preview.set_image(QPixmap.fromImage(self._to_qimage(image)))
        self.save_button.setEnabled(True)
        if elapsed is None:
            self.status_label.setText("Frame removal complete.")
        else:
            self.status_label.setText(f"Frame removal complete in {elapsed}.")

    @staticmethod
    def _to_qimage(image):
        from PySide6.QtGui import QImage

        rgb_image = image.convert("RGB")
        data = rgb_image.tobytes("raw", "RGB")
        return QImage(
            data,
            rgb_image.width,
            rgb_image.height,
            rgb_image.width * 3,
            QImage.Format.Format_RGB888,
        ).copy()

    def _save_result(self):
        if self.result_image is None:
            return
        suggested = (
            self.input_path.with_name(f"{self.input_path.stem}_frameless.png")
            if self.input_path
            else Path("frameless.png")
        )
        path, _ = QFileDialog.getSaveFileName(
            self, "Save frame-removed image", str(suggested), "PNG images (*.png)"
        )
        if not path:
            return
        output_path = Path(path)
        if output_path.suffix.lower() != ".png":
            output_path = output_path.with_suffix(".png")
        try:
            self.result_image.save(output_path, format="PNG")
        except OSError as error:
            QMessageBox.critical(self, "Could not save image", str(error))
            return
        self.status_label.setText(f"Saved: {output_path.name}")

    def _worker_failed(self, message: str):
        elapsed = self._finish_inference_timing("Failed")
        self.status_label.setText(
            "Task failed." if elapsed is None else f"Task failed after {elapsed}."
        )
        QMessageBox.critical(self, "TCG Framer error", message)
