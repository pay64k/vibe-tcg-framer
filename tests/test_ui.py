import os
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from tcg_framer.model import GAME_PROMPTS
from tcg_framer.ui import MainWindow, ModelWorker


class ModelWorkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_worker_logs_traceback_when_inference_fails(self):
        worker = ModelWorker("inference", image_path=Path("input.png"))
        errors = []
        worker.failed.connect(errors.append)

        with patch("tcg_framer.ui.run_inference", side_effect=RuntimeError("decode failed")):
            with self.assertLogs("tcg_framer.ui", level="ERROR") as logged:
                worker.run()

        self.assertEqual(errors, ["decode failed"])
        self.assertIn("Traceback", "\n".join(logged.output))


class SamplingPresetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_quick_preset_changes_steps_and_custom_steps_select_custom(self):
        window = MainWindow()
        self.addCleanup(window.close)

        self.assertEqual(window.sampling_preset.currentIndex(), 1)
        self.assertEqual(window.steps_input.value(), 5)

        window.sampling_preset.setCurrentIndex(0)
        self.assertEqual(window.steps_input.value(), 20)

        window.sampling_preset.setCurrentIndex(1)
        self.assertEqual(window.steps_input.value(), 5)

        window.steps_input.setValue(8)
        self.assertEqual(window.sampling_preset.currentIndex(), 2)

    def test_pokemon_is_the_default_prompt(self):
        window = MainWindow()
        self.addCleanup(window.close)

        self.assertEqual(window.game_selector.currentText(), "Pokémon")
        self.assertEqual(window.prompt_input.toPlainText(), GAME_PROMPTS["Pokémon"])


class InferenceTimingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_elapsed_time_and_eta_use_measured_progress(self):
        window = MainWindow()
        self.addCleanup(window.close)
        window._inference_started_at = 100.0

        with patch("tcg_framer.ui.time.monotonic", return_value=140.0):
            window._on_inference_progress(10)
        self.assertEqual(window.inference_time_label.text(), "Elapsed: 00:40")

        with patch("tcg_framer.ui.time.monotonic", return_value=160.0):
            window._on_inference_progress(30)
        self.assertEqual(
            window.inference_time_label.text(),
            "Elapsed: 01:00 · ~01:10 remaining",
        )

    def test_completion_reports_actual_elapsed_time_and_stops_timer(self):
        window = MainWindow()
        self.addCleanup(window.close)
        window._inference_started_at = 100.0
        window._inference_timer.start()

        with patch("tcg_framer.ui.time.monotonic", return_value=3823.0):
            elapsed = window._finish_inference_timing("Completed")

        self.assertEqual(elapsed, "01:02:03")
        self.assertEqual(window.inference_time_label.text(), "Completed in 01:02:03")
        self.assertFalse(window._inference_timer.isActive())
        self.assertIsNone(window._inference_started_at)

    def test_duration_formatter_uses_hours_only_when_needed(self):
        self.assertEqual(MainWindow._format_duration(65.9), "01:05")
        self.assertEqual(MainWindow._format_duration(3605), "01:00:05")


if __name__ == "__main__":
    unittest.main()
