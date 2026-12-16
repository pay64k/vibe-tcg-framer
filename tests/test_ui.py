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


if __name__ == "__main__":
    unittest.main()
