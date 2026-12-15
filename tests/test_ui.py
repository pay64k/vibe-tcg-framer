import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from tcg_framer.ui import MainWindow


class SamplingPresetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_quick_preset_changes_steps_and_custom_steps_select_custom(self):
        window = MainWindow()
        self.addCleanup(window.close)

        self.assertEqual(window.steps_input.value(), 20)
        window.sampling_preset.setCurrentIndex(1)
        self.assertEqual(window.steps_input.value(), 5)

        window.steps_input.setValue(8)
        self.assertEqual(window.sampling_preset.currentIndex(), 2)


if __name__ == "__main__":
    unittest.main()
