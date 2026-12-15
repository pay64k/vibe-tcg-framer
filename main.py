from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication

from tcg_framer.ui import MainWindow


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("TCG Framer")
    app.setOrganizationName("TCG Framer")
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
