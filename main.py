"""GUI entry point for Align4s."""

from __future__ import annotations

import sys

from PyQt5.QtWidgets import QApplication

from align4s.window import MainWindow


def main() -> int:
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    return app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
