"""Start Just Notes:  PYTHONPATH=. .venv/bin/python -m just_notes.app.main"""

from __future__ import annotations

import sys


def main() -> int:
    from PySide6.QtWidgets import QApplication

    from ..settings import Settings
    from ..store import Store
    from .theme import ThemeManager
    from .widgets import app_icon
    from .window import MainWindow

    app = QApplication(sys.argv)
    app.setApplicationName("Just Notes")
    app.setOrganizationName("Just Notes")
    app.setWindowIcon(app_icon())
    settings = Settings.load()
    ThemeManager.apply_theme(app, settings.appearance)
    window = MainWindow(Store(), settings)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
