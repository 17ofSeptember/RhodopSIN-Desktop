"""GUI entry point."""

from __future__ import annotations

import sys


def run_gui(argv: list[str] | None = None) -> int:
    from PySide6.QtWidgets import QApplication

    from .. import APP_NAME
    from ..logging_setup import setup_logging
    from .branding import app_icon, make_splash, set_windows_app_id, splash_message
    from .theme import apply_theme

    setup_logging()
    set_windows_app_id()                      # taskbar shows the RhodopSIN icon (Windows)
    app = QApplication.instance() or QApplication(argv if argv is not None else sys.argv)
    app.setApplicationName(APP_NAME)
    app.setDesktopFileName("rhodopsin")       # matches the Linux .desktop entry (Wayland/X11 icon lookup)
    app.setWindowIcon(app_icon())
    apply_theme(app)
    splash = make_splash()
    splash.show()
    splash_message(splash, "Loading workspaces…")
    from .main_window import MainWindow
    win = MainWindow()
    splash_message(splash, "Ready")
    win.show()
    # Windows' focus-stealing protection can open the window behind others; QSplashScreen.finish() would then
    # wait for an expose event that never comes.  Bring the window forward and close the splash regardless.
    win.raise_()
    win.activateWindow()
    splash.finish(win)
    from PySide6.QtCore import QTimer
    QTimer.singleShot(1200, splash.close)
    return app.exec()
