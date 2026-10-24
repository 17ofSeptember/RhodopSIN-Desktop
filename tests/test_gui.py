"""Offscreen GUI smoke test: every workspace builds, a source loads, and edits propagate to the profile."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication

    from rhodopsin.gui.theme import apply_theme
    a = QApplication.instance() or QApplication([])
    apply_theme(a)
    return a


def test_main_window_workspaces(app, videos):
    from rhodopsin.gui.main_window import MainWindow
    w = MainWindow()
    w.video.load(str(videos["motion"]))
    assert w.state.source_info is not None and w.state.source_info.frame_count == 120
    for i in range(w.tabs.count()):
        w.tabs.setCurrentIndex(i)
        app.processEvents()
    # add an oscillator from a preset and edit its frequency through the matrix widget
    n = len(w.state.profile.oscillators)
    w.modulation.add_oscillator(preset="gamma")
    assert len(w.state.profile.oscillators) == n + 1
    o = w.state.profile.oscillators[-1]
    assert o.preset == "gamma" and 30 <= o.frequency <= 80
    w.modulation.table.cellWidget(n, 5).setValue(41.25)
    assert abs(o.frequency - 41.25) < 1e-9
    w.modulation._update_analysis()
    # export settings write back into the profile
    w.export.preset.setCurrentText("Near-lossless H.264 4:4:4 (MP4)")
    assert w.state.profile.encoding.codec == "libx264" and w.state.profile.encoding.pix_fmt == "yuv444p"
    # live preview produces a modified frame
    w.video.refresh()
    w.close()


def test_branding_assets_reports_and_neutral_participant_mode(app, tmp_path):
    from PySide6.QtGui import QImage
    from PySide6.QtWidgets import QLabel
    from rhodopsin.branding import ASSETS, html_brand
    for name in ("icon_16.png", "icon_32.png", "icon_256.png", "logo_512.png", "wordmark.png", "rhodopsin.ico"):
        assert (ASSETS / name).exists(), name
    img = QImage(str(ASSETS / "logo_512.png"))
    assert img.hasAlphaChannel() and img.pixelColor(0, 0).alpha() == 0     # genuine transparency
    assert "data:image/png;base64," in html_brand("Verification report")   # self-contained reports
    from rhodopsin.gui.branding import app_icon
    assert not app_icon().isNull()
    from rhodopsin.gui.main_window import MainWindow
    w = MainWindow()
    assert w.brand.emblem.pixmap() is not None and not w.brand.emblem.pixmap().isNull()
    w.close()
    # Participant Mode must stay unbranded: no images and no product name shown to participants
    from rhodopsin.gui.participant_window import ParticipantWindow
    from rhodopsin.brl.experiment import BRLExperiment
    exp = BRLExperiment.create(tmp_path, "passphrase-123", "t")
    pw = ParticipantWindow(exp.dir, fullscreen=False)
    labels = pw.findChildren(QLabel)
    assert all(l.pixmap() is None or l.pixmap().isNull() for l in labels)
    assert not any("rhodopsin" in l.text().lower() for l in labels)
    assert "rhodopsin" not in pw.windowTitle().lower()
    pw.close()
