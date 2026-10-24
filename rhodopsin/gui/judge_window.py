"""Independent blind evaluation: scoring interface for a reviewer.

The reviewer loads a judging packet (anonymised responses, each with a shuffled list of candidate
words).  The packet contains no condition, trial order or target identity; the mapping stays in the
experiment vault.  The reviewer rates every candidate 0-100 and saves a ratings file for the operator.
"""

from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QApplication, QFileDialog, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QMessageBox,
                               QPushButton, QSlider, QSpinBox, QTextEdit, QVBoxLayout, QWidget)

from . import theme


class JudgeWindow(QWidget):
    def __init__(self, packet_path: str | None = None):
        super().__init__()
        self.setWindowTitle("RhodopSIN - Independent blind evaluation")
        self.resize(900, 700)
        self.packet = None
        self.ratings: dict = {}
        self.i = 0
        v = QVBoxLayout(self)
        top = QHBoxLayout()
        b = QPushButton("Open judging packet…")
        b.clicked.connect(self.open_dialog)
        self.judge = QLineEdit()
        self.judge.setPlaceholderText("Reviewer name or code")
        top.addWidget(b)
        top.addWidget(QLabel("Reviewer"))
        top.addWidget(self.judge)
        v.addLayout(top)
        self.instr = QLabel("")
        self.instr.setWordWrap(True)
        self.instr.setObjectName("muted")
        v.addWidget(self.instr)
        self.pos = QLabel("")
        self.pos.setObjectName("heading")
        v.addWidget(self.pos)
        self.resp = QTextEdit()
        self.resp.setReadOnly(True)
        v.addWidget(self.resp, 2)
        self.grid_w = QWidget()
        self.grid = QGridLayout(self.grid_w)
        v.addWidget(self.grid_w, 2)
        nav = QHBoxLayout()
        for text, fn in (("◀ Previous", lambda: self.go(-1)), ("Next ▶", lambda: self.go(1))):
            bb = QPushButton(text)
            bb.clicked.connect(fn)
            nav.addWidget(bb)
        nav.addStretch(1)
        self.progress = QLabel("")
        nav.addWidget(self.progress)
        s = QPushButton("Save ratings…")
        s.setObjectName("primary")
        s.clicked.connect(self.save)
        nav.addWidget(s)
        v.addLayout(nav)
        self.sliders: list = []
        if packet_path:
            self.load(packet_path)

    def open_dialog(self):
        p, _ = QFileDialog.getOpenFileName(self, "Judging packet", "", "Judging packet (*.json)")
        if p:
            self.load(p)

    def load(self, path: str):
        self.packet = json.loads(Path(path).read_text(encoding="utf-8"))
        self.ratings = {it["item_id"]: {} for it in self.packet["items"]}
        self.instr.setText(self.packet.get("instructions", ""))
        self.i = 0
        self.show_item()

    def _store(self):
        if not self.packet or not self.sliders:
            return
        it = self.packet["items"][self.i]
        self.ratings[it["item_id"]] = {c: sb.value() for c, sb in self.sliders}

    def show_item(self):
        it = self.packet["items"][self.i]
        self.pos.setText(f"Item {self.i + 1} of {len(self.packet['items'])}")
        r = it["response"]
        txt = "(The participant reported that nothing specific came to mind.)\n\n" if it.get("nothing_specific") else ""
        labels = {"free_text": "Description", "primary": "Primary impression", "secondary": "Secondary associations",
                  "emotional": "Emotional impression", "notes": "Notes"}
        txt += "\n\n".join(f"{labels[k]}: {v}" for k, v in r.items() if v)
        self.resp.setPlainText(txt or "(empty)")
        while self.grid.count():
            w = self.grid.takeAt(0).widget()
            if w:
                w.deleteLater()
        self.sliders = []
        prev = self.ratings.get(it["item_id"], {})
        for k, c in enumerate(it["candidates"]):
            lab = QLabel(c)
            sl = QSlider(Qt.Horizontal)
            sl.setRange(0, 100)
            sb = QSpinBox()
            sb.setRange(0, 100)
            sl.valueChanged.connect(sb.setValue)
            sb.valueChanged.connect(sl.setValue)
            sb.setValue(int(prev.get(c, 0)))
            self.grid.addWidget(lab, k, 0)
            self.grid.addWidget(sl, k, 1)
            self.grid.addWidget(sb, k, 2)
            self.sliders.append((c, sb))
        done = sum(1 for v in self.ratings.values() if v)
        self.progress.setText(f"{done} item(s) rated")

    def go(self, d: int):
        if not self.packet:
            return
        self._store()
        self.i = max(0, min(len(self.packet["items"]) - 1, self.i + d))
        self.show_item()

    def save(self):
        if not self.packet:
            return
        self._store()
        if not self.judge.text().strip():
            QMessageBox.information(self, "Reviewer", "Enter your reviewer name or code.")
            return
        unrated = [k for k, v in self.ratings.items() if not v or not any(v.values())]
        if unrated and QMessageBox.question(self, "Unrated items",
                                            f"{len(unrated)} item(s) have all ratings at 0. Save anyway?") != QMessageBox.Yes:
            return
        p, _ = QFileDialog.getSaveFileName(self, "Save ratings", f"ratings_{self.packet['packet_id']}.json", "JSON (*.json)")
        if p:
            Path(p).write_text(json.dumps({"packet_id": self.packet["packet_id"], "judge": self.judge.text().strip(),
                                           "ratings": self.ratings}, indent=2, ensure_ascii=False), encoding="utf-8")
            QMessageBox.information(self, "Saved", "Ratings saved. Give the file to the experiment operator.")


def run_judge(packet: str | None = None) -> int:
    from .branding import app_icon, set_windows_app_id
    set_windows_app_id()
    app = QApplication.instance() or QApplication([])
    app.setWindowIcon(app_icon())
    theme.apply_theme(app)
    w = JudgeWindow(packet)
    w.show()
    return app.exec()
