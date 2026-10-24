"""Experiment-profile management: save, load, duplicate, delete, compare."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QAbstractItemView, QFileDialog, QHBoxLayout, QLabel, QMessageBox, QPlainTextEdit,
                               QPushButton, QSplitter, QTableWidget, QVBoxLayout, QWidget)

from ..core.config import ExperimentProfile, compare_profiles
from ..core.profiles import ProfileManager
from .widgets import fill_table, heading, muted


class ProfilesWorkspace(QWidget):
    def __init__(self, state, parent=None):
        super().__init__(parent)
        self.state = state
        self.pm = ProfileManager()
        root = QVBoxLayout(self)
        bar = QHBoxLayout()
        actions = [("Save current", self.save_current), ("Load selected", self.load_selected),
                   ("Duplicate selected", self.duplicate_selected), ("Delete selected", self.delete_selected),
                   ("Compare two selected", self.compare_selected), ("Import profile file…", self.import_file),
                   ("Refresh", self.refresh)]
        for text, fn in actions:
            b = QPushButton(text)
            b.clicked.connect(fn)
            bar.addWidget(b)
        bar.addStretch(1)
        root.addLayout(bar)
        root.addWidget(muted(f"Profiles are stored as JSON in {self.pm.dir}. Each experiment directory also keeps a "
                             f"frozen copy (profile.json) of the exact configuration used."))
        split = QSplitter(Qt.Vertical)
        self.table = QTableWidget()
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.verticalHeader().setVisible(False)
        self.table.doubleClicked.connect(lambda _: self.load_selected())
        split.addWidget(self.table)
        bottom = QWidget()
        bl = QHBoxLayout(bottom)
        left = QVBoxLayout()
        left.addWidget(heading("Notes for the current profile"))
        self.notes = QPlainTextEdit()
        self.notes.textChanged.connect(self._notes)
        left.addWidget(self.notes)
        lw = QWidget()
        lw.setLayout(left)
        bl.addWidget(lw, 1)
        right = QVBoxLayout()
        self.cmp_label = heading("Comparison")
        right.addWidget(self.cmp_label)
        self.cmp = QTableWidget()
        self.cmp.verticalHeader().setVisible(False)
        right.addWidget(self.cmp)
        rw = QWidget()
        rw.setLayout(right)
        bl.addWidget(rw, 2)
        split.addWidget(bottom)
        root.addWidget(split, 1)
        state.profile_changed.connect(self._load_notes)
        self.refresh()
        self._load_notes()

    def refresh(self):
        self.rows = self.pm.list()
        fill_table(self.table, ["Name", "ID", "Created", "Oscillators", "Source", "Notes"],
                   [[r["name"], r["id"], r["created"], r["oscillators"], Path(r["source"]).name if r["source"] else "",
                     (r["notes"] or "").replace("\n", " ")[:80]] for r in self.rows])

    def _selected(self) -> list[dict]:
        idx = sorted({i.row() for i in self.table.selectionModel().selectedRows()})
        return [self.rows[i] for i in idx if i < len(self.rows)]

    def save_current(self):
        p = self.pm.save(self.state.profile)
        self.state.profile_path = p
        self.refresh()
        self.window().statusBar().showMessage(f"Saved profile to {p}", 5000)

    def load_selected(self):
        sel = self._selected()
        if not sel:
            return
        try:
            prof = ExperimentProfile.load(sel[0]["path"])
        except Exception as exc:
            QMessageBox.critical(self, "Load failed", str(exc))
            return
        self.state.set_profile(prof, Path(sel[0]["path"]))
        self.window().statusBar().showMessage(f"Loaded profile {prof.name} ({prof.id})", 5000)

    def duplicate_selected(self):
        sel = self._selected()
        src = ExperimentProfile.load(sel[0]["path"]) if sel else self.state.profile
        dup = self.pm.duplicate(src)
        self.refresh()
        self.window().statusBar().showMessage(f"Duplicated as {dup.id}", 5000)

    def delete_selected(self):
        sel = self._selected()
        if not sel:
            return
        if QMessageBox.question(self, "Delete", f"Delete {len(sel)} profile(s)?") == QMessageBox.Yes:
            for r in sel:
                Path(r["path"]).unlink(missing_ok=True)
            self.refresh()

    def compare_selected(self):
        sel = self._selected()
        if len(sel) == 1:
            a, b = ExperimentProfile.load(sel[0]["path"]), self.state.profile
            la, lb = sel[0]["name"], "current"
        elif len(sel) >= 2:
            a, b = ExperimentProfile.load(sel[0]["path"]), ExperimentProfile.load(sel[1]["path"])
            la, lb = sel[0]["name"], sel[1]["name"]
        else:
            QMessageBox.information(self, "Compare", "Select one profile (compared with the current one) or two.")
            return
        diffs = compare_profiles(a, b)
        self.cmp_label.setText(f"Comparison: {la}  vs  {lb}  ({len(diffs)} differences)")
        fill_table(self.cmp, ["Parameter", la, lb], [[k, str(x), str(y)] for k, x, y in diffs])

    def import_file(self):
        p, _ = QFileDialog.getOpenFileName(self, "Import profile", "", "Profile JSON (*.json)")
        if p:
            try:
                prof = ExperimentProfile.load(p)
                self.pm.save(prof)
                self.refresh()
            except Exception as exc:
                QMessageBox.critical(self, "Import failed", str(exc))

    def _load_notes(self):
        self.notes.blockSignals(True)
        self.notes.setPlainText(self.state.profile.notes)
        self.notes.blockSignals(False)

    def _notes(self):
        self.state.profile.notes = self.notes.toPlainText()
