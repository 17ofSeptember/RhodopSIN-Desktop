"""Participant Mode: a dedicated, minimal, full-screen testing interface.

It reads only ``participant/schedule.json`` (trial ids and stimulus files) and writes only the
hash-chained response log.  It never touches the vault, never shows file names, target words,
conditions, audio or the trial key, and never reveals whether a response was correct.
"""

from __future__ import annotations

import queue
import threading
import time
from pathlib import Path

import av
import numpy as np
from PySide6.QtCore import QElapsedTimer, QRect, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QImage, QKeySequence, QPainter, QShortcut
from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QHBoxLayout, QLabel, QLineEdit, QMessageBox,
                               QPlainTextEdit, QPushButton, QRadioButton, QSlider, QStackedWidget, QVBoxLayout,
                               QWidget)

from ..brl.experiment import BRLExperiment, ExperimentError
from ..brl.responses import ResponseLogError, now_iso
from ..core.safety import SAFETY_NOTICE

QUESTION = "What words, images, concepts, memories, or impressions came to mind while watching the video?"
PRECAUTIONS = (
    "Photosensitivity precautions. The videos contain slow, low-amplitude changes in brightness and colour. "
    "Do not take part if you have epilepsy, a history of seizures or migraine triggered by light, or if you "
    "are sensitive to flicker. Watch in a normally lit room at a comfortable distance. If you feel any "
    "discomfort, dizziness or visual disturbance, press Esc or STOP immediately and look away. You may stop "
    "at any time without giving a reason.\n\n" + SAFETY_NOTICE)

CSS = """
QWidget#root { background: #111418; }
QLabel { color: #c9d1d9; font-size: 15pt; }
QLabel#small { color: #8b96a5; font-size: 11pt; }
QLabel#big { font-size: 22pt; color: #e6edf3; }
QPushButton { font-size: 14pt; padding: 10px 26px; background: #1c232c; color: #e6edf3; border: 1px solid #2f3945; border-radius: 4px; }
QPushButton:hover { border-color: #6a8fb0; }
QPushButton#go { background: #19435c; border-color: #4f8fb8; }
QPushButton#stop { background: #4a1416; border-color: #a33; color: #ffd7d7; }
QPlainTextEdit, QLineEdit { font-size: 14pt; background: #1a2027; color: #e6edf3; border: 1px solid #2f3945; padding: 6px; }
QCheckBox, QRadioButton { font-size: 13pt; color: #c9d1d9; }
QRadioButton::indicator { width: 14px; height: 14px; border-radius: 8px; border: 1px solid #5b6675; background: #1a2027; }
QRadioButton::indicator:checked { background: #4fc3f7; border-color: #4fc3f7; }
"""


class VideoCanvas(QWidget):
    """Paints the current frame scaled to fit (aspect preserved) on a black surround."""

    def __init__(self):
        super().__init__()
        self.img: QImage | None = None
        self.setAttribute(Qt.WA_OpaquePaintEvent)

    def set_frame(self, rgb: np.ndarray | None) -> None:
        if rgb is None:
            self.img = None
        else:
            self._buf = np.ascontiguousarray(rgb)
            h, w = self._buf.shape[:2]
            self.img = QImage(self._buf.data, w, h, w * 3, QImage.Format_RGB888)
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(0, 0, 0))
        if self.img is not None:
            iw, ih = self.img.width(), self.img.height()
            s = min(self.width() / iw, self.height() / ih)
            w, h = int(iw * s), int(ih * s)
            p.setRenderHint(QPainter.SmoothPixmapTransform, True)
            p.drawImage(QRect((self.width() - w) // 2, (self.height() - h) // 2, w, h), self.img)
        p.end()


class FrameFeeder(threading.Thread):
    """Decodes a stimulus ahead of presentation (bounded queue)."""

    def __init__(self, path: Path):
        super().__init__(daemon=True)
        self.path = path
        self.q: queue.Queue = queue.Queue(maxsize=45)
        self.stop_flag = threading.Event()
        self.fps = 30.0
        self.error: str | None = None
        with av.open(str(path)) as c:
            s = c.streams.video[0]
            self.fps = float(s.average_rate or s.guessed_rate or 30)
            self.n = s.frames or 0

    def run(self):
        try:
            with av.open(str(self.path)) as c:
                vs = c.streams.video[0]
                vs.thread_type = "AUTO"
                t0 = None
                for fr in c.decode(vs):
                    if self.stop_flag.is_set():
                        return
                    t = float(fr.pts * vs.time_base) if fr.pts is not None else 0.0
                    t0 = t if t0 is None else t0
                    self.q.put((t - t0, fr.to_ndarray(format="rgb24")))
        except Exception as exc:
            self.error = str(exc)
        finally:
            self.q.put(None)


class ParticipantWindow(QWidget):
    def __init__(self, experiment_dir: str | Path, fullscreen: bool = True):
        super().__init__()
        self.setObjectName("root")
        self.setStyleSheet(CSS)
        self.setWindowTitle("Perception study")
        self.exp = BRLExperiment(experiment_dir)
        self.session = None
        self.trials: list = []
        self.pos = 0
        self.session_start = time.monotonic()
        self.trial_meta: dict = {}
        self.stack = QStackedWidget()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.stack)
        self.p_welcome = self._page_welcome()
        self.p_prep = self._page_prep()
        self.p_play = self._page_play()
        self.p_resp = self._page_response()
        self.p_rest = self._page_rest()
        self.p_break = self._page_break()
        self.p_end = self._page_end()
        for p in (self.p_welcome, self.p_prep, self.p_play, self.p_resp, self.p_rest, self.p_break, self.p_end):
            self.stack.addWidget(p)
        QShortcut(QKeySequence(Qt.Key_Escape), self, activated=self._escape)
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.PreciseTimer)
        self.timer.timeout.connect(self._tick)
        self.rest_timer = QTimer(self)
        self.rest_timer.timeout.connect(self._rest_tick)
        self.feeder: FrameFeeder | None = None
        if fullscreen:
            self.showFullScreen()
        else:
            self.resize(1280, 800)
            self.show()

    # ------------------------------------------------------------------ pages
    def _center(self, *widgets, spacing=18) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.addStretch(1)
        inner = QWidget()
        inner.setMaximumWidth(1000)
        iv = QVBoxLayout(inner)
        iv.setSpacing(spacing)
        for x in widgets:
            if isinstance(x, QWidget):
                iv.addWidget(x)
            else:
                iv.addLayout(x)
        h = QHBoxLayout()
        h.addStretch(1)
        h.addWidget(inner, 10)
        h.addStretch(1)
        v.addLayout(h)
        v.addStretch(1)
        return w

    def _label(self, text, obj=None, wrap=True) -> QLabel:
        l = QLabel(text)
        l.setWordWrap(wrap)
        if obj:
            l.setObjectName(obj)
        return l

    def _page_welcome(self) -> QWidget:
        try:
            instr = self.exp.schedule()["instructions"]
        except Exception as exc:
            instr = f"This experiment is not ready for participants ({exc})."
        self.consent = QCheckBox("I have read the precautions above, I agree to take part, and I understand that I can "
                                 "stop at any time.")
        self.code = QLineEdit()
        self.code.setPlaceholderText("Participant code (optional, no real names)")
        self.resume_code = QLineEdit()
        self.resume_code.setPlaceholderText("Session code to resume (leave empty for a new session)")
        b = QPushButton("Begin")
        b.setObjectName("go")
        b.clicked.connect(self._begin)
        q = QPushButton("Exit")
        q.clicked.connect(self.close)
        row = QHBoxLayout()
        row.addWidget(b)
        row.addWidget(q)
        row.addStretch(1)
        return self._center(self._label("Perception study", "big"), self._label(instr),
                            self._label(PRECAUTIONS, "small"), self.consent, self.code, self.resume_code, row)

    def _page_prep(self) -> QWidget:
        self.lbl_trial = self._label("", "big")
        b = QPushButton("Start video")
        b.setObjectName("go")
        b.clicked.connect(self._start_trial)
        br = QPushButton("Take a break")
        br.clicked.connect(self._take_break)
        st = QPushButton("Stop experiment")
        st.setObjectName("stop")
        st.clicked.connect(self._stop_experiment)
        row = QHBoxLayout()
        for x in (b, br, st):
            row.addWidget(x)
        row.addStretch(1)
        return self._center(self.lbl_trial, self._label("Sit comfortably and look at the centre of the screen. "
                                                         "When you are ready, press Start video."), row)

    def _page_play(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        self.canvas = VideoCanvas()
        v.addWidget(self.canvas, 1)
        bar = QHBoxLayout()
        bar.setContentsMargins(12, 4, 12, 8)
        bar.addWidget(self._label("Esc or STOP ends playback at any time.", "small"))
        bar.addStretch(1)
        s = QPushButton("STOP")
        s.setObjectName("stop")
        s.setFocusPolicy(Qt.NoFocus)
        s.clicked.connect(self._stop_playback)
        bar.addWidget(s)
        v.addLayout(bar)
        return w

    def _page_response(self) -> QWidget:
        self.r_text = QPlainTextEdit()
        self.r_text.setPlaceholderText("Describe anything that came to mind, in your own words.")
        self.r_text.setMinimumHeight(170)
        self.r_nothing = QCheckBox("Nothing specific came to mind.")
        self.r_primary = QLineEdit()
        self.r_primary.setPlaceholderText("Primary impression (optional)")
        self.r_secondary = QLineEdit()
        self.r_secondary.setPlaceholderText("Secondary associations (optional)")
        self.r_emotion = QLineEdit()
        self.r_emotion.setPlaceholderText("Emotional impression (optional)")
        self.r_conf = QSlider(Qt.Horizontal)
        self.r_conf.setRange(0, 100)
        self.r_conf.setValue(0)
        self.lbl_conf = self._label("Confidence: 0 %", "small")
        self.r_conf.valueChanged.connect(lambda v: self.lbl_conf.setText(f"Confidence: {v} %"))
        self.r_timing = QButtonGroup(self)
        trow = QHBoxLayout()
        trow.addWidget(self._label("The impression emerged:", "small", wrap=False))
        for i, (key, text) in enumerate((("during", "during playback"), ("after", "after playback"),
                                          ("both", "both"), ("unsure", "not sure"))):
            rb = QRadioButton(text)
            rb.setProperty("key", key)
            self.r_timing.addButton(rb, i)
            trow.addWidget(rb)
        trow.addStretch(1)
        self.r_notes = QLineEdit()
        self.r_notes.setPlaceholderText("Additional notes (optional)")
        b = QPushButton("Submit response")
        b.setObjectName("go")
        b.clicked.connect(self._submit)
        row = QHBoxLayout()
        row.addWidget(b)
        row.addStretch(1)
        crow = QHBoxLayout()
        crow.addWidget(self.lbl_conf)
        crow.addWidget(self.r_conf, 1)
        return self._center(self._label(QUESTION, "big"), self.r_text, self.r_nothing, self.r_primary, self.r_secondary,
                            self.r_emotion, crow, trow, self.r_notes, row, spacing=10)

    def _page_rest(self) -> QWidget:
        self.lbl_rest = self._label("", "big")
        self.btn_next = QPushButton("Continue")
        self.btn_next.setObjectName("go")
        self.btn_next.clicked.connect(self._next)
        br = QPushButton("Take a break")
        br.clicked.connect(self._take_break)
        st = QPushButton("Stop experiment")
        st.setObjectName("stop")
        st.clicked.connect(self._stop_experiment)
        row = QHBoxLayout()
        for x in (self.btn_next, br, st):
            row.addWidget(x)
        row.addStretch(1)
        return self._center(self._label("Your response has been recorded.", "big"), self.lbl_rest,
                            self._label("Please rest your eyes. Look away from the screen if you like.", "small"), row)

    def _page_break(self) -> QWidget:
        self.lbl_break = self._label("Take as long as you need. Press Resume when you are ready.")
        b = QPushButton("Resume")
        b.setObjectName("go")
        b.clicked.connect(self._resume_from_break)
        st = QPushButton("Stop experiment")
        st.setObjectName("stop")
        st.clicked.connect(self._stop_experiment)
        row = QHBoxLayout()
        row.addWidget(b)
        row.addWidget(st)
        row.addStretch(1)
        return self._center(self._label("Break", "big"), self.lbl_break, row)

    def _page_end(self) -> QWidget:
        self.lbl_end = self._label("", "big")
        self.lbl_end_info = self._label("")
        b = QPushButton("Close")
        b.clicked.connect(self.close)
        row = QHBoxLayout()
        row.addWidget(b)
        row.addStretch(1)
        return self._center(self.lbl_end, self.lbl_end_info, row)

    # ------------------------------------------------------------------ flow
    def _begin(self):
        if not self.consent.isChecked():
            QMessageBox.information(self, "Consent", "Please read the precautions and tick the consent box to begin.")
            return
        try:
            if self.resume_code.text().strip():
                self.session = self.exp.resume_session(self.resume_code.text().strip())
            else:
                self.session = self.exp.start_session(self.code.text().strip())
        except (ExperimentError, ResponseLogError, FileNotFoundError) as exc:
            QMessageBox.warning(self, "Cannot start", str(exc))
            return
        self.session.event("consent_given", precautions_shown=True)
        self.trials = self.session.pending()
        self.total = len(self.session.schedule["trials"])
        self.pos = 0
        self.session_start = time.monotonic()
        self.since_break = 0
        if not self.trials:
            return self._finish("All trials in this session are complete.")
        self._show_prep()

    def _show_prep(self):
        t = self.trials[self.pos]
        done = self.total - len(self.trials) + self.pos
        self.lbl_trial.setText(f"Trial {done + 1} of {self.total}")
        self.stack.setCurrentWidget(self.p_prep)

    def _start_trial(self):
        if self.session is None or self.pos >= len(self.trials):
            return
        t = self.trials[self.pos]
        path = self.session.stimulus_path(t)
        try:
            self.feeder = FrameFeeder(path)
        except Exception as exc:
            QMessageBox.critical(self, "Playback error", "The video could not be opened. Please tell the operator.")
            self.session.event("playback_error", trial_id=t["trial_id"], error=str(exc)[:200])
            return
        self.trial_meta = {"trial_started_at": now_iso(), "frames_shown": 0, "frames_late": 0,
                           "playback_completed": False}
        self.canvas.set_frame(None)
        self.stack.setCurrentWidget(self.p_play)
        self.feeder.start()
        self.pending_frame = None
        self.clock = QElapsedTimer()
        self.clock.start()
        self.trial_meta["playback_started_at"] = now_iso()
        self.timer.start(2)

    def _tick(self):
        now = self.clock.elapsed() / 1000.0
        period = 1.0 / self.feeder.fps
        while True:
            if self.pending_frame is None:
                try:
                    self.pending_frame = self.feeder.q.get_nowait()
                except queue.Empty:
                    return
                if self.pending_frame is None:       # end of stream
                    self.timer.stop()
                    self.trial_meta["playback_completed"] = self.feeder.error is None
                    return self._end_playback()
            t, img = self.pending_frame
            if t > now:
                return
            if now - t > 1.5 * period:
                self.trial_meta["frames_late"] += 1
            self.canvas.set_frame(img)
            self.trial_meta["frames_shown"] += 1
            self.pending_frame = None

    def _end_playback(self):
        self.trial_meta["playback_ended_at"] = now_iso()
        if self.feeder is not None:
            self.feeder.stop_flag.set()
        self.canvas.set_frame(None)
        self._clear_form()
        self.stack.setCurrentWidget(self.p_resp)
        self.r_text.setFocus()

    def _stop_playback(self):
        if self.timer.isActive():
            self.timer.stop()
            self.trial_meta["playback_completed"] = False
            self.trial_meta["stopped_by_participant"] = True
            self.session.event("playback_stopped", trial_id=self.trials[self.pos]["trial_id"])
            r = QMessageBox.question(self, "Playback stopped", "Playback was stopped.\n\nDo you want to stop the "
                                     "experiment? (No = describe any impressions and continue)",
                                     QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes)
            self._end_playback()
            if r == QMessageBox.Yes:
                self._stop_experiment(confirm=False)

    def _escape(self):
        if self.stack.currentWidget() is self.p_play:
            self._stop_playback()
        elif self.stack.currentWidget() in (self.p_prep, self.p_rest, self.p_break):
            self._stop_experiment()

    def _clear_form(self):
        self.r_text.clear()
        self.r_nothing.setChecked(False)
        for w in (self.r_primary, self.r_secondary, self.r_emotion, self.r_notes):
            w.clear()
        self.r_conf.setValue(0)
        self.r_timing.setExclusive(False)
        for b in self.r_timing.buttons():
            b.setChecked(False)
        self.r_timing.setExclusive(True)

    def _submit(self):
        t = self.trials[self.pos]
        btn = self.r_timing.checkedButton()
        fields = {"free_text": self.r_text.toPlainText().strip(), "nothing_specific": self.r_nothing.isChecked(),
                  "primary": self.r_primary.text().strip(), "secondary": self.r_secondary.text().strip(),
                  "emotional": self.r_emotion.text().strip(), "confidence": self.r_conf.value(),
                  "impression_timing": btn.property("key") if btn else None, "notes": self.r_notes.text().strip()}
        try:
            self.session.submit(t["trial_id"], fields, {**self.trial_meta, "response_submitted_at": now_iso()})
        except ResponseLogError as exc:
            QMessageBox.information(self, "Response", str(exc))
            return
        self.pos += 1
        self.since_break += 1
        if self.pos >= len(self.trials):
            return self._finish("Thank you. You have completed all trials.")
        sched = self.session.schedule
        minutes = (time.monotonic() - self.session_start) / 60
        if minutes >= sched.get("max_session_minutes", 30):
            self.session.event("session_time_limit", minutes=round(minutes, 1))
            self.lbl_break.setText(f"You have been taking part for {minutes:.0f} minutes, which is the recommended "
                                   f"maximum for one session. We recommend stopping now and continuing another time "
                                   f"with your session code: {self.session.session_id}")
            self.stack.setCurrentWidget(self.p_break)
            return
        if sched.get("break_every") and self.since_break >= sched["break_every"]:
            self.since_break = 0
            self.session.event("scheduled_break")
            self.lbl_break.setText("Scheduled break. Take as long as you need, then press Resume.")
            self.stack.setCurrentWidget(self.p_break)
            return
        self._start_rest()

    def _start_rest(self):
        self.rest_left = float(self.session.schedule.get("rest_interval_s", 10))
        self.btn_next.setEnabled(self.rest_left <= 0)
        self._rest_tick()
        self.stack.setCurrentWidget(self.p_rest)
        self.rest_timer.start(250)

    def _rest_tick(self):
        if self.rest_left > 0:
            self.lbl_rest.setText(f"Next trial available in {self.rest_left:.0f} s")
            self.rest_left -= 0.25
        else:
            self.rest_timer.stop()
            self.lbl_rest.setText("Press Continue when you are ready.")
            self.btn_next.setEnabled(True)

    def _next(self):
        self.rest_timer.stop()
        self._show_prep()

    def _take_break(self):
        self.rest_timer.stop()
        self.session.event("break_requested")
        self.lbl_break.setText("Take as long as you need. Press Resume when you are ready.")
        self.stack.setCurrentWidget(self.p_break)

    def _resume_from_break(self):
        self.session.event("break_ended")
        self.since_break = 0
        self._show_prep()

    def _stop_experiment(self, confirm: bool = True):
        if confirm and QMessageBox.question(self, "Stop", "Stop the experiment now?") != QMessageBox.Yes:
            return
        self.timer.stop()
        self.rest_timer.stop()
        if self.feeder is not None:
            self.feeder.stop_flag.set()
        if self.session is not None:
            self.session.event("stopped_by_participant", remaining=len(self.trials) - self.pos)
        self._finish("The experiment has been stopped. Thank you for taking part.")

    def _finish(self, text: str):
        if self.session is not None and self.pos >= len(self.trials):
            self.session.event("session_complete")
        self.lbl_end.setText(text)
        sid = self.session.session_id if self.session else ""
        self.lbl_end_info.setText(f"Session code: {sid}\nPlease let the operator know you have finished." if sid else "")
        self.stack.setCurrentWidget(self.p_end)

    def closeEvent(self, e):
        self.timer.stop()
        if self.feeder is not None:
            self.feeder.stop_flag.set()
        super().closeEvent(e)


def run_participant(experiment_dir: str, fullscreen: bool = True) -> int:
    # Deliberately unbranded: no RhodopSIN logo, icon or name is shown to participants, because a brain
    # emblem is a semantic cue that could bias their reported impressions.
    app = QApplication.instance() or QApplication([])
    w = ParticipantWindow(experiment_dir, fullscreen)
    w.show()
    return app.exec()
