"""Background workers so long-running operations never block the GUI."""

from __future__ import annotations

import functools
import threading
import traceback
from typing import Any, Callable

from PySide6.QtCore import QObject, QThread, Signal


class Worker(QObject):
    """Runs ``fn(progress=..., stop=...)`` on a QThread."""

    progress = Signal(float, str)
    finished = Signal(object)
    failed = Signal(str, str)     # message, traceback

    def __init__(self, fn: Callable[..., Any], *args, **kwargs):
        super().__init__()
        self.fn, self.args, self.kwargs = fn, args, kwargs
        self.stop_event = threading.Event()

    def run(self) -> None:
        try:
            res = self.fn(*self.args, progress=lambda f, m: self.progress.emit(float(f), str(m)),
                          stop=self.stop_event, **self.kwargs)
            self.finished.emit(res)
        except BaseException as exc:  # noqa: BLE001 - reported to the user
            self.failed.emit(f"{type(exc).__name__}: {exc}", traceback.format_exc())

    def cancel(self) -> None:
        self.stop_event.set()


def start_worker(parent: QObject, worker: Worker) -> QThread:
    th = QThread(parent)
    worker.moveToThread(th)
    th.started.connect(worker.run)
    worker.finished.connect(th.quit)
    worker.failed.connect(th.quit)
    th.finished.connect(th.deleteLater)
    # keep references alive for the lifetime of the thread. NOTE: only connect *bound methods* of
    # GUI-thread objects to worker signals; lambdas have no thread affinity and would run on the worker.
    parent._workers = getattr(parent, "_workers", set())
    parent._workers.add((th, worker))
    th.finished.connect(functools.partial(parent._workers.discard, (th, worker)))
    th.start()
    return th
