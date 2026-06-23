"""Background processing queue.

A single worker thread drains a FIFO queue, running core.pipeline.process_meeting one
meeting at a time. Serial on purpose: concurrent MLX transcription on the fanless M-series
Air just thermal-throttles, so FIFO is faster overall. This is pure core (no Qt) — it
talks to the UI only through plain callbacks, which the GUI wraps into Qt signals.
"""
import queue
import threading
from dataclasses import dataclass
from typing import Callable, Optional

from .pipeline import MeetingInput, ProcessResult, process_meeting


@dataclass
class Job:
    meeting: MeetingInput
    label: str


class ProcessingQueue:
    def __init__(
        self,
        on_status: Callable[[str, str], None] = lambda label, msg: None,
        on_job_done: Callable[[Job, ProcessResult], None] = lambda job, res: None,
        on_job_error: Callable[[Job, Exception], None] = lambda job, exc: None,
        on_queue_changed: Callable[[int, Optional[str]], None] = lambda pending, current: None,
        on_request_attendees: Optional[Callable[[], Optional[list]]] = None,
    ):
        self._q: "queue.Queue[Job]" = queue.Queue()
        self._on_status = on_status
        self._on_job_done = on_job_done
        self._on_job_error = on_job_error
        self._on_queue_changed = on_queue_changed
        self._on_request_attendees = on_request_attendees

        self._current: Optional[Job] = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def enqueue(self, job: Job):
        self._q.put(job)
        self._emit_queue_changed()

    def pending_count(self) -> int:
        return self._q.qsize()

    def current_label(self) -> Optional[str]:
        with self._lock:
            return self._current.label if self._current else None

    def is_busy(self) -> bool:
        with self._lock:
            return self._current is not None or not self._q.empty()

    def _emit_queue_changed(self):
        with self._lock:
            current = self._current.label if self._current else None
        self._on_queue_changed(self._q.qsize(), current)

    def _run(self):
        while not self._stop.is_set():
            try:
                job = self._q.get(timeout=0.5)
            except queue.Empty:
                continue
            with self._lock:
                self._current = job
            self._emit_queue_changed()
            try:
                res = process_meeting(
                    job.meeting,
                    on_status=lambda m, _label=job.label: self._on_status(_label, m),
                    on_request_attendees=self._on_request_attendees,
                )
                self._on_job_done(job, res)
            except Exception as e:  # never let one bad job kill the worker
                self._on_job_error(job, e)
            finally:
                with self._lock:
                    self._current = None
                self._q.task_done()
                self._emit_queue_changed()

    def shutdown(self, wait: bool = False, timeout: float = 5.0):
        self._stop.set()
        if wait:
            self._thread.join(timeout=timeout)
