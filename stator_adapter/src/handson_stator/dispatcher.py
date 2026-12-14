"""Main-thread command queue bridging gRPC worker threads to Isaac Sim."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future
import queue
import threading
from typing import TypeVar

T = TypeVar("T")


class MainThreadDispatcher:
    """Executes submitted callables sequentially on the thread running run_forever()."""

    def __init__(self) -> None:
        self._queue: queue.Queue[tuple[Callable[[], object], Future[object]] | None] = (
            queue.Queue()
        )
        self._closed = threading.Event()
        self._owner_thread_id: int | None = None

    def submit(self, fn: Callable[[], T], *, timeout_s: float | None = None) -> T:
        if (
            self._owner_thread_id is not None
            and threading.get_ident() == self._owner_thread_id
        ):
            return fn()
        if self._closed.is_set():
            raise RuntimeError("MainThreadDispatcher is stopped")
        fut: Future[object] = Future()
        self._queue.put((fn, fut))
        return fut.result(timeout=timeout_s)  # type: ignore[return-value]

    def run_forever(self, *, poll_s: float = 0.05) -> None:
        self._owner_thread_id = threading.get_ident()
        while not self._closed.is_set():
            try:
                item = self._queue.get(timeout=poll_s)
            except queue.Empty:
                continue
            if item is None:
                break
            fn, fut = item
            if fut.set_running_or_notify_cancel():
                try:
                    fut.set_result(fn())
                except BaseException as exc:
                    fut.set_exception(exc)

    def stop(self) -> None:
        self._closed.set()
        self._queue.put(None)
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                break
            if item is not None:
                _, fut = item
                if not fut.done():
                    fut.set_exception(RuntimeError("MainThreadDispatcher stopped"))
